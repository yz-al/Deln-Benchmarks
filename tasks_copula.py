"""
KernelBench-style reference tasks for copula operations.

Same contract as `tasks.py`: each task is a PyTorch reference (the *correctness +
speed oracle*, exactly like KernelBench). A candidate kernel must match this
output on random inputs and is scored by speedup over this torch-eager baseline.
`export_kernelbench.py` turns these into per-op KernelBench task files; the
self-contained evaluator in `evaluator.py` also consumes them directly.

A copula couples uniform margins into a joint law on the unit square. Every op
here is a **single elementwise forward pass** (the per-sample copula density) or
a **single reduction** (Kendall's tau, the tail-dependence estimate) built from
composed primitive torch ops rather than a library one-liner -- deliberately, so
a fused custom GPU kernel has real headroom over the eager baseline and each op
stays one clean kernel target for Wafer/Luminal generation.

Input conventions mirror the copula pipeline:
- The Gaussian / Archimedean densities take **uniform pseudo-observations**
  ``u, v`` in (0, 1); the Gaussian normal-quantile transform is done inline with
  ``torch.erfinv``.
- The Student-t copula density takes per-sample **t-scores** ``t1, t2`` (the
  marginal t-quantile transform is applied by the input generator, since torch
  has no t-quantile); the module evaluates the copula density given the scores.

The `__main__` block runs a CPU self-test comparing every module against a NumPy
closed form (and `scipy.stats` for Kendall's tau where available).
"""
import math
import torch
import torch.nn as nn

EPS = 1e-6


# --- one nn.Module per copula op (torch reference / KernelBench oracle) -------

class GaussianCopulaLogDensity(nn.Module):
    # log c(u,v) for the bivariate Gaussian copula, correlation rho.
    # z_i = sqrt(2) erfinv(2 u_i - 1);  then
    #   log c = -0.5 ln(1-r^2) - (r^2(z1^2+z2^2) - 2 r z1 z2) / (2(1-r^2)).
    def __init__(self, rho=0.5):
        super().__init__(); self.rho = rho
    def forward(self, u, v):
        r = self.rho
        z1 = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
        z2 = math.sqrt(2.0) * torch.erfinv(2.0 * v - 1.0)
        omr2 = 1.0 - r * r
        quad = (r * r * (z1 * z1 + z2 * z2) - 2.0 * r * z1 * z2) / (2.0 * omr2)
        return -0.5 * math.log(omr2) - quad


class StudentTCopulaLogDensity(nn.Module):
    # log c of the bivariate Student-t copula (dof nu, correlation rho), given the
    # per-sample t-scores t1, t2 (marginal t-quantile applied by the generator):
    #   const + ((nu+1)/2)(ln(1+t1^2/nu)+ln(1+t2^2/nu))
    #         - ((nu+2)/2) ln(1 + (t1^2+t2^2-2 r t1 t2)/(nu(1-r^2))).
    def __init__(self, nu=5.0, rho=0.4):
        super().__init__(); self.nu = nu; self.rho = rho
    def forward(self, t1, t2):
        nu, r = self.nu, self.rho
        omr2 = 1.0 - r * r
        const = (math.lgamma((nu + 2.0) / 2.0) + math.lgamma(nu / 2.0)
                 - 2.0 * math.lgamma((nu + 1.0) / 2.0) - 0.5 * math.log(omr2))
        marg = ((nu + 1.0) / 2.0) * (torch.log(1.0 + t1 * t1 / nu)
                                     + torch.log(1.0 + t2 * t2 / nu))
        joint = ((nu + 2.0) / 2.0) * torch.log(
            1.0 + (t1 * t1 + t2 * t2 - 2.0 * r * t1 * t2) / (nu * omr2))
        return const + marg - joint


class ClaytonCopulaDensity(nn.Module):
    # Clayton density c(u,v) = (1+th) (u v)^(-th-1) (u^-th + v^-th - 1)^(-1/th-2).
    def __init__(self, theta=2.0):
        super().__init__(); self.theta = theta
    def forward(self, u, v):
        th = self.theta
        s = u.pow(-th) + v.pow(-th) - 1.0
        return (1.0 + th) * (u * v).pow(-th - 1.0) * s.pow(-1.0 / th - 2.0)


class GumbelCopulaDensity(nn.Module):
    # Gumbel density via its log form; x=-ln u, y=-ln v, A=x^th+y^th, w=A^(1/th):
    #   c = exp(-w - ln(uv) + (th-1)(ln x+ln y) + (1/th-2) ln A + ln(w+th-1)).
    def __init__(self, theta=2.0):
        super().__init__(); self.theta = theta
    def forward(self, u, v):
        th = self.theta
        x = -torch.log(u)
        y = -torch.log(v)
        a = x.pow(th) + y.pow(th)
        w = a.pow(1.0 / th)
        log_c = (-w - (torch.log(u) + torch.log(v))
                 + (th - 1.0) * (torch.log(x) + torch.log(y))
                 + (1.0 / th - 2.0) * torch.log(a) + torch.log(w + th - 1.0))
        return torch.exp(log_c)


class FrankCopulaDensity(nn.Module):
    # Frank density c(u,v) = th(1-e^-th) e^{-th(u+v)}
    #                        / [(1-e^-th) - (1-e^{-th u})(1-e^{-th v})]^2.
    def __init__(self, theta=3.0):
        super().__init__(); self.theta = theta
    def forward(self, u, v):
        th = self.theta
        e = math.exp(-th)
        num = th * (1.0 - e) * torch.exp(-th * (u + v))
        den = (1.0 - e) - (1.0 - torch.exp(-th * u)) * (1.0 - torch.exp(-th * v))
        return num / (den * den)


class KendallTau(nn.Module):
    # Kendall's tau = (1/(n(n-1))) sum_{i,j} sign((x_i-x_j)(y_i-y_j)), the
    # concordant-minus-discordant rank correlation (O(n^2) all-pairs reduction).
    def forward(self, x, y):
        n = x.shape[0]
        s = torch.sign((x[:, None] - x[None, :]) * (y[:, None] - y[None, :]))
        return s.sum() / (n * (n - 1))


class TailDependence(nn.Module):
    # Nonparametric lower tail-dependence estimate lambda_L(q) = C_n(q,q) / q,
    # the empirical joint lower-exceedance probability below threshold q.
    def __init__(self, q=0.05):
        super().__init__(); self.q = q
    def forward(self, u, v):
        q = self.q
        joint = ((u <= q) & (v <= q)).to(u.dtype)
        return joint.mean() / q


# --- input generators (random tensors on the target device) ------------------

def _uniform(shape, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    u = torch.rand(shape, generator=g, device=device, dtype=torch.float32)
    return EPS + (1.0 - 2.0 * EPS) * u          # keep away from 0/1 boundaries


def uniform_pair_inputs(device="cuda", seed=0, B=1 << 20):
    return [_uniform((B,), device, seed), _uniform((B,), device, seed + 1)]


def t_score_inputs(device="cuda", seed=0, B=1 << 20, nu=5.0):
    # Marginal t-quantile transform lives here: sample Student-t scores directly.
    # t = z * sqrt(nu / w), with z ~ N(0,1) and w ~ chi-square(nu).
    g = torch.Generator(device=device).manual_seed(seed)
    z1 = torch.randn((B,), generator=g, device=device, dtype=torch.float32)
    z2 = torch.randn((B,), generator=g, device=device, dtype=torch.float32)
    # Build w ~ chi-square(nu) reproducibly straight from `g`. `Chi2.sample`
    # ignores our generator (it draws from torch's GLOBAL RNG), which made this
    # factory NON-deterministic for a fixed seed -- a fatal benchmark bug, since
    # then no kernel can reproducibly match the reference. chi-square(nu) is the
    # sum of `nu` squared standard normals for integer nu; for general nu it is
    # Gamma(nu/2, 2), which we draw as 2 * standard-gamma(nu/2) from `g`.
    def _chi2(n):
        k = float(nu)
        if float(k).is_integer():
            z = torch.randn((B, int(k)), generator=g, device=device, dtype=torch.float32)
            return (z * z).sum(-1)
        # non-integer dof: Gamma(k/2, scale=2) via the generator
        gam = torch._standard_gamma(
            torch.full((B,), k / 2.0, device=device, dtype=torch.float32), generator=g)
        return 2.0 * gam
    w1 = _chi2(0).clamp_min(1e-12)
    w2 = _chi2(1).clamp_min(1e-12)
    return [z1 * torch.sqrt(nu / w1), z2 * torch.sqrt(nu / w2)]


def paired_sample_inputs(device="cuda", seed=0, B=4096):
    # Modest n for the O(n^2) Kendall reduction; a correlated (x, y) pair.
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.rand((B,), generator=g, device=device, dtype=torch.float32)
    e = torch.rand((B,), generator=g, device=device, dtype=torch.float32)
    return [x, 0.7 * x + 0.3 * e]


# name -> (module_factory, input_factory).  Same registry contract as tasks.py.
TASKS = {
    "gaussian_copula_logpdf": (lambda: GaussianCopulaLogDensity(0.5), uniform_pair_inputs),
    "student_t_copula_logpdf": (lambda: StudentTCopulaLogDensity(5.0, 0.4), t_score_inputs),
    "clayton_copula_density": (lambda: ClaytonCopulaDensity(2.0),    uniform_pair_inputs),
    "gumbel_copula_density":  (lambda: GumbelCopulaDensity(2.0),     uniform_pair_inputs),
    "frank_copula_density":   (lambda: FrankCopulaDensity(3.0),      uniform_pair_inputs),
    "kendall_tau":            (lambda: KendallTau(),                 paired_sample_inputs),
    "tail_dependence":        (lambda: TailDependence(0.05),         paired_sample_inputs),
}


# --- CPU self-test against NumPy closed forms / scipy -------------------------

if __name__ == "__main__":
    import numpy as np
    torch.manual_seed(0)
    dev = "cpu"

    def check(name, got, ref, rtol=1e-3, atol=1e-4):
        got = torch.as_tensor(got).double()
        ref = torch.as_tensor(ref).double()
        ok = torch.allclose(got, ref, rtol=rtol, atol=atol)
        max_abs = (got - ref).abs().max().item()
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:24s} max|err|={max_abs:.3e}")
        return ok

    all_ok = True

    # Gaussian copula log-density vs a NumPy evaluation of the same closed form.
    u, v = uniform_pair_inputs(dev)
    z1 = (math.sqrt(2) * torch.erfinv(2 * u - 1)).numpy().astype(np.float64)
    z2 = (math.sqrt(2) * torch.erfinv(2 * v - 1)).numpy().astype(np.float64)
    r = 0.5
    ref_g = -0.5 * np.log(1 - r * r) - (r * r * (z1 * z1 + z2 * z2) - 2 * r * z1 * z2) / (2 * (1 - r * r))
    all_ok &= check("gaussian_copula_logpdf", GaussianCopulaLogDensity(0.5)(u, v), torch.from_numpy(ref_g))

    # Student-t copula log-density vs a direct NumPy evaluation of the same form.
    t1, t2 = t_score_inputs(dev)
    a1, a2 = t1.numpy().astype(np.float64), t2.numpy().astype(np.float64)
    nu, rr = 5.0, 0.4
    omr2 = 1 - rr * rr
    const = (math.lgamma((nu + 2) / 2) + math.lgamma(nu / 2) - 2 * math.lgamma((nu + 1) / 2) - 0.5 * math.log(omr2))
    marg = (nu + 1) / 2 * (np.log(1 + a1 * a1 / nu) + np.log(1 + a2 * a2 / nu))
    joint = (nu + 2) / 2 * np.log(1 + (a1 * a1 + a2 * a2 - 2 * rr * a1 * a2) / (nu * omr2))
    all_ok &= check("student_t_copula_logpdf", StudentTCopulaLogDensity(5.0, 0.4)(t1, t2),
                    torch.from_numpy(const + marg - joint))

    # Archimedean densities vs a central finite difference of each copula CDF.
    us, vs = 0.3, 0.6
    uu = torch.tensor([us]); vv = torch.tensor([vs])

    def fd2(C, th, h=1e-4):
        return (C(us + h, vs + h, th) - C(us + h, vs - h, th)
                - C(us - h, vs + h, th) + C(us - h, vs - h, th)) / (4 * h * h)
    clayton_C = lambda a, b, th: (a ** -th + b ** -th - 1.0) ** (-1.0 / th)
    gumbel_C = lambda a, b, th: math.exp(-(( -math.log(a)) ** th + (-math.log(b)) ** th) ** (1.0 / th))
    frank_C = lambda a, b, th: -1.0 / th * math.log(1 + (math.exp(-th * a) - 1) * (math.exp(-th * b) - 1) / (math.exp(-th) - 1))
    all_ok &= check("clayton_copula_density", ClaytonCopulaDensity(2.0)(uu, vv), torch.tensor([fd2(clayton_C, 2.0)]))
    all_ok &= check("gumbel_copula_density", GumbelCopulaDensity(2.0)(uu, vv), torch.tensor([fd2(gumbel_C, 2.0)]), rtol=1e-2, atol=1e-3)
    all_ok &= check("frank_copula_density", FrankCopulaDensity(3.0)(uu, vv), torch.tensor([fd2(frank_C, 3.0)]), rtol=1e-2, atol=1e-3)

    # Kendall's tau vs scipy (falls back to an O(n^2) numpy reference).
    x, y = paired_sample_inputs(dev, B=800)
    try:
        from scipy import stats as _sps
        ref_tau = _sps.kendalltau(x.numpy(), y.numpy()).statistic
    except ImportError:
        xn, yn = x.numpy(), y.numpy()
        ref_tau = np.mean([np.sign((xn[i] - xn) * (yn[i] - yn)).sum() for i in range(len(xn))]) / (len(xn) - 1)
    all_ok &= check("kendall_tau", KendallTau()(x, y), torch.tensor(ref_tau), rtol=1e-2, atol=1e-2)

    # Tail-dependence estimate vs a direct NumPy count.
    xu, yu = paired_sample_inputs(dev)
    q = 0.05
    ref_td = ((xu.numpy() <= q) & (yu.numpy() <= q)).mean() / q
    all_ok &= check("tail_dependence", TailDependence(0.05)(xu, yu), torch.tensor(ref_td))

    print("ALL PASS" if all_ok else "SOME FAILURES")
