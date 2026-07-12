"""
KernelBench-style reference tasks for special-function operations.

Same contract as `tasks.py`: each task is a PyTorch reference (the *correctness +
speed oracle*, exactly like KernelBench). A candidate kernel must match this
output on random inputs and is scored by speedup over this torch-eager baseline.

Every op here is written as a **single elementwise forward pass built from
composed primitive ops** (mul / add / exp / log / sqrt / pow / a fixed unrolled
series) rather than a `torch.special` one-liner. That is deliberate: it gives a
fused custom GPU kernel real headroom to beat the eager baseline, and it keeps
each op as one clean kernel target for Wafer/Luminal generation.

The `__main__` block runs a CPU self-test comparing every module against
`torch.special` (and `scipy.special` where torch lacks the function).
"""
import math
import torch
import torch.nn as nn

TWO_PI = 2.0 * math.pi
SQRT_2PI = math.sqrt(TWO_PI)
LOG_SQRT_2PI = 0.5 * math.log(TWO_PI)

# Lanczos g=7, n=9 coefficients (Numerical Recipes / Wikipedia).
_LANCZOS_G = 7.0
_LANCZOS_C = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)


# --- one nn.Module per special-function op (torch reference / KernelBench oracle) ---

class LanczosGamma(nn.Module):
    # Gamma(x) via the Lanczos approximation (valid for Re(x) > 0.5).
    def forward(self, x):
        z = x - 1.0
        acc = torch.full_like(x, _LANCZOS_C[0])
        for i in range(1, len(_LANCZOS_C)):
            acc = acc + _LANCZOS_C[i] / (z + float(i))
        t = z + (_LANCZOS_G + 0.5)
        return SQRT_2PI * t.pow(z + 0.5) * torch.exp(-t) * acc


class LGamma(nn.Module):
    # log Gamma(x) via Lanczos, evaluated in log space (valid for x > 0.5).
    def forward(self, x):
        z = x - 1.0
        acc = torch.full_like(x, _LANCZOS_C[0])
        for i in range(1, len(_LANCZOS_C)):
            acc = acc + _LANCZOS_C[i] / (z + float(i))
        t = z + (_LANCZOS_G + 0.5)
        return LOG_SQRT_2PI + (z + 0.5) * torch.log(t) - t + torch.log(acc)


class Digamma(nn.Module):
    # psi(x): fixed 6-step recurrence up to the asymptotic regime, then series.
    # psi(x) = psi(x+n) - sum_{k=0..n-1} 1/(x+k),  large-y expansion for psi(x+n).
    def __init__(self, n_shift=6):
        super().__init__(); self.n_shift = n_shift
    def forward(self, x):
        s = torch.zeros_like(x)
        y = x
        for _ in range(self.n_shift):
            s = s + 1.0 / y
            y = y + 1.0
        inv = 1.0 / y
        inv2 = inv * inv
        # psi(y) = ln y - 1/(2y) - 1/(12 y^2) + 1/(120 y^4) - 1/(252 y^6)
        tail = inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0)))
        return torch.log(y) - 0.5 * inv - tail - s


class Erf(nn.Module):
    # erf(x) via Abramowitz & Stegun 7.1.26 rational approximation.
    def forward(self, x):
        p = 0.3275911
        a1, a2, a3, a4, a5 = (
            0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429,
        )
        sign = torch.sign(x)
        ax = x.abs()
        t = 1.0 / (1.0 + p * ax)
        poly = t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))))
        return sign * (1.0 - poly * torch.exp(-ax * ax))


class Erfc(nn.Module):
    # erfc(x) = 1 - erf(x), erf via Abramowitz & Stegun 7.1.26.
    def forward(self, x):
        p = 0.3275911
        a1, a2, a3, a4, a5 = (
            0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429,
        )
        sign = torch.sign(x)
        ax = x.abs()
        t = 1.0 / (1.0 + p * ax)
        poly = t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))))
        erf = sign * (1.0 - poly * torch.exp(-ax * ax))
        return 1.0 - erf


class RegularizedGammaP(nn.Module):
    # P(a, x) = gamma(a, x) / Gamma(a) via the lower series (converges for x < a+1):
    #   P(a,x) = exp(-x + a ln x - lgamma(a)) * sum_{n>=0} x^n / (a (a+1)...(a+n))
    def __init__(self, n_terms=60):
        super().__init__(); self.n_terms = n_terms
    def forward(self, a, x):
        term = 1.0 / a
        total = term.clone()
        ap = a.clone()
        for _ in range(self.n_terms):
            ap = ap + 1.0
            term = term * x / ap
            total = total + term
        return total * torch.exp(-x + a * torch.log(x) - torch.lgamma(a))


class BesselI0(nn.Module):
    # I0(x) = sum_{k>=0} (x/2)^(2k) / (k!)^2  (power series, even function).
    def __init__(self, n_terms=40):
        super().__init__(); self.n_terms = n_terms
    def forward(self, x):
        y = (0.5 * x) * (0.5 * x)          # (x/2)^2
        term = torch.ones_like(x)
        total = term.clone()
        for k in range(1, self.n_terms + 1):
            term = term * y / float(k * k)
            total = total + term
        return total


class EllipticK(nn.Module):
    # Complete elliptic integral K(m) via the arithmetic-geometric mean:
    #   K(m) = pi / (2 * AGM(1, sqrt(1 - m))),  parameter convention m = k^2.
    def __init__(self, n_iter=8):
        super().__init__(); self.n_iter = n_iter
    def forward(self, m):
        a = torch.ones_like(m)
        b = torch.sqrt(1.0 - m)
        for _ in range(self.n_iter):
            a_next = 0.5 * (a + b)
            b = torch.sqrt(a * b)
            a = a_next
        return (0.5 * math.pi) / a


# --- input generators (random tensors, ~1<<20 elements) ----------------------

def _rand(shape, device, seed, lo, hi):
    g = torch.Generator(device=device).manual_seed(seed)
    u = torch.rand(shape, generator=g, device=device, dtype=torch.float32)
    return lo + (hi - lo) * u


def gamma_inputs(device="cuda", seed=0, N=1 << 20):
    # x > 0.5 so the Lanczos branch is exact.
    return [_rand((N,), device, seed, 0.6, 6.0)]


def digamma_inputs(device="cuda", seed=0, N=1 << 20):
    return [_rand((N,), device, seed, 0.6, 8.0)]


def erf_inputs(device="cuda", seed=0, N=1 << 20):
    return [_rand((N,), device, seed, -3.0, 3.0)]


def gammainc_inputs(device="cuda", seed=0, N=1 << 20):
    # a in [1.5, 5], x = u * a with u in [0.05, 0.85] so x < a+1 (series converges).
    a = _rand((N,), device, seed, 1.5, 5.0)
    u = _rand((N,), device, seed + 1, 0.05, 0.85)
    return [a, u * a]


def i0_inputs(device="cuda", seed=0, N=1 << 20):
    return [_rand((N,), device, seed, -6.0, 6.0)]


def ellipk_inputs(device="cuda", seed=0, N=1 << 20):
    # parameter m in [0, 0.9).
    return [_rand((N,), device, seed, 0.0, 0.9)]


# name -> (module_factory, input_factory).  Same registry contract as tasks.py.
TASKS = {
    "lanczos_gamma":     (lambda: LanczosGamma(),      gamma_inputs),
    "lgamma":            (lambda: LGamma(),            gamma_inputs),
    "digamma":           (lambda: Digamma(),           digamma_inputs),
    "erf":               (lambda: Erf(),               erf_inputs),
    "erfc":              (lambda: Erfc(),              erf_inputs),
    "regularized_gamma_p": (lambda: RegularizedGammaP(), gammainc_inputs),
    "bessel_i0":         (lambda: BesselI0(),          i0_inputs),
    "elliptic_k":        (lambda: EllipticK(),         ellipk_inputs),
}


# --- CPU self-test against torch.special / scipy.special ----------------------

if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cpu"

    def check(name, got, ref, rtol=1e-3, atol=1e-4):
        got = got.double(); ref = ref.double()
        ok = torch.allclose(got, ref, rtol=rtol, atol=atol)
        max_abs = (got - ref).abs().max().item()
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:22s} max|err|={max_abs:.3e}")
        return ok

    all_ok = True

    (x,) = gamma_inputs(dev)
    all_ok &= check("lanczos_gamma", LanczosGamma()(x), torch.exp(torch.special.gammaln(x)))
    all_ok &= check("lgamma", LGamma()(x), torch.special.gammaln(x))

    (xd,) = digamma_inputs(dev)
    all_ok &= check("digamma", Digamma()(xd), torch.special.digamma(xd))

    (xe,) = erf_inputs(dev)
    all_ok &= check("erf", Erf()(xe), torch.special.erf(xe))
    all_ok &= check("erfc", Erfc()(xe), torch.special.erfc(xe))

    a, xg = gammainc_inputs(dev)
    all_ok &= check("regularized_gamma_p", RegularizedGammaP()(a, xg),
                    torch.special.gammainc(a, xg))

    (xi,) = i0_inputs(dev)
    all_ok &= check("bessel_i0", BesselI0()(xi), torch.special.i0(xi))

    (m,) = ellipk_inputs(dev)
    try:
        import scipy.special as sp
        ref_k = torch.from_numpy(sp.ellipk(m.numpy())).float()
        all_ok &= check("elliptic_k", EllipticK()(m), ref_k)
    except ImportError:
        print("  [SKIP] elliptic_k             (scipy not available)")

    print("ALL PASS" if all_ok else "SOME FAILURES")
