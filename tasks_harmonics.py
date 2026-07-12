"""
KernelBench-style reference tasks for the spherical-harmonics operations.

Same contract as `tasks.py`: each task is a PyTorch reference (the *correctness +
speed oracle*, exactly like KernelBench: a candidate kernel must match this
output on random inputs and is scored by speedup over this torch-eager
baseline). `export_kernelbench.py` turns these into per-op KernelBench task
files; the self-contained evaluator in `evaluator.py` also consumes them
directly.

Every op here is a single forward pass that maps cleanly onto one (or a small
fixed unroll of) GPU kernel(s) — batched over many angular points and over all
(l, m) up to Lmax=16:

  * associated Legendre  P_l^m(cos theta)   via the stable forward recurrence,
  * real spherical harmonics  Y_lm(theta, phi),
  * angular power spectrum  C_l = mean_m |a_lm|^2  from coefficients,
  * forward SHT  as a basis-matrix matmul  Ylm_matrix @ f,
  * Gauss-Legendre weighted sum (quadrature)  weights @ f.

Iterative / adaptive transforms (e.g. multi-step recursive SHT pipelines) are
intentionally excluded from the kernel-gen loop; they are multi-kernel
algorithms, benchmarked separately in ../bench/.
"""
import math

import torch
import torch.nn as nn

LMAX = 16                                   # maximum degree l
N_HALF = (LMAX + 1) * (LMAX + 2) // 2       # # of (l, m) with 0 <= m <= l  (=153)
N_FULL = (LMAX + 1) ** 2                     # # of (l, m) with -l <= m <= l (=289)


# --- shared plain-torch associated-Legendre recurrence -----------------------

def _legendre_recurrence(x, L):
    """Stable forward recurrence for the associated Legendre functions P_l^m(x),
    for all 0 <= m <= l <= L, including the Condon-Shortley phase.

    x = cos(theta), any batch shape.  Returns a dict {(l, m): tensor_like_x}.
    """
    s = torch.sqrt(torch.clamp(1.0 - x * x, min=0.0))          # sin(theta)
    P = {(0, 0): torch.ones_like(x)}
    # sectoral (diagonal) terms:  P_m^m = -(2m-1) sin(theta) P_{m-1}^{m-1}
    for m in range(1, L + 1):
        P[(m, m)] = -(2 * m - 1) * s * P[(m - 1, m - 1)]
    # ascend in l at fixed m
    for m in range(0, L + 1):
        if m + 1 <= L:
            P[(m + 1, m)] = x * (2 * m + 1) * P[(m, m)]
        for l in range(m + 2, L + 1):
            P[(l, m)] = ((2 * l - 1) * x * P[(l - 1, m)]
                         - (l + m - 1) * P[(l - 2, m)]) / (l - m)
    return P


# --- one nn.Module per spherical-harmonics op (torch reference / oracle) ------

class AssociatedLegendre(nn.Module):
    # P_l^m(cos theta), stacked over 0 <= m <= l <= Lmax, batched over points.
    def __init__(self, Lmax=LMAX):
        super().__init__()
        self.Lmax = Lmax
        self.order = [(l, m) for l in range(Lmax + 1) for m in range(l + 1)]

    def forward(self, x):                              # x: (B,)  = cos(theta)
        P = _legendre_recurrence(x, self.Lmax)
        return torch.stack([P[(l, m)] for (l, m) in self.order], dim=-1)


class RealSphericalHarmonics(nn.Module):
    # Orthonormal real Y_lm(theta, phi), stacked over -l <= m <= l <= Lmax.
    def __init__(self, Lmax=LMAX):
        super().__init__()
        self.Lmax = Lmax
        self.order = [(l, m) for l in range(Lmax + 1) for m in range(-l, l + 1)]
        # normalization N_l^m = sqrt( (2l+1)/(4pi) * (l-m)!/(l+m)! ),  m = |m|
        self.norm = {}
        for l in range(Lmax + 1):
            for m in range(l + 1):
                self.norm[(l, m)] = math.sqrt(
                    (2 * l + 1) / (4 * math.pi)
                    * math.factorial(l - m) / math.factorial(l + m)
                )

    def forward(self, theta, phi):                     # theta, phi: (B,)
        x = torch.cos(theta)
        P = _legendre_recurrence(x, self.Lmax)
        root2 = math.sqrt(2.0)
        cols = []
        for (l, m) in self.order:
            am = abs(m)
            plm = self.norm[(l, am)] * P[(l, am)]
            if m > 0:
                cols.append(root2 * plm * torch.cos(m * phi))
            elif m < 0:
                cols.append(root2 * plm * torch.sin(am * phi))
            else:
                cols.append(plm)
        return torch.stack(cols, dim=-1)


class AngularPowerSpectrum(nn.Module):
    # C_l = (1/(2l+1)) sum_{m=-l}^{l} a_lm^2  from real coefficients, batched.
    def __init__(self, Lmax=LMAX):
        super().__init__()
        self.Lmax = Lmax

    def forward(self, a):                              # a: (B, (Lmax+1)^2)
        # Infer Lmax from the INPUT width ((Lmax+1)^2 coefficients) rather than the
        # fixed self.Lmax. With self.Lmax, a smaller-Lmax input left the trailing
        # blocks empty and `mean` over an empty slice produced NaN; deriving Lmax
        # from `a` makes the op well-defined for any band limit.
        Lmax = int(round(a.shape[-1] ** 0.5)) - 1      # a.shape[-1] == (Lmax+1)^2
        out, idx = [], 0
        for l in range(Lmax + 1):
            n = 2 * l + 1
            block = a[..., idx:idx + n]
            out.append((block * block).mean(-1))
            idx += n
        return torch.stack(out, dim=-1)                # (B, Lmax+1)


class ForwardSHT(nn.Module):
    # Forward spherical-harmonic transform as a basis-matrix matmul.
    def forward(self, Ylm, f):                         # (N_lm, Npix) @ (Npix, C)
        return Ylm @ f


class GaussLegendreWeightedSum(nn.Module):
    # Gauss-Legendre quadrature: integral ~ sum_i w_i f_i  == weights @ f.
    def forward(self, weights, f):                     # (Npix,) @ (Npix, C)
        return weights @ f


# --- input generators (random CUDA float32 tensor lists) ---------------------

def legendre_inputs(device="cuda", seed=0, B=1 << 16):
    g = torch.Generator(device=device).manual_seed(seed)
    theta = torch.rand(B, generator=g, device=device, dtype=torch.float32) * math.pi
    return [torch.cos(theta)]


def sph_inputs(device="cuda", seed=0, B=1 << 16):
    g = torch.Generator(device=device).manual_seed(seed)
    theta = torch.rand(B, generator=g, device=device, dtype=torch.float32) * math.pi
    phi = torch.rand(B, generator=g, device=device, dtype=torch.float32) * (2 * math.pi)
    return [theta, phi]


def alm_inputs(device="cuda", seed=0, B=1 << 16, Lmax=LMAX):
    g = torch.Generator(device=device).manual_seed(seed)
    n = (Lmax + 1) ** 2
    return [torch.randn((B, n), generator=g, device=device, dtype=torch.float32)]


def sht_inputs(device="cuda", seed=0, Npix=1 << 16, ncols=16, Lmax=LMAX):
    g = torch.Generator(device=device).manual_seed(seed)
    n = (Lmax + 1) ** 2
    Ylm = torch.randn((n, Npix), generator=g, device=device, dtype=torch.float32)
    f = torch.randn((Npix, ncols), generator=g, device=device, dtype=torch.float32)
    return [Ylm, f]


def quad_inputs(device="cuda", seed=0, Npix=1 << 16, ncols=64):
    g = torch.Generator(device=device).manual_seed(seed)
    weights = torch.rand(Npix, generator=g, device=device, dtype=torch.float32)
    f = torch.randn((Npix, ncols), generator=g, device=device, dtype=torch.float32)
    return [weights, f]


# name -> (module_factory, input_factory).  This registry drives the pipeline.
TASKS = {
    "assoc_legendre":       (lambda: AssociatedLegendre(),       legendre_inputs),
    "real_spherical_harm":  (lambda: RealSphericalHarmonics(),   sph_inputs),
    "angular_power_spec":   (lambda: AngularPowerSpectrum(),     alm_inputs),
    "forward_sht":          (lambda: ForwardSHT(),               sht_inputs),
    "gauss_legendre_sum":   (lambda: GaussLegendreWeightedSum(), quad_inputs),
}


# --- CPU self-test: allclose vs independent ground truth ---------------------

if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cpu"
    atol, rtol = 1e-5, 1e-4

    def check(name, a, b):
        ok = torch.allclose(a, b, atol=atol, rtol=rtol)
        err = (a - b).abs().max().item()
        print(f"[{'ok' if ok else 'FAIL'}] {name:24s} max|err|={err:.2e}")
        assert ok, name

    # --- associated Legendre vs explicit closed-form polynomials (l <= 3) ----
    # Condon-Shortley phase included; s = sin(theta) = sqrt(1-x^2).
    x = legendre_inputs(device=dev, seed=1, B=512)[0]
    s = torch.sqrt(1.0 - x * x)
    ref_poly = {
        (0, 0): torch.ones_like(x),
        (1, 0): x,
        (1, 1): -s,
        (2, 0): 0.5 * (3 * x * x - 1),
        (2, 1): -3 * x * s,
        (2, 2): 3 * s * s,
        (3, 0): 0.5 * (5 * x ** 3 - 3 * x),
        (3, 1): -1.5 * (5 * x * x - 1) * s,
        (3, 2): 15 * x * s * s,
        (3, 3): -15 * s ** 3,
    }
    P = AssociatedLegendre()(x)
    col = {lm: i for i, lm in enumerate(AssociatedLegendre().order)}
    for lm, ref in ref_poly.items():
        check(f"P_{lm[0]}^{lm[1]}", P[:, col[lm]], ref)

    # --- real spherical harmonics vs explicit low-order formulas (l <= 2) ----
    theta, phi = sph_inputs(device=dev, seed=2, B=512)
    xc, sc = torch.cos(theta), torch.sin(theta)
    pi = math.pi
    ref_sh = {
        (0, 0): torch.full_like(theta, 0.5 / math.sqrt(pi)),
        (1, -1): -math.sqrt(3 / (4 * pi)) * sc * torch.sin(phi),
        (1, 0): math.sqrt(3 / (4 * pi)) * xc,
        (1, 1): -math.sqrt(3 / (4 * pi)) * sc * torch.cos(phi),
        (2, -2): math.sqrt(15 / (16 * pi)) * (sc * sc) * torch.sin(2 * phi),
        (2, -1): -math.sqrt(15 / (4 * pi)) * (sc * xc) * torch.sin(phi),
        (2, 0): math.sqrt(5 / (16 * pi)) * (3 * xc * xc - 1),
        (2, 1): -math.sqrt(15 / (4 * pi)) * (sc * xc) * torch.cos(phi),
        (2, 2): math.sqrt(15 / (16 * pi)) * (sc * sc) * torch.cos(2 * phi),
    }
    Y = RealSphericalHarmonics()(theta, phi)
    ycol = {lm: i for i, lm in enumerate(RealSphericalHarmonics().order)}
    for lm, ref in ref_sh.items():
        check(f"Y_{lm[0]},{lm[1]}", Y[:, ycol[lm]], ref)

    # --- angular power spectrum vs independent per-l reduction ---------------
    a = alm_inputs(device=dev, seed=3, B=256)[0]
    Cl = AngularPowerSpectrum()(a)
    ref_cl, idx = [], 0
    for l in range(LMAX + 1):
        n = 2 * l + 1
        ref_cl.append((a[:, idx:idx + n] ** 2).sum(-1) / n)
        idx += n
    check("angular_power_spec", Cl, torch.stack(ref_cl, dim=-1))

    # --- forward SHT vs einsum ground truth ----------------------------------
    Ylm, f = sht_inputs(device=dev, seed=4, Npix=1024, ncols=8)
    check("forward_sht", ForwardSHT()(Ylm, f), torch.einsum("np,pc->nc", Ylm, f))

    # --- Gauss-Legendre weighted sum vs explicit weighted reduction ----------
    w, f2 = quad_inputs(device=dev, seed=5, Npix=1024, ncols=8)
    check("gauss_legendre_sum", GaussLegendreWeightedSum()(w, f2),
          (w.unsqueeze(-1) * f2).sum(0))

    print("all self-tests passed")
