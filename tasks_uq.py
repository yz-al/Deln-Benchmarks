"""
KernelBench-style reference tasks for the uncertainty-quantification (gPC)
operations.

Same contract as `tasks.py`: each task is a PyTorch reference (the *correctness +
speed oracle*, exactly like KernelBench — a candidate kernel must match this
output on random inputs and is scored by speedup over this torch-eager baseline).
`export_kernelbench.py` turns these into per-op KernelBench task files; the
self-contained evaluator in `evaluator.py` also consumes them directly.

Every op here is a single-forward-pass elementwise / recurrence / matvec /
reduction shape that maps cleanly onto a single GPU kernel (or a small fixed
pipeline) — the right target for Wafer/Luminal generation. The iterative /
multi-kernel UQ algorithms (Smolyak sparse-grid construction, stochastic
Galerkin projection, KL eigen-decomposition, least-squares fits) are
intentionally excluded from the kernel-gen loop; the full set lives in
`../group6_frontier/uncertainty_quant/`.

`forward` is written in PLAIN, composed torch (explicit three-term recurrences,
sums, matvecs — no `numpy.polynomial`, no fused helpers); those library helpers
are used only in the `__main__` self-test as independent oracles.
"""
import torch
import torch.nn as nn

EPS = 1e-12


# --- one nn.Module per UQ op (torch reference / KernelBench oracle) -----------

class HermiteBasis(nn.Module):
    # probabilists' Hermite design matrix: Psi[:, n] = He_n(x), per-sample
    # recurrence He_{n+1} = x He_n - n He_{n-1}
    def __init__(self, order=6):
        super().__init__(); self.order = order
    def forward(self, x):                              # x: (B,)
        P = self.order + 1
        cols = [torch.ones_like(x), x.clone()]
        for n in range(1, P - 1):
            cols.append(x * cols[n] - n * cols[n - 1])
        return torch.stack(cols[:P], dim=-1)           # (B, order+1)


class LegendreBasis(nn.Module):
    # Legendre design matrix: Psi[:, n] = P_n(x), Bonnet recurrence
    # (n+1) P_{n+1} = (2n+1) x P_n - n P_{n-1}
    def __init__(self, order=6):
        super().__init__(); self.order = order
    def forward(self, x):                              # x: (B,)
        P = self.order + 1
        cols = [torch.ones_like(x), x.clone()]
        for n in range(1, P - 1):
            cols.append(((2 * n + 1) * x * cols[n] - n * cols[n - 1]) / (n + 1))
        return torch.stack(cols[:P], dim=-1)           # (B, order+1)


class PCESurrogate(nn.Module):
    # polynomial-chaos surrogate evaluation: y = Psi @ c  (basis(Psi) @ coeffs)
    def forward(self, Psi, coeffs):                    # Psi: (B, P), coeffs: (P,)
        return Psi @ coeffs                            # (B,)


class SobolFirstOrder(nn.Module):
    # first-order Sobol indices from PCE coeffs: per-term variance v_k = c_k^2 g_k,
    # S_j = sum_{k in first-order-j} v_k / sum_{k>0} v_k.  `onehot` (P, D) marks,
    # for each term, the single dimension it depends on (all-zero row otherwise).
    def forward(self, coeffs, norms, onehot):          # (P,), (P,), (P, D)
        v = coeffs * coeffs * norms                    # per-term variance share
        total = (v * (onehot.sum(-1) > 0)).sum() + EPS # total (first-order terms)
        return (onehot * v.unsqueeze(-1)).sum(0) / total   # (D,)


class KLReconstruct(nn.Module):
    # Karhunen-Loeve reconstruction: f[s, m] = mean[m] + sum_i sqrt(lam_i) xi[s,i] phi[m,i]
    def forward(self, mean, sqrt_lambda, xi, phi):     # (M,), (R,), (S, R), (M, R)
        coeff = xi * sqrt_lambda.unsqueeze(0)          # (S, R)
        return mean.unsqueeze(0) + coeff @ phi.t()     # (S, M)


# --- input generators (random, CUDA float32 tensors) -------------------------

def _germ(shape, device, seed, lo=-3.0, hi=3.0):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.rand(shape, generator=g, device=device, dtype=torch.float32) * (hi - lo) + lo


def basis_inputs(device="cuda", seed=0, B=1 << 16):
    # germ samples for the Hermite / Legendre recurrence
    return [_germ((B,), device, seed)]


def surrogate_inputs(device="cuda", seed=0, B=1 << 16, ORDER=6):
    g = torch.Generator(device=device).manual_seed(seed)
    Psi = torch.randn((B, ORDER + 1), generator=g, device=device, dtype=torch.float32)
    coeffs = torch.randn((ORDER + 1,), generator=g, device=device, dtype=torch.float32)
    return [Psi, coeffs]


def sobol_inputs(device="cuda", seed=0, D=8, ORDER=3):
    # P = 1 constant + D first-order + D pure higher-order terms; onehot marks the
    # first-order block only.
    g = torch.Generator(device=device).manual_seed(seed)
    P = 1 + 2 * D
    coeffs = torch.randn((P,), generator=g, device=device, dtype=torch.float32)
    norms = torch.rand((P,), generator=g, device=device, dtype=torch.float32) + 0.5
    onehot = torch.zeros((P, D), device=device, dtype=torch.float32)
    for j in range(D):
        onehot[1 + j, j] = 1.0                         # term (1 + j) is first-order in dim j
    return [coeffs, norms, onehot]


def kl_inputs(device="cuda", seed=0, S=4096, M=256, R=32):
    g = torch.Generator(device=device).manual_seed(seed)
    mean = torch.randn((M,), generator=g, device=device, dtype=torch.float32)
    sqrt_lambda = torch.rand((R,), generator=g, device=device, dtype=torch.float32)
    xi = torch.randn((S, R), generator=g, device=device, dtype=torch.float32)
    phi = torch.randn((M, R), generator=g, device=device, dtype=torch.float32)
    return [mean, sqrt_lambda, xi, phi]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "hermite_basis":   (lambda: HermiteBasis(6),   basis_inputs),
    "legendre_basis":  (lambda: LegendreBasis(6),  basis_inputs),
    "pce_surrogate":   (lambda: PCESurrogate(),    surrogate_inputs),
    "sobol_first":     (lambda: SobolFirstOrder(), sobol_inputs),
    "kl_reconstruct":  (lambda: KLReconstruct(),   kl_inputs),
}


# --- CPU self-test vs independent oracles ------------------------------------
if __name__ == "__main__":
    import numpy as np
    torch.manual_seed(0)
    ok = True

    def check(name, a, b, atol=1e-4, rtol=1e-4):
        global ok
        good = torch.allclose(a, b, atol=atol, rtol=rtol)
        ok = ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}")

    order = 6

    # Hermite basis  vs  numpy.polynomial.hermite_e.hermevander
    x = torch.linspace(-2, 2, 64, dtype=torch.float64)
    He = HermiteBasis(order)(x)
    ref_he = torch.as_tensor(np.polynomial.hermite_e.hermevander(x.numpy(), order))
    check("hermite_basis", He, ref_he)

    # Legendre basis  vs  numpy.polynomial.legendre.legvander
    xl = torch.linspace(-1, 1, 64, dtype=torch.float64)
    Le = LegendreBasis(order)(xl)
    ref_le = torch.as_tensor(np.polynomial.legendre.legvander(xl.numpy(), order))
    check("legendre_basis", Le, ref_le)

    # PCE surrogate  vs  explicit matmul
    Psi = torch.randn(128, order + 1, dtype=torch.float64)
    c = torch.randn(order + 1, dtype=torch.float64)
    check("pce_surrogate", PCESurrogate()(Psi, c), Psi @ c)

    # Sobol first-order  vs  manual variance partition of an additive model
    D = 5
    P = 1 + 2 * D
    coeffs = torch.zeros(P, dtype=torch.float64)
    norms = torch.ones(P, dtype=torch.float64)
    onehot = torch.zeros(P, D, dtype=torch.float64)
    planted = torch.tensor([1., 2., 3., 4., 5.], dtype=torch.float64)
    for j in range(D):
        coeffs[1 + j] = planted[j]
        onehot[1 + j, j] = 1.0
    S = SobolFirstOrder()(coeffs, norms, onehot)
    ref_S = (planted ** 2) / (planted ** 2).sum()
    check("sobol_first", S, ref_S)

    # KL reconstruction  vs  einsum oracle
    Sn, M, R = 32, 20, 6
    mean = torch.randn(M, dtype=torch.float64)
    sl = torch.rand(R, dtype=torch.float64)
    xi = torch.randn(Sn, R, dtype=torch.float64)
    phi = torch.randn(M, R, dtype=torch.float64)
    f = KLReconstruct()(mean, sl, xi, phi)
    ref_f = mean.unsqueeze(0) + torch.einsum("sr,r,mr->sm", xi, sl, phi)
    check("kl_reconstruct", f, ref_f)

    print("ALL PASS" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)
