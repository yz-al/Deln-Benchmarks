"""
KernelBench-style reference tasks for the compressed-sensing / sparse-recovery
operations.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

Every op here is ONE iteration / operator of a sparse-recovery solver — a
matmul-plus-elementwise-threshold shape that maps cleanly onto a small number of
GPU kernels (a GEMM epilogue fused with a soft/hard-threshold). These proximal
steps are excellent *fusion targets* for Wafer/Luminal generation. The sensing
matrix `A` (m x n) is regenerated *deterministically* on every call from a FIXED
`torch.Generator(seed)` living inside `forward`, so the reference output is
reproducible and a candidate kernel can match it bit-for-(nearly-)bit.

The full multi-iteration solvers (ISTA/FISTA/ADMM/IHT/OMP/CoSaMP loops, SVT,
Chambolle TV) are intentionally excluded from the kernel-gen loop; they are
multi-kernel algorithms living in ../group6_frontier/compressed_sensing/ and are
benchmarked separately in ../bench/.
"""
import math
import torch
import torch.nn as nn

# Fixed seed so every forward regenerates the *same* sensing matrix A.
SEED = 1234


def _sensing_matrix(m, n, device, dtype, seed=SEED):
    # A (m x n) with unit-norm columns (normalized atoms), regenerated
    # deterministically so the reference is reproducible.
    g = torch.Generator(device=device).manual_seed(seed)
    A = torch.randn((m, n), generator=g, device=device, dtype=dtype)
    return A / (A.norm(dim=0, keepdim=True) + 1e-12)


# --- one nn.Module per compressed-sensing step (torch reference / KernelBench oracle) ---

class SoftThreshold(nn.Module):
    # prox of lam||.||_1:  S_t(x) = sign(x) * max(|x| - thr, 0).  Pure elementwise.
    def __init__(self, thr=0.1):
        super().__init__(); self.thr = thr
    def forward(self, x):                                  # x: (B, n)
        return torch.sign(x) * torch.clamp(x.abs() - self.thr, min=0.0)


class IstaStep(nn.Module):
    # One ISTA iteration:  x <- soft_threshold(x - step * A^T(A x - y), step*lam).
    # grad = (x @ A^T - y) @ A  is the batched GEMM; the shrink is the epilogue.
    def __init__(self, m=128, n=256, lam=0.1, step=0.5, seed=SEED):
        super().__init__(); self.m = m; self.n = n
        self.lam = lam; self.step = step; self.seed = seed
    def forward(self, x, y):                               # x:(B,n)  y:(B,m)
        # Derive the sensing-matrix shape from the INPUTS (n = x cols, m = y cols)
        # instead of the fixed self.n/self.m, so the op stays valid when the test
        # battery perturbs N or M -- A resizes to match rather than shape-crashing.
        n, m = x.shape[-1], y.shape[-1]
        A = _sensing_matrix(m, n, x.device, x.dtype, self.seed)
        grad = (x @ A.t() - y) @ A                         # A^T(A x - y), (B,n)
        z = x - self.step * grad
        thr = self.step * self.lam
        return torch.sign(z) * torch.clamp(z.abs() - thr, min=0.0)


class FistaStep(nn.Module):
    # One FISTA iteration (prox at the momentum point, fused with the Nesterov
    # extrapolation):  x_new = soft_threshold(y_mom - step*A^T(A y_mom - y), step*lam);
    # returns  y_next = x_new + beta*(x_new - x_prev).  Same GEMM+shrink as ISTA
    # plus a cheap elementwise momentum blend — the FISTA-specific fused kernel.
    def __init__(self, m=128, n=256, lam=0.1, step=0.5, beta=0.9, seed=SEED):
        super().__init__(); self.m = m; self.n = n
        self.lam = lam; self.step = step; self.beta = beta; self.seed = seed
    def forward(self, y_mom, x_prev, y):                   # (B,n),(B,n),(B,m)
        n, m = y_mom.shape[-1], y.shape[-1]                # shape from inputs (see IstaStep)
        A = _sensing_matrix(m, n, y_mom.device, y_mom.dtype, self.seed)
        grad = (y_mom @ A.t() - y) @ A
        z = y_mom - self.step * grad
        thr = self.step * self.lam
        x_new = torch.sign(z) * torch.clamp(z.abs() - thr, min=0.0)
        return x_new + self.beta * (x_new - x_prev)        # extrapolated point


class AdmmLassoStep(nn.Module):
    # One ADMM-lasso iteration.  x-update = ridge solve (A^T A + rho I)^{-1} rhs;
    # z-update = soft_threshold(x + u, lam/rho);  returns z (the sparse estimate).
    # The shrink is the fusible epilogue after the cached dense solve.
    def __init__(self, m=128, n=256, lam=0.1, rho=1.0, seed=SEED):
        super().__init__(); self.m = m; self.n = n
        self.lam = lam; self.rho = rho; self.seed = seed
    def forward(self, z, u, y):                            # (B,n),(B,n),(B,m)
        n, m = z.shape[-1], y.shape[-1]                    # shape from inputs (see IstaStep)
        A = _sensing_matrix(m, n, z.device, z.dtype, self.seed)
        M = A.t() @ A + self.rho * torch.eye(n, device=z.device, dtype=z.dtype)
        Aty = y @ A                                        # (B,n) == (A^T y)^T
        rhs = Aty + self.rho * (z - u)                     # (B,n)
        x = torch.linalg.solve(M, rhs.t()).t()             # x-update
        v = x + u
        thr = self.lam / self.rho
        return torch.sign(v) * torch.clamp(v.abs() - thr, min=0.0)   # z-update


class IhtStep(nn.Module):
    # One Iterative-Hard-Thresholding step:  x <- H_k(x + step * A^T(y - A x)),
    # where H_k keeps the k largest-magnitude entries per row (L0 projection).
    # Gradient step = batched GEMM; H_k = per-row top-k mask (the fusible epilogue).
    def __init__(self, m=128, n=256, k=8, step=1.0, seed=SEED):
        super().__init__(); self.m = m; self.n = n
        self.k = k; self.step = step; self.seed = seed
    def forward(self, x, y):                               # x:(B,n)  y:(B,m)
        n, m = x.shape[-1], y.shape[-1]                    # shape from inputs (see IstaStep)
        A = _sensing_matrix(m, n, x.device, x.dtype, self.seed)
        grad = (y - x @ A.t()) @ A                         # A^T(y - A x), (B,n)
        z = x + self.step * grad
        thr = z.abs().topk(self.k, dim=-1).values[..., -1:]   # per-row k-th mag
        return torch.where(z.abs() >= thr, z, torch.zeros_like(z))


# --- input generators (random dense matrices, CUDA float32) ------------------

def _randn(shape, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, generator=g, device=device, dtype=torch.float32)


def signal_inputs(device="cuda", seed=0, B=8192, N=256):
    # A single sparse-estimate tensor x (B x n) for the soft-threshold op.
    return [_randn((B, N), device, seed)]


def step_inputs(device="cuda", seed=0, B=8192, N=256, M=128):
    # (x, y): current estimate (B x n) and measurements (B x m).
    return [_randn((B, N), device, seed), _randn((B, M), device, seed + 1)]


def fista_inputs(device="cuda", seed=0, B=8192, N=256, M=128):
    # (y_mom, x_prev, y): momentum point, previous iterate, measurements.
    return [_randn((B, N), device, seed), _randn((B, N), device, seed + 1),
            _randn((B, M), device, seed + 2)]


def admm_inputs(device="cuda", seed=0, B=8192, N=256, M=128):
    # (z, u, y): split variable, scaled dual, measurements.
    return [_randn((B, N), device, seed), _randn((B, N), device, seed + 1),
            _randn((B, M), device, seed + 2)]


# name -> (module_factory, input_factory).  This registry drives the pipeline.
TASKS = {
    "soft_threshold": (lambda: SoftThreshold(0.1),                signal_inputs),
    "ista_step":      (lambda: IstaStep(128, 256, 0.1, 0.5),      step_inputs),
    "fista_step":     (lambda: FistaStep(128, 256, 0.1, 0.5, 0.9), fista_inputs),
    "admm_lasso_step":(lambda: AdmmLassoStep(128, 256, 0.1, 1.0), admm_inputs),
    "iht_step":       (lambda: IhtStep(128, 256, 8, 1.0),         step_inputs),
}


# --- CPU self-test: recover a sparse signal approximately --------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cpu"
    B, m, n, k = 8, 128, 256, 6

    A = _sensing_matrix(m, n, dev, torch.float32)          # same A the ops use
    # True k-sparse signals and their measurements y = A x.
    X_true = torch.zeros(B, n)
    for b in range(B):
        idx = torch.randperm(n)[:k]
        X_true[b, idx] = torch.randn(k)
    Y = X_true @ A.t()

    def rel(Xh):
        return ((Xh - X_true).norm() / (X_true.norm() + 1e-12)).item()

    # Stable step 1/L, L = ||A||_2^2 (top eigenvalue of A^T A) by power iteration.
    v = torch.randn(n); v = v / v.norm()
    for _ in range(50):
        w = A.t() @ (A @ v); L = w.norm(); v = w / L
    step = 1.0 / L.item()

    # Soft-threshold is the exact L1 prox.
    st = SoftThreshold(0.5)(torch.tensor([[-3.0, -0.2, 0.1, 2.0]]))
    assert torch.allclose(st, torch.tensor([[-2.5, 0.0, 0.0, 1.5]])), st

    # Iterate the ISTA step to recover the sparse signal.
    ista = IstaStep(m, n, lam=0.02, step=step)
    X = torch.zeros(B, n)
    for _ in range(400):
        X = ista(X, Y)
    print(f"ISTA-step recovery rel-err: {rel(X):.3e}")
    assert rel(X) < 0.1, rel(X)

    # Iterate the IHT step to recover the sparse signal.
    iht = IhtStep(m, n, k=k, step=step)
    Xi = torch.zeros(B, n)
    for _ in range(400):
        Xi = iht(Xi, Y)
    print(f"IHT-step  recovery rel-err: {rel(Xi):.3e}")
    assert rel(Xi) < 0.15, rel(Xi)

    # Iterate the ADMM-lasso step (carrying the dual u) to recover.
    admm = AdmmLassoStep(m, n, lam=0.02, rho=1.0)
    Z = torch.zeros(B, n); U = torch.zeros(B, n)
    Msolve = A.t() @ A + 1.0 * torch.eye(n)
    Aty = Y @ A
    for _ in range(200):
        Z = admm(Z, U, Y)                                  # z-update (the op)
        x = torch.linalg.solve(Msolve, (Aty + 1.0 * (Z - U)).t()).t()
        U = U + x - Z                                      # dual ascent
    print(f"ADMM-step recovery rel-err: {rel(Z):.3e}")
    assert rel(Z) < 0.2, rel(Z)

    # One FISTA step from zero equals one ISTA step from zero (x_prev = 0,
    # beta blend is x_new + beta*(x_new - 0)); check it is finite and non-trivial.
    fs = FistaStep(m, n, lam=0.02, step=0.9, beta=0.0)
    y_next = fs(torch.zeros(B, n), torch.zeros(B, n), Y)
    assert torch.isfinite(y_next).all() and y_next.abs().sum() > 0
    print("FISTA-step output finite and non-zero.")

    print("All compressed-sensing task self-tests passed.")
