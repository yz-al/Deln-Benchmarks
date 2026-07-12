"""
KernelBench-style reference tasks for the control-theory operations.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

Every op here is a single-forward-pass, torch-expressible control step composed
of batched matmuls / small linear solves — batched over many independent systems
so the whole thing maps onto a fusible GPU kernel (the right target for
Wafer/Luminal generation). Iterative controllers (full DARE-to-convergence,
receding-horizon MPC rollouts, etc.) are intentionally excluded from the
kernel-gen loop; they are multi-kernel algorithms, benchmarked separately in
../bench/.
"""
import torch
import torch.nn as nn

EPS = 1e-6


def _t(M):
    # batched transpose of the trailing two dims
    return M.transpose(-1, -2)


# --- one nn.Module per control op (torch reference / KernelBench oracle) ------

class LinearStateSpaceStep(nn.Module):
    # one discrete step of B independent systems:  x' = A x + B u
    def forward(self, A, x, Bm, u):        # A:(b,n,n) x:(b,n,1) Bm:(b,n,m) u:(b,m,1)
        return A @ x + Bm @ u              # -> (b,n,1)


class KalmanStep(nn.Module):
    # one predict+update step of a linear Kalman filter, returning the posterior mean
    #   predict: x- = A x,  P- = A P A^T + Q
    #   update:  S = H P- H^T + R,  K = P- H^T S^-1,  x+ = x- + K (z - H x-)
    def forward(self, A, P, Q, H, R, x, z):   # A,P,Q:(b,n,n) H:(b,m,n) R:(b,m,m)
        x_pred = A @ x                        # x:(b,n,1) z:(b,m,1)
        P_pred = A @ P @ _t(A) + Q
        y = z - H @ x_pred                    # innovation (b,m,1)
        S = H @ P_pred @ _t(H) + R            # innovation covariance (b,m,m)
        K = P_pred @ _t(H) @ torch.linalg.inv(S)   # Kalman gain (b,n,m)
        return x_pred + K @ y                 # posterior mean (b,n,1)


class LyapunovResidual(nn.Module):
    # discrete-Lyapunov residual:  A^T P A - P + Q  (zero at the stationary solution)
    def forward(self, A, P, Q):               # all (b,n,n)
        return _t(A) @ P @ A - P + Q


class RiccatiStep(nn.Module):
    # one fixed-point iteration of the discrete-time algebraic Riccati equation (DARE):
    #   P' = A^T P A - A^T P B (R + B^T P B)^-1 B^T P A + Q
    def forward(self, A, Bm, P, Q, R):        # A,P,Q:(b,n,n) Bm:(b,n,m) R:(b,m,m)
        At, Bt = _t(A), _t(Bm)
        S = R + Bt @ P @ Bm                   # (b,m,m)
        K = torch.linalg.inv(S) @ Bt @ P @ A  # (b,m,n)
        return At @ P @ A - At @ P @ Bm @ K + Q


class EnsembleKalmanMeanUpdate(nn.Module):
    # one ensemble-Kalman-filter (EnKF) analysis of the ensemble mean:
    #   P = X_a X_a^T / (Ne-1),  K = P H^T (H P H^T + R)^-1,  x+ = x- + K (z - H x-)
    # with X_a the mean-subtracted ensemble anomalies.
    def forward(self, X, H, R, z):            # X:(b,n,Ne) H:(b,m,n) R:(b,m,m) z:(b,m,1)
        xm = X.mean(-1, keepdim=True)         # ensemble mean (b,n,1)
        Xa = X - xm                           # anomalies (b,n,Ne)
        Ne = X.shape[-1]
        P = (Xa @ _t(Xa)) / (Ne - 1)          # sample covariance (b,n,n)
        S = H @ P @ _t(H) + R                 # (b,m,m)
        K = P @ _t(H) @ torch.linalg.inv(S)   # gain (b,n,m)
        return xm + K @ (z - H @ xm)          # updated mean (b,n,1)


class ProjectedGradientMPCStep(nn.Module):
    # one projected-gradient step of a box-constrained quadratic MPC subproblem
    #   min_u 0.5 u^T Hh u + g^T u   s.t.  lo <= u <= hi
    #   u' = clamp(u - lr (Hh u + g), lo, hi)
    def __init__(self, lr=1e-2, lo=-1.0, hi=1.0):
        super().__init__(); self.lr = lr; self.lo = lo; self.hi = hi
    def forward(self, Hh, g, u):              # Hh:(b,d,d) g,u:(b,d,1)
        grad = Hh @ u + g
        return torch.clamp(u - self.lr * grad, self.lo, self.hi)


# --- input generators (random batched systems) -------------------------------

def _randn(shape, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, generator=g, device=device, dtype=torch.float32)


def _spd(B, n, device, seed, jitter=1e-1):
    # batched symmetric positive-definite matrix:  M M^T / n + jitter I
    M = _randn((B, n, n), device, seed)
    return M @ M.transpose(-1, -2) / n + jitter * torch.eye(n, device=device, dtype=torch.float32)


def _stable_A(B, n, device, seed, rho=0.6):
    # random transition matrix scaled to be (typically) contractive
    return rho * _randn((B, n, n), device, seed) / (n ** 0.5)


def state_space_inputs(device="cuda", seed=0, B=4096, n=16, m=16):
    A = _stable_A(B, n, device, seed)
    x = _randn((B, n, 1), device, seed + 1)
    Bm = _randn((B, n, m), device, seed + 2) / (n ** 0.5)
    u = _randn((B, m, 1), device, seed + 3)
    return [A, x, Bm, u]


def kalman_inputs(device="cuda", seed=0, B=4096, n=16, m=8):
    A = _stable_A(B, n, device, seed)
    P = _spd(B, n, device, seed + 1)
    Q = _spd(B, n, device, seed + 2)
    H = _randn((B, m, n), device, seed + 3) / (n ** 0.5)
    R = _spd(B, m, device, seed + 4)
    x = _randn((B, n, 1), device, seed + 5)
    z = _randn((B, m, 1), device, seed + 6)
    return [A, P, Q, H, R, x, z]


def lyapunov_inputs(device="cuda", seed=0, B=4096, n=16):
    A = _stable_A(B, n, device, seed)
    P = _spd(B, n, device, seed + 1)
    Q = _spd(B, n, device, seed + 2)
    return [A, P, Q]


def riccati_inputs(device="cuda", seed=0, B=4096, n=16, m=8):
    A = _stable_A(B, n, device, seed)
    Bm = _randn((B, n, m), device, seed + 1) / (n ** 0.5)
    P = _spd(B, n, device, seed + 2)
    Q = _spd(B, n, device, seed + 3)
    R = _spd(B, m, device, seed + 4)
    return [A, Bm, P, Q, R]


def enkf_inputs(device="cuda", seed=0, B=4096, n=16, m=8, Ne=32):
    X = _randn((B, n, Ne), device, seed)
    H = _randn((B, m, n), device, seed + 1) / (n ** 0.5)
    R = _spd(B, m, device, seed + 2)
    z = _randn((B, m, 1), device, seed + 3)
    return [X, H, R, z]


def mpc_inputs(device="cuda", seed=0, B=4096, d=16):
    Hh = _spd(B, d, device, seed)             # positive-definite Hessian
    g = _randn((B, d, 1), device, seed + 1)
    u = _randn((B, d, 1), device, seed + 2)
    return [Hh, g, u]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "state_space_step":  (lambda: LinearStateSpaceStep(),         state_space_inputs),
    "kalman_step":       (lambda: KalmanStep(),                   kalman_inputs),
    "lyapunov_residual": (lambda: LyapunovResidual(),             lyapunov_inputs),
    "riccati_step":      (lambda: RiccatiStep(),                  riccati_inputs),
    "enkf_mean_update":  (lambda: EnsembleKalmanMeanUpdate(),     enkf_inputs),
    "mpc_pgd_step":      (lambda: ProjectedGradientMPCStep(),     mpc_inputs),
}


# --- CPU self-test: each op vs an independent torch computation ---------------
if __name__ == "__main__":
    torch.manual_seed(0)

    def mm(a, b):                              # independent batched matmul via einsum
        return torch.einsum("bij,bjk->bik", a, b)

    def ref_state_space(A, x, Bm, u):
        return mm(A, x) + mm(Bm, u)

    def ref_kalman(A, P, Q, H, R, x, z):
        Ht = H.transpose(-1, -2)
        x_pred = mm(A, x)
        P_pred = mm(mm(A, P), A.transpose(-1, -2)) + Q
        y = z - mm(H, x_pred)
        S = mm(mm(H, P_pred), Ht) + R
        # K y = P_pred H^T S^-1 y = P_pred H^T solve(S, y)   (uses solve, not inv)
        return x_pred + mm(mm(P_pred, Ht), torch.linalg.solve(S, y))

    def ref_lyapunov(A, P, Q):
        return mm(mm(A.transpose(-1, -2), P), A) - P + Q

    def ref_riccati(A, Bm, P, Q, R):
        At, Bt = A.transpose(-1, -2), Bm.transpose(-1, -2)
        S = R + mm(mm(Bt, P), Bm)
        K = torch.linalg.solve(S, mm(mm(Bt, P), A))          # solve, not inv
        return mm(mm(At, P), A) - mm(mm(mm(At, P), Bm), K) + Q

    def ref_enkf(X, H, R, z):
        Ht = H.transpose(-1, -2)
        xm = X.mean(-1, keepdim=True)
        Xa = X - xm
        Ne = X.shape[-1]
        P = mm(Xa, Xa.transpose(-1, -2)) / (Ne - 1)
        S = mm(mm(H, P), Ht) + R
        r = z - mm(H, xm)
        return xm + mm(mm(P, Ht), torch.linalg.solve(S, r))  # solve, not inv

    def ref_mpc(Hh, g, u, lr=1e-2, lo=-1.0, hi=1.0):
        grad = mm(Hh, u) + g
        return torch.minimum(torch.maximum(u - lr * grad, torch.full_like(u, lo)),
                             torch.full_like(u, hi))

    refs = {
        "state_space_step":  ref_state_space,
        "kalman_step":       ref_kalman,
        "lyapunov_residual": ref_lyapunov,
        "riccati_step":      ref_riccati,
        "enkf_mean_update":  ref_enkf,
        "mpc_pgd_step":      ref_mpc,
    }

    for name, (make, gen) in TASKS.items():
        mod = make()
        inputs = gen(device="cpu", seed=0, B=64)   # small batch keeps the CPU test fast
        out = mod(*inputs)
        expect = refs[name](*inputs)
        ok = torch.allclose(out, expect, rtol=1e-4, atol=1e-5)
        print(f"{name:20s} out={tuple(out.shape)}  allclose={ok}")
        assert ok, f"{name} mismatch: max |diff| = {(out - expect).abs().max().item():.3e}"

    print("all control tasks OK")
