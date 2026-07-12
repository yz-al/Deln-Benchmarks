"""
KernelBench-style reference tasks for Hamilton-Jacobi-Bellman / dynamic-
programming operations.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

Every op here is a *single* forward pass -- one Bellman sweep, one policy-
evaluation backup, one HJB upwind residual, one Eikonal Godunov update, or one
semi-Lagrangian interpolation step -- built from batched reductions and grid
stencils so a single fused GPU kernel (Wafer/Luminal generation) can beat the
torch-eager baseline (one thread per grid state). The iterative solvers that
wrap these steps (value/policy iteration to a fixed point, fast sweeping,
backward induction) are multi-kernel algorithms and live in
../group6_frontier/hjb_dp/ and are benchmarked separately in ../bench/.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-12


# --- one nn.Module per HJB / DP op (torch reference / KernelBench oracle) -----

class ValueIterationSweep(nn.Module):
    # One Bellman-optimality sweep of value iteration for a tabular MDP:
    #   V'(s) = max_a [ R(s,a) + gamma * sum_s' P(s,a,s') V(s') ]
    # Reduction over successors s' then max over actions a; one thread per state.
    def __init__(self, gamma=0.95):
        super().__init__(); self.gamma = gamma
    def forward(self, P, R, V):                    # P:(S,A,S) R:(S,A) V:(S,)
        Q = R + self.gamma * torch.einsum("sat,t->sa", P, V)
        return Q.max(dim=-1).values                # (S,)


class PolicyEvaluationStep(nn.Module):
    # One policy-evaluation backup for a fixed policy pi:
    #   V'(s) = R_pi(s) + gamma * sum_s' P_pi(s,s') V(s')
    # P_pi / R_pi are the transition / reward already restricted to pi.
    def __init__(self, gamma=0.95):
        super().__init__(); self.gamma = gamma
    def forward(self, P_pi, R_pi, V):              # P_pi:(S,S) R_pi:(S,) V:(S,)
        return R_pi + self.gamma * torch.mv(P_pi, V)


class HJBUpwindResidual(nn.Module):
    # First-order upwind residual of the stationary HJB / transport equation
    #   rho V(x) + a(x) . grad V(x) - g(x) = 0     on a 2D grid.
    # Upwind picks the backward difference where the drift is positive and the
    # forward difference where negative (monotone scheme); one thread per node.
    def __init__(self, rho=1.0, dx=1.0, dy=1.0):
        super().__init__(); self.rho = rho; self.dx = dx; self.dy = dy
    def forward(self, V, a_x, a_y, g):             # all (H, W)
        p = F.pad(V[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        up, down = p[0:-2, 1:-1], p[2:, 1:-1]
        left, right = p[1:-1, 0:-2], p[1:-1, 2:]
        apx, amx = a_x.clamp_min(0.0), (-a_x).clamp_min(0.0)
        apy, amy = a_y.clamp_min(0.0), (-a_y).clamp_min(0.0)
        num = (g + apx / self.dx * left + amx / self.dx * right
               + apy / self.dy * up + amy / self.dy * down)
        denom = self.rho + (apx + amx) / self.dx + (apy + amy) / self.dy
        return denom * V - num                     # residual (0 at the solution)


class EikonalFastSweepingUpdate(nn.Module):
    # One Godunov fast-sweeping update of the Eikonal equation |grad T| = f:
    #   T'(i,j) = min( T, GodunovSolve( min(T_left,T_right), min(T_up,T_down), f h ) )
    # where GodunovSolve is the upwind root of (max(T-a,0))^2+(max(T-b,0))^2=(fh)^2.
    # One thread per grid node.
    def __init__(self, h=1.0):
        super().__init__(); self.h = h
    def forward(self, T, f):                        # T:(H,W) f:(H,W)
        big = T.max().detach() + 1.0
        p = F.pad(T[None, None], (1, 1, 1, 1), mode="constant", value=float(big))[0, 0]
        up, down = p[0:-2, 1:-1], p[2:, 1:-1]
        left, right = p[1:-1, 0:-2], p[1:-1, 2:]
        a = torch.minimum(left, right)
        b = torch.minimum(up, down)
        fh = f * self.h
        disc = (2.0 * fh * fh - (a - b) ** 2).clamp_min(0.0)
        two_root = 0.5 * (a + b + torch.sqrt(disc))
        cand = torch.where((a - b).abs() >= fh, torch.minimum(a, b) + fh, two_root)
        return torch.minimum(T, cand)


class SemiLagrangianInterpStep(nn.Module):
    # One semi-Lagrangian interpolation step for advective transport:
    #   V'(x) = V( x - a(x) dt )      (bilinear interpolation at the foot point)
    # Traces each node back along the characteristic and bilinearly interpolates
    # the old field there; unconditionally stable. One thread per grid node.
    def __init__(self, dt=0.5, dx=1.0, dy=1.0):
        super().__init__(); self.dt = dt; self.dx = dx; self.dy = dy
    def forward(self, V, a_x, a_y):                # all (H, W)
        H, W = V.shape
        ii = torch.arange(H, device=V.device, dtype=V.dtype).view(H, 1).expand(H, W)
        jj = torch.arange(W, device=V.device, dtype=V.dtype).view(1, W).expand(H, W)
        fi = (ii - a_y * self.dt / self.dy)
        fj = (jj - a_x * self.dt / self.dx)
        i0 = torch.floor(fi).long().clamp(0, H - 1)
        j0 = torch.floor(fj).long().clamp(0, W - 1)
        i1 = (i0 + 1).clamp(0, H - 1)
        j1 = (j0 + 1).clamp(0, W - 1)
        wi = (fi - i0.to(V.dtype)).clamp(0.0, 1.0)
        wj = (fj - j0.to(V.dtype)).clamp(0.0, 1.0)
        flat = V.reshape(-1)
        g00 = flat[i0 * W + j0]; g01 = flat[i0 * W + j1]
        g10 = flat[i1 * W + j0]; g11 = flat[i1 * W + j1]
        return ((1 - wi) * (1 - wj) * g00 + (1 - wi) * wj * g01
                + wi * (1 - wj) * g10 + wi * wj * g11)


# --- input generators (random CUDA float32 MDPs / grid fields) ----------------

def _rand(shape, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.rand(shape, generator=g, device=device, dtype=torch.float32)


def mdp_inputs(device="cuda", seed=0, S=4096, A=8):
    # Row-stochastic transition tensor P(S,A,S), reward R(S,A), value V(S).
    P = _rand((S, A, S), device, seed) + 1e-3
    P = P / P.sum(-1, keepdim=True)
    R = _rand((S, A), device, seed + 1)
    V = _rand((S,), device, seed + 2)
    return [P, R, V]


def policy_eval_inputs(device="cuda", seed=0, S=8192):
    # Row-stochastic policy transition P_pi(S,S), reward R_pi(S), value V(S).
    Ppi = _rand((S, S), device, seed) + 1e-3
    Ppi = Ppi / Ppi.sum(-1, keepdim=True)
    Rpi = _rand((S,), device, seed + 1)
    V = _rand((S,), device, seed + 2)
    return [Ppi, Rpi, V]


def hjb_grid_inputs(device="cuda", seed=0, H=1024, W=1024):
    # Value field V, drift (a_x, a_y) in [-1,1], source g.
    V = _rand((H, W), device, seed)
    a_x = 2.0 * _rand((H, W), device, seed + 1) - 1.0
    a_y = 2.0 * _rand((H, W), device, seed + 2) - 1.0
    g = _rand((H, W), device, seed + 3)
    return [V, a_x, a_y, g]


def eikonal_inputs(device="cuda", seed=0, H=1024, W=1024):
    # Arrival-time field T (with a low-time seed region) and positive slowness f.
    T = 5.0 + 5.0 * _rand((H, W), device, seed)
    T[H // 2, W // 2] = 0.0
    f = 0.5 + _rand((H, W), device, seed + 1)
    return [T, f]


def semilag_inputs(device="cuda", seed=0, H=1024, W=1024):
    # Advected field V and a smooth-ish random velocity (a_x, a_y).
    V = _rand((H, W), device, seed)
    a_x = 2.0 * _rand((H, W), device, seed + 1) - 1.0
    a_y = 2.0 * _rand((H, W), device, seed + 2) - 1.0
    return [V, a_x, a_y]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "value_iteration_sweep":  (lambda: ValueIterationSweep(0.95),  mdp_inputs),
    "policy_evaluation_step": (lambda: PolicyEvaluationStep(0.95), policy_eval_inputs),
    "hjb_upwind_residual":    (lambda: HJBUpwindResidual(),        hjb_grid_inputs),
    "eikonal_fast_sweeping":  (lambda: EikonalFastSweepingUpdate(), eikonal_inputs),
    "semi_lagrangian_step":   (lambda: SemiLagrangianInterpStep(), semilag_inputs),
}


# --- CPU self-tests -----------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)

    # Value iteration converges on a small MDP: iterating the Bellman sweep to a
    # fixed point must satisfy the Bellman optimality equation to ~0 residual.
    S, A, gamma = 16, 4, 0.9
    P = torch.rand(S, A, S, dtype=torch.float64) + 1e-3
    P = P / P.sum(-1, keepdim=True)
    R = torch.rand(S, A, dtype=torch.float64)
    sweep = ValueIterationSweep(gamma).double()
    V = torch.zeros(S, dtype=torch.float64)
    for _ in range(5000):
        Vn = sweep(P, R, V)
        if (Vn - V).abs().max() < 1e-12:
            V = Vn
            break
        V = Vn
    Q = R + gamma * torch.einsum("sat,t->sa", P, V)
    res = (Q.max(-1).values - V).abs().max().item()
    assert res < 1e-8, f"value iteration must converge (Bellman residual {res})"

    # Policy evaluation is a contraction: the Bellman-pi operator has modulus
    # gamma, so repeated backups converge to the fixed point R_pi + gamma P_pi V.
    Ppi = P[:, 0, :]                                # policy "always action 0"
    Rpi = R[:, 0]
    peval = PolicyEvaluationStep(gamma).double()
    Vp = torch.zeros(S, dtype=torch.float64)
    for _ in range(5000):
        Vp = peval(Ppi, Rpi, Vp)
    Vp_exact = torch.linalg.solve(torch.eye(S, dtype=torch.float64)
                                  - gamma * Ppi, Rpi)
    assert torch.allclose(Vp, Vp_exact, atol=1e-8), "policy eval must match solve"

    # HJB upwind residual vanishes on the exact discrete solution: solve the
    # monotone fixed point by relaxation, then the residual must be ~0.
    Hn = Wn = 24
    Vg = torch.rand(Hn, Wn, dtype=torch.float64)
    ax = (2 * torch.rand(Hn, Wn, dtype=torch.float64) - 1)
    ay = (2 * torch.rand(Hn, Wn, dtype=torch.float64) - 1)
    g = torch.rand(Hn, Wn, dtype=torch.float64)
    hjb = HJBUpwindResidual().double()
    for _ in range(4000):                            # Jacobi relaxation
        r = hjb(Vg, ax, ay, g)
        # denom = d(residual)/dV (diagonal); V <- V - residual/denom.
        apx, amx = ax.clamp_min(0.0), (-ax).clamp_min(0.0)
        apy, amy = ay.clamp_min(0.0), (-ay).clamp_min(0.0)
        denom = 1.0 + (apx + amx) + (apy + amy)
        Vg = Vg - r / denom
    assert hjb(Vg, ax, ay, g).abs().max().item() < 1e-6, "HJB residual must vanish"

    # Eikonal update is monotone (never increases T) and a fixed point once the
    # arrival times are consistent.
    T = 5.0 + torch.rand(20, 20, dtype=torch.float64)
    T[10, 10] = 0.0
    f = torch.ones(20, 20, dtype=torch.float64)
    eik = EikonalFastSweepingUpdate().double()
    T2 = eik(T, f)
    assert (T2 <= T + 1e-12).all(), "eikonal Godunov update must not increase T"

    # Semi-Lagrangian interpolation does not amplify (max principle): the new
    # field is a convex interpolation of old values, so its peak cannot grow.
    x = torch.linspace(-3, 3, 32, dtype=torch.float64)
    bump = torch.exp(-(x[None, :] ** 2 + x[:, None] ** 2))
    sl = SemiLagrangianInterpStep(dt=0.7).double()
    adv = sl(bump, torch.ones(32, 32, dtype=torch.float64),
             torch.zeros(32, 32, dtype=torch.float64))
    assert adv.max().item() <= bump.max().item() + 1e-9, "semi-lagrangian max principle"

    print("tasks_hjb self-tests passed:", list(TASKS))
