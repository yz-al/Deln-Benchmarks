"""
KernelBench-style reference tasks for the homotopy-continuation operations.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

Every op here is a *single* batched forward pass over MANY solution paths -- one
polynomial-system evaluation, one Jacobian evaluation, one Newton corrector
step, or one Euler predictor step -- so it maps cleanly onto a single GPU kernel
with **one thread per path** (the right target for Wafer/Luminal generation).
The iterative predictor-corrector *loop* that wraps these steps to actually
track paths from t=0 to t=1 is a multi-kernel algorithm and is benchmarked
separately in ../bench/.

Polynomial-system layout (shared by every op): a square system of `n`
polynomials in `n` variables is a dense monomial table `coeffs (n, T)` /
`exps (n, T, n)`, so `F_i(x) = sum_t coeffs[i,t] * prod_v x[v]**exps[i,t,v]`.
A batch of `B` paths is a tensor `x` of shape `(B, n)`.
"""
import torch
import torch.nn as nn

EPS = 1e-12


# --- shared demo systems (registered as buffers inside the modules) ----------

def _circle_line_system():
    # Coupled target F: f1 = x1^2 + x2^2 - 1,  f2 = x1 - x2  (dense Jacobian).
    coeffs = torch.tensor([[1.0, 1.0, -1.0], [1.0, -1.0, 0.0]])
    exps = torch.zeros((2, 3, 2), dtype=torch.long)
    exps[0, 0, 0] = 2      # x1^2
    exps[0, 1, 1] = 2      # x2^2
    exps[1, 0, 0] = 1      # x1
    exps[1, 1, 1] = 1      # x2
    return coeffs, exps


def _decoupled_start_system():
    # Total-degree start G: g1 = x1^2 - 1, g2 = x2^2 - 1  (known roots +/-1).
    coeffs = torch.tensor([[1.0, -1.0], [1.0, -1.0]])
    exps = torch.zeros((2, 2, 2), dtype=torch.long)
    exps[0, 0, 0] = 2
    exps[1, 0, 1] = 2
    return coeffs, exps


def _decoupled_target_system():
    # Decoupled target F: f1 = x1^2 - 2, f2 = x2^2 - 3 (roots (+/-sqrt2,+/-sqrt3)).
    coeffs = torch.tensor([[1.0, -2.0], [1.0, -3.0]])
    exps = torch.zeros((2, 2, 2), dtype=torch.long)
    exps[0, 0, 0] = 2
    exps[1, 0, 1] = 2
    return coeffs, exps


def _eval_system(coeffs, exps, x):
    # F[b, i] = sum_t coeffs[i, t] * prod_v x[b, v] ** exps[i, t, v].
    powers = x[:, None, None, :] ** exps[None].to(x.dtype)     # (B, n, T, n)
    monomials = powers.prod(dim=-1)                            # (B, n, T)
    return (coeffs[None] * monomials).sum(dim=-1)              # (B, n)


def _eval_jacobian(coeffs, exps, x):
    # J[b, i, j] = dF_i/dx_j via the analytic power rule.
    B, n = x.shape
    T = coeffs.shape[1]
    J = x.new_zeros((B, n, n))
    for j in range(n):
        e_j = exps[:, :, j]                                    # (n, T)
        de = exps.clone()
        de[:, :, j] = torch.clamp(e_j - 1, min=0)
        powers = x[:, None, None, :] ** de[None].to(x.dtype)   # (B, n, T, n)
        monomials = powers.prod(dim=-1)                        # (B, n, T)
        mask = (e_j > 0).to(x.dtype)
        contrib = coeffs * e_j.to(x.dtype) * mask              # (n, T)
        J[:, :, j] = (contrib[None] * monomials).sum(dim=-1)
    return J


# --- one nn.Module per homotopy op (torch reference / KernelBench oracle) -----

class PolynomialSystemEval(nn.Module):
    # F(x) = batched evaluation of a square polynomial system, one row per path.
    def __init__(self):
        super().__init__()
        coeffs, exps = _circle_line_system()
        self.register_buffer("coeffs", coeffs)
        self.register_buffer("exps", exps)
    def forward(self, x):                                  # x: (B, n)
        return _eval_system(self.coeffs, self.exps, x)     # (B, n)


class JacobianEval(nn.Module):
    # J(x) = dF_i/dx_j, batched over paths (dense n x n per path).
    def __init__(self):
        super().__init__()
        coeffs, exps = _circle_line_system()
        self.register_buffer("coeffs", coeffs)
        self.register_buffer("exps", exps)
    def forward(self, x):                                  # x: (B, n)
        return _eval_jacobian(self.coeffs, self.exps, x)   # (B, n, n)


class NewtonCorrectorStep(nn.Module):
    # One Newton step of F(x)=0 over many paths: x - J^{-1} F, batched solve.
    def __init__(self):
        super().__init__()
        coeffs, exps = _circle_line_system()
        self.register_buffer("coeffs", coeffs)
        self.register_buffer("exps", exps)
    def forward(self, x):                                  # x: (B, n)
        F = _eval_system(self.coeffs, self.exps, x)        # (B, n)
        J = _eval_jacobian(self.coeffs, self.exps, x)      # (B, n, n)
        dx = torch.linalg.solve(J, -F.unsqueeze(-1)).squeeze(-1)
        return x + dx


class EulerPredictorStep(nn.Module):
    # One explicit-Euler predictor along H(x,t) = (1-t) G + t F: x + h * dx,
    # with H_x dx = -H_t and H_t = F - G.  Batched over paths.
    def __init__(self, t=0.3, h=0.05):
        super().__init__()
        self.t = t; self.h = h
        fc, fe = _decoupled_target_system()
        gc, ge = _decoupled_start_system()
        self.register_buffer("fc", fc); self.register_buffer("fe", fe)
        self.register_buffer("gc", gc); self.register_buffer("ge", ge)
    def forward(self, x):                                  # x: (B, n)
        Fv = _eval_system(self.fc, self.fe, x)
        Gv = _eval_system(self.gc, self.ge, x)
        Jf = _eval_jacobian(self.fc, self.fe, x)
        Jg = _eval_jacobian(self.gc, self.ge, x)
        Hx = (1.0 - self.t) * Jg + self.t * Jf             # (B, n, n)
        Ht = Fv - Gv                                       # (B, n)
        dx = torch.linalg.solve(Hx, -Ht.unsqueeze(-1)).squeeze(-1)
        return x + self.h * dx


# --- input generators (random batches of path points, CUDA float32) ----------

def _paths(shape, device, seed, lo=0.3, hi=1.3):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.rand(shape, generator=g, device=device, dtype=torch.float32)
    return lo + (hi - lo) * x                              # keep away from 0


def path_inputs(device="cuda", seed=0, B=1 << 16, N=2):
    return [_paths((B, N), device, seed)]


# name -> (module_factory, input_factory).  This registry drives the pipeline.
TASKS = {
    "poly_system_eval":     (lambda: PolynomialSystemEval(),  path_inputs),
    "jacobian_eval":        (lambda: JacobianEval(),          path_inputs),
    "newton_corrector":     (lambda: NewtonCorrectorStep(),   path_inputs),
    "euler_predictor":      (lambda: EulerPredictorStep(),    path_inputs),
}


# --- CPU self-test ------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)

    # Evaluation + Jacobian match the closed form on the coupled circle-line
    # system F = (x1^2 + x2^2 - 1, x1 - x2), J = [[2x1, 2x2], [1, -1]].
    x = torch.tensor([[0.6, 0.5], [0.9, 0.2]])
    F = PolynomialSystemEval()(x)
    assert torch.allclose(F, torch.stack([x[:, 0] ** 2 + x[:, 1] ** 2 - 1.0,
                                          x[:, 0] - x[:, 1]], dim=1)), F
    J = JacobianEval()(x)
    J_true = torch.zeros(2, 2, 2)
    J_true[:, 0, 0] = 2 * x[:, 0]; J_true[:, 0, 1] = 2 * x[:, 1]
    J_true[:, 1, 0] = 1.0;         J_true[:, 1, 1] = -1.0
    assert torch.allclose(J, J_true), (J, J_true)

    # Newton corrector solves the small system: iterate the single-step op to a
    # root of the circle-line system (+/-1/sqrt2, +/-1/sqrt2).
    step = NewtonCorrectorStep()
    x = torch.tensor([[0.8, 0.4]])
    for _ in range(12):
        x = step(x)
    r = 1.0 / (2.0 ** 0.5)
    assert torch.allclose(x.abs(), torch.tensor([[r, r]]), atol=1e-6), x
    print("Newton solved circle-line root:", x.tolist())

    # Euler predictor reduces the homotopy residual on the decoupled system when
    # started at a known start root (+1, +1) of G with a small step.
    pred = EulerPredictorStep(t=0.0, h=0.1)
    x0 = torch.tensor([[1.0, 1.0]])
    x1 = pred(x0)
    # H(.,t) residual after the predictor should be small and finite.
    Fv = _eval_system(pred.fc, pred.fe, x1)
    Gv = _eval_system(pred.gc, pred.ge, x1)
    Hres = ((1.0 - 0.1) * Gv + 0.1 * Fv).norm().item()
    print(f"Euler predictor residual ||H(x1, t+h)||: {Hres:.4f}")
    assert Hres < 0.5, Hres

    print("All homotopy self-tests passed.")
