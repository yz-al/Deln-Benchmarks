"""
KernelBench-style reference tasks for the information-geometry operations.

Same contract as `tasks.py`: each task is a PyTorch reference (the *correctness +
speed oracle*, exactly like KernelBench — a candidate kernel must match this
output on random inputs and is scored by speedup over this torch-eager baseline).
`export_kernelbench.py` turns these into per-op KernelBench task files; the
self-contained evaluator in `evaluator.py` also consumes them directly.

Every op here is a single-forward-pass reduction / elementwise / small-matmul
shape that maps cleanly onto a single GPU kernel — the right target for
Wafer/Luminal generation. The iterative / multi-kernel information-geometry
algorithms (the Amari alpha-connection Christoffel contraction over a full
Hessian tensor, Fisher-Rao geodesics) are intentionally excluded from the
kernel-gen loop; the parallel Triton/CUDA ports of the whole set live in
../group6_frontier/information_geometry/.

`forward` is written in PLAIN, composed torch (explicit max/exp/log for the
log-partition, an explicit dense solve for the natural gradient) — the fused
helpers (`torch.logsumexp`, `torch.linalg.solve`) appear only in the `__main__`
self-test as independent oracles.

The natural-gradient direction is a small *dense solve in the parameter
dimension* `P`; it is included as a torch-eager oracle (the candidate kernel is
scored against `torch.linalg.solve`), matching the group scope note.
"""
import torch
import torch.nn as nn

EPS = 1e-12


# --- one nn.Module per info-geometry op (torch reference / KernelBench oracle) ---

class FisherInformationMatrix(nn.Module):
    # Empirical Fisher F = (1/N) sum_n s_n s_n^T from score samples s (B, N, P).
    # Batched over B parameter sets -> (B, P, P) symmetric PSD metric.
    def forward(self, scores):                         # scores: (B, N, P)
        n = scores.shape[-2]
        return scores.transpose(-1, -2) @ scores / n


class NaturalGradientDirection(nn.Module):
    # nat = F^{-1} g, the Euclidean gradient rotated by the inverse Fisher metric.
    # Small dense solve in the parameter dim P, batched over B.
    def forward(self, F, g):                           # F: (B, P, P), g: (B, P)
        return torch.linalg.solve(F, g.unsqueeze(-1)).squeeze(-1)


class BregmanDivergence(nn.Module):
    # D_phi(p||q) = phi(p) - phi(q) - <grad phi(q), p-q>, reduced over the last
    # axis.  kind="neg_entropy": f(t)=t log t (=> generalized KL);
    # kind="squared": f(t)=t^2 (=> ||p-q||^2).
    def __init__(self, kind="neg_entropy"):
        super().__init__(); self.kind = kind
    def forward(self, p, q):                           # p, q: (B, D)
        if self.kind == "neg_entropy":
            fp = p * (p + EPS).log()
            fq = q * (q + EPS).log()
            dfq = (q + EPS).log() + 1.0
        else:
            fp = p * p; fq = q * q; dfq = 2.0 * q
        return (fp - fq - dfq * (p - q)).sum(-1)


class ExponentialFamilyLogDensity(nn.Module):
    # Categorical (softmax) exp-family: log p = <theta, T> - A(theta),
    # A(theta) = logsumexp(theta), via an explicit max-subtract reduction.
    def forward(self, theta, T):                       # theta, T: (B, D)
        m = theta.max(-1, keepdim=True).values
        lse = m.squeeze(-1) + (theta - m).exp().sum(-1).log()
        return (theta * T).sum(-1) - lse


class MirrorDescentStep(nn.Module):
    # Entropic mirror descent on the simplex:
    #   x_{t+1} = normalize( x_t * exp(-step * grad) ) = softmax(log x - step*grad).
    def __init__(self, step=0.1):
        super().__init__(); self.step = step
    def forward(self, x, grad):                        # x, grad: (B, D)
        dual = (x + EPS).log() - self.step * grad
        dual = dual - dual.max(-1, keepdim=True).values
        y = dual.exp()
        return y / y.sum(-1, keepdim=True)


# --- input generators (random scores / SPD metrics / simplex distributions) ---

def _randn(shape, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, generator=g, device=device, dtype=torch.float32)


def _simplex(shape, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.rand(shape, generator=g, device=device, dtype=torch.float32) + 1e-3
    return x / x.sum(-1, keepdim=True)


def score_inputs(device="cuda", seed=0, B=1024, N=512, P=32):
    return [_randn((B, N, P), device, seed)]


def fisher_solve_inputs(device="cuda", seed=0, B=4096, P=32):
    # SPD Fisher metrics F = (1/P) M M^T + I, and gradient vectors g.
    M = _randn((B, P, P), device, seed)
    F = M @ M.transpose(-1, -2) / P + torch.eye(P, device=device)
    g = _randn((B, P), device, seed + 1)
    return [F, g]


def two_dist_inputs(device="cuda", seed=0, B=1 << 14, D=256):
    return [_simplex((B, D), device, seed), _simplex((B, D), device, seed + 1)]


def expfam_inputs(device="cuda", seed=0, B=1 << 14, D=256):
    theta = _randn((B, D), device, seed)
    g = torch.Generator(device=device).manual_seed(seed + 7)
    idx = torch.randint(0, D, (B,), generator=g, device=device)
    T = torch.zeros((B, D), device=device, dtype=torch.float32)
    T[torch.arange(B, device=device), idx] = 1.0       # one-hot sufficient stat
    return [theta, T]


def mirror_inputs(device="cuda", seed=0, B=1 << 14, D=256):
    return [_simplex((B, D), device, seed), _randn((B, D), device, seed + 1)]


# name -> (module_factory, input_factory).  This registry drives the pipeline.
TASKS = {
    "fisher_information":     (lambda: FisherInformationMatrix(),      score_inputs),
    "natural_gradient":       (lambda: NaturalGradientDirection(),     fisher_solve_inputs),
    "bregman_divergence":     (lambda: BregmanDivergence("neg_entropy"), two_dist_inputs),
    "expfam_log_density":     (lambda: ExponentialFamilyLogDensity(),  expfam_inputs),
    "mirror_descent_step":    (lambda: MirrorDescentStep(0.1),         mirror_inputs),
}


# --- CPU self-test vs independent torch oracles ------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    ok = True

    def check(name, a, b, atol=1e-4, rtol=1e-4):
        global ok
        good = torch.allclose(a, b, atol=atol, rtol=rtol)
        ok = ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}")

    # Fisher information  vs  batched einsum oracle; symmetry + PSD.
    scores = torch.randn(8, 500, 6, dtype=torch.float64)
    F = FisherInformationMatrix()(scores)
    check("fisher_information", F, torch.einsum("bni,bnj->bij", scores, scores) / 500)
    check("fisher_information.symmetry", F, F.transpose(-1, -2))
    check("fisher_information.psd",
          (torch.linalg.eigvalsh(F) > -1e-8).all().double(),
          torch.tensor(1.0, dtype=torch.float64))

    # Natural gradient  vs  the defining equation F @ nat == g.
    M = torch.randn(8, 6, 6, dtype=torch.float64)
    Fspd = M @ M.transpose(-1, -2) + torch.eye(6, dtype=torch.float64)
    g = torch.randn(8, 6, dtype=torch.float64)
    nat = NaturalGradientDirection()(Fspd, g)
    check("natural_gradient", (Fspd @ nat.unsqueeze(-1)).squeeze(-1), g)

    # Bregman (squared)  vs  ||p-q||^2 ; (neg-entropy) nonneg + zero on diagonal.
    p = torch.softmax(torch.randn(32, 6, dtype=torch.float64), -1)
    q = torch.softmax(torch.randn(32, 6, dtype=torch.float64), -1)
    check("bregman_squared", BregmanDivergence("squared")(p, q), ((p - q) ** 2).sum(-1))
    check("bregman_neg_entropy.self", BregmanDivergence("neg_entropy")(p, p),
          torch.zeros(32, dtype=torch.float64))
    check("bregman_neg_entropy.nonneg",
          (BregmanDivergence("neg_entropy")(p, q) >= -1e-9).all().double(),
          torch.tensor(1.0, dtype=torch.float64))

    # Exp-family log-density  vs  torch.log_softmax gathered at the one-hot label.
    theta = torch.randn(16, 6, dtype=torch.float64)
    idx = torch.randint(0, 6, (16,))
    T = torch.zeros(16, 6, dtype=torch.float64)
    T[torch.arange(16), idx] = 1.0
    ld = ExponentialFamilyLogDensity()(theta, T)
    ref = torch.log_softmax(theta, -1)[torch.arange(16), idx]
    check("expfam_log_density", ld, ref)

    # Mirror descent  vs  explicit normalize(x * exp(-step*grad)); stays on simplex.
    x = torch.softmax(torch.randn(8, 6, dtype=torch.float64), -1)
    grad = torch.randn(8, 6, dtype=torch.float64)
    y = MirrorDescentStep(0.1)(x, grad)
    ref_y = x * (-0.1 * grad).exp()
    ref_y = ref_y / ref_y.sum(-1, keepdim=True)
    check("mirror_descent_step", y, ref_y)
    check("mirror_descent_step.simplex", y.sum(-1), torch.ones(8, dtype=torch.float64))

    print("ALL PASS" if ok else "SOME FAILED")
