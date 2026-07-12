"""
KernelBench-style reference tasks for the optimization operations.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

Every op here is a single-forward-pass, torch-expressible optimization step,
batched over many independent problems / a whole population of candidates — the
right shape for a single GPU kernel. The genuinely *iterative* optimizers
(multi-step PGD/ADMM loops, full GA/SA search) are intentionally excluded from
the kernel-gen loop; they are multi-kernel algorithms, benchmarked separately in
../bench/.
"""
import torch
import torch.nn as nn

EPS = 1e-12


# --- one nn.Module per optimization op (torch reference / KernelBench oracle) ---

class PGDBoxStep(nn.Module):
    # One projected-gradient-descent step onto the box [0, 1]:
    #   x <- clamp(x - lr * grad, 0, 1),  batched over many candidates.
    def __init__(self, lr=0.1):
        super().__init__(); self.lr = lr
    def forward(self, x, grad):
        return (x - self.lr * grad).clamp(0.0, 1.0)


class RastriginFitness(nn.Module):
    # Genetic-algorithm fitness on the Rastrigin function, batched population:
    #   f(x) = A*n + sum_i [ x_i^2 - A cos(2 pi x_i) ]   over the last axis.
    def __init__(self, A=10.0):
        super().__init__(); self.A = A
    def forward(self, pop):                              # pop: (P, D)
        A = self.A
        n = pop.shape[-1]
        return A * n + (pop.pow(2) - A * (2.0 * torch.pi * pop).cos()).sum(-1)


class SAAcceptance(nn.Module):
    # Simulated-annealing acceptance probabilities, elementwise:
    #   p = min(1, exp(-(f_new - f_old) / T)),  batched over candidates.
    def forward(self, f_new, f_old, T):
        return (-(f_new - f_old) / (T + EPS)).exp().clamp(max=1.0)


class ADMMXUpdate(nn.Module):
    # One ADMM x-update: solve (rho I + A^T A) x = b given a provided factor.
    # Here `factor` is the precomputed inverse M^{-1} of (rho I + A^T A), so the
    # update collapses to a single batched matmul  x = M^{-1} b.
    def forward(self, factor, b):                       # factor: (B,D,D), b: (B,D)
        return torch.matmul(factor, b.unsqueeze(-1)).squeeze(-1)


class BestCandidateSelect(nn.Module):
    # Softmax-weighted / argmax best-candidate selection over a population.
    # Packs both outputs into ONE tensor of shape (B, P+1):
    #   columns 0..P-1 = softmax weights over candidates (temperature `beta`),
    #   column  P      = argmax index of the best candidate, cast to float.
    # Unpack: w = out[:, :P]; idx = out[:, P].
    def __init__(self, beta=1.0):
        super().__init__(); self.beta = beta
    def forward(self, scores):                          # scores: (B, P)
        w = torch.softmax(self.beta * scores, dim=-1)
        idx = scores.argmax(dim=-1).to(scores.dtype)
        return torch.cat([w, idx.unsqueeze(-1)], dim=-1)  # (B, P+1)


# --- input generators (random CUDA float32 tensor lists) ----------------------

def _randn(shape, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, generator=g, device=device, dtype=torch.float32)


def _rand(shape, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.rand(shape, generator=g, device=device, dtype=torch.float32)


def pgd_inputs(device="cuda", seed=0, P=4096, D=64):
    # x already in the box, grad arbitrary.
    return [_rand((P, D), device, seed), _randn((P, D), device, seed + 1)]


def population_inputs(device="cuda", seed=0, P=4096, D=64):
    # A population spread over the Rastrigin domain [-5.12, 5.12].
    return [10.24 * _rand((P, D), device, seed) - 5.12]


def sa_inputs(device="cuda", seed=0, P=4096):
    f_new = _randn((P,), device, seed)
    f_old = _randn((P,), device, seed + 1)
    T = _rand((P,), device, seed + 2) + 0.5             # positive temperatures
    return [f_new, f_old, T]


def admm_inputs(device="cuda", seed=0, B=4096, D=64):
    # Build a well-conditioned SPD system M = rho I + A^T A and pass its inverse
    # (the "provided factor") so the x-update is a single matmul M^{-1} b.
    rho = 1.0
    A = _randn((B, D, D), device, seed)
    eye = torch.eye(D, device=device, dtype=torch.float32)
    M = rho * eye + torch.matmul(A.transpose(-1, -2), A)
    factor = torch.linalg.inv(M)
    b = _randn((B, D), device, seed + 1)
    return [factor, b]


def scores_inputs(device="cuda", seed=0, B=4096, P=64):
    return [_randn((B, P), device, seed)]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "pgd_box_step":          (lambda: PGDBoxStep(0.1),         pgd_inputs),
    "rastrigin_fitness":     (lambda: RastriginFitness(10.0),  population_inputs),
    "sa_acceptance":         (lambda: SAAcceptance(),          sa_inputs),
    "admm_x_update":         (lambda: ADMMXUpdate(),           admm_inputs),
    "best_candidate_select": (lambda: BestCandidateSelect(1.0), scores_inputs),
}


# --- CPU self-test: each op vs an independent torch ground truth --------------

if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cpu"

    # PGDBoxStep
    x, grad = pgd_inputs(device=dev, seed=0)
    out = PGDBoxStep(0.1)(x, grad)
    ref = torch.clamp(x - 0.1 * grad, 0.0, 1.0)
    assert torch.allclose(out, ref), "pgd_box_step"

    # RastriginFitness
    pop, = population_inputs(device=dev, seed=0)
    out = RastriginFitness(10.0)(pop)
    A, n = 10.0, pop.shape[-1]
    ref = A * n + torch.sum(pop ** 2 - A * torch.cos(2.0 * torch.pi * pop), dim=-1)
    assert torch.allclose(out, ref, atol=1e-4), "rastrigin_fitness"

    # SAAcceptance
    f_new, f_old, T = sa_inputs(device=dev, seed=0)
    out = SAAcceptance()(f_new, f_old, T)
    ref = torch.minimum(torch.ones_like(f_new),
                        torch.exp(-(f_new - f_old) / (T + EPS)))
    assert torch.allclose(out, ref), "sa_acceptance"

    # ADMMXUpdate: check M^{-1} b actually solves M x = b.
    factor, b = admm_inputs(device=dev, seed=0, B=8, D=16)
    out = ADMMXUpdate()(factor, b)
    ref = torch.linalg.solve(torch.linalg.inv(factor), b.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(out, ref, atol=1e-3), "admm_x_update"

    # BestCandidateSelect
    scores, = scores_inputs(device=dev, seed=0)
    P = scores.shape[-1]
    packed = BestCandidateSelect(1.0)(scores)                    # (B, P+1)
    w = packed[:, :P]
    idx = packed[:, P]
    ref_w = torch.softmax(scores, dim=-1)
    ref_idx = scores.argmax(dim=-1).to(scores.dtype)
    assert torch.allclose(w, ref_w), "best_candidate_select weights"
    assert torch.equal(idx, ref_idx), "best_candidate_select argmax"
    assert torch.allclose(w.sum(-1), torch.ones(w.shape[0])), "softmax normalization"

    print("all optimization self-tests passed:", list(TASKS.keys()))
