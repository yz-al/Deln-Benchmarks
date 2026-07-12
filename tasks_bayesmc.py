"""
KernelBench-style reference tasks for Bayesian / Monte-Carlo compute (Tier B).

Same contract as `tasks_stats.py`: each task is a PyTorch reference (the
*correctness + speed oracle*, exactly like KernelBench — a candidate kernel must
match this output on random inputs and is scored by speedup over this
torch-eager baseline).  `export_kernelbench.py` turns these into per-op
KernelBench task files; the self-contained evaluator in `evaluator.py` also
consumes them directly.

This module is the Tier B suite for bio state-space + quant filtering /
surrogate workloads: Gaussian-process surrogates (RBF Gram + GP regression
predict) and sequential Monte-Carlo (particle-filter weight update).  Every op
is a single-forward-pass shape that maps cleanly onto a small fixed GPU pipeline
(pairwise distances / a batched linear solve / an elementwise reduce) — the
right target for Wafer/Luminal generation.  Iterative multi-kernel samplers are
intentionally excluded and benchmarked separately in ../bench/.

Every `forward` returns EXACTLY ONE tensor and is deterministic given its
inputs: all randomness (including the particle filter's process noise) enters
through the input tensors, never from inside `forward`.

`forward` is written in PLAIN, composed torch (only `torch.linalg.solve` /
`cholesky_solve` for the GP linear system) — independent numpy/scipy oracles are
used only in the `__main__` self-test.
"""
import torch
import torch.nn as nn


# --- one nn.Module per Bayesian / Monte-Carlo op (torch reference / oracle) ---

class RBFKernelGram(nn.Module):
    # batched RBF (Gaussian) Gram matrix  K[b,i,j] = exp(-gamma * ||x_i - x_j||^2)
    def __init__(self, gamma=1.0):
        super().__init__(); self.gamma = gamma
    def forward(self, X):                              # X: (B, N, d)
        # squared pairwise distances via ||a||^2 + ||b||^2 - 2 a.b
        sq = (X * X).sum(-1)                           # (B, N)
        d2 = sq.unsqueeze(-1) + sq.unsqueeze(-2) - 2.0 * (X @ X.transpose(-1, -2))
        d2 = d2.clamp_min(0.0)                         # kill tiny negatives from roundoff
        return torch.exp(-self.gamma * d2)            # (B, N, N)


class GPRegressionPredict(nn.Module):
    # GP predictive mean with an RBF kernel:  mu = Kstar @ (K + sigma2 I)^-1 ytr
    def __init__(self, lengthscale=1.0, sigma2=1e-2):
        super().__init__()
        self.lengthscale = lengthscale
        self.sigma2 = sigma2
        self.gamma = 0.5 / (lengthscale * lengthscale)
    def _rbf(self, A, B):                              # A:(B,P,d) B:(B,Q,d) -> (B,P,Q)
        sa = (A * A).sum(-1)                           # (B, P)
        sb = (B * B).sum(-1)                           # (B, Q)
        d2 = sa.unsqueeze(-1) + sb.unsqueeze(-2) - 2.0 * (A @ B.transpose(-1, -2))
        return torch.exp(-self.gamma * d2.clamp_min(0.0))
    def forward(self, Xtr, ytr, Xte):                 # (B,N,d), (B,N), (B,M,d)
        K = self._rbf(Xtr, Xtr)                        # (B, N, N)
        Kstar = self._rbf(Xte, Xtr)                    # (B, M, N)
        N = K.shape[-1]
        eye = torch.eye(N, dtype=K.dtype, device=K.device)
        A = K + self.sigma2 * eye                      # (B, N, N)
        alpha = torch.linalg.solve(A, ytr.unsqueeze(-1))   # (B, N, 1)
        mean = (Kstar @ alpha).squeeze(-1)             # (B, M)
        return mean


class ParticleFilterUpdate(nn.Module):
    # one SMC step: propagate x' = a*x + noise, then Gaussian-likelihood weights
    def __init__(self, a=0.9, sigma=1.0):
        super().__init__(); self.a = a; self.sigma = sigma
    def forward(self, particles, noise, obs):         # (B,N), (B,N), (B,)
        xp = self.a * particles + noise               # propagated particles (B, N)
        resid = (obs.unsqueeze(-1) - xp) / self.sigma  # (B, N)
        logw = -0.5 * resid * resid                    # unnormalized log-weights
        logw = logw - logw.max(-1, keepdim=True).values  # stabilize before exp
        w = torch.exp(logw)                            # (B, N)
        return w / w.sum(-1, keepdim=True)             # normalized weights (B, N)


# --- input generators (random, CUDA float32 tensors) -------------------------

def gram_inputs(device="cuda", seed=0, B=8, N=512, d=8):
    # O(N^2) Gram, N kept <= 512
    g = torch.Generator(device=device).manual_seed(seed)
    return [torch.randn((B, N, d), generator=g, device=device, dtype=torch.float32)]


def gp_inputs(device="cuda", seed=0, B=8, N=256, M=128, d=8):
    # O(N^3) solve, N kept <= 256
    g = torch.Generator(device=device).manual_seed(seed)
    Xtr = torch.randn((B, N, d), generator=g, device=device, dtype=torch.float32)
    ytr = torch.randn((B, N), generator=g, device=device, dtype=torch.float32)
    Xte = torch.randn((B, M, d), generator=g, device=device, dtype=torch.float32)
    return [Xtr, ytr, Xte]


def particle_inputs(device="cuda", seed=0, B=64, N=4096):
    g = torch.Generator(device=device).manual_seed(seed)
    particles = torch.randn((B, N), generator=g, device=device, dtype=torch.float32)
    noise = torch.randn((B, N), generator=g, device=device, dtype=torch.float32)
    obs = torch.randn((B,), generator=g, device=device, dtype=torch.float32)
    return [particles, noise, obs]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "rbf_kernel_gram":        (lambda: RBFKernelGram(1.0),        gram_inputs),
    "gp_regression_predict":  (lambda: GPRegressionPredict(),     gp_inputs),
    "particle_filter_update": (lambda: ParticleFilterUpdate(),    particle_inputs),
}


# --- CPU self-test vs independent numpy/scipy oracles ------------------------
if __name__ == "__main__":
    import numpy as np
    torch.manual_seed(0)
    ok = True

    def check(name, a, b, atol=1e-6, rtol=1e-6):
        global ok
        a = a if torch.is_tensor(a) else torch.as_tensor(a)
        b = b if torch.is_tensor(b) else torch.as_tensor(b)
        good = torch.allclose(a.to(torch.float64), b.to(torch.float64), atol=atol, rtol=rtol)
        ok = ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}")

    # rbf_kernel_gram  vs  scipy cdist per batch
    from scipy.spatial.distance import cdist
    gamma = 1.0
    Xg = torch.randn(3, 40, 5, dtype=torch.float64)
    Kg = RBFKernelGram(gamma)(Xg)
    Xn = Xg.numpy()
    ref_g = np.stack([np.exp(-gamma * cdist(Xn[b], Xn[b], "sqeuclidean"))
                      for b in range(Xn.shape[0])])
    check("rbf_kernel_gram", Kg, torch.from_numpy(ref_g))

    # gp_regression_predict  vs  numpy.linalg.solve per batch
    lengthscale, sigma2 = 1.0, 1e-2
    gam = 0.5 / lengthscale ** 2
    B, N, M, d = 3, 30, 12, 4
    Xtr = torch.randn(B, N, d, dtype=torch.float64)
    ytr = torch.randn(B, N, dtype=torch.float64)
    Xte = torch.randn(B, M, d, dtype=torch.float64)
    mean = GPRegressionPredict(lengthscale, sigma2)(Xtr, ytr, Xte)
    Xtr_n, ytr_n, Xte_n = Xtr.numpy(), ytr.numpy(), Xte.numpy()
    ref_means = []
    for b in range(B):
        Kb = np.exp(-gam * cdist(Xtr_n[b], Xtr_n[b], "sqeuclidean"))
        Ksb = np.exp(-gam * cdist(Xte_n[b], Xtr_n[b], "sqeuclidean"))
        alpha = np.linalg.solve(Kb + sigma2 * np.eye(N), ytr_n[b])
        ref_means.append(Ksb @ alpha)
    check("gp_regression_predict", mean, torch.from_numpy(np.stack(ref_means)), atol=1e-5, rtol=1e-5)

    # particle_filter_update  vs  numpy
    a, sigma = 0.9, 1.0
    Bp, Np = 5, 200
    particles = torch.randn(Bp, Np, dtype=torch.float64)
    noise = torch.randn(Bp, Np, dtype=torch.float64)
    obs = torch.randn(Bp, dtype=torch.float64)
    w = ParticleFilterUpdate(a, sigma)(particles, noise, obs)
    p_n, n_n, o_n = particles.numpy(), noise.numpy(), obs.numpy()
    xp = a * p_n + n_n
    lw = -0.5 * ((o_n[:, None] - xp) / sigma) ** 2
    wn = np.exp(lw)
    wn = wn / wn.sum(1, keepdims=True)
    check("particle_filter_update", w, torch.from_numpy(wn))
    # weights are a valid normalized distribution
    check("particle_filter_update.sum1", w.sum(-1), torch.ones(Bp, dtype=torch.float64))

    print("ALL PASS" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)
