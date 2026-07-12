"""
KernelBench-style reference tasks for the probabilistic-programming operations.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

Every op here is a single forward pass expressible in plain torch — the pairwise
distance / kernel / small-linear-algebra shapes that map onto a GPU kernel (the
right target for Wafer/Luminal generation). The iterative inference algorithms
(MCMC, variational EM loops, HMC) are intentionally excluded from the kernel-gen
loop; they are multi-kernel algorithms, benchmarked separately in ../bench/.

Sizes are Gaussian-process scale: N ~ 2048 points in dim 8.
"""
import math

import torch
import torch.nn as nn

TWO_PI = 2.0 * math.pi


# --- one nn.Module per prob-programming op (torch reference / KernelBench oracle) ---

class KernelDensityEstimation(nn.Module):
    # Batched KDE: density at each query point = mean over data of an isotropic
    # Gaussian (RBF) kernel.  queries: (B, M, D), data: (B, N, D) -> (B, M)
    def __init__(self, bandwidth=1.0):
        super().__init__(); self.bandwidth = bandwidth

    def forward(self, queries, data):
        h = self.bandwidth
        D = queries.shape[-1]
        sq = torch.cdist(queries, data).pow(2)                 # (B, M, N)
        norm = (TWO_PI * h * h) ** (-0.5 * D)
        return norm * torch.exp(-sq / (2.0 * h * h)).mean(-1)  # (B, M)


class GMMResponsibilities(nn.Module):
    # GMM E-step: responsibilities = softmax over components of the (log-weight +
    # isotropic-Gaussian log-likelihood).  X: (N, D), means: (K, D),
    # log_weights: (K,) -> (N, K)
    def __init__(self, var=1.0):
        super().__init__(); self.var = var

    def forward(self, X, means, log_weights):
        v = self.var
        D = X.shape[-1]
        sq = torch.cdist(X, means).pow(2)                      # (N, K)
        log_norm = -0.5 * D * math.log(TWO_PI * v)
        log_lik = log_weights + log_norm - sq / (2.0 * v)      # (N, K)
        return torch.softmax(log_lik, dim=-1)


class RBFKernelMatrix(nn.Module):
    # Gaussian-process RBF kernel Gram matrix K(X, X).  X: (N, D) -> (N, N)
    def __init__(self, lengthscale=2.0, outputscale=1.0):
        super().__init__()
        self.lengthscale = lengthscale
        self.outputscale = outputscale

    def forward(self, X):
        l = self.lengthscale
        sq = torch.cdist(X, X).pow(2)                          # (N, N)
        return self.outputscale * torch.exp(-sq / (2.0 * l * l))


class GPPredictiveMean(nn.Module):
    # GP posterior mean  mu_* = K_* alpha  with alpha = (K + sigma^2 I)^{-1} y
    # supplied precomputed, so the op is (cross-kernel build + a single matmul).
    # Xstar: (M, D), X: (N, D), alpha: (N,) -> (M,)
    def __init__(self, lengthscale=2.0, outputscale=1.0):
        super().__init__()
        self.lengthscale = lengthscale
        self.outputscale = outputscale

    def forward(self, Xstar, X, alpha):
        l = self.lengthscale
        sq = torch.cdist(Xstar, X).pow(2)                      # (M, N)
        Kstar = self.outputscale * torch.exp(-sq / (2.0 * l * l))
        return Kstar @ alpha                                   # (M,)


class GPLogMarginalLikelihood(nn.Module):
    # Exact-GP log marginal likelihood: the quadratic + log-determinant terms,
    # via a Cholesky factor of K = K_rbf(X, X) + sigma^2 I.
    #   log p(y) = -0.5 y^T K^{-1} y - 0.5 log|K| - 0.5 N log(2 pi)
    # X: (N, D), y: (N,) -> scalar
    def __init__(self, lengthscale=2.0, outputscale=1.0, noise=1e-1):
        super().__init__()
        self.lengthscale = lengthscale
        self.outputscale = outputscale
        self.noise = noise

    def forward(self, X, y):
        l = self.lengthscale
        N = X.shape[0]
        sq = torch.cdist(X, X).pow(2)
        K = self.outputscale * torch.exp(-sq / (2.0 * l * l))
        K = K + self.noise * torch.eye(N, dtype=X.dtype, device=X.device)
        L = torch.linalg.cholesky(K)                           # K = L L^T
        z = torch.linalg.solve_triangular(L, y.unsqueeze(-1), upper=False)  # (N,1)
        quad = (z * z).sum()
        logdet = 2.0 * torch.log(torch.diagonal(L)).sum()
        return -0.5 * quad - 0.5 * logdet - 0.5 * N * math.log(TWO_PI)


# --- input generators (random CUDA float32 tensors) --------------------------

def kde_inputs(device="cuda", seed=0, B=8, M=256, N=1024, D=8):
    g = torch.Generator(device=device).manual_seed(seed)
    queries = torch.randn((B, M, D), generator=g, device=device, dtype=torch.float32)
    data = torch.randn((B, N, D), generator=g, device=device, dtype=torch.float32)
    return [queries, data]


def gmm_inputs(device="cuda", seed=0, N=2048, K=16, D=8):
    g = torch.Generator(device=device).manual_seed(seed)
    X = torch.randn((N, D), generator=g, device=device, dtype=torch.float32)
    means = torch.randn((K, D), generator=g, device=device, dtype=torch.float32)
    log_weights = torch.log_softmax(
        torch.randn((K,), generator=g, device=device, dtype=torch.float32), dim=-1)
    return [X, means, log_weights]


def points_inputs(device="cuda", seed=0, N=1024, D=8):
    g = torch.Generator(device=device).manual_seed(seed)
    return [torch.randn((N, D), generator=g, device=device, dtype=torch.float32)]


def gp_predict_inputs(device="cuda", seed=0, M=512, N=1024, D=8):
    g = torch.Generator(device=device).manual_seed(seed)
    Xstar = torch.randn((M, D), generator=g, device=device, dtype=torch.float32)
    X = torch.randn((N, D), generator=g, device=device, dtype=torch.float32)
    alpha = torch.randn((N,), generator=g, device=device, dtype=torch.float32)
    return [Xstar, X, alpha]


def gp_mll_inputs(device="cuda", seed=0, N=768, D=8):
    g = torch.Generator(device=device).manual_seed(seed)
    X = torch.randn((N, D), generator=g, device=device, dtype=torch.float32)
    y = torch.randn((N,), generator=g, device=device, dtype=torch.float32)
    return [X, y]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "kernel_density_estimation": (lambda: KernelDensityEstimation(1.0), kde_inputs),
    "gmm_responsibilities":      (lambda: GMMResponsibilities(1.0),     gmm_inputs),
    "rbf_kernel_matrix":         (lambda: RBFKernelMatrix(2.0, 1.0),    points_inputs),
    "gp_predictive_mean":        (lambda: GPPredictiveMean(2.0, 1.0),   gp_predict_inputs),
    "gp_log_marginal_likelihood": (lambda: GPLogMarginalLikelihood(2.0, 1.0, 1e-1), gp_mll_inputs),
}


# --- CPU self-test: each op vs an independent torch ground truth --------------

if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cpu"
    ok = True

    def check(name, got, ref, atol=1e-4, rtol=1e-4):
        global ok
        close = torch.allclose(got, ref, atol=atol, rtol=rtol)
        maxerr = (got - ref).abs().max().item()
        ok = ok and close
        print(f"  {name:28s} {'PASS' if close else 'FAIL'}  max|err|={maxerr:.2e}")

    # kernel_density_estimation
    q, data = kde_inputs(dev, seed=1, B=3, M=32, N=128, D=8)
    got = KernelDensityEstimation(1.0)(q, data)
    diff = q[:, :, None, :] - data[:, None, :, :]
    sq = (diff * diff).sum(-1)
    norm = (TWO_PI) ** (-0.5 * 8)
    ref = norm * torch.exp(-sq / 2.0).mean(-1)
    check("kernel_density_estimation", got, ref)

    # gmm_responsibilities
    X, means, lw = gmm_inputs(dev, seed=2, N=256, K=8, D=8)
    got = GMMResponsibilities(1.0)(X, means, lw)
    diff = X[:, None, :] - means[None, :, :]
    sq = (diff * diff).sum(-1)
    ll = lw + (-0.5 * 8 * math.log(TWO_PI)) - sq / 2.0
    e = torch.exp(ll - ll.max(-1, keepdim=True).values)
    ref = e / e.sum(-1, keepdim=True)
    check("gmm_responsibilities", got, ref)

    # rbf_kernel_matrix
    (X,) = points_inputs(dev, seed=3, N=256, D=8)
    got = RBFKernelMatrix(2.0, 1.0)(X)
    diff = X[:, None, :] - X[None, :, :]
    sq = (diff * diff).sum(-1)
    ref = torch.exp(-sq / (2.0 * 4.0))
    check("rbf_kernel_matrix", got, ref)

    # gp_predictive_mean
    Xstar, X, alpha = gp_predict_inputs(dev, seed=4, M=64, N=256, D=8)
    got = GPPredictiveMean(2.0, 1.0)(Xstar, X, alpha)
    diff = Xstar[:, None, :] - X[None, :, :]
    sq = (diff * diff).sum(-1)
    ref = torch.exp(-sq / (2.0 * 4.0)) @ alpha
    check("gp_predictive_mean", got, ref)

    # gp_log_marginal_likelihood  (independent path: slogdet + dense solve)
    X, y = gp_mll_inputs(dev, seed=5, N=128, D=8)
    got = GPLogMarginalLikelihood(2.0, 1.0, 1e-1)(X, y)
    diff = X[:, None, :] - X[None, :, :]
    sq = (diff * diff).sum(-1)
    K = torch.exp(-sq / (2.0 * 4.0)) + 0.1 * torch.eye(128)
    _, logdet = torch.linalg.slogdet(K)
    quad = y @ torch.linalg.solve(K, y)
    ref = -0.5 * quad - 0.5 * logdet - 0.5 * 128 * math.log(TWO_PI)
    check("gp_log_marginal_likelihood", got, ref, atol=1e-2, rtol=1e-3)

    print("ALL PASS" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)
