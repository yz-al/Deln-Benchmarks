"""
KernelBench-style reference tasks for the point-process operations.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

Every op here is a batched reduction / elementwise / small-linear-algebra shape
that maps cleanly onto a single GPU kernel over many event sequences or point
sets at once -- the right target for Wafer/Luminal generation. The intrinsically
sequential / stochastic point-process algorithms (homogeneous & Ogata
simulation, the EM fit loop, the DPP Gram-Schmidt sampling phase) are
intentionally excluded from the kernel-gen loop; they are multi-step drivers
around these primitives and are exercised in ../group6_frontier/point_processes/.
"""
import torch
import torch.nn as nn

EPS = 1e-12
_SQRT_2PI = 2.5066282746310002


# --- one nn.Module per point-process op (torch reference / KernelBench oracle) ---

class HawkesIntensity(nn.Module):
    # lambda(t) = mu + sum_{t_i < t} alpha exp(-beta (t - t_i))  at query times t
    def __init__(self, mu=0.5, alpha=0.8, beta=1.5):
        super().__init__(); self.mu = mu; self.alpha = alpha; self.beta = beta
    def forward(self, times, queries):             # times (B,L), queries (B,Q)
        diff = queries[:, :, None] - times[:, None, :]      # (B,Q,L)
        causal = (diff > 0).float()
        contrib = self.alpha * torch.exp(-self.beta * diff) * causal
        return self.mu + contrib.sum(-1)                    # (B,Q)


class HawkesLogLikelihood(nn.Module):
    # LL = sum_i log lambda(t_i) - mu T - (alpha/beta) sum_i (1 - e^{-beta(T-t_i)})
    def __init__(self, mu=0.5, alpha=0.8, beta=1.5, T=10.0):
        super().__init__(); self.mu = mu; self.alpha = alpha; self.beta = beta; self.T = T
    def forward(self, times):                       # times (B,L), sorted
        diff = times[:, :, None] - times[:, None, :]        # (B,L,L): t_i - t_j
        past = (diff > 0).float()
        lam = self.mu + (self.alpha * torch.exp(-self.beta * diff) * past).sum(-1)
        log_term = torch.log(lam + EPS).sum(-1)
        comp = self.mu * self.T + (self.alpha / self.beta) * (
            1.0 - torch.exp(-self.beta * (self.T - times))).sum(-1)
        return log_term - comp                              # (B,)


class PoissonThinningAcceptance(nn.Module):
    # Lewis thinning: accept a candidate with prob lambda/lambda_max => 1[u < lam/lam_max]
    def __init__(self, lam_max=1.0):
        super().__init__(); self.lam_max = lam_max
    def forward(self, lam, u):                      # lam (B,K), u (B,K)
        return (u < lam / self.lam_max).float()


class KernelIntensityEstimate(nn.Module):
    # lambda_hat(t) = sum_i (1/h) phi((t - t_i)/h)   Gaussian kernel intensity
    def __init__(self, bandwidth=1.0):
        super().__init__(); self.h = bandwidth
    def forward(self, times, queries):              # times (B,L), queries (B,Q)
        z = (queries[:, :, None] - times[:, None, :]) / self.h
        w = torch.exp(-0.5 * z * z) / (self.h * _SQRT_2PI)
        return w.sum(-1)                                    # (B,Q)


class MultivariateHawkesIntensity(nn.Module):
    # lambda_d(t) = mu_d + sum_{t_i<t} alpha[d,m_i] exp(-beta[d,m_i](t - t_i))
    def __init__(self, D=3):
        super().__init__()
        g = torch.Generator().manual_seed(7)
        self.mu = 0.1 + 0.2 * torch.rand(D, generator=g)
        self.alpha = 0.3 * torch.rand(D, D, generator=g)
        self.beta = 1.0 + torch.rand(D, D, generator=g)
    def forward(self, times, marks_onehot, queries):    # onehot (B,L,D)
        dev = times.device
        mu = self.mu.to(dev); alpha = self.alpha.to(dev); beta = self.beta.to(dev)
        diff = queries[:, :, None] - times[:, None, :]      # (B,Q,L)
        causal = (diff > 0).float()
        a = torch.einsum("blc,dc->bld", marks_onehot, alpha)    # (B,L,D)
        b = torch.einsum("blc,dc->bld", marks_onehot, beta)     # (B,L,D)
        decay = torch.exp(-b[:, None, :, :] * diff[:, :, :, None])   # (B,Q,L,D)
        contrib = (decay * a[:, None, :, :] * causal[:, :, :, None]).sum(2)
        return mu[None, None, :] + contrib                  # (B,Q,D)


class LogGaussianCoxIntensity(nn.Module):
    # lambda(t) = exp(offset + Y(t))   exponential link of a latent Gaussian field Y
    def __init__(self, offset=0.0):
        super().__init__(); self.offset = offset
    def forward(self, field):                       # field (B,Q)
        return torch.exp(field + self.offset)


class DPPMarginalKernel(nn.Module):
    # K = L (L + I)^{-1}   marginal (inclusion) kernel of an L-ensemble DPP
    def forward(self, L):                           # L (B,N,N) PSD
        N = L.shape[-1]
        eye = torch.eye(N, device=L.device, dtype=L.dtype)
        return torch.linalg.solve(L + eye, L)               # (B,N,N)


class DPPElementarySymmetric(nn.Module):
    # e_k <- e_k + lambda e_{k-1}  DP over eigenvalues (k-DPP normaliser)
    def forward(self, eig):                         # eig (B,N)
        B, N = eig.shape
        e = torch.zeros(B, N + 1, device=eig.device, dtype=eig.dtype)
        e[:, 0] = 1.0
        for i in range(N):
            lam = eig[:, i]
            for k in range(min(i + 1, N), 0, -1):
                e[:, k] = e[:, k] + lam * e[:, k - 1]
        return e                                            # (B,N+1)


# --- input generators (random CUDA float32 event sequences / point sets) ------

def _sorted_times(B, L, device, seed, scale=10.0):
    g = torch.Generator(device=device).manual_seed(seed)
    gaps = torch.rand((B, L), generator=g, device=device, dtype=torch.float32) + 1e-3
    return torch.cumsum(gaps, dim=1) * (scale / (L + 1))


def _spd(B, N, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    A = torch.randn((B, N, N), generator=g, device=device, dtype=torch.float32)
    return torch.matmul(A, A.transpose(-1, -2)) / N


def hawkes_intensity_inputs(device="cuda", seed=0, B=2048, L=64, Q=64):
    return [_sorted_times(B, L, device, seed), _sorted_times(B, Q, device, seed + 1)]


def hawkes_loglik_inputs(device="cuda", seed=0, B=2048, L=64):
    return [_sorted_times(B, L, device, seed)]


def thinning_inputs(device="cuda", seed=0, B=1 << 14, K=64):
    g = torch.Generator(device=device).manual_seed(seed)
    lam = torch.rand((B, K), generator=g, device=device, dtype=torch.float32)
    u = torch.rand((B, K), generator=g, device=device, dtype=torch.float32)
    return [lam, u]


def kde_inputs(device="cuda", seed=0, B=2048, L=64, Q=64):
    return [_sorted_times(B, L, device, seed), _sorted_times(B, Q, device, seed + 1)]


def multivariate_inputs(device="cuda", seed=0, B=1024, L=48, Q=48, D=3):
    g = torch.Generator(device=device).manual_seed(seed)
    times = _sorted_times(B, L, device, seed)
    queries = _sorted_times(B, Q, device, seed + 1)
    marks = torch.randint(0, D, (B, L), generator=g, device=device)
    onehot = torch.nn.functional.one_hot(marks, D).to(torch.float32)
    return [times, onehot, queries]


def lgcp_inputs(device="cuda", seed=0, B=1 << 13, Q=256):
    g = torch.Generator(device=device).manual_seed(seed)
    return [torch.randn((B, Q), generator=g, device=device, dtype=torch.float32)]


def dpp_marginal_inputs(device="cuda", seed=0, B=512, N=48):
    return [_spd(B, N, device, seed)]


def elem_sym_inputs(device="cuda", seed=0, B=4096, N=48):
    g = torch.Generator(device=device).manual_seed(seed)
    return [torch.rand((B, N), generator=g, device=device, dtype=torch.float32)]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "hawkes_intensity":            (lambda: HawkesIntensity(),            hawkes_intensity_inputs),
    "hawkes_log_likelihood":       (lambda: HawkesLogLikelihood(),        hawkes_loglik_inputs),
    "poisson_thinning_acceptance": (lambda: PoissonThinningAcceptance(),  thinning_inputs),
    "kernel_intensity_estimate":   (lambda: KernelIntensityEstimate(),    kde_inputs),
    "multivariate_hawkes_intensity": (lambda: MultivariateHawkesIntensity(), multivariate_inputs),
    "log_gaussian_cox_intensity":  (lambda: LogGaussianCoxIntensity(),    lgcp_inputs),
    "dpp_marginal_kernel":         (lambda: DPPMarginalKernel(),          dpp_marginal_inputs),
    "dpp_elementary_symmetric":    (lambda: DPPElementarySymmetric(),     elem_sym_inputs),
}


if __name__ == "__main__":
    # CPU self-test: build each op, run its plain-torch forward on small CPU
    # inputs, and report the output shape (no CUDA / no external deps required).
    torch.manual_seed(0)
    for name, (make, gen) in TASKS.items():
        mod = make()
        inputs = gen(device="cpu", seed=0, B=8)
        out = mod(*inputs)
        ok = torch.isfinite(out).all().item()
        print(f"{name:32s} -> {tuple(out.shape)}  finite={ok}")
