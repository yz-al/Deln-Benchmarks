"""
KernelBench-style reference tasks for the descriptive-statistics operations.

Same contract as `tasks.py`: each task is a PyTorch reference (the *correctness +
speed oracle*, exactly like KernelBench — a candidate kernel must match this
output on random inputs and is scored by speedup over this torch-eager baseline).
`export_kernelbench.py` turns these into per-op KernelBench task files; the
self-contained evaluator in `evaluator.py` also consumes them directly.

Every op here is a single-forward-pass reduction / elementwise / matmul shape
that maps cleanly onto a single GPU kernel (or a small fixed pipeline) — the
right target for Wafer/Luminal generation. Iterative / multi-kernel statistical
algorithms are intentionally excluded and benchmarked separately in ../bench/.

`forward` is written in PLAIN, composed torch (no `torch.var_mean`, `torch.cov`,
`torch.corrcoef`, ... — those fused helpers are used only in the `__main__`
self-test as independent oracles).
"""
import torch
import torch.nn as nn

EPS = 1e-12


# --- one nn.Module per descriptive-statistics op (torch reference / oracle) ---

class MeanVariance(nn.Module):
    # per-row (mean, population-variance) over the last axis, via sums (not var_mean)
    def forward(self, x):                              # x: (B, D)
        n = x.shape[-1]
        s1 = x.sum(-1)                                 # sum x
        s2 = (x * x).sum(-1)                           # sum x^2
        mean = s1 / n
        var = s2 / n - mean * mean                     # E[x^2] - E[x]^2
        return torch.stack((mean, var), dim=-1)        # (B, 2)


class Covariance(nn.Module):
    # sample covariance matrix of columns:  Xc^T Xc / (n - 1),  Xc = X - colmean
    def forward(self, x):                              # x: (n, d) observations x features
        n = x.shape[0]
        xc = x - x.mean(0, keepdim=True)
        return (xc.t() @ xc) / (n - 1)                 # (d, d)


class Correlation(nn.Module):
    # Pearson correlation matrix = cov / (std_i std_j)
    def forward(self, x):                              # x: (n, d)
        n = x.shape[0]
        xc = x - x.mean(0, keepdim=True)
        cov = (xc.t() @ xc) / (n - 1)                  # (d, d)
        std = cov.diagonal().clamp_min(EPS).sqrt()     # (d,)
        return cov / (std.unsqueeze(0) * std.unsqueeze(1))


class ZScore(nn.Module):
    # per-row z-score standardization: (x - mean) / std  (population std, via sums)
    def forward(self, x):                              # x: (B, D)
        n = x.shape[-1]
        mean = x.sum(-1, keepdim=True) / n
        var = (x * x).sum(-1, keepdim=True) / n - mean * mean
        return (x - mean) / (var + EPS).sqrt()         # (B, D)


class EmpiricalCDF(nn.Module):
    # empirical CDF of `data` evaluated at query points `q`: fraction of data <= q
    def forward(self, data, q):                        # data: (n,), q: (m,)
        le = (data.unsqueeze(0) <= q.unsqueeze(1)).to(data.dtype)   # (m, n)
        return le.mean(-1)                             # (m,)


class Histogram(nn.Module):
    # equal-width histogram over [0, 1): bucket values then bincount
    def __init__(self, bins=256):
        super().__init__(); self.bins = bins
    def forward(self, x):                              # x: (n,) in [0, 1)
        b = self.bins
        idx = (x * b).long().clamp_(0, b - 1)          # bucket index per value
        return torch.bincount(idx, minlength=b).to(x.dtype)   # (bins,)


class RankTransform(nn.Module):
    # dense rank of each element (0 = smallest) via argsort of argsort
    def forward(self, x):                              # x: (n,)
        return x.argsort().argsort()                   # (n,) long ranks


# --- input generators (random, CUDA float32 tensors) -------------------------

def matrix_inputs(device="cuda", seed=0, B=4096, D=512):
    g = torch.Generator(device=device).manual_seed(seed)
    return [torch.randn((B, D), generator=g, device=device, dtype=torch.float32)]


def cdf_inputs(device="cuda", seed=0, N=1 << 20, M=1024):
    g = torch.Generator(device=device).manual_seed(seed)
    data = torch.randn((N,), generator=g, device=device, dtype=torch.float32)
    q = torch.randn((M,), generator=g, device=device, dtype=torch.float32)
    return [data, q]


def unit_inputs(device="cuda", seed=0, N=1 << 20):
    # values in [0, 1) for the equal-width histogram
    g = torch.Generator(device=device).manual_seed(seed)
    return [torch.rand((N,), generator=g, device=device, dtype=torch.float32)]


def vector_inputs(device="cuda", seed=0, N=1 << 20):
    g = torch.Generator(device=device).manual_seed(seed)
    return [torch.randn((N,), generator=g, device=device, dtype=torch.float32)]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "mean_variance":  (lambda: MeanVariance(),   matrix_inputs),
    "covariance":     (lambda: Covariance(),     matrix_inputs),
    "correlation":    (lambda: Correlation(),    matrix_inputs),
    "zscore":         (lambda: ZScore(),         matrix_inputs),
    "empirical_cdf":  (lambda: EmpiricalCDF(),   cdf_inputs),
    "histogram":      (lambda: Histogram(256),   unit_inputs),
    "rank_transform": (lambda: RankTransform(),  vector_inputs),
}


# --- CPU self-test vs torch built-in oracles ---------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    ok = True

    def check(name, a, b, atol=1e-4, rtol=1e-4):
        global ok
        good = torch.allclose(a, b, atol=atol, rtol=rtol)
        ok = ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}")

    # mean + variance  vs  torch.mean / torch.var(unbiased=False)
    x = torch.randn(64, 32, dtype=torch.float64)
    mv = MeanVariance()(x)
    check("mean_variance.mean", mv[:, 0], x.mean(-1))
    check("mean_variance.var", mv[:, 1], x.var(-1, unbiased=False))

    # covariance  vs  torch.cov  (torch.cov takes variables-in-rows -> transpose)
    X = torch.randn(200, 16, dtype=torch.float64)
    check("covariance", Covariance()(X), torch.cov(X.t()))

    # correlation  vs  torch.corrcoef
    check("correlation", Correlation()(X), torch.corrcoef(X.t()))

    # z-score  vs  explicit (x - mean) / std(unbiased=False)
    z = ZScore()(x)
    ref = (x - x.mean(-1, keepdim=True)) / x.std(-1, unbiased=False, keepdim=True)
    check("zscore", z, ref)

    # empirical CDF  vs  independent searchsorted-based oracle
    data = torch.randn(5000, dtype=torch.float64)
    q = torch.randn(97, dtype=torch.float64)
    cdf = EmpiricalCDF()(data, q)
    sorted_data = data.sort().values
    ref_cdf = torch.searchsorted(sorted_data, q, right=True).to(torch.float64) / data.numel()
    check("empirical_cdf", cdf, ref_cdf)

    # histogram  vs  torch.histc
    xu = torch.rand(10000, dtype=torch.float64)
    bins = 32
    hist = Histogram(bins)(xu)
    check("histogram", hist, torch.histc(xu, bins=bins, min=0.0, max=1.0))

    # rank transform  vs  sort-reconstruction property: sorted[rank[i]] == x[i]
    xv = torch.randn(1000, dtype=torch.float64)
    ranks = RankTransform()(xv)
    check("rank_transform", xv.sort().values[ranks], xv)

    print("ALL PASS" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)
