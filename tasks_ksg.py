"""
KernelBench-style reference tasks for continuous / kNN information-theory
estimators.  Tier A flagship suite ("bio + quant"): the estimators below are the
CPU-only bottleneck in genomics, neuroscience and quantitative-finance pipelines
(mutual information, differential entropy, sample / permutation entropy, distance
correlation, HSIC) and the whole point of this tier is to take them "CPU-only ->
GPU".

Same contract as `tasks_stats.py`: each task is a PyTorch reference (the
*correctness + speed oracle*, exactly like KernelBench -- a candidate kernel must
match this output on random inputs and is scored by speedup over this torch-eager
baseline).  `export_kernelbench.py` turns these into per-op KernelBench task
files; the self-contained evaluator in `evaluator.py` also consumes them
directly.

Design rules (so a generated CUDA kernel can reproduce the output byte-for-byte):
  * every `forward` returns EXACTLY ONE tensor;
  * every `forward` is deterministic given its inputs -- ALL randomness lives in
    the input tensors, never inside the op;
  * `forward` is written in PLAIN, composed torch (torch.cdist, torch.topk,
    torch.special.digamma, torch.log, ... only) -- the independent oracles
    (scipy / brute-force numpy) live exclusively in the `__main__` self-test;
  * estimator hyper-parameters (k, m, r-factor, gamma) are constructor args with
    fixed defaults that any candidate kernel must reproduce.

Every op is batched over a leading dim `B` of independent datasets and returns a
single scalar per dataset -> shape `(B,)`.  O(N^2) working dims are kept <= 1024
so each op compiles/fits comfortably on one A100.
"""
import math
import torch
import torch.nn as nn

EPS = 1e-12


# --- small metric helpers (plain torch) --------------------------------------

def _pdist_inf(v):
    # batched pairwise Chebyshev (L-inf) distance:  (B, M, d) -> (B, M, M)
    return (v.unsqueeze(-2) - v.unsqueeze(-3)).abs().amax(-1)


def _double_center(a):
    # double-centering of a (B, N, N) distance matrix: a - rowmean - colmean + grandmean
    rm = a.mean(-1, keepdim=True)
    cm = a.mean(-2, keepdim=True)
    gm = a.mean(dim=(-1, -2), keepdim=True)
    return a - rm - cm + gm


# --- one nn.Module per continuous / kNN information-theory op -----------------

class KSGMutualInformation(nn.Module):
    # Kraskov-Stoegbauer-Grassberger MI estimator (algorithm 1), max/L-inf metric.
    #   eps_i = L-inf distance to the k-th NN of point i in the joint space [x,y]
    #   nx_i  = #{ j != i : ||x_i - x_j||_inf < eps_i },  ny_i similarly in y-space
    #   I     = psi(k) + psi(N) - mean_i( psi(nx_i+1) + psi(ny_i+1) )
    def __init__(self, k=3):
        super().__init__(); self.k = k

    def forward(self, x, y):                          # x: (B,N,dx), y: (B,N,dy)
        k = self.k
        N = x.shape[1]
        eye = torch.eye(N, device=x.device, dtype=torch.bool)
        z = torch.cat((x, y), dim=-1)                 # joint space
        dz = _pdist_inf(z).masked_fill(eye, float("inf"))
        eps = dz.topk(k, dim=-1, largest=False).values[..., -1]        # (B,N) k-th NN dist
        dx = _pdist_inf(x).masked_fill(eye, float("inf"))
        dy = _pdist_inf(y).masked_fill(eye, float("inf"))
        nx = (dx < eps.unsqueeze(-1)).sum(-1).to(x.dtype)              # (B,N)
        ny = (dy < eps.unsqueeze(-1)).sum(-1).to(x.dtype)
        dig = torch.special.digamma
        kf = torch.tensor(float(k), dtype=x.dtype, device=x.device)
        nf = torch.tensor(float(N), dtype=x.dtype, device=x.device)
        mi = dig(kf) + dig(nf) - (dig(nx + 1.0) + dig(ny + 1.0)).mean(-1)
        return mi                                     # (B,)


class KNNDifferentialEntropy(nn.Module):
    # Kozachenko-Leonenko differential-entropy estimator (Euclidean metric):
    #   rho_i = distance to the k-th NN of point i
    #   H = -psi(k) + psi(N) + log(c_d) + (d/N) sum_i log(rho_i)
    #   c_d = pi^(d/2) / Gamma(d/2 + 1)   (volume of the unit d-ball)
    def __init__(self, k=3):
        super().__init__(); self.k = k

    def forward(self, x):                             # x: (B,N,d)
        k = self.k
        N, d = x.shape[1], x.shape[2]
        eye = torch.eye(N, device=x.device, dtype=torch.bool)
        dist = torch.cdist(x, x, p=2).masked_fill(eye, float("inf"))
        rho = dist.topk(k, dim=-1, largest=False).values[..., -1]      # (B,N)
        dig = torch.special.digamma
        df = float(d)
        log_cd = (df / 2.0) * math.log(math.pi) \
            - torch.lgamma(torch.tensor(df / 2.0 + 1.0, dtype=x.dtype, device=x.device))
        kf = torch.tensor(float(k), dtype=x.dtype, device=x.device)
        nf = torch.tensor(float(N), dtype=x.dtype, device=x.device)
        h = -dig(kf) + dig(nf) + log_cd + (df / N) * torch.log(rho).sum(-1)
        return h                                      # (B,)


class SampleEntropy(nn.Module):
    # Sample entropy of a 1-D series (m=2, r = r_factor * std, Chebyshev metric):
    #   A  = #pairs i<j whose length-(m+1) templates are within r
    #   Bc = #pairs i<j whose length-m     templates are within r
    #   SampEn = -log(A / Bc)
    def __init__(self, m=2, r_factor=0.2):
        super().__init__(); self.m = m; self.r_factor = r_factor

    def forward(self, x):                             # x: (B,N)
        m = self.m
        B, N = x.shape
        mean = x.mean(-1, keepdim=True)
        std = ((x - mean) ** 2).mean(-1).sqrt()       # population std (B,)
        r = (self.r_factor * std).view(B, 1, 1)
        M = N - m                                      # #templates shared by both lengths
        vm = x.unfold(-1, m, 1)[:, :M, :]              # (B,M,m)
        vm1 = x.unfold(-1, m + 1, 1)[:, :M, :]         # (B,M,m+1)
        iu = torch.triu(torch.ones(M, M, device=x.device, dtype=torch.bool), diagonal=1)
        bc = ((_pdist_inf(vm) < r) & iu).sum(dim=(-1, -2)).to(x.dtype)
        a = ((_pdist_inf(vm1) < r) & iu).sum(dim=(-1, -2)).to(x.dtype)
        return -torch.log(a.clamp_min(EPS) / bc.clamp_min(EPS))         # (B,)


class PermutationEntropy(nn.Module):
    # Permutation entropy of a 1-D series (order m=3, delay=1), Shannon entropy in nats.
    # Each length-m window is mapped to its ordinal pattern (Lehmer code of the
    # argsort permutation, an index in [0, m!)); entropy of the pattern histogram.
    def __init__(self, m=3, delay=1):
        super().__init__(); self.m = m; self.delay = delay

    def forward(self, x):                             # x: (B,N)
        m, d = self.m, self.delay
        B, N = x.shape
        W = N - (m - 1) * d                            # #windows
        idx = torch.arange(W, device=x.device).unsqueeze(1) \
            + torch.arange(m, device=x.device).unsqueeze(0) * d        # (W,m)
        win = x[:, idx]                                # (B,W,m)
        perm = win.argsort(dim=-1)                     # (B,W,m) sorting permutation
        # Lehmer code: c_i = #{ j>i : perm[j] < perm[i] }
        smaller = perm.unsqueeze(-2) < perm.unsqueeze(-1)             # [...,i,j] = perm[j]<perm[i]
        jgt = torch.triu(torch.ones(m, m, device=x.device, dtype=torch.bool), diagonal=1)
        c = (smaller & jgt).sum(-1)                    # (B,W,m)
        fact = torch.tensor([math.factorial(m - 1 - i) for i in range(m)],
                            device=x.device, dtype=torch.long)
        code = (c * fact).sum(-1)                       # (B,W) pattern id in [0, m!)
        nfact = math.factorial(m)
        counts = torch.zeros(B, nfact, device=x.device, dtype=x.dtype)
        counts.scatter_add_(1, code, torch.ones_like(code, dtype=x.dtype))
        p = counts / W
        ent = -(p * torch.log(p.clamp_min(EPS))).sum(-1)              # 0*log(EPS) contributes ~0
        return ent                                     # (B,)


class DistanceCorrelation(nn.Module):
    # Szekely-Rizzo distance correlation between two 1-D samples:
    #   A = double_center(|x_i-x_j|),  B = double_center(|y_i-y_j|)
    #   dCov2 = mean(A*B),  dVarX = mean(A*A),  dVarY = mean(B*B)
    #   dCor  = sqrt( dCov2 / sqrt(dVarX*dVarY) )
    def forward(self, x, y):                           # x: (B,N), y: (B,N)
        a = (x.unsqueeze(-1) - x.unsqueeze(-2)).abs()  # (B,N,N)
        b = (y.unsqueeze(-1) - y.unsqueeze(-2)).abs()
        ac = _double_center(a)
        bc = _double_center(b)
        dcov2 = (ac * bc).mean(dim=(-1, -2))
        dvarx = (ac * ac).mean(dim=(-1, -2))
        dvary = (bc * bc).mean(dim=(-1, -2))
        denom = (dvarx * dvary).clamp_min(EPS).sqrt()
        return (dcov2 / denom).clamp_min(0.0).sqrt()   # (B,)


class HSIC(nn.Module):
    # Hilbert-Schmidt Independence Criterion with RBF kernels (gamma=1.0):
    #   K_ij = exp(-gamma ||x_i-x_j||^2),  L_ij = exp(-gamma ||y_i-y_j||^2)
    #   Hc = I - 1/N,   HSIC = trace(K Hc L Hc) / (N-1)^2
    def __init__(self, gamma=1.0):
        super().__init__(); self.gamma = gamma

    def forward(self, x, y):                           # x: (B,N,dx), y: (B,N,dy)
        N = x.shape[1]
        k = torch.exp(-self.gamma * torch.cdist(x, x, p=2) ** 2)      # (B,N,N)
        l = torch.exp(-self.gamma * torch.cdist(y, y, p=2) ** 2)
        hc = torch.eye(N, device=x.device, dtype=x.dtype) - 1.0 / N   # (N,N)
        m = (k @ hc) @ (l @ hc)                          # K Hc L Hc, batched
        tr = m.diagonal(dim1=-2, dim2=-1).sum(-1)
        return tr / (N - 1) ** 2                        # (B,)


# --- input generators (random, CUDA float32 tensors) -------------------------

def joint_inputs(device="cuda", seed=0, B=8, N=256, dx=2, dy=2):
    # two coupled point clouds for MI / HSIC (N kept <= 1024 for the N^2 metric)
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((B, N, dx), generator=g, device=device, dtype=torch.float32)
    e = torch.randn((B, N, dy), generator=g, device=device, dtype=torch.float32)
    # y depends on x through a fixed random projection W: (dx -> dy), so the
    # coupling is well-defined for ANY dx, dy (the old `x[..., :dy]` slice assumed
    # dy <= dx and shape-crashed when the battery perturbed dy above dx).
    W = torch.randn((dx, dy), generator=g, device=device, dtype=torch.float32) / (dx ** 0.5)
    y = x @ W + 0.5 * e                                # dependence, valid for all dx,dy
    return [x, y]


def cloud_inputs(device="cuda", seed=0, B=8, N=256, d=3):
    # single point cloud for kNN differential entropy
    g = torch.Generator(device=device).manual_seed(seed)
    return [torch.randn((B, N, d), generator=g, device=device, dtype=torch.float32)]


def series_inputs(device="cuda", seed=0, B=8, N=512):
    # 1-D series for sample / permutation entropy
    g = torch.Generator(device=device).manual_seed(seed)
    return [torch.randn((B, N), generator=g, device=device, dtype=torch.float32)]


def pair_series_inputs(device="cuda", seed=0, B=8, N=512):
    # two coupled 1-D series for distance correlation
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((B, N), generator=g, device=device, dtype=torch.float32)
    y = x + 0.5 * torch.randn((B, N), generator=g, device=device, dtype=torch.float32)
    return [x, y]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "ksg_mutual_information":   (lambda: KSGMutualInformation(3), joint_inputs),
    "knn_differential_entropy": (lambda: KNNDifferentialEntropy(3), cloud_inputs),
    "sample_entropy":           (lambda: SampleEntropy(2, 0.2),  series_inputs),
    "permutation_entropy":      (lambda: PermutationEntropy(3, 1), series_inputs),
    "distance_correlation":     (lambda: DistanceCorrelation(),  pair_series_inputs),
    "hsic":                     (lambda: HSIC(1.0),              joint_inputs),
}


# --- CPU self-test vs independent (scipy / brute-force numpy) oracles ---------
if __name__ == "__main__":
    import numpy as np
    from scipy.spatial.distance import cdist as np_cdist
    from scipy.special import digamma as np_digamma, gammaln as np_gammaln

    torch.manual_seed(0)
    ok = True

    def check(name, a, b, atol=1e-4, rtol=1e-4):
        global ok
        a = a.detach().cpu().to(torch.float64)
        b = torch.as_tensor(b, dtype=torch.float64)
        good = torch.allclose(a, b, atol=atol, rtol=rtol)
        ok = ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}")

    def randn(*shape, seed):
        return torch.randn(*shape, generator=torch.Generator().manual_seed(seed),
                            dtype=torch.float64)

    # ---- KSG mutual information: brute-force scipy chebyshev + sort ----------
    def ksg_oracle(X, Y, k=3):
        N = X.shape[0]
        Z = np.concatenate([X, Y], axis=1)
        Dz = np_cdist(Z, Z, metric="chebyshev"); np.fill_diagonal(Dz, np.inf)
        Dx = np_cdist(X, X, metric="chebyshev"); np.fill_diagonal(Dx, np.inf)
        Dy = np_cdist(Y, Y, metric="chebyshev"); np.fill_diagonal(Dy, np.inf)
        eps = np.sort(Dz, axis=1)[:, k - 1]
        nx = (Dx < eps[:, None]).sum(1)
        ny = (Dy < eps[:, None]).sum(1)
        return np_digamma(k) + np_digamma(N) - np.mean(np_digamma(nx + 1) + np_digamma(ny + 1))

    B, N, dx, dy = 4, 200, 2, 2
    Xt = randn(B, N, dx, seed=1)
    Yt = Xt[..., :dy] + 0.5 * randn(B, N, dy, seed=2)
    out = KSGMutualInformation(3)(Xt, Yt)
    ref = [ksg_oracle(Xt[b].numpy(), Yt[b].numpy(), 3) for b in range(B)]
    check("ksg_mutual_information", out, ref)

    # ---- kNN differential entropy: brute-force scipy euclidean + sort -------
    def kl_oracle(X, k=3):
        N, d = X.shape
        D = np_cdist(X, X); np.fill_diagonal(D, np.inf)
        rho = np.sort(D, axis=1)[:, k - 1]
        log_cd = (d / 2) * np.log(np.pi) - np_gammaln(d / 2 + 1)
        return -np_digamma(k) + np_digamma(N) + log_cd + (d / N) * np.sum(np.log(rho))

    Xt = randn(B, N, 3, seed=3)
    out = KNNDifferentialEntropy(3)(Xt)
    ref = [kl_oracle(Xt[b].numpy(), 3) for b in range(B)]
    check("knn_differential_entropy", out, ref)

    # ---- sample entropy: brute-force double loop ----------------------------
    def sampen_oracle(x, m=2, r_factor=0.2):
        n = len(x); r = r_factor * x.std()             # ddof=0
        M = n - m
        def count(L):
            c = 0
            for i in range(M):
                vi = x[i:i + L]
                for j in range(i + 1, M):
                    if np.max(np.abs(vi - x[j:j + L])) < r:
                        c += 1
            return c
        return -np.log(count(m + 1) / count(m))

    xs = randn(6, 240, seed=4)
    out = SampleEntropy(2, 0.2)(xs)
    ref = [sampen_oracle(xs[b].numpy(), 2, 0.2) for b in range(xs.shape[0])]
    check("sample_entropy", out, ref)

    # ---- permutation entropy: group by argsort pattern (encoding-independent) --
    def perment_oracle(x, m=3, delay=1):
        from collections import Counter
        n = len(x); W = n - (m - 1) * delay
        cnt = Counter()
        for i in range(W):
            w = x[[i + t * delay for t in range(m)]]
            cnt[tuple(np.argsort(w))] += 1
        p = np.array(list(cnt.values()), dtype=np.float64) / W
        return -np.sum(p * np.log(p))

    xs = randn(6, 300, seed=5)
    out = PermutationEntropy(3, 1)(xs)
    ref = [perment_oracle(xs[b].numpy(), 3, 1) for b in range(xs.shape[0])]
    check("permutation_entropy", out, ref)

    # ---- distance correlation: brute-force numpy double-centering -----------
    def dcor_oracle(x, y):
        a = np.abs(x[:, None] - x[None, :])
        b = np.abs(y[:, None] - y[None, :])
        A = a - a.mean(1, keepdims=True) - a.mean(0, keepdims=True) + a.mean()
        Bm = b - b.mean(1, keepdims=True) - b.mean(0, keepdims=True) + b.mean()
        dcov2 = (A * Bm).mean()
        return np.sqrt(dcov2 / np.sqrt((A * A).mean() * (Bm * Bm).mean()))

    xs = randn(6, 120, seed=6)
    ys = xs + 0.5 * randn(6, 120, seed=7)
    out = DistanceCorrelation()(xs, ys)
    ref = [dcor_oracle(xs[b].numpy(), ys[b].numpy()) for b in range(xs.shape[0])]
    check("distance_correlation", out, ref)

    # ---- HSIC: brute-force numpy RBF + centering ----------------------------
    def hsic_oracle(X, Y, gamma=1.0):
        n = X.shape[0]
        K = np.exp(-gamma * np_cdist(X, X) ** 2)
        L = np.exp(-gamma * np_cdist(Y, Y) ** 2)
        H = np.eye(n) - 1.0 / n
        return np.trace(K @ H @ L @ H) / (n - 1) ** 2

    B, N = 4, 100
    Xt = randn(B, N, 2, seed=8)
    Yt = Xt + 0.5 * randn(B, N, 2, seed=9)
    out = HSIC(1.0)(Xt, Yt)
    ref = [hsic_oracle(Xt[b].numpy(), Yt[b].numpy(), 1.0) for b in range(B)]
    check("hsic", out, ref)

    print("ALL PASS" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)
