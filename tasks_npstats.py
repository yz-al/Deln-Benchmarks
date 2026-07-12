"""
KernelBench-style reference tasks for nonparametric-statistics operations
(Tier A: bio + quant, "CPU-only -> GPU").

Same contract as `tasks_stats.py`: each task is a PyTorch reference (the
*correctness + speed oracle*, exactly like KernelBench -- a candidate kernel must
match this output on random inputs and is scored by speedup over this
torch-eager baseline). `export_kernelbench.py` turns these into per-op
KernelBench task files; the self-contained evaluator in `evaluator.py` also
consumes them directly.

These are the classic nonparametric-statistics workhorses that today live in
CPU-only SciPy / statsmodels code paths and are prime candidates for a "CPU-only
-> GPU" port: bootstrap resampling, Gaussian kernel density estimation, the
energy distance, and the RBF maximum-mean-discrepancy. Each op is a single
forward pass of plain, composed torch that maps onto a small fixed GPU pipeline.

Two invariants make these safe as KernelBench oracles:

  * every `forward` returns EXACTLY ONE tensor, and
  * every `forward` is DETERMINISTIC given its inputs -- all randomness comes
    from the input tensors. In particular the bootstrap resample INDICES are an
    input tensor (`idx`), never sampled inside `forward`, so a candidate kernel
    and this oracle see identical resamples.

`forward` is written in PLAIN, composed torch. The fused SciPy / NumPy helpers
(`scipy.spatial.distance.cdist`, `numpy.take_along_axis`, ...) are used only in
the `__main__` self-test as INDEPENDENT oracles.
"""
import torch
import torch.nn as nn

EPS = 1e-12


# --- one nn.Module per nonparametric-statistics op (torch reference / oracle) --

class BootstrapMean(nn.Module):
    # per-replicate resampled means. The resample indices `idx` are an INPUT
    # tensor (not sampled here) so the op is fully deterministic given inputs.
    def forward(self, data, idx):                      # data: (B, N), idx: (B, R, N) int64
        # gather data along the N axis for every replicate -> (B, R, N)
        gathered = torch.gather(data.unsqueeze(1).expand(-1, idx.shape[1], -1), 2, idx)
        return gathered.mean(-1)                       # (B, R) per-replicate means


class KDEGaussian(nn.Module):
    # Gaussian kernel density estimate of `data` evaluated at `query`, fixed
    # bandwidth h. dens[b,j] = 1/(N h sqrt(2pi)) sum_i exp(-0.5 ((q-x)/h)^2)
    def __init__(self, bandwidth=0.2):
        super().__init__(); self.h = bandwidth
    def forward(self, data, query):                    # data: (B, N), query: (B, M)
        h = self.h
        n = data.shape[-1]
        diff = query.unsqueeze(-1) - data.unsqueeze(1)  # (B, M, N)
        w = torch.exp(-0.5 * (diff / h) ** 2)           # (B, M, N)
        norm = 1.0 / (n * h * (2.0 * torch.pi) ** 0.5)
        return w.sum(-1) * norm                         # (B, M)


class EnergyDistance(nn.Module):
    # E = 2 mean_ij||x_i - y_j|| - mean_ij||x_i - x_j|| - mean_ij||y_i - y_j||
    def forward(self, X, Y):                           # X: (B, N, d), Y: (B, M, d)
        dxy = torch.cdist(X, Y)                         # (B, N, M) Euclidean
        dxx = torch.cdist(X, X)                         # (B, N, N)
        dyy = torch.cdist(Y, Y)                         # (B, M, M)
        return 2.0 * dxy.mean((-2, -1)) - dxx.mean((-2, -1)) - dyy.mean((-2, -1))  # (B,)


class MMDRBF(nn.Module):
    # biased V-statistic RBF MMD^2:
    #   mean k(X,X) + mean k(Y,Y) - 2 mean k(X,Y),  k(a,b) = exp(-gamma ||a-b||^2)
    def __init__(self, gamma=1.0):
        super().__init__(); self.gamma = gamma
    def forward(self, X, Y):                           # X: (B, N, d), Y: (B, M, d)
        g = self.gamma
        kxx = torch.exp(-g * torch.cdist(X, X) ** 2)   # (B, N, N)
        kyy = torch.exp(-g * torch.cdist(Y, Y) ** 2)   # (B, M, M)
        kxy = torch.exp(-g * torch.cdist(X, Y) ** 2)   # (B, N, M)
        return kxx.mean((-2, -1)) + kyy.mean((-2, -1)) - 2.0 * kxy.mean((-2, -1))  # (B,)


# --- input generators (random, CUDA float32 / int64 tensors) ------------------

def bootstrap_inputs(device="cuda", seed=0, B=8, N=512, R=256):
    g = torch.Generator(device=device).manual_seed(seed)
    data = torch.randn((B, N), generator=g, device=device, dtype=torch.float32)
    # resample indices in [0, N) -- the source of bootstrap randomness, as INPUT
    idx = torch.randint(0, N, (B, R, N), generator=g, device=device, dtype=torch.int64)
    return [data, idx]


def kde_inputs(device="cuda", seed=0, B=8, N=1024, M=512):
    g = torch.Generator(device=device).manual_seed(seed)
    data = torch.randn((B, N), generator=g, device=device, dtype=torch.float32)
    query = torch.randn((B, M), generator=g, device=device, dtype=torch.float32)
    return [data, query]


def pointcloud_inputs(device="cuda", seed=0, B=8, N=512, M=512, d=3):
    g = torch.Generator(device=device).manual_seed(seed)
    X = torch.randn((B, N, d), generator=g, device=device, dtype=torch.float32)
    Y = torch.randn((B, M, d), generator=g, device=device, dtype=torch.float32) + 0.5
    return [X, Y]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "bootstrap_mean":  (lambda: BootstrapMean(),   bootstrap_inputs),
    "kde_gaussian":    (lambda: KDEGaussian(0.2),  kde_inputs),
    "energy_distance": (lambda: EnergyDistance(),  pointcloud_inputs),
    "mmd_rbf":         (lambda: MMDRBF(1.0),       pointcloud_inputs),
}


# --- CPU self-test vs independent numpy/scipy oracles -------------------------
if __name__ == "__main__":
    import numpy as np
    from scipy.spatial.distance import cdist

    torch.manual_seed(0)
    ok = True

    def check(name, a, b, atol=1e-6, rtol=1e-6):
        global ok
        a = torch.as_tensor(a, dtype=torch.float64)
        b = torch.as_tensor(b, dtype=torch.float64)
        good = bool(torch.allclose(a, b, atol=atol, rtol=rtol))
        ok = ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}")

    # bootstrap_mean vs numpy take_along_axis + mean
    B, N, R = 4, 64, 32
    data = torch.randn(B, N, dtype=torch.float64)
    idx = torch.randint(0, N, (B, R, N), dtype=torch.int64)
    bm = BootstrapMean()(data, idx)
    dnp, inp = data.numpy(), idx.numpy()
    ref_bm = np.take_along_axis(dnp[:, None, :], inp, axis=2).mean(axis=2)  # (B, R)
    check("bootstrap_mean", bm, ref_bm)

    # kde_gaussian vs brute numpy reimplementation of the SAME fixed-h formula
    h = 0.2
    Bk, Nk, Mk = 3, 50, 20
    kdata = torch.randn(Bk, Nk, dtype=torch.float64)
    kquery = torch.randn(Bk, Mk, dtype=torch.float64)
    kde = KDEGaussian(h)(kdata, kquery)
    kd, kq = kdata.numpy(), kquery.numpy()
    ref_kde = np.empty((Bk, Mk))
    for b in range(Bk):
        for j in range(Mk):
            w = np.exp(-0.5 * ((kq[b, j] - kd[b]) / h) ** 2)
            ref_kde[b, j] = w.sum() / (Nk * h * np.sqrt(2.0 * np.pi))
    check("kde_gaussian", kde, ref_kde)

    # energy_distance vs scipy cdist brute per batch
    Be, Ne, Me, de = 3, 40, 35, 4
    X = torch.randn(Be, Ne, de, dtype=torch.float64)
    Y = torch.randn(Be, Me, de, dtype=torch.float64) + 0.5
    ed = EnergyDistance()(X, Y)
    Xn, Yn = X.numpy(), Y.numpy()
    ref_ed = np.empty(Be)
    for b in range(Be):
        dxy = cdist(Xn[b], Yn[b])
        dxx = cdist(Xn[b], Xn[b])
        dyy = cdist(Yn[b], Yn[b])
        ref_ed[b] = 2.0 * dxy.mean() - dxx.mean() - dyy.mean()
    check("energy_distance", ed, ref_ed)

    # mmd_rbf vs brute numpy
    gamma = 1.0
    Bm, Nm, Mm, dm = 3, 40, 35, 4
    Xm = torch.randn(Bm, Nm, dm, dtype=torch.float64)
    Ym = torch.randn(Bm, Mm, dm, dtype=torch.float64) + 0.5
    mmd = MMDRBF(gamma)(Xm, Ym)
    Xmn, Ymn = Xm.numpy(), Ym.numpy()
    ref_mmd = np.empty(Bm)
    for b in range(Bm):
        kxx = np.exp(-gamma * cdist(Xmn[b], Xmn[b]) ** 2)
        kyy = np.exp(-gamma * cdist(Ymn[b], Ymn[b]) ** 2)
        kxy = np.exp(-gamma * cdist(Xmn[b], Ymn[b]) ** 2)
        ref_mmd[b] = kxx.mean() + kyy.mean() - 2.0 * kxy.mean()
    check("mmd_rbf", mmd, ref_mmd)

    print("ALL PASS" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)
