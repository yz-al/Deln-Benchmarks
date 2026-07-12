"""
KernelBench-style reference tasks for topological-data-analysis (TDA)
vectorization ops.

Same contract as `tasks_stats.py`: each task is a PyTorch reference (the
*correctness + speed oracle*, exactly like KernelBench -- a candidate kernel must
match this output on random inputs and is scored by speedup over this
torch-eager baseline). `export_kernelbench.py` turns these into per-op
KernelBench task files; the self-contained evaluator in `evaluator.py` also
consumes them directly.

These are the *vectorization* stage of a TDA pipeline -- turning a persistence
diagram / a set of persistence intervals / a point cloud into a fixed-size
feature tensor that downstream ML models consume. Two application tiers are
covered:

  * Tier A (bio): protein / genomics structure analysis -- Vietoris-Rips
    pairwise distances of a 3-D point cloud is the filtration input, and
    persistence images / landscapes turn the resulting diagrams into
    vector features for structure classification.
  * Tier B (quant): market crash-detection ML features -- Betti curves and
    persistence landscapes of sliding-window correlation-network filtrations
    become the input features to a crash classifier.

Every op here is a single-forward-pass shape (elementwise / reduction / matmul)
that maps cleanly onto a single GPU kernel (or a small fixed pipeline) -- the
right target for Wafer/Luminal generation. Iterative diagram-*computation*
(the boundary-matrix reduction itself) is intentionally excluded; only the
vectorization stage lives here.

Diagram convention: a batch of B diagrams, each with P points, represented as a
fixed-size padded tensor `dgm:(B, P, 2)` where column 0 = birth and column 1 =
persistence (= death - birth) >= 0. Padded / empty points carry persistence 0
and contribute ~nothing. Interval ops instead take `intervals:(B, P, 2)` as
(birth, death) with death >= birth.

`forward` is written in PLAIN, composed torch. Independent numpy / scipy
brute-force oracles are used only in the `__main__` self-test.
"""
import torch
import torch.nn as nn


# --- one nn.Module per TDA-vectorization op (torch reference / oracle) --------

class PersistenceImage(nn.Module):
    # persistence image: a gaussian-smoothed, persistence-weighted 2-D histogram
    # of a (birth, persistence) diagram over a fixed HxW grid.
    def __init__(self, H=32, W=32, bmax=1.0, pmax=1.0, sigma=0.05):
        super().__init__()
        self.H = H; self.W = W
        self.bmax = bmax; self.pmax = pmax
        self.sigma = sigma

    def forward(self, dgm):                             # dgm: (B, P, 2)=(birth, pers)
        B = dgm.shape[0]
        H, W = self.H, self.W
        birth = dgm[..., 0]                             # (B, P)
        pers = dgm[..., 1]                              # (B, P)
        # pixel-center coordinates along each axis
        gx = (torch.arange(W, device=dgm.device, dtype=dgm.dtype) + 0.5) * self.bmax / W
        gy = (torch.arange(H, device=dgm.device, dtype=dgm.dtype) + 0.5) * self.pmax / H
        dx = gx.view(1, 1, W, 1) - birth.view(B, 1, 1, -1)     # (B, 1, W, P)
        dy = gy.view(1, H, 1, 1) - pers.view(B, 1, 1, -1)      # (B, H, 1, P)
        g = torch.exp(-(dx * dx + dy * dy) / (2 * self.sigma * self.sigma))  # (B,H,W,P)
        return (g * pers.view(B, 1, 1, -1)).sum(-1)    # (B, H, W)


class BettiCurve(nn.Module):
    # Betti-0 curve: number of intervals alive at each threshold,
    # betti[b, k] = sum_p 1[ birth_p <= t_k < death_p ].
    def forward(self, intervals, t):                   # intervals: (B,P,2), t: (T,)
        birth = intervals[..., 0]                       # (B, P)
        death = intervals[..., 1]                       # (B, P)
        alive = (birth.unsqueeze(-1) <= t) & (t < death.unsqueeze(-1))  # (B, P, T)
        return alive.to(intervals.dtype).sum(1)        # (B, T)


class VietorisRipsDistances(nn.Module):
    # Vietoris-Rips filtration input: full pairwise Euclidean distance matrix
    # of a batch of point clouds (||a-b||^2 = |a|^2 + |b|^2 - 2 a.b form).
    def forward(self, points):                         # points: (B, N, d)
        diff = points.unsqueeze(2) - points.unsqueeze(1)   # (B, N, N, d)
        return (diff * diff).sum(-1).clamp_min(0).sqrt()   # (B, N, N)


class PersistenceLandscape(nn.Module):
    # persistence landscape: at each threshold t, the sorted-descending tent
    # values of all intervals, keeping the top-K layers.  tent for interval p:
    # lam_p(t) = max(0, min(t - birth_p, death_p - t)).
    def __init__(self, K=5):
        super().__init__()
        self.K = K

    def forward(self, intervals, t):                   # intervals: (B,P,2), t: (T,)
        birth = intervals[..., 0]                       # (B, P)
        death = intervals[..., 1]                       # (B, P)
        tent = torch.minimum(t - birth.unsqueeze(-1),
                             death.unsqueeze(-1) - t).clamp_min(0)   # (B, P, T)
        sorted_tent, _ = tent.sort(dim=1, descending=True)           # (B, P, T)
        return sorted_tent[:, :self.K, :]              # (B, K, T)


# --- input generators (random, CUDA float32 tensors) -------------------------

def diagram_inputs(device="cuda", seed=0, B=16, P=32):
    # padded (birth, persistence) persistence diagram, both in [0, 1)
    g = torch.Generator(device=device).manual_seed(seed)
    birth = torch.rand((B, P), generator=g, device=device, dtype=torch.float32)
    pers = torch.rand((B, P), generator=g, device=device, dtype=torch.float32)
    return [torch.stack((birth, pers), dim=-1)]        # (B, P, 2)


def interval_inputs(device="cuda", seed=0, B=16, P=32, T=128):
    # persistence intervals (birth, death) with death >= birth, plus thresholds
    g = torch.Generator(device=device).manual_seed(seed)
    birth = torch.rand((B, P), generator=g, device=device, dtype=torch.float32)
    width = torch.rand((B, P), generator=g, device=device, dtype=torch.float32)
    intervals = torch.stack((birth, birth + width), dim=-1)          # (B, P, 2)
    t = torch.linspace(0.0, 2.0, T, device=device, dtype=torch.float32)  # (T,)
    return [intervals, t]


def points_inputs(device="cuda", seed=0, B=16, N=256, d=3):
    # batch of 3-D point clouds for the Vietoris-Rips distance step
    g = torch.Generator(device=device).manual_seed(seed)
    return [torch.randn((B, N, d), generator=g, device=device, dtype=torch.float32)]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "persistence_image":     (lambda: PersistenceImage(),     diagram_inputs),
    "betti_curve":           (lambda: BettiCurve(),           interval_inputs),
    "vietoris_rips_distances": (lambda: VietorisRipsDistances(), points_inputs),
    "persistence_landscape": (lambda: PersistenceLandscape(), interval_inputs),
}


# --- CPU self-test vs independent brute-force numpy / scipy oracles -----------
if __name__ == "__main__":
    import numpy as np
    from scipy.spatial.distance import cdist

    torch.manual_seed(0)
    ok = True

    def check(name, a, b, atol=1e-6, rtol=1e-6):
        global ok
        good = torch.allclose(a, b, atol=atol, rtol=rtol)
        ok = ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}")

    # -- persistence_image  vs  brute numpy triple loop on one batch element ---
    Bi, Pi, H, W = 4, 6, 8, 8
    bmax = pmax = 1.0
    sigma = 0.05
    birth = torch.rand(Bi, Pi, dtype=torch.float64)
    pers = torch.rand(Bi, Pi, dtype=torch.float64)
    dgm = torch.stack((birth, pers), dim=-1)
    img = PersistenceImage(H, W, bmax, pmax, sigma)(dgm)

    b0 = 2
    dgm_np = dgm[b0].numpy()
    gx = (np.arange(W) + 0.5) * bmax / W
    gy = (np.arange(H) + 0.5) * pmax / H
    ref_img = np.zeros((H, W))
    for h in range(H):
        for w in range(W):
            s = 0.0
            for p in range(Pi):
                bb = dgm_np[p, 0]; pp = dgm_np[p, 1]
                s += pp * np.exp(-((gx[w] - bb) ** 2 + (gy[h] - pp) ** 2)
                                 / (2 * sigma * sigma))
            ref_img[h, w] = s
    check("persistence_image", img[b0], torch.from_numpy(ref_img))

    # -- betti_curve  vs  numpy indicator sum -----------------------------------
    Bb, Pb, T = 5, 7, 40
    bth = torch.rand(Bb, Pb, dtype=torch.float64)
    dth = bth + torch.rand(Bb, Pb, dtype=torch.float64)
    intervals = torch.stack((bth, dth), dim=-1)
    t = torch.linspace(0.0, 2.0, T, dtype=torch.float64)
    betti = BettiCurve()(intervals, t)

    bn = bth.numpy(); dn = dth.numpy(); tn = t.numpy()
    ref_betti = np.zeros((Bb, T))
    for bidx in range(Bb):
        for k in range(T):
            ref_betti[bidx, k] = np.sum((bn[bidx] <= tn[k]) & (tn[k] < dn[bidx]))
    check("betti_curve", betti, torch.from_numpy(ref_betti))

    # -- vietoris_rips_distances  vs  scipy.spatial.distance.cdist --------------
    Bv, N, d = 3, 20, 3
    pts = torch.randn(Bv, N, d, dtype=torch.float64)
    dmat = VietorisRipsDistances()(pts)
    ref_d = np.stack([cdist(pts[b].numpy(), pts[b].numpy()) for b in range(Bv)])
    check("vietoris_rips_distances", dmat, torch.from_numpy(ref_d))

    # -- persistence_landscape  vs  numpy tent-sort -----------------------------
    Bl, Pl, Tl, K = 4, 9, 30, 5
    blb = torch.rand(Bl, Pl, dtype=torch.float64)
    dlb = blb + torch.rand(Bl, Pl, dtype=torch.float64)
    intervals_l = torch.stack((blb, dlb), dim=-1)
    tl = torch.linspace(0.0, 2.0, Tl, dtype=torch.float64)
    land = PersistenceLandscape(K)(intervals_l, tl)

    bln = blb.numpy(); dln = dlb.numpy(); tln = tl.numpy()
    ref_land = np.zeros((Bl, K, Tl))
    for bidx in range(Bl):
        for k in range(Tl):
            tent = np.maximum(0.0, np.minimum(tln[k] - bln[bidx], dln[bidx] - tln[k]))
            tent_sorted = np.sort(tent)[::-1]
            ref_land[bidx, :, k] = tent_sorted[:K]
    check("persistence_landscape", land, torch.from_numpy(ref_land))

    print("ALL PASS" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)
