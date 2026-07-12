"""
KernelBench-style reference tasks for materials-science compute (Tier A).

Same contract as `tasks.py` / `tasks_stats.py`: each task is a PyTorch reference
(the *correctness + speed oracle*, exactly like KernelBench — a candidate kernel
must match this output on random inputs and is scored by speedup over this
torch-eager baseline). `export_kernelbench.py` turns these into per-op
KernelBench task files; the self-contained evaluator in `evaluator.py` also
consumes them directly.

These are "Tier A" materials-science kernels — the CPU-only-today workloads that
map cleanly onto a single GPU launch (or a small fixed pipeline): the pairwise
molecular-dynamics / scattering primitives at the heart of simulation and
structure analysis (radial distribution function, structure factor, Lennard-Jones
forces, Ewald real-space electrostatics). Each system is a periodic cubic box of
`N` atoms; the ops are batched over `B` independent systems along the leading dim.

`forward` is written in PLAIN, composed torch (torch.cdist / torch.erfc /
torch.cos / torch.sin / minimum-image arithmetic — no domain libraries). Periodic
distances use the minimum-image convention:
    d = r_i - r_j;  d -= L * round(d / L);  dist = norm(d)
The independent brute-force numpy/scipy oracles live only in the `__main__`
self-test.
"""
import math

import torch
import torch.nn as nn

EPS = 1e-12


# --- one nn.Module per materials-science op (torch reference / oracle) --------

class RadialDistribution(nn.Module):
    # radial distribution function g(r): histogram of min-image pair distances,
    # normalized by the ideal-gas shell occupancy.  nbins equal-width bins over
    # [0, L/2].
    def __init__(self, L=10.0, nbins=128):
        super().__init__(); self.L = L; self.nbins = nbins

    def forward(self, pos):                            # pos: (B, N, 3)
        L, nbins = self.L, self.nbins
        B, N = pos.shape[0], pos.shape[1]
        d = pos.unsqueeze(2) - pos.unsqueeze(1)        # (B, N, N, 3)
        d = d - L * torch.round(d / L)                 # minimum image
        dist = d.norm(dim=-1)                          # (B, N, N)

        dr = (L / 2.0) / nbins
        idx = (dist / dr).long()                       # bin index per pair
        eye = torch.eye(N, device=pos.device, dtype=torch.bool).unsqueeze(0)
        mask = (dist < (L / 2.0)) & (~eye)             # in-range, exclude self

        counts = torch.zeros(B, nbins, device=pos.device, dtype=pos.dtype)
        counts.scatter_add_(1, idx.clamp(0, nbins - 1).reshape(B, -1),
                            mask.to(pos.dtype).reshape(B, -1))

        r_left = torch.arange(nbins, device=pos.device, dtype=pos.dtype) * dr
        shell = (4.0 / 3.0) * math.pi * ((r_left + dr) ** 3 - r_left ** 3)
        rho = N / (L ** 3)
        return counts / (N * rho * shell)              # (B, nbins)


class StructureFactor(nn.Module):
    # static structure factor S(q) = (1/N) |sum_j exp(i q.r_j)|^2 for each q.
    def forward(self, pos, qvecs):                     # pos: (B, N, 3), q: (Q, 3)
        N = pos.shape[1]
        phase = pos @ qvecs.t()                        # (B, N, Q)  q.r_j
        c = torch.cos(phase).sum(1)                    # (B, Q)
        s = torch.sin(phase).sum(1)                    # (B, Q)
        return (c * c + s * s) / N                     # (B, Q)


class LennardJonesForces(nn.Module):
    # pairwise Lennard-Jones forces on every atom, min-image, hard cutoff r_c.
    def __init__(self, L=10.0, epsilon=1.0, sigma=1.0, cutoff=2.5):
        super().__init__()
        self.L = L; self.epsilon = epsilon; self.sigma = sigma; self.cutoff = cutoff

    def forward(self, pos):                            # pos: (B, N, 3)
        L, eps, sig, rc = self.L, self.epsilon, self.sigma, self.cutoff
        N = pos.shape[1]
        d = pos.unsqueeze(2) - pos.unsqueeze(1)        # (B, N, N, 3)  r_i - r_j
        d = d - L * torch.round(d / L)                 # minimum image
        r = d.norm(dim=-1)                             # (B, N, N)

        eye = torch.eye(N, device=pos.device, dtype=torch.bool).unsqueeze(0)
        mask = (r < rc) & (~eye)                       # within cutoff, exclude self
        r_safe = torch.where(mask, r, torch.ones_like(r))   # avoid 0-division

        sr6 = (sig / r_safe) ** 6
        sr12 = sr6 * sr6
        # scalar magnitude / r^2 so that (factor * d_ij) is the force vector
        factor = 24.0 * eps * (2.0 * sr12 - sr6) / (r_safe * r_safe)
        factor = factor * mask.to(pos.dtype)
        return (factor.unsqueeze(-1) * d).sum(2)       # (B, N, 3)


class EwaldRealSpace(nn.Module):
    # real-space part of the Ewald electrostatic potential at each atom:
    # phi_i = sum_{j!=i, r<r_c} q_j * erfc(alpha r) / r   (min image).
    def __init__(self, L=10.0, alpha=0.3, cutoff=4.0):
        super().__init__(); self.L = L; self.alpha = alpha; self.cutoff = cutoff

    def forward(self, pos, charges):                   # pos: (B,N,3), charges: (B,N)
        L, alpha, rc = self.L, self.alpha, self.cutoff
        N = pos.shape[1]
        d = pos.unsqueeze(2) - pos.unsqueeze(1)        # (B, N, N, 3)
        d = d - L * torch.round(d / L)                 # minimum image
        r = d.norm(dim=-1)                             # (B, N, N)

        eye = torch.eye(N, device=pos.device, dtype=torch.bool).unsqueeze(0)
        mask = (r < rc) & (~eye)
        r_safe = torch.where(mask, r, torch.ones_like(r))
        contrib = charges.unsqueeze(1) * torch.erfc(alpha * r_safe) / r_safe
        contrib = contrib * mask.to(pos.dtype)
        return contrib.sum(2)                          # (B, N)


# --- input generators (random, CUDA float32 tensors) -------------------------

def position_inputs(device="cuda", seed=0, B=8, N=512, L=10.0):
    # atoms uniformly distributed in a cubic box of side L
    g = torch.Generator(device=device).manual_seed(seed)
    pos = torch.rand((B, N, 3), generator=g, device=device, dtype=torch.float32) * L
    return [pos]


def structure_inputs(device="cuda", seed=0, B=8, N=512, L=10.0, Q=256):
    # positions in the box + a shared set of Q scattering wavevectors
    g = torch.Generator(device=device).manual_seed(seed)
    pos = torch.rand((B, N, 3), generator=g, device=device, dtype=torch.float32) * L
    qvecs = torch.randn((Q, 3), generator=g, device=device, dtype=torch.float32) * (2.0 * math.pi / L)
    return [pos, qvecs]


def charged_inputs(device="cuda", seed=0, B=8, N=512, L=10.0):
    # positions in the box + (approximately zero-sum) per-atom charges
    g = torch.Generator(device=device).manual_seed(seed)
    pos = torch.rand((B, N, 3), generator=g, device=device, dtype=torch.float32) * L
    charges = torch.randn((B, N), generator=g, device=device, dtype=torch.float32)
    charges = charges - charges.mean(-1, keepdim=True)
    return [pos, charges]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "radial_distribution":  (lambda: RadialDistribution(),  position_inputs),
    "structure_factor":     (lambda: StructureFactor(),     structure_inputs),
    "lennard_jones_forces": (lambda: LennardJonesForces(),  position_inputs),
    "ewald_real_space":     (lambda: EwaldRealSpace(),      charged_inputs),
}


# --- CPU self-test vs independent brute-force numpy/scipy oracles -------------
if __name__ == "__main__":
    import numpy as np
    from scipy.special import erfc as sp_erfc

    torch.manual_seed(0)
    ok = True

    def check(name, a, b, atol=1e-4, rtol=1e-4):
        global ok
        good = torch.allclose(a, b, atol=atol, rtol=rtol)
        ok = ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}")

    def min_image(dv, L):
        return dv - L * np.round(dv / L)

    # --- radial_distribution vs brute numpy double loop (batch element 0) -----
    L, nbins, N = 10.0, 128, 30
    pos = (torch.rand(3, N, 3, dtype=torch.float64) * L)
    g = RadialDistribution(L, nbins)(pos)              # (B, nbins)

    p = pos[0].numpy()
    dr = (L / 2.0) / nbins
    counts = np.zeros(nbins)
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            dij = min_image(p[i] - p[j], L)
            rij = np.linalg.norm(dij)
            if rij < L / 2.0:
                counts[int(rij / dr)] += 1.0
    r_left = np.arange(nbins) * dr
    shell = (4.0 / 3.0) * np.pi * ((r_left + dr) ** 3 - r_left ** 3)
    rho = N / (L ** 3)
    g_ref = counts / (N * rho * shell)
    check("radial_distribution", g[0], torch.from_numpy(g_ref))

    # --- structure_factor vs brute numpy --------------------------------------
    Nsf, Q = 40, 16
    pos_sf = torch.rand(3, Nsf, 3, dtype=torch.float64) * L
    qvecs = torch.randn(Q, 3, dtype=torch.float64)
    S = StructureFactor()(pos_sf, qvecs)               # (B, Q)
    ps, qs = pos_sf.numpy(), qvecs.numpy()
    S_ref = np.zeros((ps.shape[0], Q))
    for b in range(ps.shape[0]):
        for k in range(Q):
            ph = ps[b] @ qs[k]
            S_ref[b, k] = (np.cos(ph).sum() ** 2 + np.sin(ph).sum() ** 2) / Nsf
    check("structure_factor", S, torch.from_numpy(S_ref))

    # --- lennard_jones_forces vs brute numpy ----------------------------------
    eps, sig, rc = 1.0, 1.0, 2.5
    Nlj = 30
    pos_lj = torch.rand(3, Nlj, 3, dtype=torch.float64) * L
    F = LennardJonesForces(L, eps, sig, rc)(pos_lj)    # (B, N, 3)
    pl = pos_lj.numpy()
    F_ref = np.zeros_like(pl)
    for b in range(pl.shape[0]):
        for i in range(Nlj):
            for j in range(Nlj):
                if i == j:
                    continue
                dij = min_image(pl[b, i] - pl[b, j], L)
                rij = np.linalg.norm(dij)
                if rij < rc:
                    sr6 = (sig / rij) ** 6
                    sr12 = sr6 * sr6
                    fac = 24.0 * eps * (2.0 * sr12 - sr6) / (rij * rij)
                    F_ref[b, i] += fac * dij
    check("lennard_jones_forces", F, torch.from_numpy(F_ref))

    # --- ewald_real_space vs brute numpy + scipy.special.erfc -----------------
    alpha, rce = 0.3, 4.0
    New = 30
    pos_ew = torch.rand(3, New, 3, dtype=torch.float64) * L
    q_ew = torch.randn(3, New, dtype=torch.float64)
    q_ew = q_ew - q_ew.mean(-1, keepdim=True)
    phi = EwaldRealSpace(L, alpha, rce)(pos_ew, q_ew)  # (B, N)
    pe, qe = pos_ew.numpy(), q_ew.numpy()
    phi_ref = np.zeros((pe.shape[0], New))
    for b in range(pe.shape[0]):
        for i in range(New):
            acc = 0.0
            for j in range(New):
                if i == j:
                    continue
                dij = min_image(pe[b, i] - pe[b, j], L)
                rij = np.linalg.norm(dij)
                if rij < rce:
                    acc += qe[b, j] * sp_erfc(alpha * rij) / rij
            phi_ref[b, i] = acc
    check("ewald_real_space", phi, torch.from_numpy(phi_ref))

    print("ALL PASS" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)
