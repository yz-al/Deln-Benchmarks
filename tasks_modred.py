"""
KernelBench-style reference tasks for the model-order reduction (MOR) /
data-driven dynamical-systems operations.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

Every op here is a single-forward-pass reduction / factorization that maps onto a
small number of GPU kernels — the snapshot pair, the correlation / Gram matmul,
the projected operator, the Ulam transition histogram — with the tiny dense SVD /
eig of the *reduced* matrix done by `torch.linalg`. Any randomness (the sketch
matrix) is regenerated *deterministically* on every call from a FIXED
`torch.Generator(seed)` inside `forward`, so the reference output is reproducible.

The genuinely multi-kernel iterative variants (randomized-DMD power iteration,
balanced truncation with an upstream Lyapunov solve) are exercised as full
algorithms in ../group6_frontier/model_reduction/ and benchmarked separately in
../bench/; here we keep one clean forward pass per op.
"""
import torch
import torch.nn as nn

# Fixed seed so every forward regenerates the *same* sketch matrix.
SEED = 1234
EPS = 1e-12


# --- one nn.Module per MOR op (torch reference / KernelBench oracle) ----------

class DMDReducedOperator(nn.Module):
    # DMD via SVD + eig: from a snapshot matrix Z (n, m+1) build the pair
    # (X1, X2), thin-SVD X1 = U S V^H (rank r), form the reduced operator
    # A_tilde = U^H X2 V S^-1, and return its eigenvalue magnitudes (descending).
    # This is the exact/standard DMD spectrum (Schmid 2010, Tu et al. 2014).
    def __init__(self, r=16):
        super().__init__(); self.r = r
    def forward(self, z):                              # z: (n, m+1)
        x1, x2 = z[:, :-1], z[:, 1:]
        u, s, vh = torch.linalg.svd(x1, full_matrices=False)
        r = min(self.r, s.shape[0])
        u, s, vh = u[:, :r], s[:r], vh[:r, :]
        v = vh.transpose(0, 1)
        a_tilde = u.transpose(0, 1) @ (x2 @ (v * (1.0 / s)))
        mags = torch.linalg.eigvals(a_tilde).abs()     # eig of the reduced op
        return torch.sort(mags, descending=True).values


class PODSingularValues(nn.Module):
    # POD via SVD: leading r singular values of the (mean-subtracted) snapshot
    # matrix X (n, m) — the POD energy spectrum (Sirovich 1987 / Berkooz 1993).
    def __init__(self, r=16):
        super().__init__(); self.r = r
    def forward(self, x):                              # x: (n, m)
        xc = x - x.mean(dim=1, keepdim=True)
        s = torch.linalg.svdvals(xc)                   # descending singular values
        return s[:self.r]


class GalerkinProjection(nn.Module):
    # Reduced-basis Galerkin projection matmul: A_r = Phi^T A Phi, with an
    # orthonormal reduced basis Phi (n, r) generated deterministically by a thin
    # QR of a fixed Gaussian, and A the full operator (n, n).
    def __init__(self, r=16, seed=SEED):
        super().__init__(); self.r = r; self.seed = seed
    def forward(self, a):                              # a: (n, n)
        n = a.shape[0]
        g = torch.Generator(device=a.device).manual_seed(self.seed)
        omega = torch.randn((n, self.r), generator=g, device=a.device, dtype=a.dtype)
        phi, _ = torch.linalg.qr(omega)                # orthonormal basis (n, r)
        return phi.transpose(0, 1) @ (a @ phi)         # reduced operator (r, r)


class EDMDKoopman(nn.Module):
    # EDMD Koopman regression: from dictionary evaluations Psi = [Psi_x | Psi_y]
    # stacked as (m, 2d), split into Psi_x, Psi_y (m, d) and solve the least-
    # squares Koopman matrix K = G^+ A, G = Psi_x^T Psi_x, A = Psi_x^T Psi_y
    # (Williams et al. 2015).
    def forward(self, psi):                            # psi: (m, 2d)
        d = psi.shape[1] // 2
        px, py = psi[:, :d], psi[:, d:]
        g = px.transpose(0, 1) @ px                    # Gram (d, d)
        a = px.transpose(0, 1) @ py                    # cross-Gram (d, d)
        return torch.linalg.pinv(g) @ a                # Koopman matrix (d, d)


class UlamTransferOperator(nn.Module):
    # Transfer-operator (Perron-Frobenius) Ulam matrix build: bin sample points
    # xy[:, 0] and their images xy[:, 1] into n_boxes boxes on [0, 1], count
    # box-to-box transitions, and row-normalise to the row-stochastic operator.
    def __init__(self, n_boxes=64):
        super().__init__(); self.n_boxes = n_boxes
    def forward(self, xy):                             # xy: (npts, 2) in [0, 1]
        nb = self.n_boxes
        bx = (xy[:, 0] * nb).floor().clamp_(0, nb - 1).long()
        by = (xy[:, 1] * nb).floor().clamp_(0, nb - 1).long()
        counts = torch.zeros(nb * nb, device=xy.device, dtype=xy.dtype)
        counts.index_add_(0, bx * nb + by, torch.ones_like(xy[:, 0]))
        counts = counts.view(nb, nb)
        row = counts.sum(-1, keepdim=True)
        return counts / row.clamp_min(1.0)             # row-stochastic (nb, nb)


# --- input generators (deterministic, CUDA float32) --------------------------

def _linear_snapshots(device, seed, n=256, m=192, r_true=24):
    """Snapshots from a stable low-rank linear system: Z (n, m+1)."""
    g = torch.Generator(device=device).manual_seed(seed)
    basis = torch.randn((n, r_true), generator=g, device=device, dtype=torch.float32)
    lam = 0.97 ** torch.arange(1, r_true + 1, device=device, dtype=torch.float32)
    a = basis @ torch.diag(lam) @ torch.linalg.pinv(basis)
    x = torch.randn((n,), generator=g, device=device, dtype=torch.float32)
    cols = [x]
    for _ in range(m):
        x = a @ x
        cols.append(x)
    return [torch.stack(cols, dim=1)]


def snapshot_inputs(device="cuda", seed=0, n=256, m=192):
    return _linear_snapshots(device, seed, n=n, m=m)


def snapshot_matrix_inputs(device="cuda", seed=0, n=256, m=192):
    # POD wants the (n, m) snapshot matrix (drop the trailing shifted column).
    return [_linear_snapshots(device, seed, n=n, m=m)[0][:, :m]]


def operator_inputs(device="cuda", seed=0, n=512):
    g = torch.Generator(device=device).manual_seed(seed)
    a = torch.randn((n, n), generator=g, device=device, dtype=torch.float32)
    return [a / n ** 0.5]


def dictionary_inputs(device="cuda", seed=0, m=4096, d=64):
    # Psi = [Psi_x | Psi_y] with Psi_y = Psi_x K^T so EDMD recovers K.
    g = torch.Generator(device=device).manual_seed(seed)
    px = torch.randn((m, d), generator=g, device=device, dtype=torch.float32)
    k = 0.3 * torch.randn((d, d), generator=g, device=device, dtype=torch.float32)
    py = px @ k.transpose(0, 1)
    return [torch.cat([px, py], dim=1)]


def sample_pair_inputs(device="cuda", seed=0, npts=1 << 18):
    # x uniform on [0, 1); y is the doubling-map image (2x mod 1).
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.rand((npts,), generator=g, device=device, dtype=torch.float32)
    y = torch.remainder(2.0 * x, 1.0)
    return [torch.stack([x, y], dim=1)]


# name -> (module_factory, input_factory).  This registry drives the pipeline.
TASKS = {
    "dmd_reduced_operator": (lambda: DMDReducedOperator(16),  snapshot_inputs),
    "pod_singular_values":  (lambda: PODSingularValues(16),   snapshot_matrix_inputs),
    "galerkin_projection":  (lambda: GalerkinProjection(16),  operator_inputs),
    "edmd_koopman":         (lambda: EDMDKoopman(),           dictionary_inputs),
    "ulam_transfer_operator": (lambda: UlamTransferOperator(64), sample_pair_inputs),
}


# --- CPU self-test ------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cpu"

    # DMD spectrum: the reduced-operator eigenvalue magnitudes track the true
    # decaying spectrum of the generating linear system.
    Z = snapshot_inputs(device=dev, seed=0, n=64, m=96)[0]
    mags = DMDReducedOperator(12)(Z)
    assert mags.shape == (12,)
    assert (mags[:-1] >= mags[1:] - 1e-5).all(), "DMD |eig| not sorted"
    assert mags[0] <= 1.05, f"unstable DMD spectrum {mags[0].item()}"
    print(f"DMD leading |eig| = {mags[0].item():.4f}")

    # POD singular values are non-negative and descending.
    X = snapshot_matrix_inputs(device=dev, seed=0, n=64, m=96)[0]
    sv = PODSingularValues(12)(X)
    assert sv.shape == (12,)
    assert (sv >= -1e-6).all() and (sv[:-1] >= sv[1:] - 1e-5).all()
    print(f"POD sigma[0]/sigma[11] = {(sv[0] / sv[-1]).item():.2f}")

    # Galerkin projection is r x r and preserves symmetry of a symmetric A.
    A = operator_inputs(device=dev, seed=1, n=128)[0]
    As = 0.5 * (A + A.T)
    Ar = GalerkinProjection(10)(As)
    assert Ar.shape == (10, 10)
    assert torch.allclose(Ar, Ar.T, atol=1e-4), "Galerkin broke symmetry"
    print(f"Galerkin reduced operator {tuple(Ar.shape)} symmetric OK")

    # EDMD recovers the planted Koopman matrix K (linear dictionary).
    g = torch.Generator(device=dev).manual_seed(7)
    px = torch.randn(2048, 32, generator=g)
    Ktrue = 0.3 * torch.randn(32, 32, generator=g)
    psi = torch.cat([px, px @ Ktrue.T], dim=1)
    Kest = EDMDKoopman()(psi)
    err = (Kest - Ktrue.T).abs().max().item()
    assert err < 1e-2, f"EDMD Koopman regression off ({err})"
    print(f"EDMD Koopman max abs error = {err:.2e}")

    # Ulam transfer operator: rows over populated boxes sum to 1.
    xy = sample_pair_inputs(device=dev, seed=3, npts=1 << 16)[0]
    P = UlamTransferOperator(32)(xy)
    assert P.shape == (32, 32)
    rs = P.sum(-1)
    pop = rs > 0
    assert torch.allclose(rs[pop], torch.ones_like(rs[pop]), atol=1e-5)
    print(f"Ulam operator {tuple(P.shape)} row-stochastic OK")

    print("All model-reduction self-tests passed.")
