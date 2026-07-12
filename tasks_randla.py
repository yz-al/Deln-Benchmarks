"""
KernelBench-style reference tasks for the randomized-linear-algebra (RandLA)
sketching operations.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

Every op here is a single-forward-pass sketch that maps cleanly onto a small
number of GPU kernels (a matmul, a gather, or a scatter-add) — the right target
for Wafer/Luminal generation. Randomness (the sketch / projection / hash matrix)
is regenerated *deterministically* on every call from a FIXED
`torch.Generator(seed)` living inside `forward`, so the reference output is
reproducible and a candidate kernel can match it bit-for-(nearly)-bit.

Iterative randomized algorithms (randomized SVD power iterations, sketched least
squares) are intentionally excluded from the kernel-gen loop; they are
multi-kernel algorithms, benchmarked separately in ../bench/.
"""
import math
import torch
import torch.nn as nn

# Fixed seeds so every forward regenerates the *same* sketch matrix / hash.
SEED = 1234


# --- one nn.Module per RandLA sketch op (torch reference / KernelBench oracle) ---

class GaussianRandomProjection(nn.Module):
    # Y = X @ Omega,  Omega ~ N(0,1) of shape (d, k), regenerated deterministically.
    def __init__(self, k=128, seed=SEED):
        super().__init__(); self.k = k; self.seed = seed
    def forward(self, x):                              # x: (n, d)
        d = x.shape[-1]
        g = torch.Generator(device=x.device).manual_seed(self.seed)
        omega = torch.randn((d, self.k), generator=g, device=x.device, dtype=x.dtype)
        return x @ omega


class JohnsonLindenstrauss(nn.Module):
    # Y = (X @ Omega) / sqrt(k),  Omega ~ N(0,1) (d, k).  Scaling makes the
    # embedding preserve pairwise distances / norms in expectation.
    def __init__(self, k=128, seed=SEED):
        super().__init__(); self.k = k; self.seed = seed
    def forward(self, x):                              # x: (n, d)
        d = x.shape[-1]
        g = torch.Generator(device=x.device).manual_seed(self.seed)
        omega = torch.randn((d, self.k), generator=g, device=x.device, dtype=x.dtype)
        return (x @ omega) / math.sqrt(self.k)


class HutchinsonTrace(nn.Module):
    # tr(A) ~= mean_i  z_i^T (A z_i),  z_i Rademacher (+/-1).  A square (d, d).
    # Probes stacked as columns of Z (d, m); estimate = mean over probes.
    def __init__(self, m=128, seed=SEED):
        super().__init__(); self.m = m; self.seed = seed
    def forward(self, a):                              # a: (d, d)
        d = a.shape[-1]
        g = torch.Generator(device=a.device).manual_seed(self.seed)
        bits = torch.randint(0, 2, (d, self.m), generator=g, device=a.device)
        z = bits.to(a.dtype) * 2.0 - 1.0              # Rademacher +/-1, (d, m)
        az = a @ z                                    # (d, m)
        per_probe = (z * az).sum(0)                   # z_i^T A z_i, (m,)
        return per_probe.mean()                       # scalar trace estimate


class NystromColumnSketch(nn.Module):
    # C = A[:, cols],  cols are k column indices drawn deterministically.
    # (The column sample of the Nystrom / CUR sketch.)
    def __init__(self, k=128, seed=SEED):
        super().__init__(); self.k = k; self.seed = seed
    def forward(self, a):                              # a: (n, d)
        d = a.shape[-1]
        g = torch.Generator(device=a.device).manual_seed(self.seed)
        cols = torch.randint(0, d, (self.k,), generator=g, device=a.device)
        return a.index_select(1, cols)                # (n, k)


class CountSketch(nn.Module):
    # Y[:, hash[j]] += sign[j] * X[:, j],  hash[j] in [0,k), sign[j] in {-1,+1}.
    # Signed bucket sum (Charikar-Chen-Farach-Colton feature sketch).
    def __init__(self, k=128, seed=SEED):
        super().__init__(); self.k = k; self.seed = seed
    def forward(self, x):                              # x: (n, d)
        n, d = x.shape
        g = torch.Generator(device=x.device).manual_seed(self.seed)
        hashes = torch.randint(0, self.k, (d,), generator=g, device=x.device)
        sbits = torch.randint(0, 2, (d,), generator=g, device=x.device)
        signs = sbits.to(x.dtype) * 2.0 - 1.0         # +/-1 per column, (d,)
        out = torch.zeros((n, self.k), device=x.device, dtype=x.dtype)
        out.index_add_(1, hashes, x * signs)          # scatter-add columns
        return out


# --- input generators (random dense matrices, CUDA float32) ------------------

def _randn(shape, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, generator=g, device=device, dtype=torch.float32)


def matrix_inputs(device="cuda", seed=0, N=4096, D=1024):
    return [_randn((N, D), device, seed)]


def square_inputs(device="cuda", seed=0, D=1024):
    return [_randn((D, D), device, seed)]


# name -> (module_factory, input_factory).  This registry drives the pipeline.
TASKS = {
    "gaussian_projection": (lambda: GaussianRandomProjection(128), matrix_inputs),
    "jl_embedding":        (lambda: JohnsonLindenstrauss(128),      matrix_inputs),
    "hutchinson_trace":    (lambda: HutchinsonTrace(128),           square_inputs),
    "nystrom_columns":     (lambda: NystromColumnSketch(128),       matrix_inputs),
    "count_sketch":        (lambda: CountSketch(128),               matrix_inputs),
}


# --- CPU self-test ------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)

    # JL embedding approximately preserves vector norms (up to 1/sqrt(k) scatter).
    X = torch.randn(512, 1024)
    Y = JohnsonLindenstrauss(128)(X)
    orig = X.norm(dim=1)
    emb = Y.norm(dim=1)
    rel = ((emb - orig).abs() / orig).mean().item()
    print(f"JL mean relative norm error: {rel:.4f}")
    assert rel < 0.15, f"JL did not preserve norms (rel err {rel})"

    # Two calls regenerate the identical sketch -> deterministic output.
    assert torch.equal(GaussianRandomProjection(128)(X),
                       GaussianRandomProjection(128)(X)), "projection not deterministic"

    # Hutchinson estimator approximates the true trace of a symmetric matrix.
    d = 512
    M = torch.randn(d, d)
    A = M @ M.t() / d                                  # symmetric PSD
    true_tr = torch.trace(A).item()
    est_tr = HutchinsonTrace(2048)(A).item()
    rel_tr = abs(est_tr - true_tr) / abs(true_tr)
    print(f"Hutchinson trace: true={true_tr:.3f} est={est_tr:.3f} rel_err={rel_tr:.4f}")
    assert rel_tr < 0.1, f"Hutchinson trace estimate off (rel err {rel_tr})"

    # CountSketch output shape and Nystrom column selection sanity.
    cs = CountSketch(128)(X)
    assert cs.shape == (512, 128), cs.shape
    nc = NystromColumnSketch(128)(X)
    assert nc.shape == (512, 128), nc.shape

    print("All RandLA self-tests passed.")
