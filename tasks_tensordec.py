"""
KernelBench-style reference tasks for tensor-decomposition linear-algebra ops.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

Every op here is a single benchmarkable forward pass built from the primitives
of CP/Tucker tensor decomposition (Khatri-Rao, MTTKRP, n-mode product, pairwise
contraction, unfolding + matmul). The `forward` methods deliberately spell the
math out with explicit reshapes / matmuls / einsum so that a fused GPU kernel
has room to beat the eager baseline.
"""
import torch
import torch.nn as nn


# --- one nn.Module per tensor-decomposition op (torch reference / KernelBench oracle) ---

class KhatriRao(nn.Module):
    # Column-wise Khatri-Rao (column-wise Kronecker) of A (I,R) and B (J,R) -> (I*J, R).
    # Column r of the output is kron(A[:,r], B[:,r]).
    def forward(self, A, B):
        I, R = A.shape
        J, _ = B.shape
        # (I,1,R) * (1,J,R) -> (I,J,R) -> (I*J, R)
        prod = A.unsqueeze(1) * B.unsqueeze(0)
        return prod.reshape(I * J, R)


class MTTKRP(nn.Module):
    # Matricized-Tensor Times Khatri-Rao Product along mode 0.
    # X: (I,J,K); factors B: (J,R), C: (K,R).  Result: (I,R).
    # M0 = X_(0) @ khatri_rao(C, B), computed here via einsum over J and K.
    def forward(self, X, B, C):
        return torch.einsum('ijk,jr,kr->ir', X, B, C)


class NModeProduct(nn.Module):
    # Mode-1 tensor-times-matrix (n-mode product along mode 1).
    # X: (I,J,K); U: (M,J).  Result: (I,M,K), contracting the J axis.
    def forward(self, X, U):
        return torch.einsum('ijk,mj->imk', X, U)


class PairwiseContraction(nn.Module):
    # Pairwise tensor contraction over a single shared axis.
    # A: (I,J,K); B: (K,L,M).  Contract shared K -> (I,J,L,M).
    def forward(self, A, B):
        return torch.einsum('ijk,klm->ijlm', A, B)


class UnfoldMatmul(nn.Module):
    # Mode-0 unfolding followed by a matmul.
    # X: (I,J,K) -> X_(0): (I, J*K); W: (J*K, N).  Result: (I, N).
    def forward(self, X, W):
        I, J, K = X.shape
        X0 = X.reshape(I, J * K)
        return X0 @ W


# --- input generators (random CUDA float32 tensors) --------------------------

def _randn(shape, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, generator=g, device=device, dtype=torch.float32)


def khatri_rao_inputs(device="cuda", seed=0, I=64, J=64, R=32):
    return [_randn((I, R), device, seed), _randn((J, R), device, seed + 1)]


def mttkrp_inputs(device="cuda", seed=0, I=64, J=64, K=64, R=32):
    return [
        _randn((I, J, K), device, seed),
        _randn((J, R), device, seed + 1),
        _randn((K, R), device, seed + 2),
    ]


def nmode_inputs(device="cuda", seed=0, I=64, J=64, K=64, M=32):
    return [_randn((I, J, K), device, seed), _randn((M, J), device, seed + 1)]


def contraction_inputs(device="cuda", seed=0, I=32, J=32, K=64, L=32, M=32):
    return [_randn((I, J, K), device, seed), _randn((K, L, M), device, seed + 1)]


def unfold_matmul_inputs(device="cuda", seed=0, I=64, J=64, K=64, N=32):
    return [_randn((I, J, K), device, seed), _randn((J * K, N), device, seed + 1)]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "khatri_rao":           (lambda: KhatriRao(),           khatri_rao_inputs),
    "mttkrp":               (lambda: MTTKRP(),              mttkrp_inputs),
    "n_mode_product":       (lambda: NModeProduct(),        nmode_inputs),
    "pairwise_contraction": (lambda: PairwiseContraction(), contraction_inputs),
    "unfold_matmul":        (lambda: UnfoldMatmul(),        unfold_matmul_inputs),
}


# --- CPU self-test: check each op against an einsum ground truth --------------

if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cpu"

    # Khatri-Rao: reference via einsum then reshape.
    A, B = khatri_rao_inputs(dev)
    kr = KhatriRao()(A, B)
    I, R = A.shape
    J = B.shape[0]
    kr_ref = torch.einsum('ir,jr->ijr', A, B).reshape(I * J, R)
    assert torch.allclose(kr, kr_ref, atol=1e-5), "khatri_rao mismatch"

    # MTTKRP: reference by explicit khatri_rao then matmul.
    X, Bf, Cf = mttkrp_inputs(dev)
    m = MTTKRP()(X, Bf, Cf)
    Rr = Bf.shape[1]
    Ii, Jj, Kk = X.shape
    kr_cb = torch.einsum('kr,jr->jkr', Cf, Bf).reshape(Jj * Kk, Rr)  # khatri_rao(C,B)
    m_ref = X.reshape(Ii, Jj * Kk) @ kr_cb
    assert torch.allclose(m, m_ref, atol=1e-4), "mttkrp mismatch"

    # n-mode product: reference via einsum.
    X, U = nmode_inputs(dev)
    n = NModeProduct()(X, U)
    n_ref = torch.einsum('ijk,mj->imk', X, U)
    assert torch.allclose(n, n_ref, atol=1e-5), "n_mode_product mismatch"

    # Pairwise contraction: reference via tensordot over shared axis.
    A, B = contraction_inputs(dev)
    c = PairwiseContraction()(A, B)
    c_ref = torch.tensordot(A, B, dims=([2], [0]))
    assert torch.allclose(c, c_ref, atol=1e-4), "pairwise_contraction mismatch"

    # Unfold + matmul: reference via einsum on the folded tensor.
    X, W = unfold_matmul_inputs(dev)
    u = UnfoldMatmul()(X, W)
    Ii, Jj, Kk = X.shape
    u_ref = torch.einsum('ijk,jkn->in', X, W.reshape(Jj, Kk, W.shape[1]))
    assert torch.allclose(u, u_ref, atol=1e-4), "unfold_matmul mismatch"

    print("All tensor-decomposition self-tests passed.")
