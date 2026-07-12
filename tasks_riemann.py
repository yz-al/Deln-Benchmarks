"""
KernelBench-style reference tasks for Riemannian-optimization / manifold ops.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

These mirror the torch-baseline manifold ops in
`../group6_frontier/riemannian_opt/` (Stiefel QR retraction, SPD exp/log map,
Grassmann projection, Stiefel tangent-space projection, and one Karcher/Frechet
mean update step on the SPD cone). Each `forward` spells the manifold math out
with explicit reshapes / mat-muls / batched `torch.linalg` factorizations so a
fused GPU kernel has room to beat the eager baseline. Every op is batched over a
leading `B` (a whole population of points / matrices per call).
"""
import torch
import torch.nn as nn

EPS = 1e-12


# --- shared helpers ----------------------------------------------------------

def _sym(A):
    # Symmetric part over the last two axes (batched).
    return 0.5 * (A + A.transpose(-1, -2))


def _symf(A, f):
    # V diag(f(w)) V^T for a symmetric A (batched eigh) — SPD matrix function.
    w, V = torch.linalg.eigh(_sym(A))
    return (V * f(w).unsqueeze(-2)) @ V.transpose(-1, -2)


# --- one nn.Module per Riemannian op (torch reference / KernelBench oracle) ---

class StiefelQRRetraction(nn.Module):
    # QR retraction on Stiefel St(n,p): R_X(U) = qf(X + U), sign-corrected so
    # diag(R) > 0.  X (B,n,p) with X^T X = I; U (B,n,p) tangent.  Returns (B,n,p).
    def forward(self, X, U):
        M = X + U
        Q, R = torch.linalg.qr(M)
        diag = torch.diagonal(R, dim1=-2, dim2=-1)
        sign = torch.sign(diag + (diag == 0).to(diag.dtype))
        return Q * sign.unsqueeze(-2)


class SPDExpMap(nn.Module):
    # Affine-invariant exp map on the SPD cone:
    # Exp_A(S) = A^{1/2} expm(A^{-1/2} S A^{-1/2}) A^{1/2}.  A,S (B,n,n).
    def forward(self, A, S):
        H = _symf(A, lambda w: torch.clamp(w, min=EPS).sqrt())
        Hinv = _symf(A, lambda w: torch.clamp(w, min=EPS).rsqrt())
        inner = _symf(_sym(Hinv @ S @ Hinv), torch.exp)
        return H @ inner @ H


class SPDLogMap(nn.Module):
    # Affine-invariant log map (inverse of the exp map):
    # Log_A(B) = A^{1/2} logm(A^{-1/2} B A^{-1/2}) A^{1/2}.  A,B (B,n,n) SPD.
    def forward(self, A, B):
        H = _symf(A, lambda w: torch.clamp(w, min=EPS).sqrt())
        Hinv = _symf(A, lambda w: torch.clamp(w, min=EPS).rsqrt())
        inner = _symf(_sym(Hinv @ B @ Hinv),
                      lambda w: torch.clamp(w, min=EPS).log())
        return H @ inner @ H


class GrassmannProjection(nn.Module):
    # Horizontal (Grassmann tangent) projection at X: P = (I - X X^T) Z
    # = Z - X (X^T Z).  X (B,n,p) orthonormal; Z (B,n,p).  Satisfies X^T P = 0.
    def forward(self, X, Z):
        return Z - X @ (X.transpose(-1, -2) @ Z)


class TangentSpaceProjection(nn.Module):
    # Stiefel tangent-space projection at X: P = Z - X sym(X^T Z).
    # Satisfies X^T P + P^T X = 0.  X (B,n,p) orthonormal; Z (B,n,p).
    def forward(self, X, Z):
        return Z - X @ _sym(X.transpose(-1, -2) @ Z)


class KarcherMeanUpdate(nn.Module):
    # One Karcher/Frechet-mean update step on the SPD cone (affine-invariant):
    #   T = (1/K) sum_i Log_M(A_i);   M_new = Exp_M(T).
    # M (B,n,n) current estimate; mats (B,K,n,n) the K SPD samples.
    def forward(self, M, mats):
        H = _symf(M, lambda w: torch.clamp(w, min=EPS).sqrt())
        Hinv = _symf(M, lambda w: torch.clamp(w, min=EPS).rsqrt())
        Hi = Hinv.unsqueeze(1)                          # (B,1,n,n) broadcast over K
        whitened = _sym(Hi @ mats @ Hi)                 # (B,K,n,n)
        logs = _symf(whitened, lambda w: torch.clamp(w, min=EPS).log())
        tbar = logs.mean(dim=1)                         # tangent mean (B,n,n)
        return _sym(H @ _symf(tbar, torch.exp) @ H)     # Exp_M(T)


# --- input generators (random, valid manifold points) ------------------------

def _randn(shape, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, generator=g, device=device, dtype=torch.float32)


def _stiefel(B, n, p, device, seed):
    # Orthonormal columns via QR of a random Gaussian matrix.
    Q, _ = torch.linalg.qr(_randn((B, n, p), device, seed))
    return Q


def _spd(shape_bn, device, seed):
    # SPD matrix G G^T / n + I (well-conditioned).
    B, n = shape_bn
    G = _randn((B, n, n), device, seed)
    return G @ G.transpose(-1, -2) / n + torch.eye(n, device=device)


def stiefel_retraction_inputs(device="cuda", seed=0, B=4096, n=16, p=4):
    X = _stiefel(B, n, p, device, seed)
    Z = _randn((B, n, p), device, seed + 1)
    U = 0.1 * (Z - X @ _sym(X.transpose(-1, -2) @ Z))    # small genuine tangent
    return [X, U]


def spd_exp_inputs(device="cuda", seed=0, B=4096, n=8):
    A = _spd((B, n), device, seed)
    Sr = 0.05 * _randn((B, n, n), device, seed + 1)
    S = 0.5 * (Sr + Sr.transpose(-1, -2))                # symmetric tangent
    return [A, S]


def spd_log_inputs(device="cuda", seed=0, B=4096, n=8):
    A = _spd((B, n), device, seed)
    Bmat = _spd((B, n), device, seed + 1)
    return [A, Bmat]


def stiefel_pair_inputs(device="cuda", seed=0, B=4096, n=16, p=4):
    X = _stiefel(B, n, p, device, seed)
    Z = _randn((B, n, p), device, seed + 1)
    return [X, Z]


def karcher_inputs(device="cuda", seed=0, B=1024, K=8, n=8):
    g = torch.Generator(device=device).manual_seed(seed)
    G = torch.randn((B, K, n, n), generator=g, device=device, dtype=torch.float32)
    mats = G @ G.transpose(-1, -2) / n + torch.eye(n, device=device)
    M = _spd((B, n), device, seed + 7)
    return [M, mats]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "stiefel_qr_retraction":     (lambda: StiefelQRRetraction(),   stiefel_retraction_inputs),
    "spd_exp_map":               (lambda: SPDExpMap(),             spd_exp_inputs),
    "spd_log_map":               (lambda: SPDLogMap(),             spd_log_inputs),
    "grassmann_projection":      (lambda: GrassmannProjection(),   stiefel_pair_inputs),
    "tangent_space_projection":  (lambda: TangentSpaceProjection(), stiefel_pair_inputs),
    "karcher_mean_update":       (lambda: KarcherMeanUpdate(),     karcher_inputs),
}


# --- CPU self-test: check each op against a manifold ground truth -------------

if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cpu"

    # Stiefel QR retraction: output is orthonormal (Y^T Y = I).
    X, U = stiefel_retraction_inputs(dev, B=32, n=8, p=3)
    Y = StiefelQRRetraction()(X, U)
    I = torch.eye(3).expand(32, 3, 3)
    assert torch.allclose(Y.transpose(-1, -2) @ Y, I, atol=1e-4), "stiefel_qr not orthonormal"

    # SPD exp/log round-trip: Log_A(Exp_A(S)) ~ S, and Exp stays SPD.
    A, S = spd_exp_inputs(dev, B=32, n=6)
    Bpt = SPDExpMap()(A, S)
    assert torch.linalg.eigvalsh(Bpt).min() > 0, "exp map left the SPD cone"
    Srec = SPDLogMap()(A, Bpt)
    assert torch.allclose(Srec, S, atol=1e-3), "spd exp/log round-trip mismatch"

    # Grassmann projection: horizontal (X^T P = 0).
    Xp, Z = stiefel_pair_inputs(dev, B=32, n=8, p=3)
    P = GrassmannProjection()(Xp, Z)
    assert (Xp.transpose(-1, -2) @ P).abs().max() < 1e-4, "grassmann not horizontal"

    # Stiefel tangent projection: X^T P + P^T X = 0.
    Pt = TangentSpaceProjection()(Xp, Z)
    tang = (Xp.transpose(-1, -2) @ Pt + Pt.transpose(-1, -2) @ Xp).abs().max()
    assert tang < 1e-4, "tangent projection not on the tangent space"

    # Karcher mean update: for identical samples, the update returns that matrix.
    M, mats = karcher_inputs(dev, B=8, K=5, n=5)
    same = mats[:, :1].expand(-1, 5, -1, -1).contiguous()
    upd = KarcherMeanUpdate()(mats[:, 0], same)
    assert torch.allclose(upd, _sym(mats[:, 0]), atol=1e-3), "karcher update on identical samples"
    # A general update stays SPD.
    upd2 = KarcherMeanUpdate()(M, mats)
    assert torch.linalg.eigvalsh(upd2).min() > 0, "karcher update left the SPD cone"

    print("All Riemannian-optimization self-tests passed.")
