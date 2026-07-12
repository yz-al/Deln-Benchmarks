"""
KernelBench-style reference tasks for parallelizable exact / symbolic algebra.

Same contract as `tasks.py` / `tasks_stats.py`: each task is a PyTorch reference
(the *correctness + speed oracle*, exactly like KernelBench — a candidate kernel
must match this output on random inputs and is scored by speedup over this
torch-eager baseline). `export_kernelbench.py` turns these into per-op
KernelBench task files; the self-contained evaluator in `evaluator.py` also
consumes them directly.

These are the Tier B/C "quant exact arithmetic" ops: number-theoretic transform,
negacyclic polynomial multiplication and multipoint polynomial evaluation. They
are the exact/symbolic-algebra building blocks behind lattice crypto and quant
signal work — each op here is a single dense pass (batched modular Vandermonde
matmul / schoolbook convolution / Vandermonde eval) that maps cleanly onto a
single GPU kernel (or a small fixed pipeline), the right target for
Wafer/Luminal generation.

`forward` is written in PLAIN, composed torch. Modular arithmetic is carried in
int64 with the NTT-friendly prime q = 12289 (= 3 * 2^12 + 1) and transform size
n = 256, chosen so that every intermediate accumulator stays well below 2^62
(n * q^2 ~= 3.9e13 << 4e18). Independent brute-force numpy/python oracles are
used only in the `__main__` self-test.
"""
import torch
import torch.nn as nn

# --- module-level exact-arithmetic constants (plain int math at load time) ----
Q = 12289                  # NTT-friendly prime: 3 * 2^12 + 1
N = 256                    # transform size (a power of two dividing q - 1)
G = 11                     # a primitive root of Q

# primitive N-th root of unity mod Q and its modular / size inverses
OMEGA = pow(G, (Q - 1) // N, Q)
OMEGA_INV = pow(OMEGA, Q - 2, Q)     # Fermat inverse: OMEGA^(q-2) mod q
N_INV = pow(N, Q - 2, Q)

# verify the root-of-unity properties before anyone trusts the tables below
assert pow(OMEGA, N, Q) == 1, "OMEGA is not an N-th root of unity"
assert pow(OMEGA, N // 2, Q) == Q - 1, "OMEGA^(N/2) != -1 (not primitive)"

# forward NTT Vandermonde matrix W[k, j] = OMEGA^(j*k) mod Q  (N x N, int64)
_W = [[pow(OMEGA, (j * k) % N, Q) for j in range(N)] for k in range(N)]
W_MATRIX = torch.tensor(_W, dtype=torch.int64)          # (N, N)


# --- one nn.Module per exact-algebra op (torch reference / oracle) ------------

class NTTForward(nn.Module):
    # forward number-theoretic transform: A[b,k] = (sum_j a[b,j] OMEGA^(jk)) mod q
    # implemented as a batched modular Vandermonde matmul in int64.
    def __init__(self, q=Q):
        super().__init__()
        self.q = q
        self.register_buffer("W", W_MATRIX.clone())     # (n, n), W[k,j]=omega^(jk)
    def forward(self, a):                                # a: (B, n) int64 in [0, q)
        # a @ W^T : (B,n) @ (n,n) -> (B,n); each entry sum_j a[b,j] W[k,j].
        # n * q^2 < 4e18 so the full unreduced sum fits in int64; reduce once.
        A = a @ self.W.t()                               # (B, n) int64
        A = A % self.q                                   # residues in [0, q)
        return A.to(torch.float32)                       # (B, n)


class PolyMultNegacyclic(nn.Module):
    # negacyclic (mod x^n + 1) polynomial product mod q, schoolbook O(n^2) baseline:
    #   h[k] = (sum_{i+j=k} f_i g_j  -  sum_{i+j=k+n} f_i g_j) mod q
    def __init__(self, q=Q, n=N):
        super().__init__()
        self.q = q
        self.n = n
        # sign-folded index gather: for output degree k and input degree i,
        # partner degree is (k - i); if that wraps below 0 it came from the
        # x^n = -1 fold and contributes with a minus sign.
        idx = torch.arange(n)
        # jj[k,i] = k - i (mod n) picks g coefficient; sign[k,i] = -1 when k-i<0
        diff = idx.view(n, 1) - idx.view(1, n)           # (n, n) = k - i
        self.register_buffer("gidx", diff % n)           # (n, n) folded index
        self.register_buffer("sign", torch.where(diff < 0,
                                                  torch.tensor(-1, dtype=torch.int64),
                                                  torch.tensor(1, dtype=torch.int64)))
    def forward(self, f, g):                             # f,g: (B, n) int64 in [0,q)
        B, n = f.shape[0], f.shape[-1]
        # Use the precomputed fold tables when the length matches; otherwise
        # rebuild them from the input length so the op stays valid when the
        # battery perturbs n. The negacyclic (x^n = -1) fold is pure index
        # arithmetic with no ring constraint, so any n is real added coverage.
        if n == self.n:
            gidx, sign = self.gidx, self.sign
        else:
            idx = torch.arange(n, device=f.device)
            diff = idx.view(n, 1) - idx.view(1, n)       # (n,n) = k - i
            gidx = diff % n
            sign = torch.where(diff < 0,
                               torch.tensor(-1, dtype=torch.int64, device=f.device),
                               torch.tensor(1, dtype=torch.int64, device=f.device))
        # gather g along its degree axis with the negacyclic fold indices:
        #   G[b,k,i] = sign[k,i] * g[b, (k-i) mod n]
        gg = g[:, gidx]                                  # (B, n, n) = g[b, gidx[k,i]]
        gg = gg * sign.view(1, n, n)                     # apply the -1 fold sign
        # multiply by f_i (broadcast over output degree k) and sum over i.
        # magnitudes < n*q^2 < 4e18, safe in int64; reduce mod q once at the end.
        h = (f.view(B, 1, n) * gg).sum(-1)               # (B, n) int64
        h = h % self.q                                   # signed residues -> [0, q)
        h = (h + self.q) % self.q
        return h.to(torch.float32)                       # (B, n)


class MultipointEval(nn.Module):
    # evaluate P(x) = sum_i coeffs_i x^i at each query point via a Vandermonde:
    #   out[b,j] = sum_i coeffs[b,i] * points[b,j]^i
    def forward(self, coeffs, points):                   # coeffs:(B,n) pts:(B,m) f32
        n = coeffs.shape[-1]
        expo = torch.arange(n, device=points.device, dtype=points.dtype)  # (n,)
        # cumulative powers: V[b,j,i] = points[b,j]^i  via torch.pow broadcast
        V = torch.pow(points.unsqueeze(-1), expo.view(1, 1, -1))          # (B,m,n)
        out = (V * coeffs.unsqueeze(1)).sum(-1)          # (B, m)
        return out.to(torch.float32)


# --- input generators (random CUDA tensors; ints int64, floats float32) -------

def ntt_inputs(device="cuda", seed=0, B=64, n=N, q=Q):
    g = torch.Generator(device=device).manual_seed(seed)
    a = torch.randint(0, q, (B, n), generator=g, device=device, dtype=torch.int64)
    return [a]


def polymult_inputs(device="cuda", seed=0, B=64, n=N, q=Q):
    g = torch.Generator(device=device).manual_seed(seed)
    f = torch.randint(0, q, (B, n), generator=g, device=device, dtype=torch.int64)
    gg = torch.randint(0, q, (B, n), generator=g, device=device, dtype=torch.int64)
    return [f, gg]


def eval_inputs(device="cuda", seed=0, B=64, n=N, m=256):
    g = torch.Generator(device=device).manual_seed(seed)
    # keep coeffs small and points in [-1, 1] so the Vandermonde stays finite
    coeffs = 0.5 * torch.randn((B, n), generator=g, device=device, dtype=torch.float32)
    points = 2.0 * torch.rand((B, m), generator=g, device=device, dtype=torch.float32) - 1.0
    return [coeffs, points]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "ntt_forward":            (lambda: NTTForward(),        ntt_inputs),
    "poly_mult_negacyclic":   (lambda: PolyMultNegacyclic(), polymult_inputs),
    "multipoint_eval":        (lambda: MultipointEval(),    eval_inputs),
}


# --- CPU self-test vs independent brute-force oracles -------------------------
if __name__ == "__main__":
    import numpy as np

    ok = True

    def check(name, a, b, atol=1e-4, rtol=1e-4):
        global ok
        good = torch.allclose(a, b, atol=atol, rtol=rtol)
        ok = ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}")

    # ---- ntt_forward vs a direct double-loop modular DFT on one element ----
    a = torch.randint(0, Q, (8, N), dtype=torch.int64)
    A = NTTForward()(a)                                  # (8, N) float32 residues
    # brute-force oracle on row 0: A0[k] = sum_j a0[j] * omega^(jk) mod q
    a0 = a[0].tolist()
    A0 = []
    for k in range(N):
        acc = 0
        for j in range(N):
            acc += a0[j] * pow(OMEGA, (j * k) % N, Q)
        A0.append(acc % Q)
    check("ntt_forward", A[0], torch.tensor(A0, dtype=torch.float32))

    # ---- poly_mult_negacyclic vs numpy schoolbook negacyclic conv on one el ----
    f = torch.randint(0, Q, (8, N), dtype=torch.int64)
    g = torch.randint(0, Q, (8, N), dtype=torch.int64)
    h = PolyMultNegacyclic()(f, g)                       # (8, N) float32 residues
    fi = f[0].numpy().astype(np.int64)
    gi = g[0].numpy().astype(np.int64)
    h0 = np.zeros(N, dtype=np.int64)
    for i in range(N):
        for j in range(N):
            k = i + j
            if k < N:
                h0[k] += fi[i] * gi[j]                   # x^k term
            else:
                h0[k - N] -= fi[i] * gi[j]               # x^n = -1 fold
    h0 = ((h0 % Q) + Q) % Q
    check("poly_mult_negacyclic", h[0], torch.tensor(h0.astype(np.float32)))

    # ---- multipoint_eval vs numpy.polyval (reverse coeff order) on one el ----
    coeffs = 0.5 * torch.randn(8, N, dtype=torch.float32)
    points = 2.0 * torch.rand(8, 256, dtype=torch.float32) - 1.0
    out = MultipointEval()(coeffs, points)              # (8, 256) float32
    # polyval expects highest-degree-first: reverse our ascending coeffs
    ref0 = np.polyval(coeffs[0].numpy()[::-1], points[0].numpy())
    check("multipoint_eval", out[0], torch.tensor(ref0, dtype=torch.float32),
          atol=1e-3, rtol=1e-3)

    print("ALL PASS" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)
