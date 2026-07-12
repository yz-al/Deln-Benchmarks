"""
KernelBench-style reference tasks for biological sequence algorithms (Tier A:
the canonical bio GPU wins — pairwise alignment DP and k-mer counting).

Same contract as `tasks.py` / `tasks_stats.py`: each task is a PyTorch reference
(the *correctness + speed oracle*, exactly like KernelBench — a candidate kernel
must match this output on random inputs and is scored by speedup over this
torch-eager baseline). `export_kernelbench.py` turns these into per-op
KernelBench task files; the self-contained evaluator in `evaluator.py` also
consumes them directly.

These are Tier A biological-sequence ops: batched Smith-Waterman (local
alignment), Needleman-Wunsch (global alignment), and k-mer counting. The
alignment `forward`s are written as an INTENTIONALLY slow torch-eager baseline:
a Python loop over one axis (columns) doing fully vectorized updates across the
batch and the other axis (the classic anti-diagonal / row DP). That Python-level
loop is precisely the thing a fused GPU kernel is supposed to beat.

`forward` is written in PLAIN, composed torch. The `__main__` self-test checks
each op against an INDEPENDENT nested-loop numpy oracle on one small batch
element.
"""
import torch
import torch.nn as nn


# --- one nn.Module per biological-sequence op (torch reference / oracle) ------

class SmithWaterman(nn.Module):
    # batched local alignment (Smith-Waterman), linear gap penalty.
    # H[i,j] = max(0, H[i-1,j-1]+s(a_i,b_j), H[i-1,j]+gap, H[i,j-1]+gap)
    # returns the max over the whole H matrix per batch element.
    def __init__(self, match=2, mismatch=-1, gap=-2):
        super().__init__()
        self.match, self.mismatch, self.gap = match, mismatch, gap

    def forward(self, a, b):                            # a: (B, La), b: (B, Lb) int64
        B, La = a.shape
        Lb = b.shape[1]
        dev, dt = a.device, torch.float32
        # prev = H[i-1, :]  (length Lb+1, all zeros at the top border)
        prev = torch.zeros((B, Lb + 1), device=dev, dtype=dt)
        run_max = torch.zeros((B,), device=dev, dtype=dt)
        for i in range(1, La + 1):                      # loop over rows (one axis)
            # vectorized similarity of a_i against every column of b (the batch + Lb axes)
            ai = a[:, i - 1].unsqueeze(1)               # (B, 1)
            sim = torch.where(ai == b,
                              torch.full_like(b, self.match, dtype=dt),
                              torch.full_like(b, self.mismatch, dtype=dt))  # (B, Lb)
            diag = prev[:, :-1] + sim                   # H[i-1,j-1] + s   (B, Lb)
            up = prev[:, 1:] + self.gap                 # H[i-1,j]  + gap  (B, Lb)
            # left dependency (H[i,j-1]) is intra-row -> scan the columns
            cur = torch.zeros((B, Lb + 1), device=dev, dtype=dt)
            for j in range(1, Lb + 1):
                v = torch.maximum(diag[:, j - 1], up[:, j - 1])
                v = torch.maximum(v, cur[:, j - 1] + self.gap)
                v = torch.clamp_min(v, 0.0)             # max(0, ...) for local alignment
                cur[:, j] = v
                run_max = torch.maximum(run_max, v)
            prev = cur
        return run_max                                 # (B,) float


class NeedlemanWunsch(nn.Module):
    # batched global alignment (Needleman-Wunsch), linear gap penalty.
    # standard border init H[i,0]=i*gap, H[0,j]=j*gap; no max-with-0.
    # returns the bottom-right cell H[La, Lb] per batch element.
    def __init__(self, match=2, mismatch=-1, gap=-2):
        super().__init__()
        self.match, self.mismatch, self.gap = match, mismatch, gap

    def forward(self, a, b):                            # a: (B, La), b: (B, Lb) int64
        B, La = a.shape
        Lb = b.shape[1]
        dev, dt = a.device, torch.float32
        cols = torch.arange(Lb + 1, device=dev, dtype=dt)
        prev = cols * self.gap                          # H[0, j] = j*gap  (B via broadcast)
        prev = prev.unsqueeze(0).expand(B, -1).contiguous()   # (B, Lb+1)
        for i in range(1, La + 1):                      # loop over rows (one axis)
            ai = a[:, i - 1].unsqueeze(1)               # (B, 1)
            sim = torch.where(ai == b,
                              torch.full_like(b, self.match, dtype=dt),
                              torch.full_like(b, self.mismatch, dtype=dt))  # (B, Lb)
            diag = prev[:, :-1] + sim                   # H[i-1,j-1] + s   (B, Lb)
            up = prev[:, 1:] + self.gap                 # H[i-1,j]  + gap  (B, Lb)
            cur = torch.empty((B, Lb + 1), device=dev, dtype=dt)
            cur[:, 0] = float(i) * self.gap             # H[i, 0] = i*gap
            for j in range(1, Lb + 1):
                v = torch.maximum(diag[:, j - 1], up[:, j - 1])
                v = torch.maximum(v, cur[:, j - 1] + self.gap)   # left dep (intra-row)
                cur[:, j] = v
            prev = cur
        return prev[:, Lb]                              # (B,) float, bottom-right cell


class KmerCount(nn.Module):
    # per-sequence k-mer count histogram. each length-k window is encoded as a
    # base-4 integer in [0, 4^k); returns a (B, 4^k) count histogram.
    def __init__(self, k=5):
        super().__init__()
        self.k = k

    def forward(self, seq):                            # seq: (B, L) int64 in [0, 4)
        k = self.k
        B = seq.shape[0]
        nbins = 4 ** k
        windows = seq.unfold(1, k, 1)                  # (B, L-k+1, k)
        place = (4 ** torch.arange(k - 1, -1, -1, device=seq.device)).to(seq.dtype)  # (k,)
        codes = (windows * place).sum(-1)              # (B, L-k+1) base-4 code per window
        oh = torch.nn.functional.one_hot(codes, num_classes=nbins).to(torch.float32)
        return oh.sum(1)                               # (B, 4^k) float


# --- input generators (random, CUDA int64 sequence tensors) ------------------

def pair_inputs(device="cuda", seed=0, B=64, La=128, Lb=128):
    # two batches of DNA sequences (A/C/G/T -> 0/1/2/3) for pairwise alignment
    g = torch.Generator(device=device).manual_seed(seed)
    a = torch.randint(0, 4, (B, La), generator=g, device=device, dtype=torch.int64)
    b = torch.randint(0, 4, (B, Lb), generator=g, device=device, dtype=torch.int64)
    return [a, b]


def seq_inputs(device="cuda", seed=0, B=64, L=128):
    # one batch of DNA sequences for k-mer counting
    g = torch.Generator(device=device).manual_seed(seed)
    return [torch.randint(0, 4, (B, L), generator=g, device=device, dtype=torch.int64)]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "smith_waterman":   (lambda: SmithWaterman(),  pair_inputs),
    "needleman_wunsch": (lambda: NeedlemanWunsch(), pair_inputs),
    "kmer_count":       (lambda: KmerCount(5),     seq_inputs),
}


# --- CPU self-test vs independent nested-loop numpy oracles ------------------
if __name__ == "__main__":
    import numpy as np
    torch.manual_seed(0)
    ok = True

    def check(name, a, b, atol=1e-4, rtol=1e-4):
        global ok
        good = torch.allclose(a, b, atol=atol, rtol=rtol)
        ok = ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}")

    def sw_oracle(a, b, match=2, mismatch=-1, gap=-2):
        # straightforward nested-loop Smith-Waterman on one sequence pair
        La, Lb = len(a), len(b)
        H = np.zeros((La + 1, Lb + 1), dtype=np.float64)
        best = 0.0
        for i in range(1, La + 1):
            for j in range(1, Lb + 1):
                s = match if a[i - 1] == b[j - 1] else mismatch
                v = max(0.0, H[i - 1, j - 1] + s, H[i - 1, j] + gap, H[i, j - 1] + gap)
                H[i, j] = v
                best = max(best, v)
        return best

    def nw_oracle(a, b, match=2, mismatch=-1, gap=-2):
        # straightforward nested-loop Needleman-Wunsch on one sequence pair
        La, Lb = len(a), len(b)
        H = np.zeros((La + 1, Lb + 1), dtype=np.float64)
        for i in range(La + 1):
            H[i, 0] = i * gap
        for j in range(Lb + 1):
            H[0, j] = j * gap
        for i in range(1, La + 1):
            for j in range(1, Lb + 1):
                s = match if a[i - 1] == b[j - 1] else mismatch
                H[i, j] = max(H[i - 1, j - 1] + s, H[i - 1, j] + gap, H[i, j - 1] + gap)
        return H[La, Lb]

    def kmer_oracle(seq, k=5):
        # straightforward nested-loop k-mer counter on one sequence
        nbins = 4 ** k
        hist = np.zeros(nbins, dtype=np.float64)
        for i in range(len(seq) - k + 1):
            code = 0
            for j in range(k):
                code = code * 4 + int(seq[i + j])
            hist[code] += 1.0
        return hist

    # small CPU tensors (int64 DNA sequences) for the self-test
    B, La, Lb = 4, 24, 20
    a = torch.randint(0, 4, (B, La), dtype=torch.int64)
    b = torch.randint(0, 4, (B, Lb), dtype=torch.int64)

    # smith-waterman  vs  nested-loop numpy SW on element 0
    sw = SmithWaterman()(a, b)
    ref_sw = torch.tensor(sw_oracle(a[0].numpy(), b[0].numpy()), dtype=torch.float32)
    check("smith_waterman", sw[0], ref_sw)

    # needleman-wunsch  vs  nested-loop numpy NW on element 0
    nw = NeedlemanWunsch()(a, b)
    ref_nw = torch.tensor(nw_oracle(a[0].numpy(), b[0].numpy()), dtype=torch.float32)
    check("needleman_wunsch", nw[0], ref_nw)

    # kmer_count  vs  nested-loop numpy k-mer counter on element 0 (4^5 = 1024 bins)
    seq = torch.randint(0, 4, (B, 40), dtype=torch.int64)
    km = KmerCount(5)(seq)
    ref_km = torch.tensor(kmer_oracle(seq[0].numpy(), 5), dtype=torch.float32)
    check("kmer_count", km[0], ref_km)

    print("ALL PASS" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)
