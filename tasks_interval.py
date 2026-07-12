"""
KernelBench-style reference tasks for interval-arithmetic operations.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). An interval is represented as
a pair of tensors (lo, hi) with lo <= hi elementwise; every op below is a single
forward pass over elementwise / batched shapes that maps cleanly onto one GPU
kernel — the right target for Wafer/Luminal generation.

NOTE ON ROUNDING: plain torch has no directed (outward) rounding — every op here
uses the hardware's default round-to-nearest. So these modules are the
*round-to-nearest* interval ops: mathematically correct interval formulas, but
NOT a guaranteed enclosure, because a rounded endpoint can fall just inside the
true interval. A fused custom kernel would ADD directed rounding (round lo toward
-inf, round hi toward +inf) to make the interval a sound enclosure. Here these
references serve purely as the correctness + speed baseline (the fusion target);
the candidate kernel matches these round-to-nearest values and adds the outward
rounding on top.
"""
import torch
import torch.nn as nn


# --- one nn.Module per interval op (torch reference / KernelBench oracle) -----
# Intervals are passed/returned as separate (lo, hi) tensors.

class IntervalAdd(nn.Module):
    # [alo, ahi] + [blo, bhi] = [alo + blo, ahi + bhi]
    def forward(self, alo, ahi, blo, bhi):
        return torch.stack([alo + blo, ahi + bhi], dim=-1)


class IntervalSubtract(nn.Module):
    # [alo, ahi] - [blo, bhi] = [alo - bhi, ahi - blo]
    def forward(self, alo, ahi, blo, bhi):
        return torch.stack([alo - bhi, ahi - blo], dim=-1)


class IntervalMultiply(nn.Module):
    # [alo, ahi] * [blo, bhi] = [min(P), max(P)], P = {alo*blo, alo*bhi, ahi*blo, ahi*bhi}
    def forward(self, alo, ahi, blo, bhi):
        prods = torch.stack([alo * blo, alo * bhi, ahi * blo, ahi * bhi], dim=0)
        return torch.stack([prods.amin(0), prods.amax(0)], dim=-1)


class IntervalDotProduct(nn.Module):
    # interval dot product over the last axis: sum of elementwise interval products
    def forward(self, alo, ahi, blo, bhi):
        prods = torch.stack([alo * blo, alo * bhi, ahi * blo, ahi * bhi], dim=0)
        return torch.stack([prods.amin(0).sum(-1), prods.amax(0).sum(-1)], dim=-1)


class IntervalMatVec(nn.Module):
    # interval matrix [Alo, Ahi] (M, N) times interval vector [xlo, xhi] (N,) -> (M,)
    # out_i = sum_j [A_ij] * [x_j], summing the endpoint-min/max products over j
    def forward(self, Alo, Ahi, xlo, xhi):
        xlo = xlo.unsqueeze(-2)                     # (1, N) broadcast over rows
        xhi = xhi.unsqueeze(-2)
        prods = torch.stack(
            [Alo * xlo, Alo * xhi, Ahi * xlo, Ahi * xhi], dim=0
        )                                           # (4, M, N)
        return torch.stack([prods.amin(0).sum(-1), prods.amax(0).sum(-1)], dim=-1)


# --- input generators (random intervals, lo <= hi, CUDA float32) --------------

def _interval(shape, device, seed):
    # center +/- positive half-width => guaranteed lo <= hi
    g = torch.Generator(device=device).manual_seed(seed)
    center = torch.randn(shape, generator=g, device=device, dtype=torch.float32)
    width = torch.rand(shape, generator=g, device=device, dtype=torch.float32)
    return center - width, center + width


def two_interval_inputs(device="cuda", seed=0, B=1 << 10, D=1 << 10):
    alo, ahi = _interval((B, D), device, seed)
    blo, bhi = _interval((B, D), device, seed + 1)
    return [alo, ahi, blo, bhi]


def dot_inputs(device="cuda", seed=0, B=4096, D=256):
    alo, ahi = _interval((B, D), device, seed)
    blo, bhi = _interval((B, D), device, seed + 1)
    return [alo, ahi, blo, bhi]


def matvec_inputs(device="cuda", seed=0, M=512, N=512):
    Alo, Ahi = _interval((M, N), device, seed)
    xlo, xhi = _interval((N,), device, seed + 1)
    return [Alo, Ahi, xlo, xhi]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "interval_add":      (lambda: IntervalAdd(),      two_interval_inputs),
    "interval_subtract": (lambda: IntervalSubtract(), two_interval_inputs),
    "interval_multiply": (lambda: IntervalMultiply(), two_interval_inputs),
    "interval_dot":      (lambda: IntervalDotProduct(), dot_inputs),
    "interval_matvec":   (lambda: IntervalMatVec(),   matvec_inputs),
}


# --- CPU self-test: modules vs independent torch ground truth ------------------
if __name__ == "__main__":
    torch.manual_seed(0)

    def gt_min4(a, b, c, d):
        return torch.minimum(torch.minimum(a, b), torch.minimum(c, d))

    def gt_max4(a, b, c, d):
        return torch.maximum(torch.maximum(a, b), torch.maximum(c, d))

    # small elementwise intervals
    alo, ahi = _interval((8, 16), "cpu", 0)
    blo, bhi = _interval((8, 16), "cpu", 1)

    # forward() now returns a single tensor with lo/hi stacked on a new last axis;
    # unpack via [..., 0] (lower) and [..., 1] (upper) for the oracle comparisons.

    # interval add
    out = IntervalAdd()(alo, ahi, blo, bhi)
    lo, hi = out[..., 0], out[..., 1]
    assert torch.allclose(lo, alo + blo) and torch.allclose(hi, ahi + bhi)

    # interval subtract
    out = IntervalSubtract()(alo, ahi, blo, bhi)
    lo, hi = out[..., 0], out[..., 1]
    assert torch.allclose(lo, alo - bhi) and torch.allclose(hi, ahi - blo)

    # interval multiply
    out = IntervalMultiply()(alo, ahi, blo, bhi)
    lo, hi = out[..., 0], out[..., 1]
    p = (alo * blo, alo * bhi, ahi * blo, ahi * bhi)
    assert torch.allclose(lo, gt_min4(*p)) and torch.allclose(hi, gt_max4(*p))
    assert (lo <= hi + 1e-6).all()

    # interval dot product over last axis
    out = IntervalDotProduct()(alo, ahi, blo, bhi)
    lo, hi = out[..., 0], out[..., 1]
    assert torch.allclose(lo, gt_min4(*p).sum(-1))
    assert torch.allclose(hi, gt_max4(*p).sum(-1))

    # interval matrix-vector
    Alo, Ahi = _interval((6, 5), "cpu", 2)
    xlo, xhi = _interval((5,), "cpu", 3)
    out = IntervalMatVec()(Alo, Ahi, xlo, xhi)
    lo, hi = out[..., 0], out[..., 1]
    lo_ref = torch.empty(6)
    hi_ref = torch.empty(6)
    for i in range(6):
        acc_lo = torch.zeros(())
        acc_hi = torch.zeros(())
        for j in range(5):
            q = (Alo[i, j] * xlo[j], Alo[i, j] * xhi[j],
                 Ahi[i, j] * xlo[j], Ahi[i, j] * xhi[j])
            acc_lo = acc_lo + gt_min4(*q)
            acc_hi = acc_hi + gt_max4(*q)
        lo_ref[i] = acc_lo
        hi_ref[i] = acc_hi
    assert torch.allclose(lo, lo_ref, atol=1e-5)
    assert torch.allclose(hi, hi_ref, atol=1e-5)

    # registry sanity: every task runs on CPU inputs
    for name, (make_mod, make_inp) in TASKS.items():
        mod = make_mod()
        inp = make_inp(device="cpu")
        out = mod(*inp)
        assert isinstance(out, torch.Tensor) and out.shape[-1] == 2, name
        assert (out[..., 0] <= out[..., 1] + 1e-4).all(), name

    print("tasks_interval self-test passed:", list(TASKS))
