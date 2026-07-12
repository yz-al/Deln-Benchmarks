"""
KernelBench-style reference tasks for the information-theory operations.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

Every op here is an elementwise/reduction shape that maps cleanly onto a single
GPU kernel — the right target for Wafer/Luminal generation. The iterative
info-theory algorithms (Blahut-Arimoto channel capacity / rate-distortion,
transfer entropy) are intentionally excluded from the kernel-gen loop; they are
multi-kernel algorithms, benchmarked separately in ../bench/.
"""
import torch
import torch.nn as nn

EPS = 1e-12


# --- one nn.Module per info-theoretic op (torch reference / KernelBench oracle) ---

class ShannonEntropy(nn.Module):
    # H(p) = -sum p log p   over the last axis, batched
    def forward(self, p):
        return -(p * (p + EPS).log()).sum(-1)


class CrossEntropy(nn.Module):
    # H(p,q) = -sum p log q
    def forward(self, p, q):
        return -(p * (q + EPS).log()).sum(-1)


class KLDivergence(nn.Module):
    # D_KL(p||q) = sum p log(p/q)
    def forward(self, p, q):
        return (p * ((p + EPS).log() - (q + EPS).log())).sum(-1)


class JSDivergence(nn.Module):
    # JS(p,q) = 0.5 KL(p||m) + 0.5 KL(q||m), m = (p+q)/2
    def forward(self, p, q):
        m = 0.5 * (p + q)
        kl_pm = (p * ((p + EPS).log() - (m + EPS).log())).sum(-1)
        kl_qm = (q * ((q + EPS).log() - (m + EPS).log())).sum(-1)
        return 0.5 * kl_pm + 0.5 * kl_qm


class RenyiEntropy(nn.Module):
    # H_a(p) = 1/(1-a) log sum p^a
    def __init__(self, alpha=2.0):
        super().__init__(); self.alpha = alpha
    def forward(self, p):
        a = self.alpha
        return (1.0 / (1.0 - a)) * (p.pow(a).sum(-1) + EPS).log()


class TsallisEntropy(nn.Module):
    # S_q(p) = 1/(q-1) (1 - sum p^q)
    def __init__(self, q=2.0):
        super().__init__(); self.q = q
    def forward(self, p):
        return (1.0 / (self.q - 1.0)) * (1.0 - p.pow(self.q).sum(-1))


class TotalVariation(nn.Module):
    # TV(p,q) = 0.5 sum |p-q|
    def forward(self, p, q):
        return 0.5 * (p - q).abs().sum(-1)


class MutualInformation(nn.Module):
    # I(X;Y) = sum_xy Pxy log( Pxy / (Px Py) )  from a batched joint over (X,Y)
    def forward(self, joint):                      # joint: (B, X, Y), rows sum to 1
        px = joint.sum(-1, keepdim=True)           # (B,X,1)
        py = joint.sum(-2, keepdim=True)           # (B,1,Y)
        return (joint * ((joint + EPS).log() - (px * py + EPS).log())).sum((-1, -2))


class FDivergence(nn.Module):
    # D_f(p||q) = sum q f(p/q); default f(t)=t log t  (=> KL). Chi-squared: f(t)=(t-1)^2
    def __init__(self, kind="kl"):
        super().__init__(); self.kind = kind
    def forward(self, p, q):
        t = (p + EPS) / (q + EPS)
        f = t * t.log() if self.kind == "kl" else (t - 1.0) ** 2
        return (q * f).sum(-1)


# --- input generators (random, normalized distributions) ---------------------

def _simplex(shape, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.rand(shape, generator=g, device=device, dtype=torch.float32) + 1e-3
    return x / x.sum(-1, keepdim=True)


def two_dist_inputs(device="cuda", seed=0, B=1 << 16, D=256):
    return [_simplex((B, D), device, seed), _simplex((B, D), device, seed + 1)]


def one_dist_inputs(device="cuda", seed=0, B=1 << 16, D=256):
    return [_simplex((B, D), device, seed)]


def joint_inputs(device="cuda", seed=0, B=4096, X=64, Y=64):
    g = torch.Generator(device=device).manual_seed(seed)
    j = torch.rand((B, X, Y), generator=g, device=device, dtype=torch.float32) + 1e-3
    return [j / j.sum((-1, -2), keepdim=True)]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "shannon_entropy":    (lambda: ShannonEntropy(),        one_dist_inputs),
    "cross_entropy":      (lambda: CrossEntropy(),          two_dist_inputs),
    "kl_divergence":      (lambda: KLDivergence(),          two_dist_inputs),
    "js_divergence":      (lambda: JSDivergence(),          two_dist_inputs),
    "renyi_entropy":      (lambda: RenyiEntropy(2.0),       one_dist_inputs),
    "tsallis_entropy":    (lambda: TsallisEntropy(2.0),     one_dist_inputs),
    "total_variation":    (lambda: TotalVariation(),        two_dist_inputs),
    "mutual_information": (lambda: MutualInformation(),     joint_inputs),
    "f_divergence":       (lambda: FDivergence("kl"),       two_dist_inputs),
}
