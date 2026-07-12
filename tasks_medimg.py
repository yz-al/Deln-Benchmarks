"""
KernelBench-style reference tasks for medical-imaging / radiology compute.

Same contract as `tasks.py` / `tasks_stats.py`: each task is a PyTorch reference
(the *correctness + speed oracle*, exactly like KernelBench — a candidate kernel
must match this output on random inputs and is scored by speedup over this
torch-eager baseline). `export_kernelbench.py` turns these into per-op KernelBench
task files; the self-contained evaluator in `evaluator.py` also consumes them.

These ops target the Tier A/B "CPU-only -> GPU" radiology workloads: CT/PET/MRI
reconstruction primitives (Radon backprojection, NUFFT gridding, MLEM/EM update),
image denoising (non-local means), and registration scoring (mutual information).
Each is a small fixed pipeline of dense/scatter/gather ops that maps cleanly onto
a GPU kernel — the right target for Wafer/Luminal generation.

`forward` is written in PLAIN, composed torch. The `__main__` self-test checks
each op against an INDEPENDENT brute-force numpy/scipy oracle on CPU float64.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-8


# --- one nn.Module per medical-imaging op (torch reference / oracle) ----------

class RadonBackprojection(nn.Module):
    # Unfiltered CT backprojection: smear each sinogram row back across the image.
    # For pixel (x, y) in [-1, 1]^2 and angle theta, t = x*cos + y*sin, map t in
    # [-1, 1] to the nearest detector bin, accumulate sinogram[b, a, det] over a.
    def __init__(self, H=64, W=64):
        super().__init__(); self.H = H; self.W = W

    def forward(self, sinogram, angles):               # sino: (B, A, D), angles: (A,)
        B, A, D = sinogram.shape
        H, W = self.H, self.W
        dev, dt = sinogram.device, sinogram.dtype
        xs = torch.linspace(-1.0, 1.0, W, device=dev, dtype=dt)   # columns -> x
        ys = torch.linspace(-1.0, 1.0, H, device=dev, dtype=dt)   # rows    -> y
        Y, X = torch.meshgrid(ys, xs, indexing="ij")   # (H, W) each
        cos = torch.cos(angles); sin = torch.sin(angles)          # (A,)
        # t[a, i, j] = x*cos + y*sin
        t = X[None] * cos[:, None, None] + Y[None] * sin[:, None, None]   # (A, H, W)
        det = torch.round((t + 1.0) * 0.5 * (D - 1)).long().clamp_(0, D - 1)   # (A, H, W)
        det = det.reshape(A, H * W)
        det_exp = det.unsqueeze(0).expand(B, A, H * W)             # (B, A, H*W)
        gathered = torch.gather(sinogram, 2, det_exp)             # (B, A, H*W)
        return gathered.sum(1).reshape(B, H, W)                    # (B, H, W)


class NufftGridding(nn.Module):
    # Type-1 (adjoint) NUFFT core: bilinear scatter of non-uniform samples onto a
    # uniform GxG k-space grid. kloc in [-0.5, 0.5) maps to grid coord (kloc+0.5)*G
    # in [0, G); each sample splats to its 4 neighbours with bilinear weights.
    def __init__(self, G=64):
        super().__init__(); self.G = G

    def forward(self, samples, klocs):                 # samples: (B,M), klocs: (B,M,2)
        B, M = samples.shape
        G = self.G
        coord = (klocs + 0.5) * G                       # (B, M, 2) in [0, G)
        cx, cy = coord[..., 0], coord[..., 1]           # (B, M) each
        x0 = torch.floor(cx); y0 = torch.floor(cy)
        fx = cx - x0; fy = cy - y0                       # fractional parts
        ix0 = x0.long().clamp_(0, G - 1); iy0 = y0.long().clamp_(0, G - 1)
        ix1 = (x0.long() + 1).clamp_(0, G - 1); iy1 = (y0.long() + 1).clamp_(0, G - 1)
        out = torch.zeros(B, G * G, device=samples.device, dtype=samples.dtype)
        for (ix, iy, wx, wy) in (
            (ix0, iy0, 1 - fx, 1 - fy),
            (ix1, iy0, fx, 1 - fy),
            (ix0, iy1, 1 - fx, fy),
            (ix1, iy1, fx, fy),
        ):
            idx = ix * G + iy                            # (B, M) flat grid index
            out.scatter_add_(1, idx, wx * wy * samples)
        return out.reshape(B, G, G)                      # (B, G, G)


class NonLocalMeans(nn.Module):
    # Non-local-means denoising. For each pixel, average the centre intensities of
    # neighbours in a (2s+1)^2 search window, weighted by exp(-d^2 / h^2) where d
    # is the mean squared patch difference over a (2p+1)^2 patch. Reflect borders.
    def __init__(self, p=1, s=3, h=0.1):
        super().__init__(); self.p = p; self.s = s; self.h = h

    def forward(self, image):                          # image: (B, H, W)
        B, H, W = image.shape
        p, s, h = self.p, self.s, self.h
        pad = p + s
        P = F.pad(image.unsqueeze(1), (pad, pad, pad, pad), mode="reflect").squeeze(1)
        npatch = (2 * p + 1) ** 2
        num = torch.zeros(B, H, W, device=image.device, dtype=image.dtype)
        den = torch.zeros(B, H, W, device=image.device, dtype=image.dtype)
        for di in range(-s, s + 1):
            for dj in range(-s, s + 1):
                # mean squared patch difference between centre and shifted patch
                acc = torch.zeros(B, H, W, device=image.device, dtype=image.dtype)
                for u in range(-p, p + 1):
                    for v in range(-p, p + 1):
                        c = P[:, pad + u:pad + u + H, pad + v:pad + v + W]
                        nb = P[:, pad + di + u:pad + di + u + H,
                               pad + dj + v:pad + dj + v + W]
                        d = c - nb
                        acc = acc + d * d
                mse = acc / npatch
                w = torch.exp(-(mse * mse) / (h * h))
                center = P[:, pad + di:pad + di + H, pad + dj:pad + dj + W]
                num = num + w * center
                den = den + w
        return num / den                                # (B, H, W)


class MlemUpdate(nn.Module):
    # One MLEM/EM (maximum-likelihood expectation-maximization) reconstruction
    # iteration for emission tomography (PET/SPECT). A is the (P, V) system matrix.
    def forward(self, y, x, A):                        # y:(B,P), x:(B,V), A:(P,V)
        fwd = x @ A.t()                                 # (B, P) forward projection
        ratio = y / (fwd + EPS)                          # (B, P) measured / expected
        back = ratio @ A                                 # (B, V) backprojection
        sens = A.sum(0)                                  # (V,)   sensitivity image
        return x * back / (sens + EPS)                   # (B, V)


class MIRegistrationScore(nn.Module):
    # Mutual information between two images via a joint intensity histogram.
    # Intensities in [0, 1) are hard-binned; MI = sum p_ab log(p_ab / (p_a p_b)).
    def __init__(self, bins=32):
        super().__init__(); self.bins = bins

    def forward(self, imgA, imgB):                     # imgA, imgB: (B, H, W), [0,1)
        B = imgA.shape[0]
        bins = self.bins
        ia = (imgA * bins).floor().long().clamp_(0, bins - 1).reshape(B, -1)
        ib = (imgB * bins).floor().long().clamp_(0, bins - 1).reshape(B, -1)
        flat = ia * bins + ib                            # (B, N) joint bin index
        ones = torch.ones_like(flat, dtype=imgA.dtype)
        joint = torch.zeros(B, bins * bins, device=imgA.device, dtype=imgA.dtype)
        joint.scatter_add_(1, flat, ones)
        joint = joint.reshape(B, bins, bins)
        N = flat.shape[1]
        p_ab = joint / N                                 # (B, bins, bins)
        p_a = p_ab.sum(2, keepdim=True)                  # (B, bins, 1)
        p_b = p_ab.sum(1, keepdim=True)                  # (B, 1, bins)
        eps = 1e-12
        mi = (p_ab * torch.log((p_ab + eps) / (p_a * p_b + eps))).sum(dim=(1, 2))
        return mi                                        # (B,)


# --- input generators (random, CUDA float32 tensors) -------------------------

def sinogram_inputs(device="cuda", seed=0, B=8, A=64, D=64):
    g = torch.Generator(device=device).manual_seed(seed)
    sino = torch.rand((B, A, D), generator=g, device=device, dtype=torch.float32)
    angles = torch.linspace(0.0, math.pi, A, device=device, dtype=torch.float32)
    return [sino, angles]


def nufft_inputs(device="cuda", seed=0, B=8, M=1024):
    g = torch.Generator(device=device).manual_seed(seed)
    samples = torch.randn((B, M), generator=g, device=device, dtype=torch.float32)
    klocs = torch.rand((B, M, 2), generator=g, device=device, dtype=torch.float32) - 0.5
    return [samples, klocs]


def image_inputs(device="cuda", seed=0, B=8, H=32, W=32):
    g = torch.Generator(device=device).manual_seed(seed)
    return [torch.rand((B, H, W), generator=g, device=device, dtype=torch.float32)]


def mlem_inputs(device="cuda", seed=0, B=8, P=256, V=256):
    g = torch.Generator(device=device).manual_seed(seed)
    y = torch.rand((B, P), generator=g, device=device, dtype=torch.float32)
    x = torch.rand((B, V), generator=g, device=device, dtype=torch.float32) + 0.1
    A = torch.rand((P, V), generator=g, device=device, dtype=torch.float32)
    return [y, x, A]


def mi_inputs(device="cuda", seed=0, B=8, H=64, W=64):
    g = torch.Generator(device=device).manual_seed(seed)
    imgA = torch.rand((B, H, W), generator=g, device=device, dtype=torch.float32)
    imgB = torch.rand((B, H, W), generator=g, device=device, dtype=torch.float32)
    return [imgA, imgB]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "radon_backprojection": (lambda: RadonBackprojection(),  sinogram_inputs),
    "nufft_gridding":       (lambda: NufftGridding(),        nufft_inputs),
    "nonlocal_means":       (lambda: NonLocalMeans(),        image_inputs),
    "mlem_update":          (lambda: MlemUpdate(),           mlem_inputs),
    "mi_registration_score": (lambda: MIRegistrationScore(), mi_inputs),
}


# --- CPU self-test vs independent brute-force oracles ------------------------
if __name__ == "__main__":
    import numpy as np

    torch.manual_seed(0)
    np.random.seed(0)
    ok = True

    def check(name, a, b, atol=1e-4, rtol=1e-4):
        global ok
        a = a.detach().to(torch.float64)
        b = torch.as_tensor(b, dtype=torch.float64)
        good = torch.allclose(a, b, atol=atol, rtol=rtol)
        ok = ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}")

    # --- radon_backprojection: numpy nested loop, nearest-neighbour ----------
    B, A, D, H, W = 3, 64, 64, 64, 64
    sino = torch.rand(B, A, D, dtype=torch.float64)
    angles = torch.linspace(0.0, math.pi, A, dtype=torch.float64)
    out = RadonBackprojection(H, W)(sino, angles)
    s0 = sino[0].numpy(); ang = angles.numpy()
    xs = np.linspace(-1.0, 1.0, W); ys = np.linspace(-1.0, 1.0, H)
    ref = np.zeros((H, W))
    for i in range(H):
        for j in range(W):
            acc = 0.0
            for a in range(A):
                t = xs[j] * math.cos(ang[a]) + ys[i] * math.sin(ang[a])
                det = int(np.round((t + 1.0) * 0.5 * (D - 1)))
                det = min(max(det, 0), D - 1)
                acc += s0[a, det]
            ref[i, j] = acc
    check("radon_backprojection", out[0], ref)

    # --- nufft_gridding: numpy bilinear scatter-add --------------------------
    B, M, G = 3, 512, 64
    samples = torch.randn(B, M, dtype=torch.float64)
    klocs = torch.rand(B, M, 2, dtype=torch.float64) - 0.5
    out = NufftGridding(G)(samples, klocs)
    smp = samples[0].numpy(); kl = klocs[0].numpy()
    ref = np.zeros((G, G))
    for m in range(M):
        cx = (kl[m, 0] + 0.5) * G; cy = (kl[m, 1] + 0.5) * G
        x0 = math.floor(cx); y0 = math.floor(cy)
        fx = cx - x0; fy = cy - y0
        ix0 = min(max(x0, 0), G - 1); iy0 = min(max(y0, 0), G - 1)
        ix1 = min(max(x0 + 1, 0), G - 1); iy1 = min(max(y0 + 1, 0), G - 1)
        ref[ix0, iy0] += (1 - fx) * (1 - fy) * smp[m]
        ref[ix1, iy0] += fx * (1 - fy) * smp[m]
        ref[ix0, iy1] += (1 - fx) * fy * smp[m]
        ref[ix1, iy1] += fx * fy * smp[m]
    check("nufft_gridding", out[0], ref)

    # --- nonlocal_means: numpy brute-force NLM, reflect borders --------------
    B, HH, WW, p, s, h = 3, 32, 32, 1, 3, 0.1
    img = torch.rand(B, HH, WW, dtype=torch.float64)
    out = NonLocalMeans(p, s, h)(img)
    im = img[0].numpy()
    pad = p + s
    Pimg = np.pad(im, pad, mode="reflect")
    npatch = (2 * p + 1) ** 2
    ref = np.zeros((HH, WW))
    for i in range(HH):
        for j in range(WW):
            ci, cj = i + pad, j + pad
            num = den = 0.0
            for di in range(-s, s + 1):
                for dj in range(-s, s + 1):
                    ni, nj = ci + di, cj + dj
                    acc = 0.0
                    for u in range(-p, p + 1):
                        for v in range(-p, p + 1):
                            d = Pimg[ci + u, cj + v] - Pimg[ni + u, nj + v]
                            acc += d * d
                    mse = acc / npatch
                    w = math.exp(-(mse * mse) / (h * h))
                    num += w * Pimg[ni, nj]
                    den += w
            ref[i, j] = num / den
    check("nonlocal_means", out[0], ref)

    # --- mlem_update: numpy on one element -----------------------------------
    B, Pp, V = 3, 256, 256
    y = torch.rand(B, Pp, dtype=torch.float64)
    x = torch.rand(B, V, dtype=torch.float64) + 0.1
    Amat = torch.rand(Pp, V, dtype=torch.float64)
    out = MlemUpdate()(y, x, Amat)
    yn = y[0].numpy(); xn = x[0].numpy(); An = Amat.numpy()
    fwd = xn @ An.T
    ratio = yn / (fwd + 1e-8)
    back = ratio @ An
    sens = An.sum(0)
    ref = xn * back / (sens + 1e-8)
    check("mlem_update", out[0], ref)

    # --- mi_registration_score: numpy histogram2d + MI -----------------------
    B, HH, WW, bins = 3, 64, 64, 32
    imgA = torch.rand(B, HH, WW, dtype=torch.float64)
    imgB = torch.rand(B, HH, WW, dtype=torch.float64)
    out = MIRegistrationScore(bins)(imgA, imgB)
    a = imgA[0].numpy().ravel(); b = imgB[0].numpy().ravel()
    hj, _, _ = np.histogram2d(a, b, bins=bins, range=[[0.0, 1.0], [0.0, 1.0]])
    p_ab = hj / hj.sum()
    p_a = p_ab.sum(1, keepdims=True); p_b = p_ab.sum(0, keepdims=True)
    nz = p_ab > 0
    ref = float(np.sum(p_ab[nz] * np.log(p_ab[nz] / (p_a * p_b)[nz])))
    check("mi_registration_score", out[0], torch.tensor(ref))

    print("ALL PASS" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)
