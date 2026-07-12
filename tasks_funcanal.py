"""
KernelBench-style reference tasks for the functional-analysis operations.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

Every op here is a single forward pass built from dense / FFT / conv primitives
that map cleanly onto a small number of GPU kernels -- the right target for
Wafer/Luminal generation. Iterative solvers (GMRES/CG on the same operators,
adaptive quadrature) are intentionally excluded from the kernel-gen loop; they
are multi-kernel algorithms, benchmarked separately in ../bench/.

Ops:
  * IntegralOperatorMatvec   -- quadrature discretisation of a Fredholm integral
                                operator, K @ (w * f) with a smooth Gaussian kernel.
  * GrunwaldLetnikovFracDeriv-- fractional derivative (order alpha) as a causal
                                weighted convolution with the GL binomial weights.
  * PseudoDifferentialOperator- Fourier-multiplier operator, applying the symbol
                                (1 + k^2)^(s/2) via rfft / irfft.
  * NystromFredholmResidual  -- residual of a 2nd-kind Fredholm equation,
                                f - lambda * K @ (w * f)  (Nystrom discretisation).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# --- one nn.Module per functional-analysis op (torch reference / KernelBench oracle) ---

class IntegralOperatorMatvec(nn.Module):
    # Quadrature matvec of a Fredholm integral operator:
    #   (K f)(x_i) = sum_j K(x_i, x_j) w_j f(x_j),   K(x,y) = exp(-(x-y)^2)
    def forward(self, x, w, f):                       # x,w,f: (N,)
        K = torch.exp(-(x[:, None] - x[None, :]) ** 2)  # (N, N) smooth kernel
        return K @ (w * f)                            # (N,)


class GrunwaldLetnikovFracDeriv(nn.Module):
    # Grunwald-Letnikov fractional derivative of order alpha:
    #   D^a f(x_n) ~= h^{-a} sum_{k=0}^{M-1} g_k f(x_{n-k}),  g_k = (-1)^k C(a,k)
    # implemented as a fixed-weight causal (left-padded) 1D convolution.
    def __init__(self, alpha=0.5, M=64, h=1.0):
        super().__init__()
        self.alpha = alpha
        self.M = M
        self.h = h
        g = torch.empty(M, dtype=torch.float32)
        g[0] = 1.0
        for k in range(1, M):                         # g_k = g_{k-1} (1 - (a+1)/k)
            g[k] = g[k - 1] * (1.0 - (alpha + 1.0) / k)
        # conv1d is cross-correlation: flip so tap j uses g_{M-1-j} (causal order).
        self.register_buffer("weight", g.flip(0).view(1, 1, M))

    def forward(self, f):                              # f: (N,)
        scale = self.h ** (-self.alpha)
        x = F.pad(f.view(1, 1, -1), (self.M - 1, 0))   # left-pad by M-1 (causal)
        y = F.conv1d(x, self.weight * scale)
        return y.view(-1)                             # (N,)


class PseudoDifferentialOperator(nn.Module):
    # Fourier-multiplier (pseudo-differential) operator with symbol
    #   a(k) = (1 + k^2)^(s/2)   applied via  irfft( a(k) * rfft(f) ).
    # s = 2 is the Helmholtz/Bessel-potential operator (1 - d^2/dx^2).
    def __init__(self, s=1.0, L=2.0 * math.pi):
        super().__init__()
        self.s = s
        self.L = L

    def forward(self, f):                              # f: (N,) real field
        N = f.shape[-1]
        k = 2.0 * math.pi * torch.fft.rfftfreq(N, d=self.L / N,
                                               dtype=f.dtype, device=f.device)
        symbol = (1.0 + k * k).pow(self.s / 2.0)       # real multiplier
        return torch.fft.irfft(torch.fft.rfft(f) * symbol, n=N)


class NystromFredholmResidual(nn.Module):
    # Residual apply of a Fredholm equation of the 2nd kind (Nystrom):
    #   r = f - lambda * K @ (w * f),   K(x,y) = exp(-(x-y)^2)
    def __init__(self, lam=0.5):
        super().__init__()
        self.lam = lam

    def forward(self, x, w, f):                       # x,w,f: (N,)
        K = torch.exp(-(x[:, None] - x[None, :]) ** 2)
        return f - self.lam * (K @ (w * f))


# --- input generators (random CUDA float32 tensors) --------------------------

def operator_inputs(device="cuda", seed=0, N=4096, L=1.0):
    # quadrature grid on [0, L]: nodes x, uniform weights w, random field f
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.linspace(0.0, L, N, device=device, dtype=torch.float32)
    h = L / (N - 1)
    w = torch.full((N,), h, device=device, dtype=torch.float32)
    f = torch.rand(N, generator=g, device=device, dtype=torch.float32)
    return [x, w, f]


def field_inputs(device="cuda", seed=0, N=1 << 20, L=2.0 * math.pi):
    # smooth 1D field (sinusoid + small noise) on a periodic grid [0, L)
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.linspace(0.0, L, N + 1, device=device, dtype=torch.float32)[:-1]
    f = torch.sin(x) + 0.1 * torch.rand(N, generator=g, device=device, dtype=torch.float32)
    return [f]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "integral_operator_matvec":     (lambda: IntegralOperatorMatvec(),        operator_inputs),
    "grunwald_letnikov_frac_deriv": (lambda: GrunwaldLetnikovFracDeriv(0.5),  field_inputs),
    "pseudo_differential_operator": (lambda: PseudoDifferentialOperator(1.0), field_inputs),
    "nystrom_fredholm_residual":    (lambda: NystromFredholmResidual(0.5),    operator_inputs),
}


if __name__ == "__main__":
    # --- CPU self-tests (correct torch math) ---
    torch.manual_seed(0)
    dev = "cpu"

    # 1) Spectral derivative sanity: d/dx sin(x) = cos(x) via the same FFT machinery
    #    the pseudo-differential operator uses (symbol i*k instead of (1+k^2)^(s/2)).
    #    (float64: (1+k^2)^(s/2) amplifies high-k round-off, so use double here).
    N = 1024
    L = 2.0 * math.pi
    x = torch.linspace(0.0, L, N + 1, dtype=torch.float64)[:-1]
    f = torch.sin(x)
    k = 2.0 * math.pi * torch.fft.rfftfreq(N, d=L / N, dtype=torch.float64)
    df = torch.fft.irfft(1j * k * torch.fft.rfft(f), n=N)
    assert torch.allclose(df, torch.cos(x), atol=1e-8), "spectral derivative != cos"

    # 2) Pseudo-differential operator: s=0 is the identity multiplier a(k)=1.
    op0 = PseudoDifferentialOperator(s=0.0, L=L)
    assert torch.allclose(op0(f), f, atol=1e-10), "s=0 symbol is not identity"
    # s=2 gives (1 - d^2/dx^2) sin(x) = sin(x) + sin(x) = 2 sin(x) (k=1 mode).
    op2 = PseudoDifferentialOperator(s=2.0, L=L)
    assert torch.allclose(op2(f), 2.0 * f, atol=1e-8), "(1-d^2/dx^2) sin != 2 sin"

    # 3) Grunwald-Letnikov: conv path matches the explicit causal weighted sum.
    gl = GrunwaldLetnikovFracDeriv(alpha=0.5, M=8, h=0.5)
    sig = torch.randn(32)
    out = gl(sig)
    g = gl.weight.flip(2).view(-1) * (gl.h ** (-gl.alpha))  # undo flip -> g_k * h^{-a}
    ref = torch.stack([
        sum(g[kk] * sig[n - kk] for kk in range(min(gl.M, n + 1)))
        for n in range(sig.numel())
    ])
    assert torch.allclose(out, ref, atol=1e-5), "GL conv != direct GL sum"

    # 4) Integral operator + Nystrom residual match an explicit construction.
    xi, wi, fi = operator_inputs(device=dev, N=128)
    Kref = torch.exp(-(xi[:, None] - xi[None, :]) ** 2)
    assert torch.allclose(IntegralOperatorMatvec()(xi, wi, fi),
                          Kref @ (wi * fi), atol=1e-5), "K matvec mismatch"
    lam = 0.5
    assert torch.allclose(NystromFredholmResidual(lam)(xi, wi, fi),
                          fi - lam * (Kref @ (wi * fi)), atol=1e-5), "Nystrom residual mismatch"

    # 5) Every registered task runs end-to-end on CPU (small sizes).
    for name, (make, gen) in TASKS.items():
        n = 256 if name.endswith(("matvec", "residual")) else 4096
        y = make()(*gen(device=dev, N=n))
        assert torch.isfinite(y).all(), f"{name} produced non-finite output"
        print(f"ok  {name:32s} -> {tuple(y.shape)}")

    print("all functional-analysis self-tests passed")
