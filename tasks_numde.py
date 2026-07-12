"""
KernelBench-style reference tasks for numerical-differentiation / PDE stencil ops.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

Every op here is a *single* forward pass -- one explicit time step / one operator
application -- built out of tensor slicing, `torch.roll`, and FFTs. These are
deliberately expressed as many small elementwise/shift ops so a single fused GPU
kernel (Wafer/Luminal generation) can beat the torch-eager baseline. The
iterative time-marching loops that wrap these steps are multi-kernel algorithms
and are benchmarked separately in ../bench/.
"""
import torch
import torch.nn as nn


# --- one nn.Module per numerical-differentiation op (torch reference / oracle) ---

class Heat1DStep(nn.Module):
    # One explicit (forward-Euler) finite-difference step of the 1D heat equation:
    #   u_new = u + alpha * (u_{i+1} + u_{i-1} - 2 u_i)
    # Periodic boundary via circular shift (torch.roll).
    def __init__(self, alpha=0.2):
        super().__init__(); self.alpha = alpha
    def forward(self, u):                              # u: (N,)
        lap = torch.roll(u, -1, dims=-1) + torch.roll(u, 1, dims=-1) - 2.0 * u
        return u + self.alpha * lap


class Laplacian2D(nn.Module):
    # 2D 5-point Laplacian stencil:
    #   L[i,j] = u[i+1,j] + u[i-1,j] + u[i,j+1] + u[i,j-1] - 4 u[i,j]
    # Implemented with zero-padding + slicing shifts (Dirichlet-0 boundary).
    def forward(self, u):                              # u: (H, W)
        p = torch.nn.functional.pad(u, (1, 1, 1, 1))   # pad last two dims by 1
        up    = p[:-2, 1:-1]
        down  = p[2:,  1:-1]
        left  = p[1:-1, :-2]
        right = p[1:-1, 2:]
        return up + down + left + right - 4.0 * u


class Wave2DStep(nn.Module):
    # One explicit finite-difference step of the 2D wave equation:
    #   u_next = 2 u - u_prev + c2 * laplacian(u)
    # c2 = (c * dt / dx)^2 is the squared Courant number. Periodic via roll.
    def __init__(self, c2=0.25):
        super().__init__(); self.c2 = c2
    def forward(self, u, u_prev):                      # u, u_prev: (H, W)
        lap = (torch.roll(u, -1, dims=-2) + torch.roll(u, 1, dims=-2)
               + torch.roll(u, -1, dims=-1) + torch.roll(u, 1, dims=-1)
               - 4.0 * u)
        return 2.0 * u - u_prev + self.c2 * lap


class RK4LinearODEStep(nn.Module):
    # One classical RK4 step for the linear test ODE  u' = f(u) = -u,
    # advanced over dt, batched over many independent trajectories.
    #   k1 = f(u); k2 = f(u + dt/2 k1); k3 = f(u + dt/2 k2); k4 = f(u + dt k3)
    #   u_new = u + dt/6 (k1 + 2 k2 + 2 k3 + k4)
    def __init__(self, dt=0.1):
        super().__init__(); self.dt = dt
    def forward(self, u):                              # u: (N,)
        dt = self.dt
        k1 = -u
        k2 = -(u + 0.5 * dt * k1)
        k3 = -(u + 0.5 * dt * k2)
        k4 = -(u + dt * k3)
        return u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


class SpectralPoisson2D(nn.Module):
    # Solve  laplacian(u) = f  on a periodic square via FFT:
    #   f_hat = rfft2(f);  u_hat = -f_hat / k^2 (zero the k=0 mean);  u = irfft2(u_hat)
    def __init__(self, L=2.0 * torch.pi):
        super().__init__(); self.L = L
    def forward(self, f):                              # f: (H, W), zero-mean source
        H, W = f.shape[-2], f.shape[-1]
        two_pi = 2.0 * torch.pi
        ky = torch.fft.fftfreq(H, d=self.L / (two_pi * H),
                               device=f.device, dtype=f.dtype)   # (H,)
        kx = torch.fft.rfftfreq(W, d=self.L / (two_pi * W),
                               device=f.device, dtype=f.dtype)   # (W//2+1,)
        k2 = ky[:, None] ** 2 + kx[None, :] ** 2                 # (H, W//2+1)
        k2 = k2.clone()
        k2[0, 0] = 1.0                                           # avoid /0 at DC
        f_hat = torch.fft.rfft2(f)
        u_hat = -f_hat / k2
        u_hat[0, 0] = 0.0                                        # zero-mean solution
        return torch.fft.irfft2(u_hat, s=(H, W))


# --- input generators (random CUDA float32 fields) ---------------------------

def _rand(shape, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.rand(shape, generator=g, device=device, dtype=torch.float32)


def field_1d_inputs(device="cuda", seed=0, N=1 << 20):
    return [_rand((N,), device, seed)]


def field_2d_inputs(device="cuda", seed=0, H=2048, W=2048):
    return [_rand((H, W), device, seed)]


def wave_2d_inputs(device="cuda", seed=0, H=2048, W=2048):
    return [_rand((H, W), device, seed), _rand((H, W), device, seed + 1)]


def source_2d_inputs(device="cuda", seed=0, H=2048, W=2048):
    # Zero-mean random source so the periodic Poisson solve is well posed.
    f = _rand((H, W), device, seed)
    return [f - f.mean()]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "heat1d_step":       (lambda: Heat1DStep(0.2),      field_1d_inputs),
    "laplacian2d":       (lambda: Laplacian2D(),        field_2d_inputs),
    "wave2d_step":       (lambda: Wave2DStep(0.25),     wave_2d_inputs),
    "rk4_linear_ode":    (lambda: RK4LinearODEStep(0.1), field_1d_inputs),
    "spectral_poisson":  (lambda: SpectralPoisson2D(),  source_2d_inputs),
}


# --- CPU self-tests -----------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)

    # Heat step conserves total mass (periodic stencil sums to zero increment).
    u = torch.rand(4096, dtype=torch.float64)
    u1 = Heat1DStep(0.2).double()(u)
    assert abs(u1.sum().item() - u.sum().item()) < 1e-8, "heat step must conserve mass"

    # Laplacian of a plane wave  u = sin(kx x) sin(ky y)  is  ~ -(kx^2+ky^2) u
    # (interior only; the padded/Dirichlet boundary is excluded from the check).
    H = W = 128
    kx = 2.0 * torch.pi * 3 / W
    ky = 2.0 * torch.pi * 2 / H
    x = torch.arange(W, dtype=torch.float64)
    y = torch.arange(H, dtype=torch.float64)
    u2 = torch.sin(ky * y)[:, None] * torch.sin(kx * x)[None, :]
    lap = Laplacian2D().double()(u2)
    # Discrete stencil eigenvalue: -(4 - 2cos(kx) - 2cos(ky)) ~ -(kx^2+ky^2) for small k.
    eig = -(4.0 - 2.0 * torch.cos(torch.tensor(kx, dtype=torch.float64))
            - 2.0 * torch.cos(torch.tensor(ky, dtype=torch.float64)))
    interior = slice(1, -1)
    assert torch.allclose(lap[interior, interior], eig * u2[interior, interior],
                          atol=1e-8), "Laplacian of plane wave must be ~ -k^2 * u"

    # Spectral Poisson: recover u from f = laplacian(u) for a smooth periodic field.
    Hs = Ws = 64
    xs = torch.arange(Ws, dtype=torch.float32) * (2.0 * torch.pi / Ws)
    ys = torch.arange(Hs, dtype=torch.float32) * (2.0 * torch.pi / Hs)
    u_true = torch.sin(xs)[None, :] + torch.cos(2.0 * ys)[:, None]
    u_true = u_true - u_true.mean()
    # Build f = laplacian(u_true) exactly in Fourier space for a clean round trip.
    f_hat = torch.fft.rfft2(u_true)
    ky2 = torch.fft.fftfreq(Hs, d=1.0 / Hs)[:, None] ** 2
    kx2 = torch.fft.rfftfreq(Ws, d=1.0 / Ws)[None, :] ** 2
    f = torch.fft.irfft2(-(ky2 + kx2) * f_hat, s=(Hs, Ws))
    u_rec = SpectralPoisson2D().float()(f.float())
    assert torch.allclose(u_rec, u_true, atol=1e-4), "Poisson solve must invert laplacian"

    print("tasks_numde self-tests passed:", list(TASKS))
