"""
KernelBench-style reference tasks for the quasi-Monte-Carlo (QMC) & cubature
operations.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

Every op here is a single-forward-pass shape that maps cleanly onto a GPU kernel
whose natural layout is **one thread per (point, dimension)** (Sobol / Halton /
rank-1 lattice point generation) or a simple reduction (QMC integral estimate,
Clenshaw-Curtis `weights @ f`) — the right target for Wafer/Luminal generation.
The point generators are *genuine*: Sobol uses real direction numbers (Joe-Kuo
primitive-polynomial recurrence + Gray code), Halton the real radical inverse.
The combinatorial cubature builders (Smolyak sparse grid, Gauss product,
digital-shift scrambling, the full randomized-QMC error estimate) are the
multi-kernel / host-combinatorial members of this family and are intentionally
excluded from the kernel-gen loop; they live in
`../group6_frontier/qmc_cubature/` and are benchmarked separately in `../bench/`.
"""
import math
import torch
import torch.nn as nn

EPS = 1e-12
BITS = 30                          # fixed-point resolution for Sobol digits


# Joe & Kuo (new-joe-kuo-6) table: row j (0-based) is space dimension j+1
# (dimension 0 = Van der Corput). Each row = (degree s, coeff int a, m_init).
_JOE_KUO = [
    (1, 0, [1]), (2, 1, [1, 3]), (3, 1, [1, 3, 1]), (3, 2, [1, 1, 1]),
    (4, 1, [1, 1, 3, 3]), (4, 4, [1, 3, 5, 13]), (5, 2, [1, 1, 5, 5, 17]),
    (5, 4, [1, 1, 5, 5, 5]), (5, 7, [1, 1, 7, 11, 19]), (5, 11, [1, 1, 5, 1, 1]),
    (5, 13, [1, 1, 1, 3, 11]), (5, 14, [1, 3, 5, 5, 31]), (6, 1, [1, 3, 3, 9, 7, 49]),
    (6, 13, [1, 1, 1, 15, 21, 21]), (6, 16, [1, 3, 1, 13, 27, 49]),
]


def _direction_numbers(dim, bits=BITS):
    # (dim, bits) int64 direction integers via the Joe-Kuo recurrence.
    V = [[0] * bits for _ in range(dim)]
    for k in range(bits):
        V[0][k] = 1 << (bits - 1 - k)               # dimension 0: Van der Corput
    for j in range(1, dim):
        s, a, m_init = _JOE_KUO[j - 1]
        v = [0] * (bits + 1)
        for k in range(1, min(s, bits) + 1):
            v[k] = m_init[k - 1] << (bits - k)
        for k in range(s + 1, bits + 1):
            val = v[k - s] ^ (v[k - s] >> s)
            for i in range(1, s):
                if (a >> (s - 1 - i)) & 1:
                    val ^= v[k - i]
            v[k] = val
        for k in range(1, bits + 1):
            V[j][k - 1] = v[k]
    return torch.tensor(V, dtype=torch.int64)


def _first_primes(k):
    primes, c = [], 2
    while len(primes) < k:
        if all(c % p for p in primes if p * p <= c):
            primes.append(c)
        c += 1
    return torch.tensor(primes, dtype=torch.int64)


# --- one nn.Module per QMC / cubature op (torch reference / KernelBench oracle) ---

class SobolPoints(nn.Module):
    # Randomized Sobol points (N, D) in [0,1)^D. The deterministic Sobol base
    # x_i = XOR of the direction integers selected by the Gray code g = i ^ (i>>1)
    # is randomized by a Cranley-Patterson rotation: out = frac(x + shift), where
    # `shift` is a random vector in [0,1)^D. This keeps the point set a valid
    # randomized-QMC (RQMC) sequence while making the output depend on the input.
    def __init__(self, n, bits=BITS):
        super().__init__(); self.n = n; self.bits = bits
    def forward(self, V, shift):                       # V: (D, bits) int64; shift: (D,)
        D = V.shape[0]
        i = torch.arange(self.n, device=V.device, dtype=torch.int64)
        gray = i ^ (i >> 1)                            # (N,)
        x = torch.zeros(self.n, D, dtype=torch.int64, device=V.device)
        for k in range(self.bits):
            bit = ((gray >> k) & 1)                    # (N,)
            x ^= bit[:, None] * V[None, :, k]          # XOR-select direction k
        base = x.to(torch.float64) / float(1 << self.bits)
        return torch.frac(base + shift[None, :].to(torch.float64))   # Cranley-Patterson


class HaltonPoints(nn.Module):
    # Randomized Halton points (N, D). The deterministic radical inverse phi_b(i)
    # in prime bases (D,) is randomized by a Cranley-Patterson rotation:
    # out = frac(phi + shift) with `shift` a random vector in [0,1)^D. The result
    # stays a valid randomized-QMC point set but now depends on the input.
    def __init__(self, n):
        super().__init__(); self.n = n
    def forward(self, bases, shift):                   # bases: (D,) int64 primes; shift: (D,)
        D = bases.shape[0]
        idx = torch.arange(1, self.n + 1, device=bases.device, dtype=torch.int64)
        out = torch.zeros(self.n, D, dtype=torch.float64, device=bases.device)
        for j in range(D):
            b = int(bases[j].item())
            ndig = int(math.floor(math.log(max(self.n, 2), b))) + 2
            r = torch.zeros(self.n, dtype=torch.float64, device=bases.device)
            f = 1.0 / b
            ii = idx.clone()
            for _ in range(ndig):
                r += (ii % b).to(torch.float64) * f
                ii //= b
                f /= b
            out[:, j] = r
        return torch.frac(out + shift[None, :].to(torch.float64))     # Cranley-Patterson


class LatticeRank1Points(nn.Module):
    # Randomized rank-1 lattice points (N, D): the deterministic lattice
    # x_i = frac(i * z / N) for generating vector z is randomized by the same
    # Cranley-Patterson rotation: out = frac(i*z/N + shift) with `shift` a random
    # vector in [0,1)^D, yielding a valid randomized-QMC (shifted lattice) rule.
    def __init__(self, n):
        super().__init__(); self.n = n
    def forward(self, z, shift):                       # z: (D,) int64; shift: (D,)
        i = torch.arange(self.n, device=z.device, dtype=torch.int64)
        x = (i[:, None] * z[None, :]) % self.n
        base = x.to(torch.float64) / float(self.n)
        return torch.frac(base + shift[None, :].to(torch.float64))    # Cranley-Patterson


class QMCIntegral(nn.Module):
    # QMC integral estimate of the random-coefficient test integrand
    # f(x) = exp(sum_d c_d * x_d) over [0,1]^D: the equal-weight sample mean over
    # the supplied QMC points. The coefficient vector `c` is a random input, so
    # the estimate depends on the input (not a fixed constant). Exact integral is
    # prod_d (exp(c_d) - 1) / c_d.
    def forward(self, points, c):                      # points: (N, D) in [0,1]^D; c: (D,)
        return torch.exp(points @ c.to(points.dtype)).mean()


class ClenshawCurtisQuadrature(nn.Module):
    # Clenshaw-Curtis quadrature estimate `weights @ f`, weights built in-module
    # from the closed form w_k = (c_k/n)(1 - sum_j b_j/(4j^2-1) cos(2 j k pi/n)).
    # f are the integrand values at the nodes x_k = cos(k pi/n) on [-1,1].
    def __init__(self, n):
        super().__init__(); self.n = n
    def forward(self, f):                              # f: (..., n+1)
        # Derive the rule size from the INPUT (f has n+1 node values), not the
        # fixed self.n, so the op stays valid when the battery perturbs n -- the
        # CC weights are closed-form for any n, so this is real added coverage.
        n = f.shape[-1] - 1
        k = torch.arange(n + 1, dtype=f.dtype, device=f.device)
        theta = k * math.pi / n
        half = n // 2
        if half >= 1:
            j = torch.arange(1, half + 1, dtype=f.dtype, device=f.device)
            b = torch.where((2 * j) == n, 1.0, 2.0)                 # (half,)
            C = torch.cos(2.0 * j[None, :] * theta[:, None])        # (n+1, half)
            s = (b[None, :] / (4.0 * j[None, :] ** 2 - 1.0) * C).sum(-1)
        else:
            s = torch.zeros_like(theta)
        c = torch.where((k == 0) | (k == n), 1.0, 2.0)
        w = c / n * (1.0 - s)                                       # (n+1,)
        return (w * f).sum(-1)


# --- input generators (genuine QMC constructions / random node values) --------

def sobol_inputs(device="cuda", seed=0, N=1 << 12, D=8):
    # deterministic Sobol direction numbers + a random Cranley-Patterson shift.
    g = torch.Generator(device=device).manual_seed(seed)
    V = _direction_numbers(D, BITS).to(device)
    shift = torch.rand(D, generator=g, device=device, dtype=torch.float64)
    return [V, shift]


def halton_inputs(device="cuda", seed=0, N=1 << 12, D=8):
    # prime bases + a random Cranley-Patterson shift in [0,1)^D.
    g = torch.Generator(device=device).manual_seed(seed)
    bases = _first_primes(D).to(device)
    shift = torch.rand(D, generator=g, device=device, dtype=torch.float64)
    return [bases, shift]


def lattice_inputs(device="cuda", seed=0, N=1 << 12, D=8):
    # Korobov generating vector z = (1, a, a^2, ...) mod N with a fixed multiplier,
    # plus a random Cranley-Patterson shift in [0,1)^D.
    a = 1571
    z = [pow(a, j, N) for j in range(D)]
    g = torch.Generator(device=device).manual_seed(seed)
    shift = torch.rand(D, generator=g, device=device, dtype=torch.float64)
    return [torch.tensor(z, dtype=torch.int64, device=device), shift]


def qmc_integral_inputs(device="cuda", seed=0, N=1 << 12, D=8):
    # a genuine (unshifted) Halton QMC point set to integrate over, plus a random
    # coefficient vector c defining the integrand f(x) = exp(sum_d c_d x_d).
    g = torch.Generator(device=device).manual_seed(seed)
    zero = torch.zeros(D, dtype=torch.float64, device=device)
    pts = HaltonPoints(N)(_first_primes(D).to(device), zero)
    c = torch.rand(D, generator=g, device=device, dtype=torch.float64)
    return [pts, c]


def cc_inputs(device="cuda", seed=0, n=64):
    # integrand values at the n+1 Clenshaw-Curtis nodes of a smooth function
    g = torch.Generator(device=device).manual_seed(seed)
    k = torch.arange(n + 1, device=device, dtype=torch.float64)
    nodes = torch.cos(k * math.pi / n)
    f = torch.exp(nodes) + 0.1 * torch.rand(n + 1, generator=g, device=device, dtype=torch.float64)
    return [f]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "sobol_points":       (lambda: SobolPoints(1 << 12),            sobol_inputs),
    "halton_points":      (lambda: HaltonPoints(1 << 12),          halton_inputs),
    "lattice_rank1":      (lambda: LatticeRank1Points(1 << 12),    lattice_inputs),
    "qmc_integral":       (lambda: QMCIntegral(),                  qmc_integral_inputs),
    "clenshaw_curtis":    (lambda: ClenshawCurtisQuadrature(64),   cc_inputs),
}


# --- CPU self-test ------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cpu"

    # 1) Sobol (RQMC): Cranley-Patterson-shifted; oracle-match + input-sensitive.
    D_s, n_s = 4, 1024
    V = _direction_numbers(D_s, BITS)
    shift0 = torch.rand(D_s, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    S = SobolPoints(n_s)(V, shift0)
    assert S.shape == (n_s, D_s)
    assert torch.all(S >= 0) and torch.all(S < 1), "Sobol RQMC points must lie in [0,1)"
    # independent shifted-sequence oracle: frac(deterministic Sobol base + shift)
    i = torch.arange(n_s, dtype=torch.int64); gray = i ^ (i >> 1)
    xb = torch.zeros(n_s, D_s, dtype=torch.int64)
    for k in range(BITS):
        xb ^= ((gray >> k) & 1)[:, None] * V[None, :, k]
    sobol_base = xb.to(torch.float64) / float(1 << BITS)
    assert torch.allclose(S, torch.frac(sobol_base + shift0), atol=1e-12)
    # base point 0 is the origin, so the shifted point 0 equals the shift itself
    assert torch.allclose(S[0], torch.frac(shift0), atol=1e-12)
    # non-degeneracy: a different random shift must change the output
    shift1 = torch.rand(D_s, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    assert not torch.allclose(S, SobolPoints(n_s)(V, shift1)), "sobol_points must depend on the shift"
    print("sobol_points: Cranley-Patterson shifted, oracle-match + input-sensitive  OK")

    # 2) Halton (RQMC): shifted radical inverse; oracle-match + input-sensitive.
    D_h, n_h = 2, 8
    bases = _first_primes(D_h)
    shift0 = torch.rand(D_h, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    H = HaltonPoints(n_h)(bases, shift0)
    # independent radical-inverse base
    halton_base = torch.zeros(n_h, D_h, dtype=torch.float64)
    for j in range(D_h):
        b = int(bases[j])
        for idx in range(1, n_h + 1):
            r, f, ii = 0.0, 1.0 / b, idx
            while ii > 0:
                r += (ii % b) * f; ii //= b; f /= b
            halton_base[idx - 1, j] = r
    # base dim-0 is the Van der Corput sequence
    assert torch.allclose(halton_base[:4, 0],
                          torch.tensor([0.5, 0.25, 0.75, 0.125], dtype=torch.float64), atol=1e-12)
    assert torch.allclose(H, torch.frac(halton_base + shift0), atol=1e-12)
    shift1 = torch.rand(D_h, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    assert not torch.allclose(H, HaltonPoints(n_h)(bases, shift1)), "halton_points must depend on the shift"
    print("halton_points: shifted radical-inverse, oracle-match + input-sensitive  OK")

    # 3) Rank-1 lattice (RQMC): shifted lattice; oracle-match + input-sensitive.
    n = 1597
    z = torch.tensor([1, 987], dtype=torch.int64)
    shift0 = torch.rand(2, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    L = LatticeRank1Points(n)(z, shift0)
    i = torch.arange(n, dtype=torch.int64)
    lattice_base = ((i[:, None] * z[None, :]) % n).to(torch.float64) / float(n)
    assert torch.all(L >= 0) and torch.all(L < 1), "lattice RQMC points must lie in [0,1)"
    assert torch.allclose(L, torch.frac(lattice_base + shift0), atol=1e-12)
    assert torch.allclose(L[0], torch.frac(shift0), atol=1e-12)   # base point 0 = origin
    shift1 = torch.rand(2, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    assert not torch.allclose(L, LatticeRank1Points(n)(z, shift1)), "lattice_rank1 must depend on the shift"
    print("lattice_rank1: shifted rank-1 lattice, oracle-match + input-sensitive  OK")

    # 5) Clenshaw-Curtis: weights@f integrates x^2 on [-1,1] exactly (= 2/3).
    ncc = 32
    knodes = torch.arange(ncc + 1, dtype=torch.float64)
    xcc = torch.cos(knodes * math.pi / ncc)
    val = ClenshawCurtisQuadrature(ncc)(xcc ** 2)
    assert abs(float(val) - 2.0 / 3.0) < 1e-10, float(val)
    # and integrates the constant 1 to the interval length 2.
    one = ClenshawCurtisQuadrature(ncc)(torch.ones(ncc + 1, dtype=torch.float64))
    assert abs(float(one) - 2.0) < 1e-10, float(one)
    print("clenshaw_curtis: exact on x^2 and constants  OK")

    # 4) QMC integral (random-coefficient integrand): oracle-match, input-sensitive,
    #    and still beats plain Monte-Carlo on the smooth integrand.
    D, N = 5, 1 << 13
    c0 = torch.rand(D, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    halton_pts = HaltonPoints(N)(_first_primes(D), torch.zeros(D, dtype=torch.float64))
    qmc_est = float(QMCIntegral()(halton_pts, c0))
    # independent integrand oracle: mean of exp(points @ c)
    assert abs(qmc_est - float(torch.exp(halton_pts @ c0).mean())) < 1e-12
    # exact integral of exp(sum_d c_d x_d) over [0,1]^D = prod_d (exp(c_d)-1)/c_d
    exact = float(torch.prod((torch.exp(c0) - 1.0) / c0))
    g = torch.Generator(device=dev).manual_seed(0)
    mc_pts = torch.rand(N, D, generator=g, dtype=torch.float64)
    mc_est = float(QMCIntegral()(mc_pts, c0))
    qmc_err, mc_err = abs(qmc_est - exact), abs(mc_est - exact)
    assert qmc_err < mc_err, f"QMC {qmc_err:.2e} should beat MC {mc_err:.2e}"
    # non-degeneracy: a different random coefficient vector changes the estimate
    c1 = torch.rand(D, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    assert abs(qmc_est - float(QMCIntegral()(halton_pts, c1))) > 1e-9, "qmc_integral must depend on c"
    print(f"qmc_integral: err {qmc_err:.3e} beats MC {mc_err:.3e}, oracle-match + input-sensitive  OK")

    print("\ntasks_qmc self-tests passed:", list(TASKS))
