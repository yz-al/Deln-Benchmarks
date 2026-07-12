"""
KernelBench-style reference tasks for the game-theory operations.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

Every op here is a single-forward-pass, torch-expressible shape that maps cleanly
onto a GPU kernel — the right target for Wafer/Luminal generation, batched over a
leading game axis. The iterative / pivoting equilibrium solvers (Lemke-Howson
Nash, Lemke LCP, correlated-equilibrium & zero-sum LPs, the fictitious-play
convergence loop) are intentionally excluded from the kernel-gen loop; they are
multi-kernel / host-driven algorithms, implemented in
`../group6_frontier/game_theory/`.
"""
import torch
import torch.nn as nn

EPS = 1e-12


# --- one nn.Module per game-theory op (torch reference / KernelBench oracle) ---

class ExpectedPayoff(nn.Module):
    # expected payoff, bimatrix bilinear form:  u_g = x_g^T P_g y_g
    def forward(self, x, P, y):                     # x:(B,M), P:(B,M,N), y:(B,N) -> (B,)
        Py = torch.einsum("bmn,bn->bm", P, y)       # P y  (payoff per pure row)
        return torch.einsum("bm,bm->b", x, Py)      # x^T (P y)


class BestResponsePayoff(nn.Module):
    # best-response payoff, argmax over pure strategies:  max_i (P y)_i
    # (the value a best-responding row player secures against opponent mix y)
    def forward(self, P, y):                        # P:(B,M,N), y:(B,N) -> (B,)
        u = torch.einsum("bmn,bn->bm", P, y)        # induced payoff vector
        return u.max(dim=-1).values


class ReplicatorStep(nn.Module):
    # replicator-dynamics step (multiplicative):  x_i <- x_i f_i / phi,
    # fitness f = A y, mean fitness phi = x^T f.  A is passed positive so f > 0.
    def forward(self, x, A, y):                     # x:(B,M), A:(B,M,N), y:(B,N) -> (B,M)
        f = torch.einsum("bmn,bn->bm", A, y)        # fitness of each pure strategy
        phi = torch.einsum("bm,bm->b", x, f)        # population mean fitness
        xn = x * f / (phi.unsqueeze(-1) + EPS)
        return xn / (xn.sum(-1, keepdim=True) + EPS)


class FictitiousPlayBelief(nn.Module):
    # fictitious-play belief update: fold a freshly observed opponent action
    # (one-hot) into the running counts and renormalise to the empirical belief.
    def forward(self, counts, observed_onehot):     # both (B,N) -> (B,N)
        c = counts + observed_onehot
        return c / (c.sum(-1, keepdim=True) + EPS)


class RegretMatching(nn.Module):
    # regret-matching / CFR update: map cumulative counterfactual regrets to the
    # next strategy, sigma_i = max(R_i,0)/sum_k max(R_k,0), uniform when no regret>0.
    def forward(self, R):                           # R:(B,N) -> (B,N)
        pos = R.clamp_min(0.0)
        s = pos.sum(-1, keepdim=True)
        uni = torch.full_like(R, 1.0 / R.shape[-1])
        return torch.where(s > EPS, pos / (s + EPS), uni)


# --- input generators (random CUDA float32 games / strategy profiles) ---------

def _simplex(shape, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.rand(shape, generator=g, device=device, dtype=torch.float32) + 1e-3
    return x / x.sum(-1, keepdim=True)


def _rand(shape, device, seed, scale=1.0, offset=0.0):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.rand(shape, generator=g, device=device, dtype=torch.float32) * scale + offset


def payoff_profile_inputs(device="cuda", seed=0, B=4096, M=32, N=32):
    # row strategy, payoff matrix, column strategy for the bilinear expected payoff
    return [_simplex((B, M), device, seed),
            _rand((B, M, N), device, seed + 1, scale=2.0, offset=-1.0),
            _simplex((B, N), device, seed + 2)]


def best_response_inputs(device="cuda", seed=0, B=4096, M=32, N=32):
    # payoff matrix + opponent mixed strategy for the best-response payoff
    return [_rand((B, M, N), device, seed, scale=2.0, offset=-1.0),
            _simplex((B, N), device, seed + 1)]


def replicator_inputs(device="cuda", seed=0, B=4096, M=32, N=32):
    # current strategy + POSITIVE payoff matrix + opponent strategy for one step
    return [_simplex((B, M), device, seed),
            _rand((B, M, N), device, seed + 1, scale=1.0, offset=0.1),
            _simplex((B, N), device, seed + 2)]


def belief_inputs(device="cuda", seed=0, B=4096, N=32):
    # running opponent-action counts + a one-hot observed action
    g = torch.Generator(device=device).manual_seed(seed)
    counts = torch.randint(0, 20, (B, N), generator=g, device=device).float()
    idx = torch.randint(0, N, (B,), generator=g, device=device)
    onehot = torch.nn.functional.one_hot(idx, N).float()
    return [counts, onehot]


def regret_inputs(device="cuda", seed=0, B=4096, N=32):
    # cumulative counterfactual regrets (can be negative) for regret matching
    return [_rand((B, N), device, seed, scale=4.0, offset=-2.0)]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "expected_payoff":       (lambda: ExpectedPayoff(),        payoff_profile_inputs),
    "best_response_payoff":  (lambda: BestResponsePayoff(),    best_response_inputs),
    "replicator_step":       (lambda: ReplicatorStep(),        replicator_inputs),
    "fictitious_play_belief": (lambda: FictitiousPlayBelief(), belief_inputs),
    "regret_matching":       (lambda: RegretMatching(),        regret_inputs),
}


# --- CPU self-test ------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cpu"

    # 1) expected payoff matches an explicit bilinear double sum
    x, P, y = payoff_profile_inputs(device=dev, B=8, M=5, N=4)
    u = ExpectedPayoff()(x, P, y)
    ref = torch.stack([x[b] @ (P[b] @ y[b]) for b in range(x.shape[0])])
    assert torch.allclose(u, ref, atol=1e-5), \
        f"expected_payoff mismatch: max err {(u - ref).abs().max().item()}"
    print("expected_payoff: matches explicit x^T P y  OK")

    # 2) best-response payoff = max over rows of (P y)
    P2, y2 = best_response_inputs(device=dev, B=8, M=6, N=5)
    v = BestResponsePayoff()(P2, y2)
    ref2 = torch.stack([(P2[b] @ y2[b]).max() for b in range(P2.shape[0])])
    assert torch.allclose(v, ref2, atol=1e-5), \
        f"best_response_payoff mismatch: {(v - ref2).abs().max().item()}"
    print("best_response_payoff: matches max_i (P y)_i  OK")

    # 3) replicator step: output is a valid distribution and fixed at equilibrium
    xr, Ar, yr = replicator_inputs(device=dev, B=8, M=5, N=5)
    xn = ReplicatorStep()(xr, Ar, yr)
    assert torch.allclose(xn.sum(-1), torch.ones(xn.shape[0]), atol=1e-5) and (xn >= -1e-6).all()
    # a strictly dominant strategy grows: build a game where row 0 dominates
    Adom = torch.zeros(1, 3, 3); Adom[0, 0, :] = 2.0; Adom[0, 1:, :] = 1.0
    x0 = torch.full((1, 3), 1.0 / 3.0); yy = torch.full((1, 3), 1.0 / 3.0)
    step = ReplicatorStep()(x0, Adom, yy)
    assert step[0, 0] > x0[0, 0], "dominant strategy share should increase"
    print("replicator_step: simplex-preserving & dominant share grows  OK")

    # 4) fictitious-play belief update: renormalised counts
    counts, onehot = belief_inputs(device=dev, B=8, N=5)
    belief = FictitiousPlayBelief()(counts, onehot)
    ref4 = (counts + onehot) / (counts + onehot).sum(-1, keepdim=True)
    assert torch.allclose(belief, ref4, atol=1e-6)
    assert torch.allclose(belief.sum(-1), torch.ones(belief.shape[0]), atol=1e-5)
    print("fictitious_play_belief: renormalised empirical belief  OK")

    # 5) regret matching: positive-regret normalisation & uniform fallback
    R = torch.tensor([[3.0, -1.0, 1.0], [-1.0, -2.0, -3.0]])
    sm = RegretMatching()(R)
    assert torch.allclose(sm[0], torch.tensor([0.75, 0.0, 0.25]), atol=1e-5)
    assert torch.allclose(sm[1], torch.tensor([1 / 3, 1 / 3, 1 / 3]), atol=1e-5)
    assert torch.allclose(sm.sum(-1), torch.ones(2), atol=1e-5)
    print("regret_matching: positive-part normalisation & uniform fallback  OK")

    print("\nall game-theory task self-tests passed")
