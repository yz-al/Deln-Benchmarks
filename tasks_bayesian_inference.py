"""
KernelBench-style reference tasks for batched Bayesian-inference operations.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

Every op here is a *single forward pass* that is cleanly torch-expressible and
batched (the natural target for Wafer/Luminal single-kernel generation): one
Kalman filter predict+update step, a batched multivariate-Gaussian log-density,
a log-domain sum-product belief-propagation message update (batched over edges),
a particle-filter weight update + normalize, and the EM E-step responsibilities
for a Gaussian mixture (a softmax over per-component log-likelihoods). Iterative
whole-algorithm inference (full BP to convergence, full particle-filter
recursion, full EM) is intentionally excluded from the kernel-gen loop; those
are multi-kernel algorithms, benchmarked separately in ../bench/.
"""
import math

import torch
import torch.nn as nn

EPS = 1e-12


# --- one nn.Module per Bayesian-inference op (torch reference / KernelBench oracle) ---

class KalmanPredictUpdate(nn.Module):
    # One linear-Gaussian Kalman step, batched over B independent filters.
    #   predict:  x' = F x,           P' = F P F^T + Q
    #   update:   y  = z - H x',       S = H P' H^T + R
    #             K  = P' H^T S^-1,     x_new = x' + K y
    #             P_new = (I - K H) P'
    # x:(B,d) P:(B,d,d) F:(B,d,d) Q:(B,d,d) H:(B,m,d) R:(B,m,m) z:(B,m)
    def forward(self, x, P, F, Q, H, R, z):
        Ht = H.transpose(-1, -2)
        x_pred = (F @ x.unsqueeze(-1)).squeeze(-1)                 # (B,d)
        P_pred = F @ P @ F.transpose(-1, -2) + Q                   # (B,d,d)
        y = z - (H @ x_pred.unsqueeze(-1)).squeeze(-1)            # (B,m)
        S = H @ P_pred @ Ht + R                                    # (B,m,m)
        PHt = P_pred @ Ht                                          # (B,d,m)
        # K = PHt @ S^-1  (S symmetric)  ->  K^T = S^-1 @ PHt^T
        K = torch.linalg.solve(S, PHt.transpose(-1, -2)).transpose(-1, -2)  # (B,d,m)
        x_new = x_pred + (K @ y.unsqueeze(-1)).squeeze(-1)        # (B,d)
        I = torch.eye(P_pred.shape[-1], device=P_pred.device, dtype=P_pred.dtype)
        P_new = (I - K @ H) @ P_pred                              # (B,d,d)
        # Pack both outputs into a single tensor (evaluator requires one Tensor).
        # Layout: (B, d + d*d) = [ x_new (d) | flatten(P_new) row-major (d*d) ].
        # Unpack: x_new = out[:, :d]; P_new = out[:, d:].reshape(B, d, d).
        B, d = x_new.shape
        return torch.cat([x_new, P_new.reshape(B, d * d)], dim=-1)  # (B, d + d*d)


class MVNLogDensity(nn.Module):
    # log N(x; mu, Sigma) with Sigma = L L^T (L lower-Cholesky), batched.
    #   = -0.5 [ d log(2pi) + logdet Sigma + (x-mu)^T Sigma^-1 (x-mu) ]
    # x:(B,d) mu:(B,d) L:(B,d,d) lower-triangular, positive diagonal
    def forward(self, x, mu, L):
        d = x.shape[-1]
        diff = (x - mu).unsqueeze(-1)                              # (B,d,1)
        sol = torch.linalg.solve_triangular(L, diff, upper=False).squeeze(-1)  # (B,d)
        maha = (sol * sol).sum(-1)                                 # (B,)
        logdet = 2.0 * torch.diagonal(L, dim1=-2, dim2=-1).clamp_min(EPS).log().sum(-1)
        return -0.5 * (d * math.log(2.0 * math.pi) + logdet + maha)


class SumProductMessage(nn.Module):
    # Log-domain sum-product message update, batched over E edges.
    #   out(x_j) = logsumexp_{x_i} [ log_psi(x_i, x_j) + log_in(x_i) ]
    # then normalized (log-message sums to 1 in probability domain).
    # log_potential:(E,K,K)  log_in:(E,K)  ->  (E,K)
    def forward(self, log_potential, log_in):
        m = log_potential + log_in.unsqueeze(-1)                   # (E,K,K)
        out = torch.logsumexp(m, dim=1)                           # (E,K)  sum over source state i
        return out - torch.logsumexp(out, dim=-1, keepdim=True)


class ParticleWeightUpdate(nn.Module):
    # Particle-filter importance weight update + normalize, batched over B filters.
    #   w_new_n ∝ w_n * likelihood_n   (done in log-domain, then softmax-normalized)
    # log_w:(B,N)  log_lik:(B,N)  ->  normalized weights (B,N), rows sum to 1
    def forward(self, log_w, log_lik):
        lw = log_w + log_lik
        lw = lw - torch.logsumexp(lw, dim=-1, keepdim=True)
        return lw.exp()


class GMMResponsibilities(nn.Module):
    # EM E-step for a Gaussian mixture: responsibilities r_{bk} = softmax_k(log pi_k + log N_k).
    # log_pi:(B,K)  log_lik:(B,K)  ->  responsibilities (B,K), rows sum to 1
    def forward(self, log_pi, log_lik):
        return torch.softmax(log_pi + log_lik, dim=-1)


# --- input generators (random CUDA float32 tensors) --------------------------

def _chol(B, d, g, device, jitter=1.0):
    # lower-Cholesky factor of a random SPD matrix, batched (B,d,d)
    A = torch.randn((B, d, d), generator=g, device=device, dtype=torch.float32) / math.sqrt(d)
    cov = A @ A.transpose(-1, -2) + jitter * torch.eye(d, device=device, dtype=torch.float32)
    return torch.linalg.cholesky(cov)


def _spd(B, d, g, device, jitter=1.0):
    L = _chol(B, d, g, device, jitter)
    return L @ L.transpose(-1, -2)


def kalman_inputs(device="cuda", seed=0, B=4096, d=32):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((B, d), generator=g, device=device, dtype=torch.float32)
    P = _spd(B, d, g, device, jitter=1.0)
    I = torch.eye(d, device=device, dtype=torch.float32)
    F = I + 0.1 * torch.randn((B, d, d), generator=g, device=device, dtype=torch.float32) / math.sqrt(d)
    Q = _spd(B, d, g, device, jitter=0.1)
    H = 0.5 * torch.randn((B, d, d), generator=g, device=device, dtype=torch.float32)
    R = _spd(B, d, g, device, jitter=0.5)
    z = torch.randn((B, d), generator=g, device=device, dtype=torch.float32)
    return [x, P, F, Q, H, R, z]


def mvn_inputs(device="cuda", seed=0, B=4096, d=32):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((B, d), generator=g, device=device, dtype=torch.float32)
    mu = torch.randn((B, d), generator=g, device=device, dtype=torch.float32)
    L = _chol(B, d, g, device, jitter=1.0)
    return [x, mu, L]


def bp_inputs(device="cuda", seed=0, E=4096, K=8):
    g = torch.Generator(device=device).manual_seed(seed)
    log_potential = torch.randn((E, K, K), generator=g, device=device, dtype=torch.float32)
    log_in = torch.randn((E, K), generator=g, device=device, dtype=torch.float32)
    return [log_potential, log_in]


def particle_inputs(device="cuda", seed=0, B=4096, N=32):
    g = torch.Generator(device=device).manual_seed(seed)
    log_w = torch.randn((B, N), generator=g, device=device, dtype=torch.float32)
    log_lik = torch.randn((B, N), generator=g, device=device, dtype=torch.float32)
    return [log_w, log_lik]


def gmm_inputs(device="cuda", seed=0, B=4096, K=8):
    g = torch.Generator(device=device).manual_seed(seed)
    log_pi = torch.log_softmax(torch.randn((B, K), generator=g, device=device, dtype=torch.float32), dim=-1)
    log_lik = torch.randn((B, K), generator=g, device=device, dtype=torch.float32)
    return [log_pi, log_lik]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "kalman_predict_update": (lambda: KalmanPredictUpdate(),  kalman_inputs),
    "mvn_log_density":       (lambda: MVNLogDensity(),        mvn_inputs),
    "sum_product_message":   (lambda: SumProductMessage(),    bp_inputs),
    "particle_weight_update":(lambda: ParticleWeightUpdate(), particle_inputs),
    "gmm_responsibilities":  (lambda: GMMResponsibilities(),  gmm_inputs),
}


# --- CPU self-test: each op vs an independent torch ground truth --------------

def _ref_kalman(x, P, F, Q, H, R, z):
    B, d = x.shape
    m = z.shape[-1]
    xs, Ps = [], []
    I = torch.eye(d)
    for b in range(B):
        xp = F[b] @ x[b]
        Pp = F[b] @ P[b] @ F[b].T + Q[b]
        S = H[b] @ Pp @ H[b].T + R[b]
        Kg = Pp @ H[b].T @ torch.linalg.inv(S)
        xn = xp + Kg @ (z[b] - H[b] @ xp)
        Pn = (I - Kg @ H[b]) @ Pp
        xs.append(xn); Ps.append(Pn)
    return torch.stack(xs), torch.stack(Ps)


def _ref_mvn(x, mu, L):
    B, d = x.shape
    out = []
    for b in range(B):
        cov = L[b] @ L[b].T
        diff = (x[b] - mu[b])
        maha = diff @ torch.linalg.inv(cov) @ diff
        logdet = torch.linalg.slogdet(cov)[1]
        out.append(-0.5 * (d * math.log(2.0 * math.pi) + logdet + maha))
    return torch.stack(out)


def _ref_bp(log_potential, log_in):
    E, K, _ = log_potential.shape
    out = torch.empty((E, K))
    for e in range(E):
        for j in range(K):
            out[e, j] = torch.logsumexp(log_potential[e, :, j] + log_in[e], dim=0)
        out[e] = out[e] - torch.logsumexp(out[e], dim=0)
    return out


def _ref_particle(log_w, log_lik):
    lw = log_w + log_lik
    lw = lw - torch.logsumexp(lw, dim=-1, keepdim=True)
    w = lw.exp()
    return w / w.sum(-1, keepdim=True)


def _ref_gmm(log_pi, log_lik):
    logits = log_pi + log_lik
    e = (logits - logits.max(-1, keepdim=True).values).exp()
    return e / e.sum(-1, keepdim=True)


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cpu"
    ok = True

    x, P, F, Q, H, R, z = kalman_inputs(device=dev, seed=1, B=32, d=8)
    B, d = x.shape
    packed = KalmanPredictUpdate()(x, P, F, Q, H, R, z)          # (B, d + d*d)
    xn = packed[:, :d]
    Pn = packed[:, d:].reshape(B, d, d)
    rxn, rPn = _ref_kalman(x, P, F, Q, H, R, z)
    c = torch.allclose(xn, rxn, atol=1e-4, rtol=1e-4) and torch.allclose(Pn, rPn, atol=1e-4, rtol=1e-4)
    ok &= c; print(f"kalman_predict_update: {'OK' if c else 'FAIL'}")

    x, mu, L = mvn_inputs(device=dev, seed=2, B=32, d=8)
    c = torch.allclose(MVNLogDensity()(x, mu, L), _ref_mvn(x, mu, L), atol=1e-4, rtol=1e-4)
    ok &= c; print(f"mvn_log_density: {'OK' if c else 'FAIL'}")

    lp, li = bp_inputs(device=dev, seed=3, E=64, K=8)
    c = torch.allclose(SumProductMessage()(lp, li), _ref_bp(lp, li), atol=1e-5, rtol=1e-5)
    ok &= c; print(f"sum_product_message: {'OK' if c else 'FAIL'}")

    lw, li = particle_inputs(device=dev, seed=4, B=32, N=16)
    c = torch.allclose(ParticleWeightUpdate()(lw, li), _ref_particle(lw, li), atol=1e-6, rtol=1e-6)
    ok &= c; print(f"particle_weight_update: {'OK' if c else 'FAIL'}")

    lpi, li = gmm_inputs(device=dev, seed=5, B=32, K=8)
    c = torch.allclose(GMMResponsibilities()(lpi, li), _ref_gmm(lpi, li), atol=1e-6, rtol=1e-6)
    ok &= c; print(f"gmm_responsibilities: {'OK' if c else 'FAIL'}")

    print("ALL PASS" if ok else "SOME FAILED")
