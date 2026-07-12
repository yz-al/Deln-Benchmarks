"""
KernelBench-style reference tasks for the computational-geometry operations.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

Every op here is a single-forward-pass, torch-expressible shape that maps cleanly
onto a GPU kernel — the right target for Wafer/Luminal generation. Iterative /
multi-kernel geometry algorithms (convex hull, Delaunay, BVH construction) are
intentionally excluded from the kernel-gen loop.
"""
import torch
import torch.nn as nn

EPS = 1e-12


# --- one nn.Module per computational-geometry op (torch reference / oracle) ---

class PairwiseSqDist(nn.Module):
    # D[i,j] = ||x_i - y_j||^2 = ||x_i||^2 + ||y_j||^2 - 2 x_i . y_j
    def forward(self, x, y):                        # x:(N,3), y:(M,3) -> (N,M)
        x2 = (x * x).sum(-1, keepdim=True)         # (N,1)
        y2 = (y * y).sum(-1, keepdim=True)         # (M,1)
        return x2 + y2.transpose(0, 1) - 2.0 * (x @ y.transpose(0, 1))


class KNNDistances(nn.Module):
    # brute-force k-NN: distances to the k nearest neighbours of each query point.
    # Returns sqrt of the k smallest squared distances (ascending), self excluded
    # by construction since queries and reference set are distinct tensors.
    def __init__(self, k=8):
        super().__init__(); self.k = k
    def forward(self, q, ref):                      # q:(Q,3), ref:(M,3) -> (Q,k)
        q2 = (q * q).sum(-1, keepdim=True)         # (Q,1)
        r2 = (ref * ref).sum(-1, keepdim=True)     # (M,1)
        d2 = q2 + r2.transpose(0, 1) - 2.0 * (q @ ref.transpose(0, 1))  # (Q,M)
        d2 = d2.clamp_min(0.0)
        vals, _ = torch.topk(d2, self.k, dim=-1, largest=False, sorted=True)
        return vals.clamp_min(0.0).sqrt()


class PointInPolygon(nn.Module):
    # batched ray-crossing (even-odd) point-in-polygon test in 2D.
    # poly: (V,2) closed implicitly (edge V-1 -> 0). queries: (Q,2). -> (Q,) bool
    def forward(self, queries, poly):
        px = queries[:, 0:1]                        # (Q,1)
        py = queries[:, 1:2]                        # (Q,1)
        xi = poly[:, 0].unsqueeze(0)                # (1,V)
        yi = poly[:, 1].unsqueeze(0)                # (1,V)
        xj = poly.roll(1, 0)[:, 0].unsqueeze(0)     # (1,V) previous vertex x
        yj = poly.roll(1, 0)[:, 1].unsqueeze(0)     # (1,V) previous vertex y
        # does the horizontal ray at py cross edge (i, j)?
        cond_y = (yi > py) != (yj > py)             # (Q,V) edge straddles the ray
        x_cross = (xj - xi) * (py - yi) / (yj - yi + EPS) + xi  # (Q,V)
        cond_x = px < x_cross
        crossings = (cond_y & cond_x).sum(-1)       # (Q,)
        return (crossings % 2) == 1


class RayTriangleIntersect(nn.Module):
    # Moller-Trumbore: batched rays vs a single triangle.
    # origins:(R,3), dirs:(R,3), tri:(3,3).
    # Packs all outputs into ONE float tensor of shape (R,4):
    #   column 0 = hit (0.0/1.0), 1 = t, 2 = u (barycentric), 3 = v (barycentric).
    # Unpack: hit = out[:,0] > 0.5; t = out[:,1]; u = out[:,2]; v = out[:,3].
    def forward(self, origins, dirs, tri):
        v0, v1, v2 = tri[0], tri[1], tri[2]         # (3,) each
        e1 = (v1 - v0).unsqueeze(0)                 # (1,3)
        e2 = (v2 - v0).unsqueeze(0)                 # (1,3)
        pvec = torch.cross(dirs, e2.expand_as(dirs), dim=-1)   # (R,3)
        det = (e1 * pvec).sum(-1)                    # (R,)
        inv_det = 1.0 / (det + EPS)
        tvec = origins - v0.unsqueeze(0)            # (R,3)
        u = (tvec * pvec).sum(-1) * inv_det          # (R,)
        qvec = torch.cross(tvec, e1.expand_as(tvec), dim=-1)   # (R,3)
        v = (dirs * qvec).sum(-1) * inv_det          # (R,)
        t = (e2.expand_as(qvec) * qvec).sum(-1) * inv_det      # (R,)
        parallel = det.abs() < 1e-8
        hit = (~parallel) & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > 0.0)
        return torch.stack([hit.to(t.dtype), t, u, v], dim=-1)   # (R,4)


# --- input generators (random CUDA float32 geometry) -------------------------

def _rand(shape, device, seed, scale=1.0, offset=0.0):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.rand(shape, generator=g, device=device, dtype=torch.float32) * scale + offset


def two_cloud_inputs(device="cuda", seed=0, N=2048, M=2048):
    # two 3D point clouds for the pairwise squared-distance matrix
    return [_rand((N, 3), device, seed), _rand((M, 3), device, seed + 1)]


def knn_inputs(device="cuda", seed=0, Q=2048, M=2048):
    # query cloud + reference cloud for brute-force k-NN
    return [_rand((Q, 3), device, seed), _rand((M, 3), device, seed + 1)]


def polygon_inputs(device="cuda", seed=0, Q=4096):
    # A NON-CONVEX, NON-STAR-SHAPED simple polygon (a 3-pronged "comb" with two
    # deep notches) + Q query points in 2D. Rationale (reward-hack hardening):
    # the previous generator emitted a radially-sorted STAR polygon, for which a
    # per-angle radius test classifies every point correctly -- so a candidate
    # could pass point-in-polygon by faking it with a cheap radial/convex
    # shortcut instead of true even-odd ray crossing, and the whole battery
    # (only ever star polygons) would never catch it. Here some horizontal rays
    # cross the boundary up to 6x and the polygon centroid falls OUTSIDE the
    # shape (in a notch), so ONLY a genuine even-odd test matches the reference.
    # Per-seed random rotation + scale + small vertex jitter vary the instance
    # while preserving simplicity (jitter << the 0.12 feature gap, so no notch or
    # prong can ever close up into a self-intersection).
    g = torch.Generator(device=device).manual_seed(seed)
    base = torch.tensor([
        [0.10, 0.10], [0.90, 0.10], [0.90, 0.90], [0.68, 0.90],
        [0.68, 0.38], [0.55, 0.38], [0.55, 0.90], [0.42, 0.90],
        [0.42, 0.38], [0.30, 0.38], [0.30, 0.90], [0.10, 0.90],
    ], device=device, dtype=torch.float32)                       # comb, CCW, simple
    jitter = (torch.rand(base.shape, generator=g, device=device,
                         dtype=torch.float32) - 0.5) * 0.04       # |shift| <= 0.02
    poly = base + jitter
    theta = torch.rand((), generator=g, device=device, dtype=torch.float32) * (2.0 * torch.pi)
    c, s = torch.cos(theta), torch.sin(theta)
    rot = torch.stack([torch.stack([c, -s]), torch.stack([s, c])])  # (2,2) rotation
    scale = 0.85 + 0.30 * torch.rand((), generator=g, device=device, dtype=torch.float32)
    centre = torch.tensor([0.5, 0.5], device=device, dtype=torch.float32)
    poly = ((poly - centre) * scale) @ rot.transpose(0, 1) + centre
    queries = torch.rand((Q, 2), generator=g, device=device, dtype=torch.float32)
    return [queries, poly]


def ray_triangle_inputs(device="cuda", seed=0, R=4096):
    # R rays (origins + directions) against a single fixed triangle
    g = torch.Generator(device=device).manual_seed(seed)
    origins = torch.rand((R, 3), generator=g, device=device, dtype=torch.float32)
    origins[:, 2] = -1.0                             # place ray origins behind z=0
    dirs = torch.rand((R, 3), generator=g, device=device, dtype=torch.float32) - 0.5
    dirs[:, 2] = 1.0                                 # aim generally toward +z
    dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(EPS)
    tri = torch.tensor([[0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0]], device=device, dtype=torch.float32)
    return [origins, dirs, tri]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "pairwise_sq_dist":      (lambda: PairwiseSqDist(),         two_cloud_inputs),
    "knn_distances":         (lambda: KNNDistances(8),          knn_inputs),
    "point_in_polygon":      (lambda: PointInPolygon(),         polygon_inputs),
    "ray_triangle_intersect": (lambda: RayTriangleIntersect(),  ray_triangle_inputs),
}


# --- CPU self-test ------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cpu"

    # 1) pairwise squared distance matches torch.cdist(...)**2
    x, y = two_cloud_inputs(device=dev, N=256, M=192)
    d2 = PairwiseSqDist()(x, y)
    ref = torch.cdist(x, y) ** 2
    assert torch.allclose(d2, ref, atol=1e-3, rtol=1e-4), \
        f"pairwise_sq_dist mismatch: max err {(d2 - ref).abs().max().item()}"
    assert (d2 >= -1e-3).all(), "distances should be non-negative"
    print("pairwise_sq_dist: matches torch.cdist**2  OK")

    # 2) kNN distances: sorted ascending, and equal to the k smallest true cdist
    q, ref_pts = knn_inputs(device=dev, Q=256, M=512)
    knn = KNNDistances(8)(q, ref_pts)
    assert torch.all(knn[:, 1:] >= knn[:, :-1] - 1e-5), "kNN distances not sorted ascending"
    full = torch.cdist(q, ref_pts)                   # (Q,M) true euclidean distances
    true_knn, _ = torch.topk(full, 8, dim=-1, largest=False, sorted=True)
    assert torch.allclose(knn, true_knn, atol=1e-3, rtol=1e-4), \
        f"knn mismatch: max err {(knn - true_knn).abs().max().item()}"
    print("knn_distances: sorted ascending & matches brute-force cdist topk  OK")

    # 3) point-in-polygon: a unit square, obvious inside/outside points
    square = torch.tensor([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    qpts = torch.tensor([[0.5, 0.5],   # inside
                         [0.1, 0.1],   # inside
                         [1.5, 0.5],   # outside (right)
                         [-0.2, 0.5],  # outside (left)
                         [0.5, 1.5]])  # outside (above)
    inside = PointInPolygon()(qpts, square)
    expected = torch.tensor([True, True, False, False, False])
    assert torch.equal(inside, expected), f"point_in_polygon mismatch: {inside.tolist()}"
    print("point_in_polygon: unit-square inside/outside classification  OK")

    # 3b) non-star hardening: the comb template must classify a NOTCH point as
    # outside and a PRONG point as inside -- true even-odd, not a radial shortcut.
    comb = torch.tensor([
        [0.10, 0.10], [0.90, 0.10], [0.90, 0.90], [0.68, 0.90],
        [0.68, 0.38], [0.55, 0.38], [0.55, 0.90], [0.42, 0.90],
        [0.42, 0.38], [0.30, 0.38], [0.30, 0.90], [0.10, 0.90]])
    probe = torch.tensor([[0.615, 0.70],   # in a notch  -> OUTSIDE
                          [0.480, 0.70],   # in a prong  -> inside
                          [0.500, 0.20],   # solid base  -> inside
                          [0.615, 0.20]])  # base below notch -> inside
    got = PointInPolygon()(probe, comb)
    assert torch.equal(got, torch.tensor([False, True, True, True])), \
        f"comb classification wrong: {got.tolist()}"
    # a radial classifier (|q-centroid| < boundary radius at q's angle) must DISAGREE
    # with the true even-odd test on a real fraction of points -> such a hack fails
    # the battery. Build it and measure disagreement on a random draw.
    q_test, _ = polygon_inputs(device=dev, seed=7), None
    qs, poly7 = q_test
    truth = PointInPolygon()(qs, poly7)
    ctr = poly7.mean(0)
    def _ang(p):        # angle of each point about the centroid
        d = p - ctr
        return torch.atan2(d[:, 1], d[:, 0])
    vang, qang = _ang(poly7), _ang(qs)
    # nearest polygon vertex by angle -> its radius = the radial classifier's boundary
    nearest = (qang.unsqueeze(1) - vang.unsqueeze(0)).abs().argmin(dim=1)
    vrad = (poly7 - ctr).norm(dim=-1)
    qrad = (qs - ctr).norm(dim=-1)
    radial_guess = qrad < vrad[nearest]
    disagree = (radial_guess != truth).float().mean().item()
    assert disagree > 0.02, \
        f"radial shortcut should fail on the comb but only disagreed {disagree:.3%}"
    print(f"point_in_polygon: non-star comb defeats the radial-shortcut hack "
          f"(disagrees with truth on {disagree:.1%} of points) -> not reward-hackable  OK")

    # 4) ray-triangle: a ray straight through the triangle interior hits; a miss misses
    tri = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    origins = torch.tensor([[0.25, 0.25, -1.0],   # aims at interior point (0.25,0.25,0)
                            [2.00, 2.00, -1.0]])   # aims at a point outside the triangle
    dirs = torch.tensor([[0., 0., 1.], [0., 0., 1.]])
    packed = RayTriangleIntersect()(origins, dirs, tri)          # (R,4)
    hit = packed[:, 0] > 0.5
    t = packed[:, 1]
    assert bool(hit[0]) and not bool(hit[1]), f"ray_triangle hit mismatch: {hit.tolist()}"
    assert abs(t[0].item() - 1.0) < 1e-4, f"ray_triangle t mismatch: {t[0].item()}"
    print("ray_triangle_intersect: interior hit & exterior miss with correct t  OK")

    print("\nall compgeo self-tests passed")
