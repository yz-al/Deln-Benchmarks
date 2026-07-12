"""
KernelBench-style reference tasks for the geometry-processing (discrete
differential geometry) operations.

Each task is a PyTorch reference (the *correctness + speed oracle*, exactly like
KernelBench: a candidate kernel must match this output on random inputs and is
scored by speedup over this torch-eager baseline). `export_kernelbench.py` turns
these into per-op KernelBench task files; the self-contained evaluator in
`evaluator.py` also consumes them directly.

A mesh is a pair of torch tensors: vertex positions ``verts`` (V,3) float and
triangle faces ``faces`` (F,3) int64. The ops here are the single-forward-pass,
torch-expressible shapes that map cleanly onto a GPU kernel -- per-face maps and
per-vertex scatter-adds -- the right target for Wafer/Luminal generation. The
iterative / sparse-solve geometry algorithms (geodesic heat method, implicit
mean-curvature flow, Taubin sweeps) are intentionally excluded from the
kernel-gen loop; they are multi-kernel / linear-solve algorithms benchmarked
separately (see ../group6_frontier/geometry_processing/).
"""
import torch
import torch.nn as nn

EPS = 1e-12


# --- shared discrete-operator helpers (per-face maps + per-vertex scatter-adds) ---

def _cotangents(verts, faces):
    # cot0,cot1,cot2 = cotangent of the interior angle at each face corner, and
    # the double area (|edge0 x edge1|). cot at a corner = (adjacent edges dot)
    # / (2 * area). One entry per face.
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    dbl = torch.cross(v1 - v0, v2 - v0, dim=-1).norm(dim=-1).clamp_min(EPS)  # 2*area
    cot0 = ((v1 - v0) * (v2 - v0)).sum(-1) / dbl     # angle at corner 0
    cot1 = ((v2 - v1) * (v0 - v1)).sum(-1) / dbl     # angle at corner 1
    cot2 = ((v0 - v2) * (v1 - v2)).sum(-1) / dbl     # angle at corner 2
    return cot0, cot1, cot2, dbl


def _cotan_laplacian_apply(verts, faces, x):
    # y = L x with the cotangent Laplacian L (libigl sign: off-diagonal
    # L_ij = w_ij >= 0, diagonal L_ii = -sum_j w_ij), w_ij = 1/2 (cot a + cot b).
    # (L x)_i = sum_j w_ij (x_j - x_i), assembled by per-edge scatter-add.
    V = verts.shape[0]
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    cot0, cot1, cot2, _ = _cotangents(verts, faces)
    w0 = 0.5 * cot0        # weight of edge (i1,i2), opposite corner 0
    w1 = 0.5 * cot1        # weight of edge (i2,i0), opposite corner 1
    w2 = 0.5 * cot2        # weight of edge (i0,i1), opposite corner 2
    y = torch.zeros_like(x)

    def _edge(a, b, w):
        wab = w.unsqueeze(-1) * (x[b] - x[a])
        y.index_add_(0, a, wab)
        y.index_add_(0, b, -wab)

    _edge(i1, i2, w0)
    _edge(i2, i0, w1)
    _edge(i0, i1, w2)
    return y


def _barycentric_mass(verts, faces):
    # lumped (diagonal) mass: each face donates area/3 to each of its 3 vertices.
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    v0, v1, v2 = verts[i0], verts[i1], verts[i2]
    area = 0.5 * torch.cross(v1 - v0, v2 - v0, dim=-1).norm(dim=-1)
    m = torch.zeros(verts.shape[0], device=verts.device, dtype=verts.dtype)
    third = area / 3.0
    m.index_add_(0, i0, third)
    m.index_add_(0, i1, third)
    m.index_add_(0, i2, third)
    return m.clamp_min(EPS)


# --- one nn.Module per geometry-processing op (torch reference / KernelBench oracle) ---

class FaceNormals(nn.Module):
    # per-face unit normal n_f = normalize((v1-v0) x (v2-v0)); one row per triangle
    def forward(self, verts, faces):                 # verts:(V,3) faces:(F,3) -> (F,3)
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        n = torch.cross(v1 - v0, v2 - v0, dim=-1)
        return n / n.norm(dim=-1, keepdim=True).clamp_min(EPS)


class CotanLaplacianApply(nn.Module):
    # y = L x, cotangent Laplacian applied to a per-vertex signal x (V,C).
    # The per-edge cotangent-weighted scatter-add -- the GPU-parallel primitive.
    def forward(self, verts, faces, x):              # x:(V,C) -> (V,C)
        return _cotan_laplacian_apply(verts, faces, x)


class MeanCurvatureVector(nn.Module):
    # mean-curvature normal Hn_i = (1/(2 A_i)) (L x)_i with x = vertex positions
    # and A_i the barycentric (lumped-mass) vertex area. |Hn| = mean curvature.
    def forward(self, verts, faces):                 # -> (V,3)
        lx = _cotan_laplacian_apply(verts, faces, verts)
        mass = _barycentric_mass(verts, faces)
        return 0.5 * lx / mass.unsqueeze(-1)


class LaplacianSmoothingStep(nn.Module):
    # one explicit Laplacian smoothing step x <- x + lambda * M^{-1} (L x); with
    # the cotangent L this is one forward-Euler mean-curvature-flow update.
    def __init__(self, lam=0.5):
        super().__init__(); self.lam = lam
    def forward(self, verts, faces):                 # -> (V,3)
        lx = _cotan_laplacian_apply(verts, faces, verts)
        mass = _barycentric_mass(verts, faces)
        return verts + self.lam * lx / mass.unsqueeze(-1)


# --- input generators (small triangulated meshes: verts float + faces int64) ---

def _grid_mesh(n, device, seed=0, bump=0.2, jitter=0.02):
    # a regularly triangulated n x n plane over [0,1]^2, lifted by a smooth bump
    # (+ tiny jitter) so cotangents / curvature are generic and non-degenerate.
    g = torch.Generator(device=device).manual_seed(seed)
    xs = torch.linspace(0.0, 1.0, n, device=device, dtype=torch.float32)
    gx, gy = torch.meshgrid(xs, xs, indexing="ij")
    z = bump * torch.sin(3.14159265 * gx) * torch.sin(3.14159265 * gy)
    if jitter:
        z = z + jitter * torch.rand((n, n), generator=g, device=device, dtype=torch.float32)
    verts = torch.stack([gx.reshape(-1), gy.reshape(-1), z.reshape(-1)], dim=-1).contiguous()
    idx = torch.arange(n * n, device=device).reshape(n, n)
    v00 = idx[:-1, :-1].reshape(-1)
    v01 = idx[:-1, 1:].reshape(-1)
    v10 = idx[1:, :-1].reshape(-1)
    v11 = idx[1:, 1:].reshape(-1)
    f1 = torch.stack([v00, v10, v11], dim=-1)        # lower triangle of each cell
    f2 = torch.stack([v00, v11, v01], dim=-1)        # upper triangle of each cell
    faces = torch.cat([f1, f2], dim=0).to(torch.int64)
    return verts, faces


def mesh_inputs(device="cuda", seed=0, n=48):
    # a mesh (verts, faces) for the per-face / per-vertex ops
    v, f = _grid_mesh(n, device, seed)
    return [v, f]


def mesh_signal_inputs(device="cuda", seed=0, n=48):
    # a mesh plus a random per-vertex 3-vector signal x for the Laplacian apply
    v, f = _grid_mesh(n, device, seed)
    g = torch.Generator(device=device).manual_seed(seed + 7)
    x = torch.rand((v.shape[0], 3), generator=g, device=device, dtype=torch.float32)
    return [v, f, x]


# name -> (module_factory, input_factory).  This registry drives the whole pipeline.
TASKS = {
    "cotan_laplacian_apply":    (lambda: CotanLaplacianApply(),      mesh_signal_inputs),
    "face_normals":             (lambda: FaceNormals(),              mesh_inputs),
    "mean_curvature_vector":    (lambda: MeanCurvatureVector(),      mesh_inputs),
    "laplacian_smoothing_step": (lambda: LaplacianSmoothingStep(0.5), mesh_inputs),
}


# --- CPU self-test ------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cpu"

    N = 12
    verts, faces = _grid_mesh(N, dev, seed=0)
    flat_v, flat_f = _grid_mesh(N, dev, seed=0, bump=0.0, jitter=0.0)
    grid = torch.arange(N * N).reshape(N, N)
    interior = grid[1:-1, 1:-1].reshape(-1)          # vertices not on the border

    # 1) face normals are unit length
    n = FaceNormals()(verts, faces)
    assert torch.allclose(n.norm(dim=-1), torch.ones(n.shape[0]), atol=1e-5), \
        "face normals are not unit length"
    # a flat mesh has all normals aligned with +/- z
    nf = FaceNormals()(flat_v, flat_f)
    assert torch.allclose(nf[:, :2].abs(), torch.zeros_like(nf[:, :2]), atol=1e-5), \
        "flat-mesh normals should be axis-aligned (+/- z)"
    print("face_normals: unit length & flat-mesh normals axis-aligned  OK")

    # 2) cotangent Laplacian annihilates constants (row sums are zero)
    ones = torch.ones((verts.shape[0], 3))
    lc = CotanLaplacianApply()(verts, faces, ones)
    assert lc.abs().max() < 1e-4, f"L @ const != 0: max {lc.abs().max().item()}"
    # and L is symmetric: <x, L y> == <L x, y>
    g = torch.Generator().manual_seed(1)
    xr = torch.rand((verts.shape[0], 3), generator=g)
    yr = torch.rand((verts.shape[0], 3), generator=g)
    lx = CotanLaplacianApply()(verts, faces, xr)
    ly = CotanLaplacianApply()(verts, faces, yr)
    lhs = (xr * ly).sum().item()
    rhs = (lx * yr).sum().item()
    assert abs(lhs - rhs) < 1e-3 * (abs(lhs) + 1.0), \
        f"cotangent Laplacian not symmetric: {lhs} vs {rhs}"
    print("cotan_laplacian_apply: annihilates constants & is symmetric  OK")

    # 3) mean-curvature vector vanishes at interior vertices of a flat mesh
    hv = MeanCurvatureVector()(flat_v, flat_f)
    assert hv[interior].abs().max() < 1e-4, \
        f"flat-mesh interior mean curvature != 0: {hv[interior].abs().max().item()}"
    print("mean_curvature_vector: ~0 on interior of a flat mesh  OK")

    # 4) one Laplacian smoothing step leaves flat-mesh interior vertices fixed (L x = 0)
    sm = LaplacianSmoothingStep(0.5)(flat_v, flat_f)
    assert torch.allclose(sm[interior], flat_v[interior], atol=1e-5), \
        "smoothing perturbed the interior of a flat mesh"
    # on a closed mesh (no boundary drift), smoothing a noisy octahedron must
    # reduce the Dirichlet energy -x^T L x >= 0
    oct_v = torch.tensor([[1., 0, 0], [-1, 0, 0], [0, 1, 0],
                          [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    oct_f = torch.tensor([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
                          [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], dtype=torch.int64)
    gg = torch.Generator().manual_seed(3)
    oct_v = oct_v + 0.05 * torch.rand((6, 3), generator=gg)   # roughen it
    e0 = -(oct_v * CotanLaplacianApply()(oct_v, oct_f, oct_v)).sum().item()
    v1 = LaplacianSmoothingStep(0.1)(oct_v, oct_f)
    e1 = -(v1 * CotanLaplacianApply()(v1, oct_f, v1)).sum().item()
    assert e1 <= e0 + 1e-6, f"smoothing increased Dirichlet energy: {e0} -> {e1}"
    print("laplacian_smoothing_step: fixes a flat mesh & lowers Dirichlet energy  OK")

    print("\nall geomproc self-tests passed")
