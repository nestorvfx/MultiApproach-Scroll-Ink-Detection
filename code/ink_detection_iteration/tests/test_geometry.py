"""Grid, normals, chunk sampling and the guard's pixel mapping, on synthetic data (CPU)."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ink_iter.ct import ChunkSampler, RemoteZarr  # noqa: E402
from ink_iter.grid import SheetGrid  # noqa: E402
from ink_iter.guard import pixel_blank  # noqa: E402


def chunks_touched(pts, C: int):
    """Chunk indices [n, 3] (long tensor) of every trilinear corner of pts [..., 3]."""
    base = torch.floor(pts.reshape(-1, 3)).long()
    ids = []
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                ids.append(torch.div(base + torch.tensor((dz, dy, dx), device=pts.device), C, rounding_mode="floor"))
    return torch.unique(torch.cat(ids), dim=0)


def _local_zarr(tmp_path, shape=(40, 50, 60), C=16, fn=None):
    """A zarr v2 level on disk laid out like the CT cache (raw uint8 chunks at z/y/x)."""
    root = tmp_path / "ct"
    root.mkdir()
    (root / ".zarray").write_text(json.dumps({"shape": list(shape), "chunks": [C, C, C], "dtype": "|u1",
                                              "compressor": None, "fill_value": 0, "order": "C",
                                              "zarr_format": 2, "dimension_separator": "/"}))
    z, y, x = np.meshgrid(*(np.arange(s) for s in shape), indexing="ij")
    vol = fn(z, y, x).astype(np.uint8)
    nz, ny, nx = (-(-s // C) for s in shape)
    for cz in range(nz):
        for cy in range(ny):
            for cx in range(nx):
                block = np.zeros((C, C, C), np.uint8)
                part = vol[cz * C:(cz + 1) * C, cy * C:(cy + 1) * C, cx * C:(cx + 1) * C]
                block[:part.shape[0], :part.shape[1], :part.shape[2]] = part
                p = root / str(cz) / str(cy) / str(cx)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(block.tobytes())
    return RemoteZarr("http://unused", root), vol


def test_trilinear_is_exact_on_a_linear_volume_across_chunk_borders(tmp_path):
    z, _ = _local_zarr(tmp_path, fn=lambda z, y, x: 10 + 2 * z + y + x)          # max 10+78+49+59 = 196
    rng = np.random.default_rng(0)
    pts = rng.uniform([1, 1, 1], [38, 48, 58], (5000, 3))
    ids = chunks_touched(torch.as_tensor(pts), z.C).numpy()
    smp = ChunkSampler(z, ids, "cpu")
    got = smp.sample(torch.as_tensor(pts)).numpy()
    want = 10 + 2 * pts[:, 0] + pts[:, 1] + pts[:, 2]
    assert np.abs(got - want).max() < 1e-3


def test_outside_the_volume_and_missing_chunks_read_zero(tmp_path):
    z, _ = _local_zarr(tmp_path, fn=lambda z, y, x: np.full(z.shape, 100))
    ids = np.array([[0, 0, 0]])
    smp = ChunkSampler(z, ids, "cpu")                                           # only chunk (0,0,0) loaded
    pts = torch.tensor([[5.0, 5.0, 5.0], [-3.0, 5.0, 5.0], [5.0, 5.0, 40.0]])
    v = smp.sample(pts).numpy()
    assert v[0] == pytest.approx(100) and v[1] == 0 and v[2] == 0


def test_chunks_touched_includes_both_corners():
    ids = chunks_touched(torch.tensor([[15.5, 0.2, 31.9]], dtype=torch.float64), 16).numpy()
    got = {tuple(r) for r in ids}
    assert got == {(a, 0, c) for a in (0, 1) for c in (1, 2)}


def _cylinder_tifxyz(d, R=200.0, cy=300.0, cx=300.0, H=40, W=60, cell_vox=5.0, level0_um=8.64):
    """A patch of a cylinder about the axis (y=cy, x=cx): rows = z, columns = arc length."""
    import tifffile

    d.mkdir(parents=True)
    zz = np.arange(H)[:, None] * cell_vox + 100
    th = np.arange(W)[None, :] * cell_vox / R
    y = np.broadcast_to(cy + R * np.cos(th), (H, W))
    x = np.broadcast_to(cx + R * np.sin(th), (H, W))
    z = np.broadcast_to(zz, (H, W))
    for a, v in (("x", x), ("y", y), ("z", z)):
        tifffile.imwrite(d / f"{a}.tif", np.ascontiguousarray(v, np.float32))
    (d / "meta.json").write_text(json.dumps({"vesuvius": {"cell_um": cell_vox * level0_um, "level0_um": level0_um}}))
    return {"z": [0.0, 1000.0], "y": [cy, cy], "x": [cx, cx]}


def test_grid_shape_points_and_inward_normals(tmp_path):
    axis = _cylinder_tifxyz(tmp_path / "m.tifxyz")
    g = SheetGrid(tmp_path / "m.tifxyz", axis, 8.64, device="cpu")
    assert g.f == pytest.approx(5.0)
    assert g.shape == (int(39 * 5.0) + 1, int(59 * 5.0) + 1)
    p, n, ok = g.band(0, g.shape[0])
    assert ok[5:-5, 5:-5].all()
    # a pixel at an integer multiple of f is its cell's point
    assert torch.allclose(p[50, 100], g.xyz[10, 20])
    # normals are unit and point toward the axis
    inward = torch.stack([torch.zeros_like(p[..., 0]), 300 - p[..., 1], 300 - p[..., 2]], -1)
    inward = inward / torch.linalg.vector_norm(inward, dim=-1, keepdim=True)
    cos = (n * inward).sum(-1)[ok]
    assert torch.allclose(torch.linalg.vector_norm(n, dim=-1)[ok], torch.ones(1, dtype=n.dtype))
    assert cos.min() > 0.99


def test_one_orientation_for_the_whole_sheet_with_a_rough_axis(tmp_path):
    """A cylinder patch about (300, 300) given an axis 260 voxels off: about 40 % of its cells face away from that axis,
    yet every normal keeps the sheet's own orientation, toward the true centre (no cell's depth order reversed)."""
    _cylinder_tifxyz(tmp_path / "m.tifxyz")
    rough = {"z": [0.0, 1000.0], "y": [300.0, 300.0], "x": [560.0, 560.0]}
    g = SheetGrid(tmp_path / "m.tifxyz", rough, 8.64, device="cpu")
    assert 0.5 < g.axis_agree < 0.7
    p, n, ok = g.band(0, g.shape[0])
    centre = torch.stack([torch.zeros_like(p[..., 0]), 300 - p[..., 1], 300 - p[..., 2]], -1)
    centre = centre / torch.linalg.vector_norm(centre, dim=-1, keepdim=True)
    assert (n * centre).sum(-1)[ok].min() > 0.99


def test_a_mirrored_mesh_is_told_from_one_seen_from_the_front(tmp_path):
    import tifffile

    axis = _cylinder_tifxyz(tmp_path / "m.tifxyz")             # rows along z downward, columns along theta
    g = SheetGrid(tmp_path / "m.tifxyz", axis, 8.64, device="cpu")
    assert g.recto_from_front() == pytest.approx(0.0)          # the recto (facing the axis) seen from behind
    d = tmp_path / "front.tifxyz"
    d.mkdir()
    for a in ("x", "y", "z"):
        tifffile.imwrite(d / f"{a}.tif", np.ascontiguousarray(tifffile.imread(tmp_path / "m.tifxyz" / f"{a}.tif")[:, ::-1]))
    (d / "meta.json").write_text((tmp_path / "m.tifxyz" / "meta.json").read_text())
    assert SheetGrid(d, axis, 8.64, device="cpu").recto_from_front() == pytest.approx(1.0)


def test_pixel_blank_maps_pixels_to_their_nearest_cell():
    cell = np.full((4, 5), np.inf, np.float32)
    cell[1, 2] = 100.0
    blank = pixel_blank(cell, f=4.0, shape=(13, 17), radius_um=500.0)
    rows, cols = np.nonzero(blank)
    assert rows.min() == 2 and rows.max() == 5 and cols.min() == 6 and cols.max() == 9
