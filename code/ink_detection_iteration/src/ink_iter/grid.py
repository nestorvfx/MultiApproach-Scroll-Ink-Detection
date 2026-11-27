"""A sheet's pixel grid: the flattened mesh resampled at the scan's pitch, each pixel with its 3-D point and unit
normal. It is the grid of the archive's clean sheet (surface_extraction pipeline/cleansheet.py), reproduced exactly,
so every image of a sheet — render, masks, predictions, labels — shares one pixel grid:

    points   bilinear between the four mesh cells around the pixel (all four must be valid)
    normals  from the cell grid's masked-Gaussian-smoothed positions (sigma 2 cells), with one orientation for the
             whole sheet: the side most of its cells face toward the scroll axis (the recto — the side the sheet's mesh
             traces — faces the axis), so a positive offset along the normal leaves the papyrus body; axis_agree is the
             share of cells whose own normal faces the axis
    facing   recto_from_front: the share of cells whose image (rows down, columns to the right) shows the recto from
             the front, as the official meshes do (PHerc0139 GT windings, PHerc1667 flatboi meshes and merged unwrap);
             below 0.5 the mesh is mirrored and the render refuses it
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SIGMA_CELLS = 2.0


def read_tifxyz(d: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """(xyz float64 [H, W, 3] in (z, y, x) order, valid bool [H, W], meta.json)."""
    import tifffile

    d = Path(d)
    x, y, z = (tifffile.imread(d / f"{a}.tif").astype(np.float64) for a in ("x", "y", "z"))
    valid = (x >= 0) & (y >= 0) & (z >= 0)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return np.stack([z, y, x], axis=-1), valid, meta


def _interp(x, xp, fp):
    """np.interp on the device (xp increasing, clamped at both ends)."""
    import torch

    j = torch.searchsorted(xp, x.contiguous(), right=True).clamp(1, len(xp) - 1) - 1
    out = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]) * (x - xp[j]) + fp[j]
    return torch.where(x <= xp[0], fp[0], torch.where(x >= xp[-1], fp[-1], out))


def smoothed_normals(xyz, valid, sigma: float = SIGMA_CELLS):
    """Unit normals of a cell grid (float64 [H, W, 3], bool [H, W] tensors) from its masked-Gaussian-smoothed
    positions, and where they are defined."""
    import torch

    F = torch.nn.functional
    r = int(4 * sigma + 0.5)
    g = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=xyz.device, dtype=torch.float64) / sigma) ** 2)
    g = g / g.sum()

    def blur(t):
        t = F.conv2d(t[:, None], g.view(1, 1, 1, -1), padding=(0, r))
        return F.conv2d(t, g.view(1, 1, -1, 1), padding=(r, 0))[:, 0]

    v = valid.double()
    w = blur(v[None])[0]
    f = blur((xyz * v[..., None]).permute(2, 0, 1)) / w.clamp(min=1e-6)
    du, dv = torch.gradient(f, dim=1)[0], torch.gradient(f, dim=2)[0]
    n = torch.stack([du[1] * dv[2] - du[2] * dv[1], du[2] * dv[0] - du[0] * dv[2], du[0] * dv[1] - du[1] * dv[0]], -1)
    norm = torch.linalg.vector_norm(n, dim=-1, keepdim=True)
    return n / norm.clamp(min=1e-9), valid & (norm[..., 0] > 1e-9)


class SheetGrid:
    """The pixel grid of one sheet. Coordinates are voxel indices of the processed scan level."""

    def __init__(self, mesh_dir: Path, axis: dict, pitch_um: float, level: int = 0, device="cuda"):
        import torch

        xyz, valid, meta = read_tifxyz(mesh_dir)
        self.meta = meta
        self.cell_um = float(meta["vesuvius"]["cell_um"])
        self.pitch_um = float(pitch_um)
        s = 2.0 ** level
        dev = torch.device(device)
        self.xyz = torch.as_tensor(xyz / s, device=dev)
        valid_t = torch.as_tensor(valid, device=dev)
        zs, ay, ax = (torch.as_tensor(np.asarray(axis[k], np.float64) / s, device=dev) for k in ("z", "y", "x"))
        nrm, nok = smoothed_normals(self.xyz, valid_t)
        cy = _interp(self.xyz[..., 0], zs, ay)
        cx = _interp(self.xyz[..., 0], zs, ax)
        inward = torch.stack([torch.zeros_like(cy), cy - self.xyz[..., 1], cx - self.xyz[..., 2]], -1)
        self.okc = valid_t & nok
        # one orientation for the whole sheet, the mesh's own: its normals keep their continuity, and the axis only
        # decides which face is the recto (the side most of the sheet's cells face). Orienting each cell on its own
        # would reverse the depth order wherever the direction to the axis runs along the sheet (a rough axis, a
        # crushed scroll, a tilted or kinked part of the sheet).
        side = torch.sign((nrm * inward).sum(-1))[self.okc]
        s = 1.0 if float(side.sum()) >= 0 else -1.0
        self.nrm = nrm * s
        self.axis_agree = float((side == s).double().mean()) if side.numel() else float("nan")
        self._inward = inward
        self.H, self.W = valid.shape
        self.f = self.cell_um / self.pitch_um                      # output pixels per mesh cell
        self.shape = (int((self.H - 1) * self.f) + 1, int((self.W - 1) * self.f) + 1)

    def recto_from_front(self) -> float:
        """The share of the mesh's interior cells (all four neighbours valid) where the image — rows down, columns to
        the right — shows the surface as seen from the scroll axis: right x down (into the image) points away from
        the axis, with the scan's (x, y, z) taken as a right-handed frame. 1 = the recto from the front, as the
        official meshes show it; 0 = mirrored."""
        import torch

        v = self.okc
        ok = v.clone()
        ok[1:] &= v[:-1]
        ok[:-1] &= v[1:]
        ok[:, 1:] &= v[:, :-1]
        ok[:, :-1] &= v[:, 1:]
        if not bool(ok.any()):
            return float("nan")
        p = self.xyz.flip(-1)                                    # (x, y, z)
        dr, dc = torch.gradient(p, dim=0)[0], torch.gradient(p, dim=1)[0]
        into = torch.linalg.cross(dc, dr, dim=-1)
        return float(((into * self._inward.flip(-1)).sum(-1) < 0)[ok].double().mean())

    def points(self, rows, cols):
        """Pixel coordinates (float64 tensors, same shape) -> (point, unit normal, all four cells valid)."""
        import torch

        u, v = rows / self.f, cols / self.f
        i0 = u.floor().long().clamp(0, self.H - 2)
        j0 = v.floor().long().clamp(0, self.W - 2)
        a, b = (u - i0)[..., None], (v - j0)[..., None]
        corners = [(i0, j0), (i0 + 1, j0), (i0, j0 + 1), (i0 + 1, j0 + 1)]
        okc = self.okc
        ok = okc[i0, j0] & okc[i0 + 1, j0] & okc[i0, j0 + 1] & okc[i0 + 1, j0 + 1]
        wts = [(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b]
        p = sum(w * self.xyz[ci, cj] for w, (ci, cj) in zip(wts, corners))
        n = sum(w * self.nrm[ci, cj] for w, (ci, cj) in zip(wts, corners))
        return p, n / torch.linalg.vector_norm(n, dim=-1, keepdim=True).clamp(min=1e-9), ok

    def band(self, y0: int, y1: int):
        """Every pixel of rows [y0, y1): (point [h, W, 3], normal [h, W, 3], ok [h, W])."""
        import torch

        dev = self.xyz.device
        rows = torch.arange(y0, y1, device=dev, dtype=torch.float64)
        cols = torch.arange(self.shape[1], device=dev, dtype=torch.float64)
        u, v = torch.meshgrid(rows, cols, indexing="ij")
        return self.points(u, v)

    def cell_points(self) -> tuple[np.ndarray, np.ndarray]:
        """Valid mesh cells: their 3-D points (voxels, [N, 3]) and (row, col) indices ([N, 2])."""
        ok = self.okc.cpu().numpy()
        ij = np.argwhere(ok)
        return self.xyz.cpu().numpy()[ok], ij
