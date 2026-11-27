"""Stage `render` (per site): each fitted sheet unwrapped and rendered from the official CT, on the GPU.

Unwrapping (in the site's frame, sheetfit.Frame): rows are one voxel apart along t1 (the scroll axis projected onto
the sheet's plane); along each row, columns are one voxel of arc apart on the sheet itself (the integral of
sqrt(1 + (d depth / d b)^2) db), measured from the sheet's middle column. A pixel's 3-D point is
p0 + a t1 + b t2 + depth n0. The stretch along the rows (the sheet's slope along t1) is not corrected: at most ~40 %
where the slope gate (45 degrees) lets a sheet through, usually a few percent; harmless for pretraining.

Rendering, the convention of every 9 um training item and of the prize-sheet renders (ink_detection_iteration
render.py): layer k samples the scan at point + (k - K) * normal, one voxel apart, trilinear, the normal pointing
TOWARD THE SCROLL AXIS, so the papyrus body lies at low indices and the m7 surface at the centre layer K. LAYERS = 21
(the official 21-slice representation; the model reads 17 of them with +-2 jitter).

The normal's orientation is chosen once per sheet: toward the scroll axis on average over its pixels. A pixel is valid
where the sheet is (its fitted cells, nearest-cell lookup) and its point lies outside every exclusion zone. Each patch
is cropped to its valid pixels' bounding box.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from . import overview
from .pool import ChunkPool, keys_for_points
from .remote import ZarrArray

LAYERS = 21


@dataclass
class Unwrapped:
    sheet_index: int
    P: object            # (H, W, 3) torch float32, processed voxels (z, y, x)
    n: object            # (H, W, 3) torch float32, unit normals toward the axis
    valid: object        # (H, W) torch bool
    z0: int              # processed-level height of row 0
    meta: dict


def _fill_nearest(a: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    bad = ~np.isfinite(a)
    if not bad.any():
        return a
    if bad.all():
        return np.zeros_like(a)
    idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def _zones_inside(P, zones):
    import torch

    hit = torch.zeros(P.shape[:-1], dtype=torch.bool, device=P.device)
    for lo, hi, _ in zones:
        lo_t = torch.as_tensor(lo, dtype=P.dtype, device=P.device)
        hi_t = torch.as_tensor(hi, dtype=P.dtype, device=P.device)
        hit |= ((P >= lo_t) & (P < hi_t)).all(-1)
    return hit


def unwrap(sheet, fr, ov: dict, zones, device) -> Unwrapped | None:
    """A fitted height field over its site's frame -> pixel points, normals and validity (see the module text)."""
    import torch

    dev = torch.device(device)
    S = torch.as_tensor(_fill_nearest(sheet.r), dtype=torch.float32, device=dev)          # (Nz, Nt) depth along n0
    mask = torch.as_tensor(sheet.mask, device=dev)
    nz, nt = S.shape
    step = float(fr.step)
    rows_valid = np.nonzero(sheet.mask.any(1))[0]
    k0, k1 = int(rows_valid.min()), int(rows_valid.max())
    ao = torch.arange(int(math.ceil(fr.a[k0])), int(math.floor(fr.a[k1])) + 1, device=dev, dtype=torch.float32)
    if ao.numel() < 8:
        return None
    kf = (ao - float(fr.a[0])) / step
    ka = kf.floor().long().clamp(0, nz - 1)
    kb = (ka + 1).clamp(0, nz - 1)
    w = (kf - ka.float()).clamp(0, 1)[:, None]
    Srow = S[ka] * (1 - w) + S[kb] * w                                         # (H, Nt)
    Mrow = mask[kf.round().long().clamp(0, nz - 1)]                            # (H, Nt)
    seg = torch.sqrt(step ** 2 + (Srow[:, 1:] - Srow[:, :-1]) ** 2)           # arc of one column step on the sheet
    A = torch.cat([torch.zeros((Srow.shape[0], 1), device=dev), torch.cumsum(seg, 1)], 1)
    cols_valid = np.nonzero(sheet.mask.any(0))[0]
    jref = int((cols_valid.min() + cols_valid.max()) // 2)
    A = A - A[:, jref:jref + 1]
    jj = torch.arange(nt, device=dev)[None].expand_as(Mrow)
    jmin = torch.where(Mrow, jj, torch.full_like(jj, nt)).amin(1)
    jmax = torch.where(Mrow, jj, torch.full_like(jj, -1)).amax(1)
    has = jmax >= 0
    if not bool(has.any()):
        return None
    r_ = torch.arange(Srow.shape[0], device=dev)
    vmin = float(A[r_[has], jmin[has]].min())
    vmax = float(A[r_[has], jmax[has]].max())
    vo = torch.arange(int(math.floor(vmin)), int(math.ceil(vmax)) + 1, device=dev, dtype=torch.float32)
    H, W = ao.numel(), vo.numel()
    vv = vo[None].expand(H, W).contiguous()
    idx = torch.searchsorted(A.contiguous(), vv).clamp(1, nt - 1)
    a0 = torch.gather(A, 1, idx - 1)
    a1 = torch.gather(A, 1, idx)
    frac = ((vv - a0) / (a1 - a0).clamp_min(1e-6)).clamp(0, 1)
    jf = (idx - 1).float() + frac
    inside_cols = (vv >= A[:, :1]) & (vv <= A[:, -1:])
    s0 = torch.gather(Srow, 1, idx - 1)
    s1 = torch.gather(Srow, 1, idx)
    depth = s0 * (1 - frac) + s1 * frac
    valid = torch.gather(Mrow, 1, jf.round().long().clamp(0, nt - 1)) & inside_cols
    bcoord = float(fr.b[0]) + jf * step
    P = fr.to_xyz(ao[:, None].expand(H, W), bcoord, depth)                     # (H, W, 3) z, y, x
    du = torch.zeros_like(P)
    dv = torch.zeros_like(P)
    du[1:-1] = (P[2:] - P[:-2]) / 2
    du[0], du[-1] = P[1] - P[0], P[-1] - P[-2]
    dv[:, 1:-1] = (P[:, 2:] - P[:, :-2]) / 2
    dv[:, 0], dv[:, -1] = P[:, 1] - P[:, 0], P[:, -1] - P[:, -2]
    n = torch.cross(du, dv, dim=-1)
    n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    valid &= torch.isfinite(P).all(-1) & torch.isfinite(n).all(-1)
    # one orientation per sheet: toward the scroll axis on average (a per-pixel sign would flip on oblique sheets)
    zz = P[..., 0].reshape(-1).cpu().numpy()
    cy = torch.as_tensor(np.interp(zz, ov["z"], ov["cy"]), dtype=torch.float32, device=dev).view(H, W)
    cx = torch.as_tensor(np.interp(zz, ov["z"], ov["cx"]), dtype=torch.float32, device=dev).view(H, W)
    to_axis = torch.stack([torch.zeros_like(cy), cy - P[..., 1], cx - P[..., 2]], -1)
    to_axis = to_axis / to_axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    mean_cos = float((n * to_axis).sum(-1)[valid].mean()) if bool(valid.any()) else 0.0
    if mean_cos < 0:
        n = -n
    excluded = 0
    if zones:
        hit = _zones_inside(P, zones) & valid
        excluded = int(hit.sum())
        valid &= ~hit
    if int(valid.sum()) == 0:
        return None
    rr = torch.nonzero(valid.any(1)).reshape(-1)
    cc = torch.nonzero(valid.any(0)).reshape(-1)
    r0, r1, c0, c1 = int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1
    meta = {"excluded_px": excluded, "normal_to_axis_cos": round(abs(mean_cos), 3),
            "centre_zyx": [round(float(x), 1) for x in P[(r0 + r1) // 2, (c0 + c1) // 2].tolist()]}
    return Unwrapped(sheet.index, P[r0:r1, c0:c1].contiguous(), n[r0:r1, c0:c1].contiguous(),
                     valid[r0:r1, c0:c1].contiguous(), 0, meta)


def render(ct: ZarrArray, sheets: list[Unwrapped], device, layers: int = LAYERS) -> tuple[list, dict]:
    """uint8 (layers, H, W) per sheet (0 outside its valid pixels), from one pool of the CT chunks they need."""
    import torch

    t0 = time.time()
    K = layers // 2
    keys = set()
    for u in sheets:
        pts = u.P[u.valid]
        if pts.numel():
            keys.update(keys_for_points(pts, ct.chunks, ct.shape, pad=K + 1.5, stride=2))
    fetched = ct.fetch(sorted(keys))
    t1 = time.time()
    pool = ChunkPool(ct, keys, device, fetched)
    del fetched
    out = []
    for u in sheets:
        H, W = u.valid.shape
        img = torch.zeros((layers, H, W), dtype=torch.uint8, device=u.P.device)
        pts = u.P[u.valid]
        nn_ = u.n[u.valid]
        for k in range(layers):
            vals = pool.sample(pts + (k - K) * nn_)
            img[k][u.valid] = vals.round().clamp(0, 255).to(torch.uint8)
        out.append(img)
    st = {"ct_chunks": pool.n_keys, "ct_present": pool.n_present, "ct_fetch_s": round(t1 - t0, 1),
          "render_s": round(time.time() - t1, 1)}
    del pool
    return out, st


def window_origins(valid, window: int = 256, stride: int = 32, min_frac: float = 0.98):
    """Top-left corners (on a stride grid) of the window x window crops with >= min_frac valid pixels: (n, 2) int32."""
    import torch

    H, W = valid.shape
    if H < window or W < window:
        return np.zeros((0, 2), np.int32)
    ii = torch.cumsum(torch.cumsum(valid.float(), 0), 1)
    ii = torch.nn.functional.pad(ii, (1, 0, 1, 0))
    ys = torch.arange(0, H - window + 1, stride, device=valid.device)
    xs = torch.arange(0, W - window + 1, stride, device=valid.device)
    Y, X = torch.meshgrid(ys, xs, indexing="ij")
    s = ii[Y + window, X + window] - ii[Y, X + window] - ii[Y + window, X] + ii[Y, X]
    ok = s >= min_frac * window * window
    return torch.stack([Y[ok], X[ok]], -1).to(torch.int32).cpu().numpy()


def texture_mask(img, valid, block: int = 16, min_std: float = 5.0):
    """valid restricted to papyrus texture: 16-px blocks of the surface layers (mean of the centre three) whose
    grey-level standard deviation is below min_std are featureless (a container wall, packing, a flat band of the
    m7 off the papyrus) and drop out. Measured 2026-10-05: papyrus blocks have std >= ~7 (median 11-29 per patch on
    PHerc0846A / 1218 / Paris 4); a featureless m7 sheet had a median of 3.6."""
    import torch
    import torch.nn.functional as F

    L = img.shape[0]
    c = img[L // 2 - 1:L // 2 + 2].float().mean(0)[None, None]
    v = valid.float()[None, None]
    m1 = F.avg_pool2d(c * v, block, ceil_mode=True)
    m2 = F.avg_pool2d(c * c * v, block, ceil_mode=True)
    mv = F.avg_pool2d(v, block, ceil_mode=True).clamp_min(1e-6)
    var = (m2 / mv - (m1 / mv) ** 2).clamp_min(0)
    ok = (var.sqrt() >= min_std) | (mv < 0.25)                # blocks mostly outside the sheet are left to `valid`
    ok = F.interpolate(ok.float(), scale_factor=block, mode="nearest")[0, 0, :valid.shape[0], :valid.shape[1]] > 0.5
    return valid & ok
