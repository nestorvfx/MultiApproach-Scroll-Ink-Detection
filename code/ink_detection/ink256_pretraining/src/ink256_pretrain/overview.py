"""Stage `overview` (per volume): the scroll's axis, radii and material map from a coarse CT pyramid level.

Reads one coarse level whole (the one nearest OVERVIEW_UM per voxel: ~0.2 GB for a survey scan, up to ~2.5 GB for a
2.4 um scan), then streams it through the GPU in 64-slice blocks (three passes), so GPU memory stays small:
- material = voxels above the Otsu threshold of the stored (non-zero) voxels: papyrus vs air inside the scan mask;
- the axis = per-slice centroid of the material, smoothed over +-1 mm of height (the "sweep frame" every radius and
  angle is measured about, as in surface_extraction);
- radii per slice: the 2nd / 99th percentile of the material's distance from the axis;
- the material map: material voxels per (overview slice, 5-degree sector, radial bin), so the planner can estimate how
  much papyrus any site holds.
Everything is stored in PROCESSED-level voxel units (volumes.Volume.level).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import remote
from .volumes import Volume

OVERVIEW_UM = 150.0          # target voxel of the overview level
N_SECTORS = 72               # 5-degree sectors of the material map
SMOOTH_MM = 1.0              # the axis is smoothed over +-SMOOTH_MM of height


def pick_level(v: Volume) -> tuple[int, remote.ZarrArray]:
    """The coarse level whose voxel is nearest OVERVIEW_UM (levels above the processed one only)."""
    best = None
    for lvl in range(v.level + 1, v.level + 8):
        url = remote.level_url(v.ct_url, lvl)
        if remote.get(url + "/.zarray") is None:
            break
        um = v.level0_um * 2 ** lvl
        score = abs(np.log(um / OVERVIEW_UM))
        if best is None or score < best[0]:
            best = (score, lvl)
    if best is None:
        raise FileNotFoundError(f"{v.key}: no coarser pyramid level than {v.level} at {remote.group_url(v.ct_url)}")
    return best[1], remote.ZarrArray(remote.level_url(v.ct_url, best[1]))


def otsu(hist: np.ndarray) -> int:
    """Otsu threshold of a 256-bin histogram (bins 1..255; 0 = unstored / masked)."""
    h = hist.astype(np.float64).copy()
    h[0] = 0
    p = h / max(h.sum(), 1.0)
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    sb[~np.isfinite(sb)] = 0
    return int(np.argmax(sb))


def build(v: Volume, out_dir: Path, device: str = "cuda") -> dict:
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lvl, arr = pick_level(v)
    f = 2 ** (lvl - v.level)                            # overview voxel in processed voxels
    vol = arr.read((0, 0, 0), arr.shape)
    t_read = time.time() - t0
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    if vol.dtype != np.uint8:                           # uint16 scans: window to 8 bits at the stored voxels' 0.1-99.9 %
        nz = vol[vol > 0]
        lo, hi = (np.percentile(nz, [0.1, 99.9]) if nz.size else (0, 1))
        vol = np.where(vol > 0, np.clip((vol.astype(np.float32) - lo) / max(hi - lo, 1) * 254 + 1, 1, 255), 0)
        vol = vol.astype(np.uint8)
    Z, Y, X = vol.shape
    BZ = 64                                             # slices per GPU block: memory stays small for any volume

    def blocks():
        for z0 in range(0, Z, BZ):
            yield z0, min(Z, z0 + BZ), torch.from_numpy(np.ascontiguousarray(vol[z0:z0 + BZ])).to(dev)

    hist = torch.zeros(256, dtype=torch.int64, device=dev)
    for _, _, t in blocks():                            # pass 1: the histogram -> the material threshold
        hist += torch.bincount(t.reshape(-1).long(), minlength=256)
    hist = hist.cpu().numpy()
    thr = otsu(hist)
    yy = torch.arange(Y, device=dev, dtype=torch.float32)
    xx = torch.arange(X, device=dev, dtype=torch.float32)
    cnt_n, cy_n, cx_n = np.zeros(Z), np.zeros(Z), np.zeros(Z)
    for z0, z1, t in blocks():                          # pass 2: per-slice material and centroid
        m = (t > thr).float()
        c = m.sum((1, 2))
        cnt_n[z0:z1] = c.cpu().numpy()
        cy_n[z0:z1] = ((m.sum(2) * yy[None]).sum(1) / c.clamp_min(1)).cpu().numpy()
        cx_n[z0:z1] = ((m.sum(1) * xx[None]).sum(1) / c.clamp_min(1)).cpu().numpy()
    occupied = cnt_n >= 0.02 * cnt_n.max()
    if occupied.sum() < 3:
        raise RuntimeError(f"{v.key}: the overview holds almost no material (threshold {thr})")
    zi = np.arange(Z)
    cy_i = np.interp(zi, zi[occupied], cy_n[occupied])
    cx_i = np.interp(zi, zi[occupied], cx_n[occupied])
    w = max(1, int(round(SMOOTH_MM * 1000 / (v.pitch_um * f))))
    kern = np.ones(2 * w + 1) / (2 * w + 1)
    pad = lambda a: np.pad(a, w, mode="edge")                       # noqa: E731
    cy_s = np.convolve(pad(cy_i), kern, mode="valid")
    cx_s = np.convolve(pad(cx_i), kern, mode="valid")
    gy, gx = torch.meshgrid(yy, xx, indexing="ij")
    rmax = int(np.ceil(np.hypot(Y, X)))
    rbin = max(1, int(np.ceil(rmax / 400)))                           # overview voxels per radial bin (<= ~400 bins)
    nrb = rmax // rbin + 1
    mapz = np.zeros((Z, N_SECTORS, nrb), np.int32)
    cyt = torch.as_tensor(cy_s, dtype=torch.float32, device=dev)
    cxt = torch.as_tensor(cx_s, dtype=torch.float32, device=dev)
    for z0, z1, t in blocks():                          # pass 3: the (slice, sector, radial bin) material map
        for s0 in range(z0, z1, 16):
            s1 = min(z1, s0 + 16)
            dy = gy[None] - cyt[s0:s1, None, None]
            dx = gx[None] - cxt[s0:s1, None, None]
            r = torch.sqrt(dy * dy + dx * dx)
            th = torch.atan2(dy, dx)                                  # angle convention: atan2(y - cy, x - cx)
            sec = ((th + np.pi) / (2 * np.pi) * N_SECTORS).long().clamp(0, N_SECTORS - 1)
            rb = (r / rbin).long().clamp(0, nrb - 1)
            m = t[s0 - z0:s1 - z0] > thr
            idx = (torch.arange(s1 - s0, device=dev)[:, None, None] * N_SECTORS + sec) * nrb + rb
            flat = torch.zeros((s1 - s0) * N_SECTORS * nrb, dtype=torch.int32, device=dev)
            flat.scatter_add_(0, idx[m], torch.ones(int(m.sum()), dtype=torch.int32, device=dev))
            mapz[s0:s1] = flat.view(s1 - s0, N_SECTORS, nrb).cpu().numpy()
    radial = mapz.sum(1).astype(np.float64)                           # (Z, nrb)
    cum = np.cumsum(radial, 1)
    tot = np.maximum(cum[:, -1:], 1)
    r_pct = np.zeros((Z, 3), np.float32)
    for j, q in enumerate((0.02, 0.5, 0.99)):
        r_pct[:, j] = ((cum / tot) < q).sum(1) * rbin
    # to processed-level voxel units: overview index i covers processed [i f, (i+1) f) -> centre (i + 0.5) f - 0.5
    to_proc = lambda a: (np.asarray(a, np.float64) + 0.5) * f - 0.5       # noqa: E731
    res = {
        "z": to_proc(zi),
        "cy": to_proc(cy_s), "cx": to_proc(cx_s),
        "r_in": r_pct[:, 0] * f, "r_mid": r_pct[:, 1] * f, "r_out": r_pct[:, 2] * f,
        "material": cnt_n,
        "occupied": occupied,
        "map": mapz,
    }
    np.savez_compressed(out_dir / "overview.npz", **res)
    meta = {"volume": v.key, "overview_level": lvl, "overview_um": v.level0_um * 2 ** lvl, "factor": f,
            "shape_overview": [Z, Y, X], "threshold": thr, "n_sectors": N_SECTORS, "radial_bin_overview_vox": rbin,
            "processed_level": v.level, "processed_um": v.pitch_um, "read_s": round(t_read, 1),
            "total_s": round(time.time() - t0, 1), "download": remote.stats_line()}
    (out_dir / "overview.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def load(out_dir: Path) -> tuple[dict, dict]:
    d = dict(np.load(out_dir / "overview.npz"))
    meta = json.loads((out_dir / "overview.json").read_text(encoding="utf-8"))
    return d, meta


def axis_at(ov: dict, z: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """The axis (cy, cx) at processed-level heights z (linear interpolation)."""
    return np.interp(z, ov["z"], ov["cy"]), np.interp(z, ov["z"], ov["cx"])
