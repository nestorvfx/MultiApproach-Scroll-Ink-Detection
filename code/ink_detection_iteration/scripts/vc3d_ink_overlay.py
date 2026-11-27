"""An iteration's ink map of one sheet as a VC3D overlay volume: the approach's forward probability (the mean of its
views), put back into the scan at every render pixel's 3-D point and spread +-K voxels along the sheet's normal, as a
uint8 OME-Zarr volume the size of the CT (only the chunks around the sheet are written). In VC3D: Attach Volume, then
pick it as the overlay volume (opacity, threshold, colormap; Space toggles the overlay); it shows in the flattened
segment view and, as a band across the sheet, in the plane views.

    python scripts/vc3d_ink_overlay.py <sample> <sheet short> [--approach C] [--iteration 0] [--half 4] [--out DIR]

Value = probability x 255 (A's floor 0.25 = 64; green thresholds 0.75 / 0.743 / 0.765 = 191 / 189 / 195).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ink_iter import approaches, archive, iteration, paths, render  # noqa: E402

C = 128                                                     # chunk edge (voxels), as the CT
LEVELS = 4                                                  # level 0 and three 2x max-pooled levels


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("sheet")
    ap.add_argument("--approach", default="C")
    ap.add_argument("--iteration", type=int, default=0)
    ap.add_argument("--half", type=int, default=4, help="voxels on each side of the surface along its normal")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import tensorstore as ts
    import torch

    sc = archive.load(a.sample)
    sheet = sc.sheet(a.sheet)
    apx = approaches.approach(a.approach)
    npz = paths.iterations(a.sample, "history", iteration.iteration_folder(a.sample, a.iteration), "_sheets",
                           sheet.name, "ink9um_views", f"{apx['id']}.npz")
    with np.load(npz) as z:
        prob = np.mean([z[v].astype(np.float32) for v in apx["views"]], 0)
    g = render.grid_for(sc, sheet, "cuda")
    if tuple(prob.shape) != tuple(g.shape):
        raise SystemExit(f"map {prob.shape} != render grid {g.shape}")
    shape = tuple(int(v) for v in sc.shape_zyx)
    name = f"{a.sample}_{sheet.short}_iter{a.iteration:02d}_ink_{apx['label']}"
    out = Path(a.out) if a.out else paths.data("vc3d_overlays", name + ".zarr")
    out.mkdir(parents=True, exist_ok=True)

    # every render pixel's point +- half voxels along its normal -> voxel, keeping the maximum per voxel
    ks = torch.arange(-a.half, a.half + 1, device="cuda", dtype=torch.float64)
    keys, vals = [], []
    for y0 in range(0, g.shape[0], 256):
        y1 = min(g.shape[0], y0 + 256)
        p, n, ok = g.band(y0, y1)
        v = torch.as_tensor(np.clip(prob[y0:y1] * 255 + 0.5, 0, 255).astype(np.uint8), device="cuda")[ok]
        pp, nn = p[ok], n[ok]
        for k in ks:
            q = torch.round(pp + k * nn).long()                      # (z, y, x) level-0 voxels
            inb = ((q >= 0) & (q < torch.as_tensor(shape, device="cuda"))).all(1)
            key = (q[inb, 0] * shape[1] + q[inb, 1]) * shape[2] + q[inb, 2]
            keys.append(key.cpu().numpy())
            vals.append(v[inb].cpu().numpy())
    key = np.concatenate(keys)
    val = np.concatenate(vals)
    o = np.lexsort((-val.astype(np.int16), key))                  # per voxel the largest value first
    key, val = key[o], val[o]
    first = np.ones(len(key), bool)
    first[1:] = key[1:] != key[:-1]
    key, val = key[first], val[first]
    z, rem = np.divmod(key, shape[1] * shape[2])
    y, x = np.divmod(rem, shape[2])
    print(f"{name}: {len(key):,} voxels, value p50 {np.median(val):.0f} p99 {np.percentile(val, 99):.0f}", flush=True)

    meta = {"type": "vol", "uuid": name, "name": name, "format": "zarr", "width": shape[2], "height": shape[1],
            "slices": shape[0], "voxelsize": sc.pitch_um, "min": 0.0, "max": 255.0,
            "derived_from": {"sample": sc.sample, "volume_id": sc.volume_id, "volume_url": sc.volume_url,
                             "sheet": sheet.name, "approach": apx["label"], "iteration": a.iteration,
                             "map": str(npz), "half_depth_voxels": a.half,
                             "value": "forward probability (mean of the approach's views) x 255"}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    datasets = []
    lv_z, lv_y, lv_x, lv_v = z, y, x, val
    lv_shape = shape
    for lv in range(LEVELS):
        spec = {"driver": "zarr", "kvstore": {"driver": "file", "path": str(out / str(lv))},
                "metadata": {"shape": list(lv_shape), "chunks": [C, C, C], "dtype": "|u1", "fill_value": 0,
                             "order": "C", "dimension_separator": "/",
                             "compressor": {"id": "blosc", "cname": "zstd", "clevel": 3, "shuffle": 1}},
                "create": True, "delete_existing": True}
        arr = ts.open(spec).result()
        cid = ((lv_z // C) * ((lv_shape[1] + C - 1) // C) + lv_y // C) * ((lv_shape[2] + C - 1) // C) + lv_x // C
        oc = np.argsort(cid, kind="stable")
        cid_s = cid[oc]
        bounds = np.flatnonzero(np.r_[True, cid_s[1:] != cid_s[:-1], True])
        futs = []
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            idx = oc[b0:b1]
            cz, cy, cx = lv_z[idx[0]] // C, lv_y[idx[0]] // C, lv_x[idx[0]] // C
            z0, y0, x0 = cz * C, cy * C, cx * C
            z1, y1, x1 = min(z0 + C, lv_shape[0]), min(y0 + C, lv_shape[1]), min(x0 + C, lv_shape[2])
            blk = np.zeros((z1 - z0, y1 - y0, x1 - x0), np.uint8)
            np.maximum.at(blk, (lv_z[idx] - z0, lv_y[idx] - y0, lv_x[idx] - x0), lv_v[idx])
            futs.append(arr[z0:z1, y0:y1, x0:x1].write(blk))
        for f in futs:
            f.result()
        print(f"  level {lv}: {len(bounds) - 1} chunks", flush=True)
        datasets.append({"path": str(lv), "coordinateTransformations": [
            {"type": "scale", "scale": [sc.pitch_um * 2 ** lv] * 3}]})
        # the next level: 2x max-pooling of the voxels written
        lv_z, lv_y, lv_x = lv_z // 2, lv_y // 2, lv_x // 2
        lv_shape = tuple((s + 1) // 2 for s in lv_shape)
        k2 = (lv_z * lv_shape[1] + lv_y) * lv_shape[2] + lv_x
        o2 = np.lexsort((-lv_v.astype(np.int16), k2))
        k2, lv_z, lv_y, lv_x, lv_v = k2[o2], lv_z[o2], lv_y[o2], lv_x[o2], lv_v[o2]
        f2 = np.ones(len(k2), bool)
        f2[1:] = k2[1:] != k2[:-1]
        lv_z, lv_y, lv_x, lv_v = lv_z[f2], lv_y[f2], lv_x[f2], lv_v[f2]
    attrs = {"note_axes_order": "ZYX (slice, row, col)", "multiscales": [{
        "version": "0.4", "name": name, "axes": [{"name": ax, "type": "space"} for ax in "zyx"],
        "datasets": datasets, "metadata": {"downsampling_method": "max"}}]}
    (out / ".zattrs").write_text(json.dumps(attrs, indent=2), encoding="utf-8")
    (out / ".zgroup").write_text(json.dumps({"zarr_format": 2}), encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
