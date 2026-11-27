"""Crop a sheet to its first `--rows` pixel rows everywhere the sample holds it, without reading it again (2026-10-26:
a sheet whose lowest tenth was crossed by another winding; every copy cropped in place, the cut at a multiple of the
readers' window steps, 64 / 128 px).

  render    data/renders/<sample>/<sheet>/: surface.zarr (shape; the chunks past the cut removed, those across it zeroed
            below it), valid.png / .tif, ct_surface.png, ct_max.png, render.json (shape, surface_mm2)
  guard     data/guard/<sample>/<sheet>.png
  mesh      the flattened tifxyz the render was made from (its cells past the cut: rows of the mesh grid, pixels per
            cell from render.json), its _flat_mask.tif; the unflattened tifxyz: its cells nearest (3-D) to a removed
            flattened cell set invalid (-1); both meta.json bboxes again
  maps      every iteration's whole-sheet maps (history/*/_sheets/<sheet>/: ink9um_views/*.npz, tta/*.npz, *.png) and the
            TTA raw cache (runs/<sample>/tta_raw/*/<short>/*.npz)
  areas     sheets.json (area_mm2, area_flat_mm2), state.json guard (area_mm2, labelable_mm2) and trainable_mm2
  latest    latest/<split>/<sheet>/ removed (made again by refresh_latest)

The kept rows' readings stay exactly as stored (the CT under them is unchanged); a later reading near the cut sees
the sheet's edge where the strip was. Then: compose / report / refresh_latest of every iteration.

usage: python development/crop_sheet.py <sample> <sheet short> --rows N [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from ink_iter import archive, config, images, iteration, paths
from ink_iter.log import log


def crop_png(p: Path, n: int) -> None:
    from PIL import Image
    im = Image.open(p)
    im.load()
    im.crop((0, 0, im.width, n)).save(p)


def crop_tif(p: Path, n: int) -> None:
    import tifffile
    a = tifffile.imread(p)
    tifffile.imwrite(p, np.ascontiguousarray(a[:n]))


def crop_npz(p: Path, n: int, H: int) -> None:
    with np.load(p) as z:
        d = {k: (z[k][..., :n, :] if z[k].ndim >= 2 and z[k].shape[-2] == H else z[k]) for k in z.files}
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, **d)
    tmp.replace(p)


def crop_zarr(z: Path, n: int) -> None:
    import numcodecs
    meta = json.loads((z / ".zarray").read_text(encoding="utf-8"))
    ch = meta["chunks"][1]
    codec = numcodecs.get_codec(meta["compressor"])
    sep = meta.get("dimension_separator", ".")
    last = (n - 1) // ch
    for f in list(z.iterdir()):
        if f.name.startswith("."):
            continue
        idx = [int(x) for x in f.name.split(sep)]
        if idx[1] > last:
            f.unlink()
        elif idx[1] == last and (last + 1) * ch > n:          # the chunk across the cut: zero below it
            a = np.frombuffer(codec.decode(f.read_bytes()), dtype=meta["dtype"]).reshape(meta["chunks"]).copy()
            a[:, n - last * ch:, :] = 0
            f.write_bytes(codec.encode(a))
    meta["shape"][1] = n
    (z / ".zarray").write_text(json.dumps(meta), encoding="utf-8")


def crop_meshes(flat: Path, mesh: Path | None, cells: int, flat_mask: Path | None) -> dict:
    import tifffile
    from scipy.spatial import cKDTree
    xyz = [tifffile.imread(flat / f"{c}.tif") for c in "xyz"]
    gone = np.stack([a[cells:] for a in xyz], -1).reshape(-1, 3)
    kept = np.stack([a[:cells] for a in xyz], -1).reshape(-1, 3)
    gone, kept = gone[(gone > 0).all(1)], kept[(kept > 0).all(1)]
    for c, a in zip("xyz", xyz):
        tifffile.imwrite(flat / f"{c}.tif", np.ascontiguousarray(a[:cells]))
    if flat_mask is not None and flat_mask.exists():
        crop_tif(flat_mask, cells)
    out = {"flat_cells_removed": int(len(gone))}
    for t, pts in ((flat, kept), (mesh, None)):
        if t is None or not t.exists():
            continue
        if t == mesh:                                          # the unflattened grid: nearest flattened cell decides
            mx = [tifffile.imread(mesh / f"{c}.tif") for c in "xyz"]
            p = np.stack(mx, -1)
            ok = (p > 0).all(-1)
            tree = cKDTree(np.concatenate([kept, gone]))
            _, i = tree.query(p[ok], k=1)
            drop = np.zeros(ok.shape, bool)
            drop[ok] = i >= len(kept)
            for c, a in zip("xyz", mx):
                a = a.copy()
                a[drop] = -1
                tifffile.imwrite(mesh / f"{c}.tif", a)
            out["mesh_cells_invalid"] = int(drop.sum())
            pts = p[ok & ~drop]
        mp = t / "meta.json"
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if "bbox" in meta and len(pts):
            meta["bbox"] = [pts.min(0).astype(float).tolist(), pts.max(0).astype(float).tolist()]
        meta["cropped"] = "rows past the cut removed, 2026-10-26 (development/crop_sheet.py)"
        mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("sample"); a.add_argument("sheet"); a.add_argument("--rows", type=int, required=True)
    a.add_argument("--dry-run", action="store_true")
    o = a.parse_args()
    config.use_sample(o.sample)
    st = iteration.load_state(o.sample)
    sc = archive.load(o.sample)
    s = sc.sheet(o.sheet)
    n = o.rows
    rd = paths.data("renders", o.sample, s.name)
    rec = json.loads((rd / "render.json").read_text(encoding="utf-8"))
    H, W = rec["shape"][1], rec["shape"][2]
    if not 0 < n < H:
        raise SystemExit(f"{s.short} has {H} rows: --rows {n} cuts nothing")
    px = (st["pitch_um"] / 1000) ** 2
    valid = iteration._valid(o.sample, s)
    keep_mm2, cut_mm2 = valid[:n].sum() * px, valid[n:].sum() * px
    log(f"{s.short}: {H} -> {n} rows; keeps {keep_mm2:.1f} mm², removes {cut_mm2:.1f} mm²")
    if o.dry_run:
        return 0
    # the render
    crop_zarr(rd / "surface.zarr", n)
    for f in ("valid.png", "ct_surface.png", "ct_max.png"):
        if (rd / f).exists():
            crop_png(rd / f, n)
    if (rd / "valid.tif").exists():
        crop_tif(rd / "valid.tif", n)
    rec["shape"][1] = n
    rec["surface_mm2"] = round(float(keep_mm2), 1)
    rec["cropped"] = {"rows": n, "from_rows": H, "removed_mm2": round(float(cut_mm2), 1), "when": "2026-10-26",
                      "why": "a crossing winding at the bottom"}
    (rd / "render.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    g = paths.data("guard", o.sample, f"{s.name}.png")
    if g.exists():
        crop_png(g, n)
    # the meshes
    f = float(rec["grid"]["pixels_per_mesh_cell"])
    cells = int(np.ceil(n / f)) + 1                            # every pixel row's nearest cell (rint) kept
    flat_mask = s.flat.parent / f"{s.name}_flat_mask.tif" if s.flat else None
    mo = crop_meshes(Path(s.flat), Path(s.mesh) if s.mesh else None, cells, flat_mask)
    log(f"{s.short}: meshes cropped to {cells} flattened rows ({mo})")
    # every stored map
    for hs in paths.iterations(o.sample, "history").glob(f"*/_sheets/{s.name}"):
        for p in hs.rglob("*"):
            if p.suffix == ".npz":
                crop_npz(p, n, H)
            elif p.suffix == ".png":
                crop_png(p, n)
    for p in paths.runs(o.sample, "tta_raw").glob(f"*/{s.short}/*.npz"):
        crop_npz(p, n, H)
    # the areas
    sj = paths.iterations(o.sample, "sheets.json")
    doc = json.loads(sj.read_text(encoding="utf-8"))
    for row in (doc if isinstance(doc, list) else doc.get("sheets", [])):
        if row.get("name") == s.name:
            ratio = keep_mm2 / max(keep_mm2 + cut_mm2, 1e-9)
            for k in ("area_mm2", "area_flat_mm2"):
                if row.get(k):
                    row[k] = round(float(row[k]) * ratio, 1)
            row["cropped"] = rec["cropped"]
    sj.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    st = iteration.load_state(o.sample)
    gd = st.get("guard", {}).get(s.name)
    if gd:
        blank = iteration._blank(o.sample, s)
        b = float(blank.sum() * px) if blank is not None else 0.0
        gd.update({"area_mm2": round(float(keep_mm2), 1), "blank_mm2": round(b, 1),
                   "labelable_mm2": round(float(keep_mm2) - b, 1)})
        st["trainable_mm2"] = round(sum(v["labelable_mm2"] for v in st["guard"].values()), 1)
        iteration.save_state(o.sample, st)
    for split in ("training", "validation"):
        shutil.rmtree(iteration.latest_dir(o.sample, split, s), ignore_errors=True)
    log(f"{s.short}: cropped everywhere; now compose / report / refresh_latest each iteration")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
