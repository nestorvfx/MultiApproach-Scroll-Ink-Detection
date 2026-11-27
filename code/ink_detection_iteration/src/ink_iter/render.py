"""Stage `render`: every sheet's surface volume — the input of the 9 µm models.

Per sheet, into data/renders/<sample>/<sheet>/:
    surface.zarr    uint8 [33, H, W]: layer k samples the scan at point + (k - 16) · normal (one voxel apart, trilinear),
                    on the clean sheet's pixel grid (grid.py). Layer 16 is the sheet's surface; the layer index grows
                    toward the scroll axis, so the papyrus body lies at low indices — the convention the ink model was
                    trained with. 0 where the mesh has no cell. Unlike the archive's clean sheet nothing is masked:
                    the models were trained on complete surface volumes.
    valid.png/.tif  where the mesh defines the surface (255)
    ct_surface.png  the surface layers (mean of layers 15–17), contrast-stretched: the papyrus fibres
    ct_max.png      the maximum over layers 13–19, contrast-stretched: bright deposits (visible ink shows up here)
A mesh whose image would show the recto from behind (grid.SheetGrid.recto_from_front < 0.5: mirrored against the
official meshes) is refused; render.json records the share.
    render.json     grid, depth, CT source, chunks, timings
The scan is read from the public open-data bucket, only the 128³ chunks the sheet passes through (ct.py).
"""
from __future__ import annotations

import json
import math
import shutil
import time

import numpy as np

from ink_iter import archive, config, images, paths, zarrs
from ink_iter.ct import ChunkSampler, RemoteZarr
from ink_iter.grid import SheetGrid
from ink_iter.log import log


def mesh_for(sheet: archive.Sheet) -> tuple:
    """The mesh the sheet's pixel grid is built on, and the grid description: the clean sheet's (<name>_sheet.json),
    or — for the main extraction's pieces, which have no clean sheet — the flattened mesh."""
    if sheet.grid_json is None:
        return (sheet.flat or sheet.mesh), {"grid": "flat" if sheet.flat else "mesh"}
    gj = json.loads(sheet.grid_json.read_text(encoding="utf-8"))
    mesh = sheet.flat if gj.get("grid", "flat") == "flat" and sheet.flat else sheet.mesh
    return mesh, gj


def grid_for(sc: archive.Scroll, sheet: archive.Sheet, device="cuda", mesh=None) -> SheetGrid:
    """The sheet's pixel grid; `mesh`: another tifxyz on the same cells (e.g. the sheet's mesh pushed or pulled along its
    normals, development/pushpull_sweep.py), giving the same pixel grid."""
    own, gj = mesh_for(sheet)
    mesh = mesh or own
    level = int(round(math.log2(sc.pitch_um / float(json.loads((mesh / "meta.json").read_text())["vesuvius"]["level0_um"]))))
    g = SheetGrid(mesh, archive.scroll_axis(sc), sc.pitch_um, level=level, device=device)
    if "pixels" in gj and list(g.shape) != [int(v) for v in gj["pixels"]]:
        raise ValueError(f"{sheet.name}: pixel grid {g.shape} != the clean sheet's {gj['pixels']}")
    g.level = level
    return g


def render_sheet(sc: archive.Scroll, sheet: archive.Sheet, force: bool = False, device="cuda", mesh=None,
                 out=None, pixel_offsets=None) -> dict:
    """The sheet's render into data/renders/<sheet>/: render.half_depth_layers on each side of the surface. `mesh` /
    `out`: another mesh on the sheet's cells (grid_for) rendered into another folder. `pixel_offsets`: float [H, W] on
    the pixel grid, each pixel's surface moved that many voxels along its normal (a depth map, e.g. the push / pull
    viewer's automatic depths, development/pushpull_replay.py)."""
    import torch

    out = paths.data("renders", sc.sample, sheet.name) if out is None else out
    rec_path = out / "render.json"
    if rec_path.exists() and not force:
        return json.loads(rec_path.read_text())
    for stale in (out / "train_surface.zarr", out / "train_surface.json"):   # the guard-blanked copy of an old render
        if stale.is_dir():
            shutil.rmtree(stale)
        elif stale.exists():
            stale.unlink()
    cr, cv = config.section("render"), config.section("views")
    t0 = time.time()
    dev = torch.device(device)
    g = grid_for(sc, sheet, dev, mesh)
    front = g.recto_from_front()
    if not front >= 0.5:
        raise ValueError(f"{sheet.name}: the mesh's image shows the recto from behind (recto_from_front {front:.2f}): "
                         f"mirrored against the official meshes; re-orient the extraction's archive first")
    K = int(cr["half_depth_layers"])
    L = 2 * K + 1
    ks = torch.arange(-K, K + 1, device=dev, dtype=torch.float64)
    z = RemoteZarr(f"{sc.volume_url}/{g.level}", paths.data("ct", sc.sample, str(g.level)))
    Ho, Wo = g.shape
    B = int(cr["band_rows"])
    nch = torch.as_tensor(z.nchunks, device=dev)

    # pass 1: the chunks each band of rows needs — every trilinear corner of every layer, marked in a boolean grid of
    # the volume's chunks
    occ = torch.zeros(z.nchunks, dtype=torch.bool, device=dev)
    corners = torch.tensor([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)], device=dev)
    bands = []
    po = None if pixel_offsets is None else torch.as_tensor(np.asarray(pixel_offsets, np.float64), device=dev)
    for y0 in range(0, Ho, B):
        p, n, ok = g.band(y0, min(Ho, y0 + B))
        if not bool(ok.any()):
            bands.append(np.zeros((0, 3), np.int64))
            continue
        pp, nn = p[ok], n[ok]
        if po is not None:
            pp = pp + po[y0:min(Ho, y0 + B)][ok][:, None] * nn
        occ.zero_()
        for k in ks:
            base = torch.floor(pp + k * nn).long()
            for off in corners:
                ci = torch.div(base + off, z.C, rounding_mode="floor")
                ci = ci[((ci >= 0) & (ci < nch)).all(1)]
                occ[ci[:, 0], ci[:, 1], ci[:, 2]] = True
        bands.append(occ.nonzero().cpu().numpy())
    need = np.unique(np.concatenate(bands), axis=0) if bands else np.zeros((0, 3), np.int64)
    fetch = z.fetch(need, threads=int(cr["fetch_threads"]), what=f"{sheet.short} CT")
    t1 = time.time()

    # pass 2: sample every layer, band by band, with only the band's chunks on the GPU
    arr = zarrs.create(out / "surface.zarr", (L, Ho, Wo), chunks=(L, 256, 256))
    valid = np.zeros((Ho, Wo), bool)
    hs, hm = int(cv["surface_halfwidth"]), int(cv["max_halfwidth"])
    view_s = np.zeros((Ho, Wo), np.float32)
    view_m = np.zeros((Ho, Wo), np.uint8)
    for b, y0 in enumerate(range(0, Ho, B)):
        y1 = min(Ho, y0 + B)
        if not len(bands[b]):
            continue
        smp = ChunkSampler(z, bands[b], dev)
        p, n, ok = g.band(y0, y1)
        pp, nn = p[ok], n[ok]
        if po is not None:
            pp = pp + po[y0:y1][ok][:, None] * nn
        vals = torch.zeros((L, y1 - y0, Wo), dtype=torch.uint8, device=dev)
        for i, k in enumerate(ks):
            v = smp.sample(pp + k * nn)
            vals[i][ok] = (v + 0.5).clamp(0, 255).to(torch.uint8)
        arr[:, y0:y1, :].write(vals.cpu().numpy()).result()
        valid[y0:y1] = ok.cpu().numpy()
        view_s[y0:y1] = vals[K - hs:K + hs + 1].float().mean(0).cpu().numpy()
        view_m[y0:y1] = vals[K - hm:K + hm + 1].max(0).values.cpu().numpy()
        del smp
    t2 = time.time()

    images.save_gray(out / "valid.png", valid.astype(np.uint8) * 255)
    import tifffile

    tifffile.imwrite(out / "valid.tif", valid.astype(np.uint8) * 255, compression="zlib")
    s_lo, s_hi = images.percentiles(view_s, valid)
    m_lo, m_hi = images.percentiles(view_m, valid)
    images.save_gray(out / "ct_surface.png", images.stretch(view_s, valid, s_lo, s_hi))
    images.save_gray(out / "ct_max.png", images.stretch(view_m, valid, m_lo, m_hi))
    area = float(valid.sum()) * (sc.pitch_um / 1000) ** 2
    ct_empty = bool(valid.any()) and not view_m[valid].any()
    if ct_empty:
        log(f"{sheet.short}: the scan stores no CT around this sheet (every chunk lies outside the scan's sample "
            f"mask): it is left out of the split")
    rec = {"sheet": sheet.name, "short": sheet.short, "surface": "surface.zarr", "shape": [L, Ho, Wo], "ct_empty": ct_empty,
           "pitch_um": sc.pitch_um, "surface_layer": K, "layers": L, "layer_spacing_um": sc.pitch_um,
           "depth_order": "layer index grows toward the scroll axis; the papyrus body lies at low indices",
           "sampling": "trilinear, one voxel per layer along the smoothed mesh normal",
           "normals": {"orientation": "one for the whole sheet: the side most of its cells face toward the scroll axis",
                       "cells_facing_the_axis": round(g.axis_agree, 4)},
           "mesh": str(mesh) if mesh else str(mesh_for(sheet)[0].relative_to(sc.root)),
           **({"pixel_offsets_voxels": [round(float(np.min(pixel_offsets)), 3), round(float(np.max(pixel_offsets)), 3)]}
              if pixel_offsets is not None else {}),
           "grid": {"pixels_per_mesh_cell": round(g.f, 6)},
           "recto_from_front": round(front, 3),
           "surface_mm2": round(area, 1),
           "views": {"ct_surface": {"layers": [K - hs, K + hs], "reduce": "mean", "stretch": [s_lo, s_hi]},
                     "ct_max": {"layers": [K - hm, K + hm], "reduce": "max", "stretch": [m_lo, m_hi]}},
           "ct": {"url": z.url, "chunk": z.C, **fetch},
           "seconds": {"fetch": round(t1 - t0, 1), "render": round(t2 - t1, 1), "total": round(time.time() - t0, 1)}}
    rec_path.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    log(f"{sheet.short}: rendered {L} × {Ho} × {Wo} ({area:.0f} mm²) in {rec['seconds']['total']:.0f} s")
    return rec


def render_scroll(sample: str, sheets: list[str] | None = None, force: bool = False) -> list[dict]:
    sc = archive.load(sample)
    todo = [sc.sheet(k) for k in sheets] if sheets else list(sc.sheets)
    return [render_sheet(sc, s, force=force) for s in todo]


def load_render(sample: str, sheet: archive.Sheet) -> dict:
    p = paths.data("renders", sample, sheet.name, "render.json")
    if not p.exists():
        raise FileNotFoundError(f"{sheet.short}: not rendered yet (ink-iter render {sample})")
    rec = json.loads(p.read_text())
    rec["dir"] = p.parent
    return rec
