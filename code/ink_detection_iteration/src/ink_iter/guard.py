"""The guard: no training input ever holds a CT voxel that the held-out sheet's render holds.

Both the model's training crops and its predictions read nothing but render columns, and each column is anchored at
a point of its own sheet: all 33 layers of a column lie within 16 layers (138 µm at 8.64 µm) of that point, and
trilinear sampling reads CT voxels within one voxel (15 µm) of a sample — 153 µm in all. A training column and a
held-out column can therefore hold a common CT voxel only if their surface points are within 2 × 153 = 306 µm.
Distances are measured between mesh cells (47.46 µm apart), each side off by up to 34 µm: 374 µm. The radius
(config guard.radius_mm) is 0.4 mm. It holds for any window position inside the render, since it covers every
stored layer; the width of a window does not enter, because a wider window only reads more columns of its own sheet.

Training pixels within the radius are blanked in the render copy used for training (zero in every layer, outside
the surface mask), and labels drawn there are not used. The held-out sheet itself is never a training surface.
"""
from __future__ import annotations

import json

import numpy as np

from ink_iter import archive, images, paths
from ink_iter.log import log


def pixel_blank(cell_dist: np.ndarray, f: float, shape: tuple[int, int], radius_um: float) -> np.ndarray:
    """Per pixel of the sheet's grid (shape): the distance of its nearest mesh cell (cell_dist, µm; inf = no cell)
    is below radius_um. A pixel at (r, c) lies at cell coordinates (r / f, c / f)."""
    H, W = cell_dist.shape
    ci = np.clip(np.floor(np.arange(shape[0]) / f + 0.5).astype(np.int64), 0, H - 1)
    cj = np.clip(np.floor(np.arange(shape[1]) / f + 0.5).astype(np.int64), 0, W - 1)
    return cell_dist[np.ix_(ci, cj)] < radius_um


def _held_cells(hg, rows: tuple[int, int] | None) -> np.ndarray:
    """The held-out sheet's valid cells (3-D points, voxels) — only those of the held-out rows for a region."""
    pts, ij = hg.cell_points()
    if rows is None:
        return pts
    r = ij[:, 0] * hg.f                                          # a cell's pixel row
    return pts[(r >= rows[0]) & (r < rows[1])]


def surface_mask(sc: archive.Scroll, sheet: archive.Sheet) -> np.ndarray:
    """Where the sheet is on its pixel grid: the render's surface mask, or before rendering the clean sheet's mask (the
    main extraction's pieces have none: they must be rendered first)."""
    import tifffile

    p = paths.data("renders", sc.sample, sheet.name, "valid.png")
    if p.exists():
        return images.load_gray(p) > 0
    if sheet.grid_mask is None:
        raise FileNotFoundError(f"{sheet.short}: not rendered yet and no clean sheet in the archive (ink-iter render)")
    return tifffile.imread(sheet.grid_mask) > 0


def held_area_mm2(sc: archive.Scroll, holdout: archive.Sheet, rows: tuple[int, int]) -> float:
    """Area of the sheet within the held-out rows."""
    m = surface_mask(sc, holdout)[rows[0]:rows[1]]
    return float(m.sum()) * (sc.pitch_um / 1000) ** 2


def sheet_area_mask(sc: archive.Scroll, sheet: archive.Sheet, shape: tuple[int, int]) -> np.ndarray:
    """Where the sheet is on its pixel grid (surface_mask), checked against the grid's shape."""
    m = surface_mask(sc, sheet)
    if m.shape != tuple(shape):
        raise ValueError(f"{sheet.short}: surface mask {m.shape} != pixel grid {shape}")
    return m


def compute(sc: archive.Scroll, holdout: archive.Sheet, training: list[archive.Sheet], radius_mm: float,
            held_rows: tuple[int, int] | None = None, write: bool = True, device="cuda") -> dict:
    """Per training sheet: its pixels within radius_mm of the held-out sheet (or of its held-out rows) — written as
    data/guard/<sample>/<sheet>.png (255 = blanked) unless write is False. With held_rows the held-out sheet itself
    is among `training`: its rows and the strip around them are blanked, the rest trains."""
    from scipy.spatial import cKDTree

    from ink_iter.render import grid_for

    um = sc.pitch_um
    if radius_mm <= 0 and not held_rows:                       # off: nothing is blanked
        out = {}
        for s in training:
            g = grid_for(sc, s, device)
            area = sheet_area_mask(sc, s, g.shape)
            a = round(float(area.sum()) * (um / 1000) ** 2, 1)
            out[s.name] = {"area_mm2": a, "blank_mm2": 0.0, "labelable_mm2": a}
            if write:
                images.save_gray(paths.data("guard", sc.sample, f"{s.name}.png"), np.zeros(g.shape, np.uint8))
        return out
    hg = grid_for(sc, holdout, device)
    held = _held_cells(hg, held_rows)
    if not len(held):
        raise ValueError(f"no mesh cell of {holdout.short} lies in the held-out rows {held_rows}")
    tree = cKDTree(held * um)
    radius_um = radius_mm * 1000
    out = {}
    for s in training:
        g = hg if s.name == holdout.name else grid_for(sc, s, device)
        pts, ij = g.cell_points()
        d, _ = tree.query(pts * um, k=1, workers=-1)
        cell = np.full((g.H, g.W), np.inf, np.float32)
        cell[ij[:, 0], ij[:, 1]] = d
        blank = pixel_blank(cell, g.f, g.shape, radius_um)
        if s.name == holdout.name and held_rows:
            blank[held_rows[0]:held_rows[1]] = True                 # the held-out rows themselves, cells or not
        area = sheet_area_mask(sc, s, g.shape)
        px = (um / 1000) ** 2
        rec = {"area_mm2": round(float(area.sum()) * px, 1), "blank_mm2": round(float((blank & area).sum()) * px, 1),
               "labelable_mm2": round(float((area & ~blank).sum()) * px, 1),
               "min_distance_mm": round(float(d.min()) / 1000, 3) if len(d) else None}
        if write:
            path = paths.data("guard", sc.sample, f"{s.name}.png")
            images.save_gray(path, blank.astype(np.uint8) * 255)
            rec["blank"] = str(path.relative_to(paths.ROOT))
        out[s.name] = rec
        log(f"guard {s.short}: nearest held-out point {rec['min_distance_mm']} mm; blanked {rec['blank_mm2']} mm²")
    if write:
        for p in paths.data("guard", sc.sample).glob("*.png"):     # masks of sheets that no longer train
            if p.stem not in out:
                p.unlink()
        paths.data("guard", sc.sample, "guard.json").write_text(json.dumps(
            {"holdout": holdout.name, "holdout_rows": list(held_rows) if held_rows else None, "radius_mm": radius_mm,
             "sheets": out}, indent=1), encoding="utf-8")
    return out


def restore(sample: str) -> dict:
    """The guard masks of the split recorded in state.json, written again (e.g. on a machine that received the
    iterations/ folder but did not run `init`)."""
    st = json.loads(paths.iterations(sample, "state.json").read_text(encoding="utf-8"))
    sc = archive.load(sample)
    rows = tuple(st["holdout_rows"]) if st.get("holdout_rows") else None
    log(f"{sample}: guard masks missing on this machine; re-computing them for the recorded split")
    return compute(sc, sc.sheet(st["holdout"]), [sc.sheet(n) for n in st["training"]],
                   float(st["guard_radius_mm"]), held_rows=rows, write=True)


def blank_mask(sample: str, sheet: archive.Sheet) -> np.ndarray:
    p = paths.data("guard", sample, f"{sheet.name}.png")
    if not p.exists():
        restore(sample)
    return images.load_gray(p) > 0
