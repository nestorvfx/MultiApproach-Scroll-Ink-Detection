"""Build a custom sample's sheets (data/scrolls/<sample>/) from a spec: sheets that do not come straight from one of
the extractions' archives (e.g. corrected by hand in VC3D, or grown by another tool), each with its provenance.

    python scripts/custom_sample.py iterations/Custom/<sample>/sheets.json

The spec (JSON) names the sample, the scan (volume id, pitch, URL, shape), the scroll axis file, and per sheet: its
name, short name, role (`held out` / `training`), the source tifxyz folders (`mesh`, `flat`: the SLIM-flattened one
the render uses; `mesh` may equal `flat` when only the flattened mesh exists) and `provenance` (free text and facts).
Paths are relative to the project folder or absolute.

A sheet with a `cropped` record (development/crop_sheet.py) has its copies cropped again the same way.

Writes, never touching the sources:
    data/scrolls/<sample>/manifest.json        the archive loader's format (archive.load): scan, surfaces with
                                               rank, name, short, role, tifxyz, tifxyz_flat, true areas, provenance,
                                               and the SHA-256 of every source and copied file
    data/scrolls/<sample>/scroll_axis.json     copied from the spec's axis file
    data/scrolls/<sample>/<short>/<name>.tifxyz/, <name>_flat.tifxyz/   the copies: x/y/z.tif (and generations.tif)
                                               byte-identical; meta.json = the source's, with the `vesuvius` block the
                                               render reads (scan, cell size, cells, valid cells, true area) and the
                                               provenance added
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _path(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else ROOT / q


def _sha(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _grid(d: Path):
    import tifffile

    x, y, z = (tifffile.imread(d / f"{a}.tif").astype(np.float64) for a in "xyz")
    return np.stack([x, y, z], -1), (x >= 0) & (y >= 0) & (z >= 0)


def true_area_mm2(d: Path, um: float) -> float:
    """The mesh's 3-D area: every quad whose four cells are valid, as two triangles (level-0 voxels -> mm²)."""
    P, v = _grid(d)
    q = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
    a, b, c, e = P[:-1, :-1][q], P[1:, :-1][q], P[:-1, 1:][q], P[1:, 1:][q]
    t1 = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    t2 = 0.5 * np.linalg.norm(np.cross(b - e, c - e), axis=1)
    return float((t1 + t2).sum()) * (um / 1000) ** 2


def copy_tifxyz(src: Path, dst: Path, scan: dict, extra: dict) -> dict:
    """src -> dst (planes byte-identical), meta.json with the `vesuvius` block; returns the files' SHA-256."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    sums = {}
    for f in sorted(src.iterdir()):
        if f.suffix == ".tif":
            shutil.copy2(f, dst / f.name)
            sums[f.name] = {"source": _sha(f), "copy": _sha(dst / f.name)}
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    sums["meta.json"] = {"source": _sha(src / "meta.json")}
    scale = float(meta["scale"][0])
    P, v = _grid(dst)
    ves = dict(meta.get("vesuvius") or {})
    ves.update({"sample": scan["scroll"], "volume_id": scan["volume_id"], "level0_um": scan["level0_um"],
                "volume_url": scan["volume_url"], "processed_level": 0,
                "coords": "level-0 voxel indices of volume_id; planes x/y/z; -1 = no geometry",
                "cell_um": round(scan["level0_um"] / scale, 2), "cells": list(v.shape), "valid_cells": int(v.sum()),
                "area_mm2_true": round(true_area_mm2(dst, scan["level0_um"]), 2), **extra})
    meta["vesuvius"] = ves
    (dst / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return sums


def main(spec_path: str) -> int:
    spec = json.loads(_path(spec_path).read_text(encoding="utf-8"))
    sample, scan = spec["sample"], spec["scan"]
    root = ROOT / "data" / "scrolls" / sample
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(_path(spec["scroll_axis"]), root / "scroll_axis.json")
    surfaces = []
    for rank, s in enumerate(spec["sheets"], 1):
        name, short = s["name"], s["short"]
        prov = {"role": s["role"], **s["provenance"]}
        flat_dst = root / short / f"{name}_flat.tifxyz"
        sums = {"flat": copy_tifxyz(_path(s["flat"]), flat_dst, scan, {"provenance": prov})}
        if s.get("mesh") and s["mesh"] != s["flat"]:
            mesh_dst = root / short / f"{name}.tifxyz"
            sums["mesh"] = copy_tifxyz(_path(s["mesh"]), mesh_dst, scan, {"provenance": prov})
        else:
            mesh_dst = flat_dst                           # only the flattened mesh exists (e.g. corrected in VC3D)
        if s.get("cropped"):
            # a sheet cropped after it joined (development/crop_sheet.py; the source stays uncropped): the copies are
            # cropped again exactly as crop_sheet.py did (its render rows -> mesh rows), so a rebuild never undoes it
            sys.path.insert(0, str(ROOT / "development"))
            from crop_sheet import crop_meshes
            rj = ROOT / "data" / "renders" / sample / name / "render.json"
            ppc = float(json.loads(rj.read_text(encoding="utf-8"))["grid"]["pixels_per_mesh_cell"])
            crop_meshes(flat_dst, mesh_dst if mesh_dst != flat_dst else None,
                        int(np.ceil(int(s["cropped"]["rows"]) / ppc)) + 1, None)
            for d in {flat_dst, mesh_dst}:
                mp = d / "meta.json"
                meta = json.loads(mp.read_text(encoding="utf-8"))
                _, v = _grid(d)
                meta["vesuvius"].update({"cells": list(v.shape), "valid_cells": int(v.sum()),
                                         "area_mm2_true": round(true_area_mm2(d, scan["level0_um"]), 2)})
                mp.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        flat_meta = json.loads((flat_dst / "meta.json").read_text(encoding="utf-8"))["vesuvius"]
        mesh_meta = json.loads((mesh_dst / "meta.json").read_text(encoding="utf-8"))["vesuvius"]
        cell = flat_meta["cell_um"] / 1000
        surfaces.append({"rank": rank, "name": name, "short": short, "role": s["role"],
                         "tifxyz": str(mesh_dst.relative_to(root)).replace("\\", "/"),
                         "tifxyz_flat": str(flat_dst.relative_to(root)).replace("\\", "/"),
                         "area_mm2_true": mesh_meta["area_mm2_true"],
                         "area_mm2_flat": round(flat_meta["valid_cells"] * cell * cell, 2),
                         "sources": {"mesh": s.get("mesh"), "flat": s["flat"]}, "sha256": sums, "provenance": prov})
        print(f"{short}: {name}; true {mesh_meta['area_mm2_true']} mm2, flat {surfaces[-1]['area_mm2_flat']} mm2 "
              f"({flat_meta['valid_cells']:,} cells of {flat_meta['cell_um']} um)")
    man = {"sample": sample, "kind": "custom", "scroll": scan["scroll"], "volume_id": scan["volume_id"],
           "level0_um": scan["level0_um"], "processed_level": 0, "volume_url": scan["volume_url"],
           "vol_shape_zyx": scan["vol_shape_zyx"], "scroll_axis_from": spec["scroll_axis"],
           "built_by": "scripts/custom_sample.py " + spec_path, "surfaces": surfaces}
    (root / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"{sample}: {len(surfaces)} sheets -> {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
