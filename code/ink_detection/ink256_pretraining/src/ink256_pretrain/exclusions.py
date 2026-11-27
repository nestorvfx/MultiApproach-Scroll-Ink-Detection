"""Exclusion zones: the papyrus the 9 um models were evaluated on never enters pretraining.

The held-out items of the all1 refits (ink9um_train/experiments/all1_refit/README.md §1, "the sentinel") are:
the official validation regions of PHerc0139 w016, PHerc0814 46527 and PHerc1667 w029; PHerc Paris 4 w02 (the whole
surface, every scan of it); and Fragment 6 (a separate fragment scan, which pretraining does not read at all).

A zone is an axis-aligned box in one volume's level-0 voxel frame: the bounding box of the item's official segment
mesh on that volume (tifxyz x/y/z are level-0 voxel coordinates of the volume the mesh is "on"), the WHOLE segment
(not only its validation region: conservative), grown by a margin (2 mm, the gap the 9 um production used around
held-out areas). configs/exclusions.json holds them; `build` writes it from configs/sentinel.json (one mesh url per
item and volume). The planner drops every site whose box could touch a zone, and the renderer masks any pixel inside
one, so the boxes are enforced twice.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import remote
from .volumes import CONFIGS, Volume


@dataclass
class Zone:
    name: str
    volume_id: str
    lo: tuple            # level-0 voxels (z, y, x), margin included
    hi: tuple
    source: str


def load(path: str | Path | None = None) -> list[Zone]:
    p = Path(path) if path else CONFIGS / "exclusions.json"
    if not p.exists():
        return []
    return [Zone(z["name"], str(z["volume_id"]), tuple(z["lo"]), tuple(z["hi"]), z.get("source", ""))
            for z in json.loads(p.read_text(encoding="utf-8"))["zones"]]


def fingerprint(path: str | Path | None = None) -> str | None:
    """sha256 of configs/exclusions.json (None if it does not exist): plans record it, extraction checks it."""
    import hashlib

    p = Path(path) if path else CONFIGS / "exclusions.json"
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def zones_for(v: Volume, path: str | Path | None = None) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """The volume's zones in PROCESSED-level voxels: (lo, hi, name)."""
    s = v.scale_to_level0
    return [(np.asarray(z.lo, np.float64) / s, np.asarray(z.hi, np.float64) / s, z.name)
            for z in load(path) if z.volume_id == v.volume_id]


def inside(points_zyx: np.ndarray, zones) -> np.ndarray:
    """Boolean per point (..., 3): inside any zone (processed-level voxels)."""
    pts = np.asarray(points_zyx)
    hit = np.zeros(pts.shape[:-1], bool)
    for lo, hi, _ in zones:
        hit |= np.all((pts >= lo) & (pts < hi), axis=-1)
    return hit


def sphere_hits(centre_zyx, radius: float, zones) -> bool:
    """Does a ball (processed-level voxels) touch any zone? (A site's box in any orientation fits in its ball.)"""
    c = np.asarray(centre_zyx, np.float64)
    for lo, hi, _ in zones:
        nearest = np.clip(c, lo, hi)
        if float(np.linalg.norm(c - nearest)) <= radius:
            return True
    return False


def _read_tif(url: str) -> np.ndarray:
    import tifffile

    body = remote.get(url)
    if body is None:
        raise FileNotFoundError(url)
    return tifffile.imread(io.BytesIO(body))


def mesh_bbox(mesh_url: str) -> tuple[np.ndarray, np.ndarray]:
    """Level-0 (z, y, x) bounding box of a tifxyz mesh's valid nodes (x/y/z.tif; invalid nodes are -1)."""
    X, Y, Z = (_read_tif(f"{mesh_url.rstrip('/')}/{a}.tif").astype(np.float64) for a in "xyz")
    valid = (X >= 0) & (Y >= 0) & (Z >= 0) & np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)
    if not valid.any():
        raise ValueError(f"{mesh_url}: no valid node")
    pts = np.stack([Z[valid], Y[valid], X[valid]], -1)
    return pts.min(0), pts.max(0)


def build(sentinel_path: str | Path | None = None, out_path: str | Path | None = None) -> list[dict]:
    """configs/sentinel.json -> configs/exclusions.json. sentinel.json: {"margin_mm": 2.0, "items": [{"name", "meshes":
    [{"volume_id", "level0_um", "mesh_url"}]}]}; a mesh_url is the https folder of an official tifxyz mesh."""
    sp = Path(sentinel_path) if sentinel_path else CONFIGS / "sentinel.json"
    s = json.loads(sp.read_text(encoding="utf-8"))
    margin_mm = float(s.get("margin_mm", 2.0))
    zones = []
    for item in s["items"]:
        for m in item["meshes"]:
            lo, hi = mesh_bbox(m["mesh_url"])
            mv = margin_mm * 1000.0 / float(m["level0_um"])
            zones.append({"name": item["name"], "volume_id": str(m["volume_id"]),
                          "lo": [float(a) for a in np.floor(lo - mv)], "hi": [float(a) for a in np.ceil(hi + mv + 1)],
                          "source": m["mesh_url"], "margin_mm": margin_mm})
            print(f"zone {item['name']} on {m['volume_id']}: lo {zones[-1]['lo']} hi {zones[-1]['hi']}", flush=True)
    op = Path(out_path) if out_path else CONFIGS / "exclusions.json"
    op.write_text(json.dumps({"_about": "built by `ink256pt exclusions` from configs/sentinel.json; level-0 voxels "
                                       "(z, y, x) of each volume; whole segment bounding box + margin",
                              "zones": zones}, indent=1), encoding="utf-8")
    return zones
