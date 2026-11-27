"""Stage `plan` (per volume): where in the scroll to extract sheets, in which order.

A site is a point in the papyrus; the fit (sheetfit.py) measures the sheets' normal there and fits every sheet crossing
a BOX_MM x BOX_MM box, +-HALF_DEPTH_MM deep along that normal. Site centres tile the scroll in cylindrical cells about
its axis (overview.py): heights in steps of SITE_DZ_MM over the occupied height (minus Z_MARGIN_MM at both ends, where
scrolls are crushed and ragged), radial shells of SHELL_DR_MM from R_MIN_FRAC of the outer radius outward, and per shell
sectors about ARC_MM long; a cell with too little material (overview material map) is no site. A site whose box could
touch an exclusion zone (the held-out evaluation papyrus) in any orientation is dropped. The order is stratified: every
round draws one site from each (height stratum x shell) cell at a random angle, so any prefix of the list spreads over
the whole scroll; extraction walks the list until the volume's area budget is met.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import exclusions, overview
from .volumes import Volume


@dataclass
class PlanConfig:
    site_dz_mm: float = 6.0
    shell_dr_mm: float = 4.0
    arc_mm: float = 8.0
    z_margin_mm: float = 5.0
    r_min_frac: float = 0.25
    min_material: float = 0.15          # share of material voxels in the cell
    box_mm: float = 6.0                 # for the exclusion check (sheetfit's box)
    half_depth_mm: float = 2.0
    layer_spacing_um: float = 130.0     # a prior for the area estimate only
    z_strata: int = 4
    seed: int = 0


@dataclass
class Site:
    wid: str
    zc: float           # processed-level voxels
    yc: float
    xc: float
    r: float            # radius about the axis, voxels
    th: float           # angle atan2(y - cy, x - cx)
    material: float     # share of material in the cell
    est_area_cm2: float


def plan(v: Volume, work: Path, cfg: PlanConfig, zones: list | None = None) -> list[Site]:
    ov, meta = overview.load(work)
    f = meta["factor"]
    pitch_mm = v.pitch_um / 1000.0
    zs = ov["z"]
    occ = ov["occupied"]
    zm = cfg.z_margin_mm / pitch_mm
    z_lo, z_hi = float(zs[occ].min()) + zm, float(zs[occ].max()) - zm
    dz = cfg.site_dz_mm / pitch_mm
    n_z = max(1, int((z_hi - z_lo) // dz))
    margin = 0.5 * ((z_hi - z_lo) - n_z * dz)
    n_sec = meta["n_sectors"]
    rbin_proc = meta["radial_bin_overview_vox"] * f
    mapz = ov["map"]
    shell = cfg.shell_dr_mm / pitch_mm
    box_vol_mm3 = cfg.box_mm ** 2 * 2 * cfg.half_depth_mm
    reach = math.sqrt(2 * (cfg.box_mm / 2) ** 2 + cfg.half_depth_mm ** 2) / pitch_mm   # box corner, any orientation
    rng = np.random.default_rng(cfg.seed)
    zones = zones if zones is not None else exclusions.zones_for(v)
    sites, cells, dropped = [], [], 0
    for iz in range(n_z):
        z0 = z_lo + margin + iz * dz
        z1 = z0 + dz
        sel = (zs >= z0) & (zs < z1)
        if not sel.any():
            continue
        zc = 0.5 * (z0 + z1)
        cy, cx = overview.axis_at(ov, zc)
        r_out = float(np.median(ov["r_out"][sel]))
        n_sh = max(1, int(math.ceil((1 - cfg.r_min_frac) * r_out / shell)))
        for ish in range(n_sh):
            r1 = r_out - ish * shell
            r0 = max(cfg.r_min_frac * r_out, r1 - shell)
            if r1 - r0 < 0.5 * shell:
                continue
            rm = 0.5 * (r0 + r1)
            n_th = max(4, int(math.ceil(2 * math.pi * rm * pitch_mm / cfg.arc_mm)))
            dth = 2 * math.pi / n_th
            off = rng.random() * dth
            b0, b1 = int(r0 // rbin_proc), int(math.ceil(r1 / rbin_proc))
            # cell volume in overview voxels, for the material share
            for it in range(n_th):
                th0 = -math.pi + off + it * dth
                s = (np.arange(int(math.floor((th0 + math.pi) / (2 * math.pi) * n_sec)),
                               int(math.ceil((th0 + dth + math.pi) / (2 * math.pi) * n_sec))) % n_sec)
                mat_vox = float(mapz[sel][:, s, b0:b1].sum())
                cell_vox = sel.sum() * (len(s) / n_sec) * math.pi * ((b1 * rbin_proc / f) ** 2 - (b0 * rbin_proc / f) ** 2)
                share = mat_vox / max(cell_vox, 1.0)
                if share < cfg.min_material:
                    continue
                th = th0 + 0.5 * dth
                y, x = cy + rm * math.sin(th), cx + rm * math.cos(th)
                if zones and exclusions.sphere_hits((zc, y, x), reach, zones):
                    dropped += 1
                    continue
                est = share * box_vol_mm3 / (cfg.layer_spacing_um / 1000.0) / 100.0
                sites.append(Site(f"z{iz:03d}_s{ish:02d}_t{it:03d}", float(zc), float(y), float(x), float(rm),
                                  float(th), round(share, 3), round(est, 2)))
                cells.append((iz * cfg.z_strata // n_z, ish))
    keys = sorted(set(cells))
    cell_of = np.array([keys.index(c) for c in cells])
    order_key = np.zeros(len(sites))
    for ci in range(len(keys)):
        idx = np.flatnonzero(cell_of == ci)
        perm = rng.permutation(idx.size)
        order_key[idx[perm]] = np.arange(idx.size) * len(keys) + ci + rng.random(idx.size) * 0.01
    ordered = [sites[i] for i in np.argsort(order_key)]
    (work / "plan.json").write_text(json.dumps({"volume": v.key, "config": asdict(cfg), "n_z": n_z,
                                                "n_sites": len(ordered), "dropped_by_exclusion": dropped,
                                                "exclusions_sha256": exclusions.fingerprint(),
                                                "est_area_all_cm2": round(sum(s.est_area_cm2 for s in ordered), 0),
                                                "sites": [asdict(s) for s in ordered]}, indent=1), encoding="utf-8")
    return ordered


def load(work: Path) -> list[Site]:
    d = json.loads((work / "plan.json").read_text(encoding="utf-8"))
    return [Site(**s) for s in d["sites"]]
