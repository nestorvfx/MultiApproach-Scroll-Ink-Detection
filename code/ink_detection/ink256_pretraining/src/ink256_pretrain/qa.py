"""`ink256pt qa-mesh`: how well the fitted sheets follow official segment meshes traced on the same scan.

For each chosen official mesh (tifxyz on the volume, `<sample>/segments/<seg>/mesh/<seg>-on-<volume>-<um>um.tifxyz`;
the sentinel's segments are skipped), K sites are placed on random valid mesh nodes and fitted exactly as extraction
fits them (sheetfit.fit). The official sheet's local piece - the mesh nodes within the box's half side of the site's
node in the mesh's own grid, so a mesh that spirals through the box again on another winding is not mixed in - is put
in the site's frame (a, b, depth) and compared with the fitted sheets' depth at (a, b):
- covered_2 / covered_4: share of official nodes with one of our sheets within 2 / 4 voxels (how much of the official
  surface our sheets reproduce);
- abs_med: median |our depth - official depth| over covered_4 nodes; signed_med: median signed difference (a constant
  offset between the m7 band centre and the traced surface shows here);
- jump_share: for the sheet that matches the official surface best (most nodes within 2 voxels), the share of its
  overlapping nodes that lie more than half a layer spacing away (where it left the official sheet: a jump).
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np

from . import remote, sheetfit
from .plan import Site
from .volumes import Volume

SENTINEL_SEGMENTS = ("20250108000004-w029_2025010827", "20260226000000-46527_2um_try2",
                     "20251212185248-w029_20251212185248662_flatboi", "20231031143852")


BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"


def _prefixes(prefix: str) -> list[str]:
    """Common prefixes ('folders') directly under `prefix` (S3 ListObjectsV2 with delimiter '/', all pages)."""
    import urllib.parse
    import xml.etree.ElementTree as ET

    ns = "{http://s3.amazonaws.com/doc/2006-03-01/}"
    out, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, "delimiter": "/"}
        if token:
            q["continuation-token"] = token
        body = remote.get(f"{BUCKET}/?{urllib.parse.urlencode(q)}")
        root = ET.fromstring(body)
        out += [e.find(f"{ns}Prefix").text for e in root.findall(f"{ns}CommonPrefixes")]
        if root.findtext(f"{ns}IsTruncated") != "true":
            return out
        token = root.findtext(f"{ns}NextContinuationToken")


def list_meshes(v: Volume) -> list[str]:
    """https folders of the official meshes in this volume's frame (the sentinel's segments left out)."""
    found = []
    for seg in _prefixes(f"{v.sample}/segments/"):
        name = seg.rstrip("/").rsplit("/", 1)[-1]
        if name in SENTINEL_SEGMENTS or name == "raw":
            continue
        for m in _prefixes(f"{seg}mesh/"):
            if f"-on-{v.volume_id}-" in m and m.rstrip("/").endswith(".tifxyz"):
                found.append(f"{BUCKET}/{m.rstrip('/')}")
    return sorted(found)


def _read_mesh(url: str):
    """The mesh's node grid: (H, W, 3) level-0 (z, y, x) and its validity (invalid nodes are -1)."""
    import tifffile

    arrs = []
    for ax in "xyz":
        body = remote.get(f"{url}/{ax}.tif")
        if body is None:
            raise FileNotFoundError(f"{url}/{ax}.tif")
        arrs.append(tifffile.imread(io.BytesIO(body)).astype(np.float64))
    X, Y, Z = arrs
    ok = (X >= 0) & (Y >= 0) & (Z >= 0) & np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)
    return np.stack([Z, Y, X], -1), ok


def _bilinear(S, mask, fa, fb):
    """Values of S (M, nz, nt) at fractional cells (fa, fb); NaN outside each sheet's mask (nearest cell)."""
    M, nz, nt = S.shape
    a0 = np.clip(np.floor(fa).astype(int), 0, nz - 2)
    b0 = np.clip(np.floor(fb).astype(int), 0, nt - 2)
    wa = np.clip(fa - a0, 0, 1)
    wb = np.clip(fb - b0, 0, 1)
    v = (S[:, a0, b0] * (1 - wa) * (1 - wb) + S[:, a0 + 1, b0] * wa * (1 - wb) + S[:, a0, b0 + 1] * (1 - wa) * wb
         + S[:, a0 + 1, b0 + 1] * wa * wb)
    near = mask[:, np.clip(np.round(fa).astype(int), 0, nz - 1), np.clip(np.round(fb).astype(int), 0, nt - 1)]
    return np.where(near, v, np.nan)


def check(v: Volume, n_meshes: int, sites_per_mesh: int, cfg: sheetfit.FitConfig, device, seed: int = 0,
          log=print) -> dict:
    rng = np.random.default_rng(seed)
    meshes = list_meshes(v)
    if not meshes:
        raise FileNotFoundError(f"{v.key}: no official mesh in its frame")
    chosen = [meshes[i] for i in rng.permutation(len(meshes))[:n_meshes]]
    m7 = remote.ZarrArray(v.m7_url)
    s = v.scale_to_level0
    rows = []
    for url in chosen:
        grid0, ok = _read_mesh(url)
        grid = (grid0 - (s - 1) / 2) / s                           # level-0 voxel -> processed-level voxel
        step = np.nanmedian(np.linalg.norm(np.diff(grid, axis=1), axis=-1)[ok[:, 1:] & ok[:, :-1]])
        R = int(np.ceil(cfg.box_mm * 1000.0 / v.pitch_um / 2 / max(step, 1e-6)))     # box half side, in mesh nodes
        cand = np.argwhere(ok)
        for k in rng.choice(len(cand), size=min(sites_per_mesh, len(cand)), replace=False):
            i, j = cand[k]
            c = grid[i, j]
            # one local piece of the official sheet: its grid window around the node (a mesh spiralling through the
            # box again on another winding is not part of it)
            win = (slice(max(0, i - R), i + R + 1), slice(max(0, j - R), j + R + 1))
            pts = grid[win][ok[win]]
            site = Site(f"qa{i}_{j}", float(c[0]), float(c[1]), float(c[2]), 0.0, 0.0, 1.0, 0.0)
            sheets, fr, st = sheetfit.fit(m7, v, site, cfg, device)
            rec = {"mesh": url.rsplit("/", 1)[-1], "coherence": st.get("coherence"), "sheets": len(sheets),
                   "spacing": st.get("spacing_vox"), "reason": st.get("reason")}
            if not sheets or fr is None:
                rows.append(rec)
                continue
            rel = pts - fr.p0
            a, b, d = rel @ fr.t1, rel @ fr.t2, rel @ fr.n0
            half = (len(fr.a) - 1) / 2 * fr.step
            inbox = (np.abs(a) <= half) & (np.abs(b) <= half) & (np.abs(d) <= fr.d[-1])
            a, b, d = a[inbox], b[inbox], d[inbox]
            fa = (a - fr.a[0]) / fr.step
            fb = (b - fr.b[0]) / fr.step
            S = np.stack([sh.r for sh in sheets])
            Mk = np.stack([sh.mask for sh in sheets])
            depth = _bilinear(np.nan_to_num(S), Mk, fa, fb)        # (n_sheets, n_nodes)
            diff = depth - d[None]
            absd = np.abs(diff)
            best = np.nanmin(np.where(np.isfinite(absd), absd, np.inf), 0)
            has = np.isfinite(best) & (best < np.inf)
            n = int(inbox.sum())
            rec.update({"official_nodes": n, "covered_2": round(float((best <= 2).sum() / max(n, 1)), 3),
                        "covered_4": round(float((best <= 4).sum() / max(n, 1)), 3)})
            c4 = best <= 4
            if c4.any():
                idx = np.nanargmin(np.where(np.isfinite(absd), absd, np.inf), 0)
                signed = diff[idx, np.arange(diff.shape[1])]
                rec["abs_med"] = round(float(np.median(best[c4])), 2)
                rec["signed_med"] = round(float(np.median(signed[c4])), 2)
                m = int(np.argmax((absd <= 2).sum(1)))             # the sheet that follows the official one best
                over = np.isfinite(absd[m])
                sp = st.get("spacing_vox") or 15.0
                rec["jump_share"] = round(float((absd[m][over] > 0.5 * sp).sum() / max(over.sum(), 1)), 3)
                rec["best_sheet_overlap_nodes"] = int(over.sum())
            rows.append(rec)
            log(json.dumps(rec))
    good = [r for r in rows if "covered_2" in r]
    summ = {"volume": v.key, "meshes": len(chosen), "sites": len(rows), "sites_fitted": len(good)}
    if good:
        w = np.array([r["official_nodes"] for r in good], float)
        for key in ("covered_2", "covered_4"):
            summ[key + "_weighted"] = round(float(np.average([r[key] for r in good], weights=w)), 3)
        js = [r["jump_share"] for r in good if "jump_share" in r]
        am = [r["abs_med"] for r in good if "abs_med" in r]
        sm = [r["signed_med"] for r in good if "signed_med" in r]
        summ.update({"jump_share_median": round(float(np.median(js)), 3) if js else None,
                     "abs_med_median": round(float(np.median(am)), 2) if am else None,
                     "signed_med_median": round(float(np.median(sm)), 2) if sm else None})
    return {"summary": summ, "sites": rows}
