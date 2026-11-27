"""A scroll's extracted sheets: the archive a surface-extraction pipeline stores per scroll, in the dataset repo
(`--repo` or `INK_SHEETS_REPO`). Two kinds, told apart by the local sample name:

- `<sample>` (e.g. PHerc0211): surface_extraction's archive, `prize_scrolls_first_letters/<sample>.tar`. Unpacked:
      manifest.json            every delivered sheet: name, site, areas, position in the scroll, file paths
      scroll_axis.json         the scroll axis (level-0 voxel indices): which face of each sheet is the recto
      site_<i>/<name>.tifxyz/  the sheet's mesh on its site grid (x/y/z.tif: level-0 voxel indices, -1 = none)
      site_<i>/<name>_flat.tifxyz/   the same surface, SLIM-flattened (47.46 µm cells)
      site_<i>/<name>_sheet.tif / _sheet_mask.tif / _sheet.json   the clean sheet (CT of the sheet's own voxels
                               only, 5–21 layers), its mask and its pixel grid
      site_<i>/<name>_where.png      where the sheet lies in the scroll
  Sheets are named `<sample>_<volume>_site<i>_sheet<j>` (short `site<i>_sheet<j>`).
- `<sample>_main` (e.g. PHerc0211_main): surface_extraction_main's archive, `prize_scrolls_first_letters/v2/<sample>.tar`
  (the main extraction since 2026-10-08). Unpacked (into `<sample>_main/`): manifest.json (`surfaces`: rank, name,
  areas, file paths), scroll_axis.json, certified.json, and per piece `<name>.tifxyz/`, `<name>_flat.tifxyz/` (SLIM,
  47.46 µm cells), `<name>_mask.tif` / `_flat_mask.tif` (on the mesh cells), `<name>_where.png`, `<name>_render.jpg`
  (the CT on the flattened piece, ~14 µm/px). Pieces are named `<sample>_<volume>_v2_p<rank>` (short `p<rank>`, p001 =
  the largest); there is no clean sheet: the render's grid is the flattened mesh at the scan's pitch (grid.py).
Only the meshes (and the clean sheet's grid and mask, where there is one) are used here; the surface volumes the ink
models read are rendered from the scan itself (render.py).
"""
from __future__ import annotations

import json
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path

from ink_iter import paths
from ink_iter.log import log

REPO = __import__("os").environ.get("INK_SHEETS_REPO", "")   # the Hugging Face dataset holding the archives
GROUND_TRUTH = {"PHercParis4", "PHerc1667"}
MAIN = "_main"                                   # local sample suffix of the main extraction's sheets (folder v2/)


def source(sample: str) -> tuple[str, str]:
    """(the archive's own sample name, its folder in the dataset repo) for a local sample name."""
    if sample.endswith(MAIN):
        return sample[: -len(MAIN)], "prize_scrolls_first_letters/v2"
    return sample, "ground_truth_scrolls" if sample in GROUND_TRUTH else "prize_scrolls_first_letters"


def short_name(name: str) -> str:
    """A sheet's short name from its full name: `p<rank>` for the main extraction's pieces
    (`<sample>_<volume>_v2_p001`), `site<i>_sheet<j>` for the first extraction's sheets."""
    parts = name.split("_")
    return parts[-1] if len(parts) >= 2 and parts[-2] == "v2" else "_".join(parts[-2:])


def sheet_short(sample: str, name: str) -> str:
    """A sheet's short name as its scroll's manifest gives it (a custom sample names its own, e.g. `site3_grown`),
    else short_name(name)."""
    try:
        return load(sample).sheet(name).short
    except (FileNotFoundError, KeyError):
        return short_name(name)


@dataclass(frozen=True)
class Sheet:
    name: str                   # <sample>_<volume>_site<i>_sheet<j>, as in the archive (and the tifxyz)
    short: str                  # site<i>_sheet<j>
    site: str
    index: int
    mesh: Path                  # the site-grid tifxyz
    flat: Path | None           # the flattened tifxyz
    grid_json: Path | None      # <name>_sheet.json: the clean sheet's pixel grid (None: the main extraction's pieces)
    grid_mask: Path | None      # <name>_sheet_mask.tif: 1 extracted, 2 filled, 0 none, on the pixel grid (None: likewise)
    locator: Path | None
    area_mm2: float             # true 3-D area
    area_flat_mm2: float | None
    render: Path | None = None  # the archive's own picture of the sheet (the main extraction's <name>_render.jpg)


@dataclass(frozen=True)
class Scroll:
    sample: str
    volume_id: str
    pitch_um: float             # the scan's voxel size = the render pitch
    volume_url: str             # the scan's zarr (level 0 is <volume_url>/0)
    shape_zyx: tuple[int, int, int]
    root: Path
    sheets: tuple[Sheet, ...]

    def sheet(self, key: str) -> Sheet:
        for s in self.sheets:
            if key in (s.name, s.short):
                return s
        raise KeyError(f"{self.sample}: no sheet {key!r} (have {[s.short for s in self.sheets]})")


def download(sample: str, repo: str = REPO, folder: str | None = None, force: bool = False) -> Scroll:
    """<folder>/<archive sample>.tar from the dataset repo (HF_TOKEN), unpacked into data/scrolls/<sample>/
    (source(): `<sample>_main` = the main extraction's archive of <sample>, folder v2/)."""
    if not repo:
        raise SystemExit("ink-iter download: name the dataset (--repo or INK_SHEETS_REPO)")
    base, default_folder = source(sample)
    folder = folder or default_folder
    dst = paths.data("scrolls", sample)
    if dst.joinpath("manifest.json").exists() and not force:
        log(f"{sample}: already unpacked at {dst}")
        return load(sample)
    from huggingface_hub import hf_hub_download

    cache = paths.data("archives")
    cache.mkdir(parents=True, exist_ok=True)
    log(f"{sample}: downloading {repo}/{folder}/{base}.tar")
    tar = Path(hf_hub_download(repo, f"{folder}/{base}.tar", repo_type="dataset", local_dir=str(cache)))
    log(f"{sample}: {tar.stat().st_size / 1e6:.1f} MB; unpacking")
    if dst.exists():
        shutil.rmtree(dst)
    tmp = paths.data("scrolls", f".unpack_{sample}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with tarfile.open(tar) as t:
        names = t.getnames()
        if not all(n == base or n.startswith(base + "/") for n in names):
            raise ValueError(f"{tar}: expected every entry under {base}/")
        t.extractall(tmp, filter="data")
    (tmp / base).rename(dst)
    tmp.rmdir()
    sc = load(sample)
    log(f"{sample}: {len(sc.sheets)} sheets, {sum(s.area_mm2 for s in sc.sheets):.0f} mm² in total")
    for s in sc.sheets:
        log(f"  {s.short:16s} {s.area_mm2:8.1f} mm²   {s.name}")
    return sc


def load(sample: str) -> Scroll:
    root = paths.data("scrolls", sample)
    m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    sheets = []
    for r in m["surfaces"]:
        name = r["name"]
        if "site" not in r:                                    # the main extraction: pieces ranked by area, no site
            s = Sheet(name=name, short=r.get("short") or f"p{int(r['rank']):03d}", site="", index=int(r["rank"]),
                      mesh=root / r["tifxyz"], flat=(root / r["tifxyz_flat"]) if r.get("tifxyz_flat") else None,
                      grid_json=None, grid_mask=None, locator=(root / r["locator"]) if r.get("locator") else None,
                      area_mm2=float(r["area_mm2_true"]), area_flat_mm2=r.get("area_mm2_flat"),
                      render=(root / r["render"]) if r.get("render") and (root / r["render"]).exists() else None)
            required = (s.mesh,) + ((s.flat,) if s.flat else ())
        else:
            site_dir = root / f"site_{r['site']}"
            if not r.get("clean_sheet"):
                log(f"{name}: no clean sheet in the archive (its pixel grid defines the render grid) — skipped")
                continue
            s = Sheet(name=name, short=f"site{r['site']}_sheet{r['sheet']}", site=str(r["site"]), index=int(r["sheet"]),
                      mesh=root / r["tifxyz"], flat=(root / r["tifxyz_flat"]) if r.get("tifxyz_flat") else None,
                      grid_json=site_dir / f"{name}_sheet.json", grid_mask=root / r["clean_sheet_mask"],
                      locator=(root / r["locator"]) if r.get("locator") else None,
                      area_mm2=float(r["area_mm2_true"]), area_flat_mm2=r.get("area_mm2_flat"))
            required = (s.mesh, s.grid_json, s.grid_mask) + ((s.flat,) if s.flat else ())
        for p in required:
            if not p.exists():
                raise FileNotFoundError(f"{name}: {p} missing from the archive")
        sheets.append(s)
    sheets.sort(key=lambda s: -s.area_mm2)
    return Scroll(sample=sample, volume_id=m["volume_id"], pitch_um=float(m["level0_um"]) * 2 ** int(m.get("processed_level", 0)),
                  volume_url=m["volume_url"].rstrip("/"), shape_zyx=tuple(int(v) for v in m["vol_shape_zyx"]),
                  root=root, sheets=tuple(sheets))


def scroll_axis(sc: Scroll) -> dict:
    """{'z': [...], 'y': [...], 'x': [...]} in level-0 voxel indices."""
    return json.loads((sc.root / "scroll_axis.json").read_text(encoding="utf-8"))
