"""Stage `extract` (per volume): overview -> plan -> sites (fit -> unwrap -> render -> store) until the volume's area
budget is met. Resumable: a site recorded in state.json is never redone (a failed one is tried again); a killed run continues
where it stopped. A failing site is logged and skipped; MAX_CONSECUTIVE_FAILURES stop the volume; extraction stops
when the disk has less than MIN_FREE_DISK_GB free.
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import exclusions, overview, plan, remote, render, sheetfit, store
from .volumes import CONFIGS, Volume


def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else CONFIGS / "extract.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _preview(path: Path, imgs: list, max_side: int = 768) -> None:
    """The centre layer of up to 6 sheets side by side, contrast-stretched (QA only)."""
    from PIL import Image

    tiles = []
    for img in imgs[:6]:
        c = img[img.shape[0] // 2].cpu().numpy().astype(np.float32)
        nz = c[c > 0]
        if nz.size:
            lo, hi = np.percentile(nz, [1, 99])
            c = np.clip((c - lo) / max(hi - lo, 1) * 255, 0, 255)
        t = Image.fromarray(c.astype(np.uint8))
        t.thumbnail((max_side, max_side))
        tiles.append(t)
    if not tiles:
        return
    W = sum(t.width for t in tiles) + 8 * (len(tiles) - 1)
    H = max(t.height for t in tiles)
    canvas = Image.new("L", (W, H), 0)
    x = 0
    for t in tiles:
        canvas.paste(t, (x, 0))
        x += t.width + 8
    canvas.save(path, quality=85)


def run_volume(v: Volume, cfg: dict, out_root: Path, work_root: Path, device: str = "cuda",
               max_sites: int | None = None, log=print) -> dict:
    fp = exclusions.fingerprint()
    if fp is None and not cfg.get("allow_no_exclusions", False):
        raise FileNotFoundError("configs/exclusions.json is missing: run `ink256pt exclusions` first (the held-out "
                                "evaluation papyrus must be excluded before any site is planned or rendered)")
    vol_dir = out_root / v.key
    (vol_dir / "patches").mkdir(parents=True, exist_ok=True)
    work = work_root / v.key
    work.mkdir(parents=True, exist_ok=True)
    if not (work / "overview.json").exists():
        meta = overview.build(v, work, device)
        log(f"[{v.key}] overview: level {meta['overview_level']} ({meta['overview_um']:.0f} um), threshold "
            f"{meta['threshold']}, {meta['total_s']} s, {meta['download']}")
    if not (work / "plan.json").exists():
        ws = plan.plan(v, work, plan.PlanConfig(**cfg.get("plan", {})))
        log(f"[{v.key}] plan: {len(ws)} sites, est. {sum(w.est_area_cm2 for w in ws):.0f} cm2 of papyrus in their boxes")
    planned = json.loads((work / "plan.json").read_text(encoding="utf-8")).get("exclusions_sha256")
    if planned != fp:
        raise RuntimeError(f"{v.key}: plan.json was made with other exclusion zones ({planned}) than "
                           f"configs/exclusions.json ({fp}); delete {work / 'plan.json'} (and re-extract) to re-plan")
    sites = plan.load(work)
    ov, _ = overview.load(work)
    fitcfg = sheetfit.FitConfig(**cfg.get("fit", {}))
    layers = int(cfg.get("layers", render.LAYERS))
    win = int(cfg.get("window", 256))
    stride = int(cfg.get("origin_stride", 32))
    min_frac = float(cfg.get("origin_min_frac", 0.98))
    n_preview = int(cfg.get("previews_per_volume", 3))
    tex_min = float(cfg.get("texture_min_std", 5.0))
    target = float(cfg["area_per_volume_cm2"]) * v.weight
    state = store.load_state(vol_dir)
    http = int(cfg.get("http_workers", 32))                     # parallel chunk requests per volume job
    m7 = remote.ZarrArray(v.m7_url, workers=http)
    ct = remote.ZarrArray(v.ct_url, workers=http)
    if m7.shape != ct.shape:
        raise ValueError(f"{v.key}: m7 {m7.shape} and CT {ct.shape} are not on one grid")
    zones = exclusions.zones_for(v)
    pitch_mm = v.pitch_um / 1000.0
    done_now, fails = 0, 0
    max_fails = int(cfg.get("max_consecutive_failures", 25))
    min_free_gb = float(cfg.get("min_free_disk_gb", 20))
    for w in sites:
        if state["accepted_area_cm2"] >= target:
            break
        if max_sites is not None and done_now >= max_sites:
            break
        if w.wid in state["sites"] and "error" not in state["sites"][w.wid]:
            continue                                                # done; a failed site is tried again
        free_gb = shutil.disk_usage(vol_dir).free / 1e9
        if free_gb < min_free_gb:
            log(f"[{v.key}] stopping: {free_gb:.0f} GB free on {vol_dir} (< {min_free_gb:.0f}); resume after freeing space")
            break
        try:
            t0 = time.time()
            sheets, fr, st = sheetfit.fit(m7, v, w, fitcfg, device)
            unw = []
            for s in sheets:
                u = render.unwrap(s, fr, ov, zones, device)
                if u is not None:
                    unw.append(u)
            imgs, st2 = render.render(ct, unw, device, layers) if unw else ([], {})
            area_mm2, n_written, kept_imgs = 0.0, 0, []
            for u, img in zip(unw, imgs):
                before = int(u.valid.sum())
                u.valid = render.texture_mask(img, u.valid, min_std=tex_min)
                img[:, ~u.valid] = 0
                if int(u.valid.sum()) < 0.5 * before:                  # mostly featureless: not papyrus
                    continue
                origins = render.window_origins(u.valid, win, stride, min_frac)
                if len(origins) == 0:
                    continue
                a = float(u.valid.sum()) * pitch_mm ** 2
                name = f"{w.wid}_w{u.sheet_index:03d}"
                sheet = next(s for s in sheets if s.index == u.sheet_index)
                meta = {"volume": v.key, "sample": v.sample, "volume_id": v.volume_id, "scan": v.scan,
                        "pitch_um": v.pitch_um, "level": v.level, "layers": layers, "surface_layer": layers // 2,
                        "depth_order": "layer index grows toward the scroll axis; the papyrus body lies at low indices",
                        "site": asdict(w), "sheet": u.sheet_index, "area_mm2": round(a, 2),
                        "shape": [layers, *u.valid.shape], "spacing_vox": st.get("spacing_vox"),
                        **{f"fit_{k}": val for k, val in sheet.stats.items()}, **u.meta}
                store.write_patch(vol_dir / "patches" / f"{name}.zarr", img.cpu().numpy(), u.valid.cpu().numpy(),
                                  origins, meta)
                store.append_index(vol_dir, {"path": f"patches/{name}.zarr", "volume": v.key, "scan": v.scan,
                                             "pitch_um": v.pitch_um, "area_mm2": round(a, 2),
                                             "n_origins": int(len(origins)), "shape": meta["shape"]})
                area_mm2 += a
                n_written += 1
                kept_imgs.append(img)
            if kept_imgs and len(state["sites"]) < n_preview:
                (vol_dir / "previews").mkdir(exist_ok=True)
                _preview(vol_dir / "previews" / f"{w.wid}.jpg", kept_imgs)
        except Exception as e:                                      # noqa: BLE001  a bad site must not end the volume
            import traceback

            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            fails += 1
            state["sites"][w.wid] = {"error": f"{type(e).__name__}: {e}"[:500]}
            store.save_state(vol_dir, state)
            log(f"[{v.key}] {w.wid}: FAILED {type(e).__name__}: {e} | {traceback.format_exc(limit=3)!r}")
            if fails >= max_fails:
                log(f"[{v.key}] {fails} consecutive failures: stopping this volume")
                break
            continue
        fails = 0
        rec = {**st, **st2, "patches": n_written, "area_cm2": round(area_mm2 / 100, 2),
               "seconds": round(time.time() - t0, 1)}
        state["sites"][w.wid] = rec
        state["accepted_area_cm2"] = round(state["accepted_area_cm2"] + area_mm2 / 100, 2)
        state["patches"] = state.get("patches", 0) + n_written
        store.save_state(vol_dir, state)
        done_now += 1
        log(f"[{v.key}] {w.wid}: coh {st.get('coherence')}, {n_written} sheets, {area_mm2 / 100:.1f} cm2 (total {state['accepted_area_cm2']:.0f}"
            f" / {target:.0f}), spacing {st.get('spacing_vox')} vox, {rec['seconds']} s"
            + (f" ({st.get('reason')})" if st.get("reason") else "") + f"; {remote.stats_line()}")
    state["complete"] = state["accepted_area_cm2"] >= target
    store.save_state(vol_dir, state)
    return state
