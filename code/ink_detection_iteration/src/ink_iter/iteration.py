"""Iterations of one scroll: the training / validation split, the folders you look at and draw in, and the loop.

    iterations/<sample>/state.json                   the split, the iteration, the model of each iteration
    iterations/<sample>/latest/                      the newest iteration; replaced by every new iteration, except your
        SUMMARY.md                                   drawings, whose marks are carried onto the new image
        training/<sheet>/<short>__draw.png           <- your labels (docs/METHOD.md), on A's map: written by
                                                     `ink-iter grid-marks` from marks on the grid's map panels (or for
                                                     every training sheet with config compare.draw_image)
        training/<sheet>/<short>__prediction.png     A's map of the iteration (A_DISPLAY: black 0.25, white 0.75)
        training/<sheet>/<short>__overlay.jpg        the CT surface darkened where A predicts ink
        training/<sheet>/<short>__ct_surface.jpg     the CT surface layers (fibres); __ct_max.jpg: bright deposits
        training/<sheet>/<short>__preview.jpg        CT | A | overlay, downscaled, with a scale bar
        training/<sheet>/<short>__compare.jpg        the grid (1/4 resolution), per approach its map | its rules on
                                                     the CT surface, two per row; A, B, C, D (approaches.py)
        training/<sheet>/<short>__render.jpg         the extraction's own render of the sheet (main extraction only)
        training/<sheet>/<short>__labels_used.png    what trained this iteration's models (iteration >= 1): ink green,
                                                     no ink red, ignored dimmed (a copy from history/<folder>/labels/)
        validation/<sheet>/...                       the held-out sheet (or region): the same images, no drawing, plus
        validation/<sheet>/<short>__progress.jpg     A's map in every iteration so far, on one scale
    iterations/<sample>/history/iter_NN/             every iteration, kept as it was
        training/<sheet>/...                         the prediction (full resolution), its preview and numbers; your
                                                     drawing on it (__labels_drawn.png) and what training made of it
                                                     (__labels_used.png, __labels.json)
        validation/<sheet>/...
        _sheets/<sheet>/                             the models' full-resolution outputs for the whole sheet, 8-bit PNG
                                                     (0–255 = probability 0–1); latest/ and the folders above are made
                                                     from them, so a new split needs no new predictions
        report.md
    iterations/<sample>/drawing_backups/             every drawing as it was before a new image was painted under it

The split: one held-out sheet — the validation sheet, never labelled and never trained on, predicted every
iteration — and every other sheet for training. Optionally only a band of the held-out sheet's rows is held out
(`init --holdout-area`); that band then appears cropped in validation/ and blacked out in training/, where the rest
of the sheet can be labelled.

Iteration 0 is four 9 µm approaches on every sheet, each beside its rules (approaches.py): the production pipeline A
(config `ink9um`); B, its 128-px sibling, C, the pretrained 256-px model, and D, the PHerc. 1667 network trained like A
(config `references`). Iteration k >= 1
is one approach fine-tuned (A by default; `next --model`) on the labels (labels.py: your drawings and the automatic
labels of one or more approaches' rules; ink9um_finetune.py), beside the others as they were last made.

Every image of a sheet outside the grid shows the model of the iteration — A as stored in iteration 0, the fine-tuned
approach in iteration k — the drawing's background, __prediction.png, the preview, the overlay, the held-out progress.
The grid (__compare.jpg) shows every approach.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ink_iter import archive, config, guard, images, labels, paths
from ink_iter.log import log
from ink_iter.render import load_render

VIEWS = ("ct_surface", "ct_max")
MIN_HOLDOUT_MM2 = 400.0


# ------------------------------------------------------------------------------------------------ state
def state_path(sample: str) -> Path:
    return paths.iterations(sample, "state.json")


def load_state(sample: str) -> dict:
    p = state_path(sample)
    if not p.exists():
        raise FileNotFoundError(f"{sample}: not initialised (ink-iter init {sample})")
    return json.loads(p.read_text(encoding="utf-8"))


def save_state(sample: str, st: dict) -> None:
    p = state_path(sample)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
    tmp.replace(p)


@dataclass(frozen=True)
class Entry:
    """One sheet as one split sees it."""
    sheet: archive.Sheet
    split: str                              # training | validation
    rows: tuple[int, int] | None = None     # validation of a held-out region: its pixel rows (the images are cropped)
    masked: bool = False                    # training part of the held-out sheet: its region + guard blacked out


def ct_empty(sample: str, sheet: archive.Sheet) -> bool:
    """The render found no stored CT around the sheet (outside the scan's sample mask): nothing to predict on."""
    p = paths.data("renders", sample, sheet.name, "render.json")
    return p.exists() and bool(json.loads(p.read_text()).get("ct_empty"))


def entries(st: dict, sc: archive.Scroll) -> list[Entry]:
    """Every (sheet, split) the folders hold, the held-out one first: the sheets of the split recorded by `init` that
    have CT around them. A sheet outside that split (e.g. one whose CT appeared in the scan after `init`) joins only
    through `init --force`."""
    rows = tuple(st["holdout_rows"]) if st.get("holdout_rows") else None
    split = {st["holdout"], *st["training"]}
    out = []
    for s in sc.sheets:
        if s.name not in split or ct_empty(st["sample"], s):
            continue
        if s.name == st["holdout"]:
            out.insert(0, Entry(s, "validation", rows))
            if rows:
                out.append(Entry(s, "training", masked=True))
        else:
            out.append(Entry(s, "training"))
    return out


def training_entries(st: dict, sc: archive.Scroll) -> list[Entry]:
    return [e for e in entries(st, sc) if e.split == "training"]


def latest_dir(sample: str, split: str | None = None, sheet: archive.Sheet | None = None) -> Path:
    p = paths.iterations(sample, "latest")
    return p / split / sheet.name if sheet is not None else (p / split if split else p)


def iteration_folder(sample: str, k: int) -> str:
    """Iteration k's folder name under history/: iter_kk, or the name recorded with it (state.json models[k]["folder"]:
    iter_kk_from_jj_labels_ll when its A did not start from iteration k - 1; folder_name)."""
    p = state_path(sample)
    if k > 0 and p.exists():
        f = json.loads(p.read_text(encoding="utf-8"))["models"].get(str(k), {}).get("folder")
        if f:
            return f
    return f"iter_{k:02d}"


LABELLERS = ("you", "llm")                  # who drew the marks an iteration trained on (next --labelled-by)


def other_fine_tunes(st: dict, labs) -> bool:
    """Whether an iteration so far fine-tuned an approach other than `labs`: the next folder then names its fine-tuned
    approach even when that is the main one (folder_name name_model; PHerc0211_Custom: B in 1-2, then A -> `_A`)."""
    return any(set(fine_tuned(st, j)) - set(labs) for j in range(1, st["iteration"] + 1))


def folder_name(k: int, from_iteration: int, auto_from: int | None, drawn_weight: float | None = None,
                labelled_by: str = "you", model: str | None = None, models=None, tier: str = "green",
                band: float | None = None, ink_level: float | None = None, name_model: bool = False,
                newest: int | None = None, base: int | None = None, auto: str | None = None,
                no_ink: dict | None = None) -> str:
    """iter_kk when iteration k fine-tunes A from iteration k - 1 on A's automatic labels of k - 1; else the name says
    what differs: _from_jj (the starting weights, when not the approach's newest: `newest`, default k - 1 — its last
    fine-tune, or as stored) and _labels_ll (the iteration whose maps gave the automatic labels), _basekk (on top of
    the labels iteration kk trained on, --base-labels),
    or _noauto (no automatic labels: auto_from None); _B / _C: that approach was fine-tuned instead of the main one (A;
    PHerc0211_Custom: B fine-tuned, A not); _autoAC: the automatic labels came from those approaches' rules (not the
    configured labels.auto_models: A's, or the sample's pipeline.yaml's); with name_model (other_fine_tunes) the main
    approach is named too (_A). _wN: trained on drawn marks, each drawn pixel
    weighing N automatic labels in the loss (absent when no drawn mark was trained). _llm: the marks were drawn by the
    AI agent (next --labelled-by llm). _orange: automatic ink from the approaches' orange tier too; _bandX: the band
    around your green strokes kept free of automatic no ink was X mm (not config labels.partial_band_mm); _inkL:
    automatic ink at the level L (--ink-level) instead of each approach's own green. `auto` "ink" (automatic ink, no
    automatic no ink; 2026-10-22: the name must say it): _Fgreen when it is every approach's green (F's green
    in the grid), else _auto<models>_green. With the automatic no ink from its own source (`no_ink`, no_ink_source):
    _Fgreen (or _auto<models>) for the ink, then _red<JJ><models><level>, e.g. _Fgreen_red00ABCD0.29 = F's green of
    the latest iteration + the red of A-D of iteration 0 at 0.29. Automatic labels from some training sheets only
    (--auto-sheets) are recorded in state.json and the report, not in the name."""
    from ink_iter import approaches

    main = approaches.main()["label"]                      # A, or the sample's pipeline.yaml first approach
    model = model or main
    default = auto_models()                                # the configured automatic labels' approaches
    models = list(models) if models else default
    every = {ap["label"] for ap in approaches.approach_list()}
    f_models = set(models) == every and tier == "green" and ink_level is None
    red = no_ink if no_ink and auto == "all" else None     # the automatic no ink from its own source
    f_green = f_models and (auto == "ink" or red is not None)
    newest = k - 1 if newest is None else newest
    name = f"iter_{k:02d}"
    if from_iteration != newest:
        name += f"_from_{from_iteration:02d}"
    if auto_from is None:
        name += "_noauto"
    elif auto_from != k - 1 or from_iteration != newest:
        name += f"_labels_{auto_from:02d}"
    if model != main or name_model:
        name += f"_{model}"
    if base is not None:
        name += f"_base{base:02d}"
    if auto_from is not None and f_green:                  # F's green: every approach's green, no automatic no ink
        name += "_Fgreen"
    elif auto_from is not None and list(models) != default:
        name += "_auto" + "".join(models)
    if auto_from is not None and auto == "ink" and not f_green:
        name += "_green"
    if auto_from is not None and red is not None:
        name += f"_red{int(red['from']):02d}{''.join(red['models'])}" + (f"{red['level']:g}" if red.get("level") is not None else "")
    if auto_from is not None and tier != "green":
        name += f"_{tier}"
    if auto_from is not None and ink_level is not None:
        name += f"_ink{ink_level:g}"
    if auto_from is not None and band is not None:
        name += f"_band{band:g}"
    if drawn_weight is not None:
        name += f"_w{drawn_weight:g}"
    if labelled_by != "you":
        name += f"_{labelled_by}"
    return name


def history_dir(sample: str, k: int, split: str | None = None, sheet: archive.Sheet | None = None) -> Path:
    p = paths.iterations(sample, "history", iteration_folder(sample, k))
    return p / split / sheet.name if sheet is not None else (p / split if split else p)


def outputs_dir(sample: str, k: int, sheet: archive.Sheet) -> Path:
    return paths.iterations(sample, "history", iteration_folder(sample, k), "_sheets", sheet.name)


def draw_path(sample: str, sheet: archive.Sheet) -> Path:
    return latest_dir(sample, "training", sheet) / f"{sheet.short}__draw.png"


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _f(v, fmt: str = ".4f") -> str:
    return "–" if v is None else format(v, fmt)


def _valid(sample: str, sheet: archive.Sheet) -> np.ndarray:
    return images.load_gray(paths.data("renders", sample, sheet.name, "valid.png")) > 0


def _sheet(sample: str, sheet: archive.Sheet) -> np.ndarray:
    """The sheet's own surface on its pixel grid, where every approach's rules read and the automatic labels come
    from: the render's surface (valid.png) without the cells the extraction filled over holes — the main extraction's
    flattened-mesh mask 2 / 3 (an enclosed hole taken in, interpolated over an m7 hole) at each pixel's nearest cell,
    the first extraction's clean-sheet mask 2 (voxels filled into a hole). Drawn marks still count there."""
    import tifffile

    valid = _valid(sample, sheet)
    if sheet.grid_mask is not None:
        m = tifffile.imread(sheet.grid_mask)
        return valid & (m != 2) if m.shape == valid.shape else valid
    fm = sheet.flat.parent / f"{sheet.name}_flat_mask.tif" if sheet.flat else None
    rj = paths.data("renders", sample, sheet.name, "render.json")
    if fm is None or not fm.exists() or not rj.exists():
        return valid
    m = tifffile.imread(fm)
    f = float(json.loads(rj.read_text())["grid"]["pixels_per_mesh_cell"])
    ri = np.clip(np.rint(np.arange(valid.shape[0]) / f).astype(int), 0, m.shape[0] - 1)
    ci = np.clip(np.rint(np.arange(valid.shape[1]) / f).astype(int), 0, m.shape[1] - 1)
    return valid & (m[ri][:, ci] < 2)


def _blank(sample: str, sheet: archive.Sheet) -> np.ndarray | None:
    p = paths.data("guard", sample, f"{sheet.name}.png")
    return images.load_gray(p) > 0 if p.exists() else None


def _drawn_trained(sample: str, st: dict, sc: archive.Scroll) -> bool:
    """Whether any training sheet's drawing holds a mark training uses (green, blue, red; orange is not trained)."""
    cl = config.section("labels")
    for e in training_entries(st, sc):
        dp = draw_path(sample, e.sheet)
        if dp.exists():
            m = labels.read_marks(dp, images.load_gray(dp).shape, cl)
            if (m.partial | m.letter | m.no_ink).any():
                return True
    return False


def _has_marks(sample: str, sc: archive.Scroll) -> bool:
    cl = config.section("labels")
    for s in sc.sheets:
        dp = draw_path(sample, s)
        if dp.exists() and labels.read_marks(dp, images.load_gray(dp).shape, cl).any():
            return True
    return False


AUTO = ("no-ink", "ink", "all", "none")


def auto_models(models=None) -> list[str]:
    """The approaches whose rules give the automatic labels: `models` (labels or a comma list), else config
    labels.auto_models."""
    if isinstance(models, str):
        models = [m.strip() for m in models.split(",") if m.strip()]
    from ink_iter import approaches

    return list(models or config.section("labels").get("auto_models") or [approaches.main()["label"]])


def auto_maps(sample: str, sheet: archive.Sheet, pitch_um: float, k: int = 0, models=None,
              ink_level: float | None = None, tier: str | None = None,
              no_ink_level: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The automatic labels' masks from the rules of the approaches `models` (auto_models) as iteration k left them
    (`--auto-from`; each approach's newest maps up to k: its fine-tune where one was made, else as stored):
    (automatic ink, its certainty, the no-ink pool). Automatic ink: any approach's green — its probability smoothed at
    stroke scale at or above its own almost_certain (or `ink_level` for all); the certainty is the largest margin above
    that threshold (the ink-share cap drops the least certain first). The no-ink pool: any approach's red. A pixel one
    approach calls green and another red is in neither. Both only on the sheet's own surface (_sheet: no holes, no
    cells filled over them), and only where the whole ± labels.auto_edge_margin_mm square around the pixel is that
    surface (nothing near a hole, the edge or a filled cell: the cleanest labels). None where a map is not on this
    machine. tier (config labels.auto_ink_tier): "green" = each approach's almost_certain, "orange" = its likely. The
    no-ink pool is each approach's red at its own threshold, as the grid shows it (no loosening, 2026-10-14), or
    at `no_ink_level` for every approach (--no-ink-level: named per run; the rule's ± radius stays)."""
    from scipy import ndimage

    from ink_iter import approaches

    valid = _valid(sample, sheet)
    own = _sheet(sample, sheet)
    size = 2 * int(round(float(config.section("labels").get("auto_edge_margin_mm", 0.27)) * 1000 / pitch_um)) + 1
    core = ndimage.uniform_filter(own.astype(np.float32), size=size, mode="constant") > 1 - 1e-4
    cl = config.section("labels")
    tier = tier or cl.get("auto_ink_tier") or "green"
    ink, red = np.zeros(valid.shape, bool), np.zeros(valid.shape, bool)
    cert = np.zeros(valid.shape, np.float32)
    for key in auto_models(models):
        ap = approaches.approach(key)
        j = _maps_latest(sample, k, sheet, ap)
        if j is None:
            return None
        npz = _views_dir(sample, j, sheet) / f"{ap['id']}.npz"
        sm = approaches.smoothed_a(npz, own, pitch_um, ap["views"], ap["certain"])
        level = float(ink_level if ink_level is not None
                      else ap["certain"]["likely" if tier == "orange" else "almost_certain"])
        green = (sm >= level) & own
        cert = np.where(green, np.maximum(cert, sm - level), cert)
        ink |= green
        rule = ap["certain"] if no_ink_level is None else dict(ap["certain"], no_ink=float(no_ink_level))
        red |= approaches.certain_no_ink(npz, own, pitch_um, ap["views"], rule)
    both = ink & red
    return ink & ~both & core, cert, red & ~both & core


def no_ink_source(st: dict, frm=None, models=None, level: float | None = None, auto_from: int | None = None,
                  auto_models_=None) -> dict | None:
    """The automatic no ink's own source (--no-ink-from / --no-ink-models / --no-ink-level): {"from": iteration,
    "models": [...], "level": threshold or None}, what is not given taken from the automatic ink's (auto_from,
    auto_models_); None when none of the three is given (the no ink then comes with the automatic ink)."""
    if frm is None and models is None and level is None:
        return None
    from ink_iter import approaches

    return {"from": iteration_arg(st, frm if frm is not None else auto_from, "--no-ink-from"),
            "models": [approaches.approach(x)["label"] for x in auto_models(models or auto_models_)],
            "level": float(level) if level is not None else None}


def iteration_arg(st: dict, v, what: str) -> int:
    """An iteration given on the command line (or in config): a number, or `latest` / None = the current iteration."""
    k = st["iteration"]
    j = k if v in (None, "latest") else int(v)
    if not 0 <= j <= k:
        raise SystemExit(f"{what} {j}: {st['sample']} has iterations 0 to {k}")
    return j


def model_approach(st: dict, k: int) -> dict:
    """The approach whose model iteration k made: A in iteration 0 (as stored); in iteration k >= 1 the approach that
    was fine-tuned (state.json models[k]["approach"], A when absent)."""
    from ink_iter import approaches

    if k == 0:
        return approaches.main()
    return approaches.approach(st["models"].get(str(k), {}).get("approach", "A"))


def fine_tuned(st: dict, k: int) -> list[str]:
    """The approaches iteration k fine-tuned, its model (`approach`) first (state.json models[k]["approaches"]; older
    records name one `approach`); none in iteration 0."""
    m = st["models"].get(str(k), {}) if k > 0 else {}
    return list(m.get("approaches") or ([m.get("approach", "A")] if m.get("ink9um") else []))


def _newest_fine_tune(st: dict, k: int, label: str) -> int:
    """The newest iteration <= k that fine-tuned approach `label`; 0 when none did (its maps are the stored model's).
    The same iteration whose maps the grid and a combined approach (E) take for it (_maps_latest)."""
    return next((j for j in range(k, 0, -1) if label in fine_tuned(st, j)), 0)


def fine_tune_record(st: dict, k: int, label: str) -> dict | None:
    """Iteration k's fine-tune of approach `label` (models[k]["fine_tunes"][label]; older records: "ink9um")."""
    m = st["models"].get(str(k), {}) if k > 0 else {}
    return (m.get("fine_tunes") or {}).get(label) or (m.get("ink9um") if m.get("approach", "A") == label else None)


def start_iteration(st: dict, ap: dict, from_iteration=None) -> int:
    """The iteration whose weights of approach `ap` a fine-tune starts from: `from_iteration` (a number, or latest /
    None = config ink9um.finetune_from) where latest = the newest iteration that fine-tuned `ap`, else 0 (`ap` as
    stored)."""
    v = from_iteration if from_iteration is not None else config.section("ink9um").get("finetune_from", "latest")
    if v in (None, "latest"):
        return next((j for j in range(st["iteration"], 0, -1) if ap["label"] in fine_tuned(st, j)), 0)
    return iteration_arg(st, v, "--from")


def model_checkpoint(st: dict, j: int, ap: dict | None = None) -> Path:
    """The weights of approach `ap` (default the model of iteration j) as iteration j left them: its stored model for
    0, else iteration j's fine-tune of `ap` (which must exist)."""
    from ink_iter import approaches

    ap = ap or model_approach(st, j)
    if j == 0:
        return approaches.stored_checkpoint(ap)
    r = fine_tune_record(st, j, ap["label"])
    if not r:
        made = ", ".join(fine_tuned(st, j)) or "none"
        raise SystemExit(f"iteration {j} fine-tuned {made}, not {ap['label']}: start {ap['label']} from 0 (as stored) "
                         f"or from one of its own iterations")
    return Path(r["checkpoint"])


# ------------------------------------------------------------------------------------------------- init
def rows_for_area(sc: archive.Scroll, sheet: archive.Sheet, area_mm2: float, side: str) -> tuple[int, int]:
    """The band of pixel rows, from the top or the bottom of the sheet's grid, that holds `area_mm2` of the sheet
    (its surface mask, guard.surface_mask)."""
    per_row = guard.surface_mask(sc, sheet).sum(axis=1) * (sc.pitch_um / 1000) ** 2
    H = len(per_row)
    cum = np.cumsum(per_row if side == "top" else per_row[::-1])
    n = int(np.searchsorted(cum, area_mm2)) + 1
    if n > H:
        raise ValueError(f"{sheet.short} holds only {cum[-1]:.0f} mm², less than {area_mm2} mm²")
    return (0, n) if side == "top" else (H - n, H)


def init(sample: str, holdout: str | None = None, force: bool = False, holdout_rows: tuple[int, int] | None = None,
         holdout_area_mm2: float | None = None, holdout_from: str = "top", dry_run: bool = False) -> dict:
    """The split and its guard. Default: the largest sheet >= 4 cm² held out whole. A held-out region is a band of
    rows of that sheet (holdout_rows, or holdout_area_mm2 from the top / bottom); the rest of it trains."""
    sc = archive.load(sample)
    if state_path(sample).exists() and not force and not dry_run:
        st = load_state(sample)
        if holdout and sc.sheet(holdout).name != st["holdout"]:
            raise ValueError(f"{sample} is initialised with held-out {st['holdout']}; use --force to change it "
                             f"(only before any label is drawn)")
        log(f"{sample}: initialised; held-out {st['holdout_short']}" + (f" rows {st['holdout_rows']}" if st.get("holdout_rows") else ""))
        return st
    if force and not dry_run and state_path(sample).exists() and _has_marks(sample, sc):
        raise ValueError("labels have been drawn already; changing the split now would leak them into the held-out "
                         "evidence")
    usable = [s for s in sc.sheets if not ct_empty(sample, s)]
    for s in sc.sheets:
        if s not in usable:
            log(f"{s.short}: no CT stored around it (outside the scan's sample mask) — not part of the split")
    if not usable:
        raise ValueError(f"{sample}: no sheet has CT around it")
    if holdout:
        ho = sc.sheet(holdout)
        if ho not in usable:
            raise ValueError(f"{ho.short} has no CT around it and cannot be held out")
    else:
        big = [s for s in usable if s.area_mm2 >= MIN_HOLDOUT_MM2]
        ho = big[0] if big else usable[0]
        if not big:
            log(f"no sheet reaches {MIN_HOLDOUT_MM2:.0f} mm²; holding out the largest ({ho.area_mm2:.0f} mm²)")
    if holdout_area_mm2:
        holdout_rows = rows_for_area(sc, ho, holdout_area_mm2, holdout_from)
    rows = tuple(int(v) for v in holdout_rows) if holdout_rows else None
    training = [s for s in usable if s.name != ho.name] + ([ho] if rows else [])
    radius = float(config.section("guard")["radius_mm"])
    g = guard.compute(sc, ho, training, radius, held_rows=rows, write=not dry_run)
    held_mm2 = ho.area_mm2 if not rows else float(guard.held_area_mm2(sc, ho, rows))
    log(f"{sample}: held out (validation) {ho.short}" + (f" rows {rows[0]}:{rows[1]}" if rows else "") +
        f", {held_mm2:.0f} mm²")
    trainable = 0.0
    for s in training:
        r = g[s.name]
        trainable += r["labelable_mm2"]
        part = " (the rest of the held-out sheet)" if s.name == ho.name else ""
        guard_txt = (f", guard blanks {r['blank_mm2']:.0f} mm² ({r['blank_mm2'] / max(r['area_mm2'], 1e-9):.0%})"
                     if r["blank_mm2"] else "")
        log(f"  training {s.short:14s}{part} surface {r['area_mm2']:.0f} mm²{guard_txt} -> "
            f"{r['labelable_mm2']:.0f} mm² can be labelled")
    log(f"  labelable area in total: {trainable:.0f} mm²")
    if rows and held_mm2 < MIN_HOLDOUT_MM2:
        log(f"note: the held-out region holds {held_mm2:.0f} mm², less than the {MIN_HOLDOUT_MM2:.0f} mm² of a claim")
    if dry_run:
        return {"holdout": ho.name, "holdout_rows": rows, "holdout_mm2": held_mm2, "guard": g,
                "trainable_mm2": trainable}
    for d in (paths.iterations(sample, "latest"),):
        if d.exists():
            shutil.rmtree(d)
    old = load_state(sample) if state_path(sample).exists() else None
    st = {"sample": sample, "scroll_volume": sc.volume_id, "pitch_um": sc.pitch_um, "created": _now(),
          "holdout": ho.name, "holdout_short": ho.short, "holdout_rows": list(rows) if rows else None,
          "holdout_mm2": round(held_mm2, 1), "training": [s.name for s in training], "guard_radius_mm": radius,
          "guard": g, "trainable_mm2": round(trainable, 1), "iteration": 0,
          "predicted": old.get("predicted") if old and old.get("iteration") == 0 else None,
          "models": {"0": {"labels": None}}}
    if st["predicted"] == 0 and not all((_ink9um_dir(sample, 0, e.sheet) / "ink9um.json").exists()
                                        for e in entries(st, sc)):
        st["predicted"] = None                         # a sheet of the new split, or a new machine: nothing to compose
        log(f"{sample}: iteration 0 has no whole-sheet prediction for every sheet of this split: "
            f"run `ink-iter predict {sample}`")
    save_state(sample, st)
    if st["predicted"] == 0:                           # iteration 0's outputs are split-independent: recompose
        compose(sample, 0)
        refresh_latest(sample, 0)
        write_report(sample, 0)
    return st


def add_training(sample: str, sheets: list[str] | None = None) -> dict:
    """Sheets of the scroll outside the recorded split (all of them, or those named in `sheets`) join it as training
    sheets; the held-out sheet, the other training sheets and every drawing stay as they are, so this is allowed after
    labels were drawn (nothing enters or leaves the held-out evidence). Each gets its guard as `init` computes it and
    no labels until it is drawn on; recorded in state.json `split_changes`. Then `ink-iter ink9um` reads it with the
    stored approaches (iteration 0) and `ink-iter predict` with the current iteration's models."""
    st = load_state(sample)
    sc = archive.load(sample)
    split = {st["holdout"], *st["training"]}
    out = [s for s in sc.sheets if s.name not in split]
    if sheets:
        named = set(sheets)
        unknown = named - {x for s in out for x in (s.name, s.short)}
        if unknown:
            raise SystemExit(f"{', '.join(sorted(unknown))}: not a sheet of {sample} outside its split "
                             f"(outside: {', '.join(s.short for s in out) or 'none'})")
        out = [s for s in out if named & {s.name, s.short}]
    new = []
    for s in out:
        if ct_empty(sample, s):
            log(f"{s.short}: no CT stored around it (outside the scan's sample mask) — not added")
        else:
            new.append(s)
    if not new:
        log(f"{sample}: no sheet to add (every sheet with CT is in the split)")
        return st
    ho = sc.sheet(st["holdout"])
    rows = tuple(st["holdout_rows"]) if st.get("holdout_rows") else None
    g = guard.compute(sc, ho, new, float(st["guard_radius_mm"]), held_rows=rows)
    st["training"] += [s.name for s in new]
    st["guard"].update({s.name: g[s.name] for s in new})
    st["trainable_mm2"] = round(float(st.get("trainable_mm2", 0)) + sum(g[s.name]["labelable_mm2"] for s in new), 1)
    st.setdefault("split_changes", []).append({"added_training": [s.name for s in new], "at_iteration": st["iteration"],
                                               "when": _now()})
    save_state(sample, st)
    for s in new:
        log(f"{sample}: training + {s.short} ({g[s.name]['labelable_mm2']:.0f} mm² can be labelled); read it with "
            f"`ink-iter ink9um {sample}` (iteration 0) and `ink-iter predict {sample}` (iteration {st['iteration']})")
    return st


# ---------------------------------------------------------------------------------------------- predict
A_DISPLAY =("the model's probability p shown as (p - 0.25) / 0.5: black at 0.25 and below (the no-ink target of the "
             "9 µm recipe, label smoothing 0.5), white at 0.75 and above (the ink target), mid-gray at 0.5; the same "
             "scale in every iteration")


def a_display(nat: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """The model's map (8-bit probability) as every image outside the grid shows it (A_DISPLAY); 0 off the surface."""
    p = nat.astype(np.float32) / 255
    return np.where(valid, np.clip((p - 0.25) / 0.5, 0, 1) * 255 + 0.5, 0).astype(np.uint8)


def predict(sample: str, k: int | None = None, ink9um: bool = True, sheets: list[str] | None = None,
            forward_only: bool = False) -> None:
    """Iteration k on every sheet (whole sheets, into history/iter_k/_sheets/): with `ink9um` the 9 µm approaches — in
    iteration 0 pipeline A and the references, for k >= 1 every fine-tune of iteration k; then the split's folders.
    `sheets` (short or full names; `next --read-sheets`): only these are read in iteration k; the others show their
    newest earlier reading."""
    from ink_iter import approaches

    st = load_state(sample)
    k = st["iteration"] if k is None else int(k)
    if ink9um and k == 0:
        _ink9um_predict_all(sample, 0, references=True)
    elif ink9um:
        for label in fine_tuned(st, k):
            _ink9um_predict_all(sample, k, Path(fine_tune_record(st, k, label)["checkpoint"]),
                                ap=approaches.approach(label), sheets=sheets, forward_only=forward_only)
        _write_combined(sample, k)                        # E again: the mean of its members' newest maps
    compose(sample, k)
    st = load_state(sample)
    if k == st["iteration"]:
        st["predicted"] = k
        save_state(sample, st)
        refresh_latest(sample, k)
    write_report(sample, k)


# ------------------------------------------------------------------------------------- the 9 µm approaches
def _ink9um_dir(sample: str, k: int, sheet: archive.Sheet, ap: dict | None = None) -> Path:
    """An approach's reading of iteration k (default A): prediction_forward.png / prediction_reverse.png, ink9um.json —
    written for the model iteration k made (A as stored in iteration 0, the fine-tuned approach in iteration k)."""
    return outputs_dir(sample, k, sheet) / (ap["model"] if ap else config.section("ink9um")["model"])


def _views_dir(sample: str, k: int, sheet: archive.Sheet) -> Path:
    """The 9 µm models' maps of iteration k, one float16 map per view and direction (approaches.py): ink9um.npz, and
    in iteration 0 the references' <id>.npz."""
    return outputs_dir(sample, k, sheet) / "ink9um_views"


def _ink9um_latest(sample: str, k: int, sheet: archive.Sheet, ap: dict | None = None) -> int | None:
    """The newest iteration <= k with a reading of approach `ap` (default A) on this sheet."""
    return next((j for j in range(k, -1, -1) if (_ink9um_dir(sample, j, sheet, ap) / "ink9um.json").exists()), None)


def _maps_latest(sample: str, k: int, sheet: archive.Sheet, ap: dict) -> int | None:
    """The newest iteration <= k holding approach `ap`'s maps for this sheet (ink9um_views/<id>.npz)."""
    return next((j for j in range(k, -1, -1) if (_views_dir(sample, j, sheet) / f"{ap['id']}.npz").exists()), None)


def _ink9um_predict_all(sample: str, k: int, checkpoint: Path | None = None, references: bool = False,
                        ap: dict | None = None, sheets: list[str] | None = None, forward_only: bool = False) -> None:
    """The model of iteration k — approach `ap` (default A) as stored, or its fine-tune `checkpoint` — on every sheet,
    read with its views, and with `references` the other approaches as stored (iteration 0): whole sheets, maps into
    history/iter_k/_sheets/<sheet>/ink9um_views/<id>.npz, its reading into history/iter_k/_sheets/<sheet>/<model>/.
    `forward_only`: the views in the forward depth order only (no depth-reversed decoy: that sheet gets no cut)."""
    from ink_iter import approaches

    ap = ap or approaches.main()
    st = load_state(sample)
    sc = archive.load(sample)
    ck = Path(checkpoint) if checkpoint else approaches.stored_checkpoint(ap)
    names = set(sheets or [])
    sheets = [e.sheet for e in entries(st, sc) if not (e.split == "training" and e.masked)
              and (not names or e.sheet.short in names or e.sheet.name in names)]
    if names and len(sheets) != len(names):
        raise SystemExit(f"--read-sheets: {sorted(names)}; found {[s.short for s in sheets]} in the split")
    renders = []
    for sheet in sheets:
        rec = load_render(sample, sheet)
        renders.append({"id": sheet.short, "dir": str(rec["dir"]), "surface_layer": int(rec["surface_layer"]),
                        "out": str(_views_dir(sample, k, sheet))})
    specs = [approaches.spec(ap, Path(checkpoint) if checkpoint else None)]          # None: the approach as stored
    if references:
        specs += [x for x in approaches.reference_specs() if x["id"] != ap["id"]]
    if forward_only:                                     # every model of the job: no depth-reversed reading
        specs = [{**x, "directions": ["f"]} for x in specs]
    approaches.run_maps(renders, specs, paths.runs(sample, "jobs", f"iter_{k:02d}_ink9um_infer.json"))
    if references:                                       # E and any other approach made from the others' maps
        for cap in approaches.combined():
            for sheet in sheets:
                approaches.write_combined(_views_dir(sample, k, sheet), cap)
    for sheet in sheets:
        od = _ink9um_dir(sample, k, sheet, ap)
        info = approaches.write_ink9um_pngs(_views_dir(sample, k, sheet) / f"{ap['id']}.npz", od,
                                            _valid(sample, sheet), ap["views"])
        (od / "ink9um.json").write_text(json.dumps({
            "iteration": k, "approach": ap["label"], "model": ap["model"], "checkpoint": str(ck), **info,
            "forward": "the mean probability over the views, layers as rendered (papyrus body at low indices); "
                       "reverse: the opposite depth order"}, indent=1), encoding="utf-8")


def _write_combined(sample: str, k: int) -> None:
    """In iteration k >= 1, every combined approach (E) whose members include one fine-tuned in k, made again from each
    member's newest maps up to k (the fine-tuned ones of k, the others as last made) into iteration k's maps."""
    from ink_iter import approaches

    st = load_state(sample)
    sc = archive.load(sample)
    tuned = set(fine_tuned(st, k))
    for cap in approaches.combined():
        members = [approaches.approach(m) for m in cap["combine"]]
        if not tuned & {m["label"] for m in members}:
            continue
        for e in entries(st, sc):
            if e.split == "training" and e.masked:
                continue
            files = {}
            for m in members:
                j = _maps_latest(sample, k, e.sheet, m)
                if j is None:
                    break
                files[m["id"]] = _views_dir(sample, j, e.sheet) / f"{m['id']}.npz"
            else:
                vd = _views_dir(sample, k, e.sheet)
                if vd.exists():                              # a sheet iteration k did not read (--read-sheets) keeps
                    approaches.write_combined(vd, cap, files)   # its earlier E


def ink9um(sample: str) -> None:
    """Iteration 0's 9 µm approaches on every sheet (pipeline A and the references; maps already there are kept),
    then the iteration's folders (`predict` of iteration 0 does the same)."""
    _ink9um_predict_all(sample, 0, references=True)
    compose(sample, 0)
    st = load_state(sample)
    if st["iteration"] == 0 and st.get("predicted") == 0:
        refresh_latest(sample, 0)
    write_report(sample, 0)


def _compare(sample: str, k: int, e: Entry, pitch_um: float, hd: Path) -> None:
    """The approaches of iteration k beside their rules, a grid of rows (approaches.py): per approach (A, then the
    references B, C, D and E of config `references`) its map | its rules on the CT surface, in history (<short>__compare.jpg,
    at config compare.scale; refresh_latest copies it into latest/), the numbers into <short>__approaches.json. A is
    iteration k's (or its newest before k); the references are iteration 0's, never fine-tuned."""
    from ink_iter import approaches

    s = e.sheet
    apm = model_approach(load_state(sample), k)                     # the model this iteration's images show
    j = _ink9um_latest(sample, k, s, apm)
    if j is None:
        return
    npzs, its = {}, {}
    for ap in approaches.approach_list():                          # each approach's newest maps up to k
        jj = _maps_latest(sample, k, s, ap)
        if jj is not None:
            npzs[ap["id"]], its[ap["id"]] = _views_dir(sample, jj, s) / f"{ap['id']}.npz", jj
    if apm["id"] not in npzs:
        return
    valid = _valid(sample, s)
    maps, stats = approaches.sheet_maps(npzs, valid, apm["id"])
    a = images.load_gray(_ink9um_dir(sample, j, s, apm) / "prediction_forward.png")[valid].astype(np.float32) / 255
    if e.split == "validation" or not e.masked:
        images.save_gray(_ink9um_dir(sample, j, s, apm) / "a_cut.png", stats["a_cut_mask"].astype(np.uint8) * 255)
    blank = _blank(sample, s) if e.masked else None
    ct = _view(e, images.load_gray(paths.data("renders", sample, s.name, "ct_surface.png")), blank)
    c = config.section("compare")
    own = _sheet(sample, s)                                         # the rules read the sheet's own surface
    panels, per, greens, reds = [], {}, [], []
    for ap in approaches.approach_list():
        key = ap["id"]
        if key not in maps:
            continue
        f, it = npzs[key], its[key]
        tiers, cert = approaches.certain_tiers(f, own, pitch_um, ap["views"], ap["certain"], ap["label"])
        greens.append(tiers == 2)
        reds.append(tiers == 3)
        p = approaches.a_forward(f, ap["views"])[valid]
        if ap.get("combine") and it:                                 # E made again from fine-tuned members
            parts = []
            for mem in map(approaches.approach, ap["combine"]):       # each member's maps it was made from
                jm = _maps_latest(sample, it, s, mem) or 0
                parts.append(f"{mem['label']} ({f'iteration {jm}' if jm else 'as stored'})")
            head = f"{ap['label']}: mean of {', '.join(parts)}, iteration {it}"
        else:
            head = f"{ap['title']}, iteration {it}" + (" (fine-tuned)" if it else "")
        panels.append((head,
                       _view(e, approaches.display(maps[key], valid), blank)))
        panels.append((approaches.certain_title(cert, ap["label"]), approaches.certain_panel(ct, _view(e, tiers, blank))))
        per[ap["label"]] = {"id": key, "iteration": it, "views": ap["views"], "certain": cert,
                            "rules_own": ap["own_rules"], "cut": stats["cuts"].get(key),
                            "mean_prob": float(p.mean()) if p.size else None,
                            "share_above_0.5": float((p > 0.5).mean()) if p.size else None}
    drawable = list(range(0, len(panels), 2))                       # the approaches' map panels (grid-marks reads them)
    sums = None
    if c.get("tier_sum_panel", True) and len(greens) >= 2:          # F: their green and red added up, one panel, not
        g, r, sums = approaches.tier_counts(greens, reds, pitch_um, list(per))   # drawn on
        panels.append((approaches.tier_counts_title(sums),
                       approaches.tier_counts_panel(ct, _view(e, g, blank), _view(e, r, blank), len(greens))))
    img = approaches.compare_image(panels, pitch_um, hd / f"{s.short}__compare.jpg", cols=int(c["columns"]))
    rec = {"iteration": k, "model": apm["label"], "ink9um_iteration": j, "panels": [p[0] for p in panels],
           "image": img,
           "drawable_panels": drawable, "tier_sums": sums,
           "a": {"mean_prob": float(a.mean()) if a.size else None,
                 "share_above_0.5": float((a > 0.5).mean()) if a.size else None},
           "display": "each map's within-sheet rank: black up to quantile "
                      f"{c['display_low_quantile']}, white from {c['display_high_quantile']}, power "
                      f"{c['display_gamma']} between",
           "a_cut": stats["a_cut"], "top1pct_overlap": stats["top1pct_overlap"], "approaches": per,
           "certain": per.get(apm["label"], {}).get("certain", {})}
    (hd / f"{s.short}__approaches.json").write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")


# ---------------------------------------------------------------------------------------------- compose
def _view(e: Entry, a: np.ndarray, blank: np.ndarray | None) -> np.ndarray:
    """A whole-sheet image as the entry shows it: cropped to a held-out region, or with it blacked out."""
    if e.rows:
        return a[e.rows[0]:e.rows[1]]
    if e.masked and blank is not None:
        a = a.copy()
        a[blank] = 0
    return a


def compose(sample: str, k: int) -> None:
    """history/iter_k/{training,validation}/<sheet>/ from the whole-sheet outputs in history/iter_k/_sheets/: per
    sheet A's newest map (the iteration's own, or the newest before it) as every image outside the grid shows it
    (a_display), a JPEG preview (CT | A | overlay), the grid of the approaches and their numbers. The CT views and the overlay are written only into latest/ (refresh_latest)."""
    st = load_state(sample)
    sc = archive.load(sample)
    keep = {(e.split, e.sheet.name) for e in entries(st, sc)}
    kept = {n for n, ks in (st.get("history_only") or {}).items() if k in ks}   # a replaced sheet kept as this
    for split in ("training", "validation"):                                     # iteration's record (state
        d = history_dir(sample, k, split)                                        # history_only): left as it is
        if not d.exists():
            continue
        for sd in d.iterdir():
            if not sd.is_dir() or sd.name in kept:
                continue
            for p in sd.iterdir():
                if "__labels" in p.name:                           # the drawing and labels of a finished iteration
                    continue
                shutil.rmtree(p) if p.is_dir() else p.unlink()
            if (split, sd.name) not in keep and not any(sd.iterdir()):
                sd.rmdir()
    apm = model_approach(st, k)
    read = set((st["models"].get(str(k)) or {}).get("read_sheets") or []) if k else set()
    for e in entries(st, sc):
        s = e.sheet
        if read and s.short not in read and s.name not in read:     # not read in iteration k: no images of it here
            shutil.rmtree(history_dir(sample, k, e.split, s), ignore_errors=True)
            continue
        j = _ink9um_latest(sample, k, s, apm)
        if j is None:
            continue
        rd = paths.data("renders", sample, s.name)
        blank = _blank(sample, s) if e.masked else None
        valid = _view(e, _valid(sample, s), blank)
        od = _ink9um_dir(sample, j, s, apm)
        nat = _view(e, images.load_gray(od / "prediction_forward.png"), blank)
        disp = a_display(nat, valid)
        info = {"iteration": j, "sheet": s.name, "model": f"{apm['label']} ({apm['model']})",
                "checkpoint": json.loads((od / "ink9um.json").read_text()).get("checkpoint"), "display": A_DISPLAY}
        title = f"{apm['label']}, iteration {j}"
        ct = _view(e, images.load_gray(rd / "ct_surface.png"), blank)
        ov = images.overlay(ct, disp, valid)
        hd = history_dir(sample, k, e.split, s)
        hd.mkdir(parents=True, exist_ok=True)
        images.save_gray(hd / f"{s.short}__prediction.png", disp)
        where = "" if not (e.rows or e.masked) else (" (held-out rows)" if e.rows else " (held-out region blacked out)")
        images.preview([(f"CT surface{where}", ct), (title, disp), ("overlay", ov)],
                       sc.pitch_um, hd / f"{s.short}__preview.jpg")
        p = nat[valid].astype(np.float32) / 255
        info_e = {**info, "split": e.split, "rows": list(e.rows) if e.rows else None, "masked": e.masked,
                  "mean_prob": float(p.mean()) if p.size else None,
                  "share_above_0.5": float((p > 0.5).mean()) if p.size else None}
        (hd / f"{s.short}__prediction.json").write_text(json.dumps(info_e, indent=1, default=float), encoding="utf-8")
        _compare(sample, k, e, sc.pitch_um, hd)
        from ink_iter import tta                                    # the optional second grid, where its maps exist
        tta.grid(sample, k, e, sc.pitch_um, hd)


def redraw(sample: str) -> None:
    """Every iteration's images again from the maps it keeps (history/iter_NN/_sheets/, on the GPU machine), with
    the current code: the combined approaches' maps (E) again from their members' (iteration 0: as stored; later: each
    member's newest), history/ per iteration (its labels untouched), its report, then latest/ (the drawings keep their
    marks, on the newest model's map)."""
    from ink_iter import approaches

    st = load_state(sample)
    sc = archive.load(sample)
    for k in range(st["iteration"] + 1):
        if k == 0:
            for cap in approaches.combined():
                for e in entries(st, sc):
                    if not (e.split == "training" and e.masked):
                        approaches.write_combined(_views_dir(sample, 0, e.sheet), cap)
        else:
            _write_combined(sample, k)
        compose(sample, k)
        write_report(sample, k)
    refresh_latest(sample, st["iteration"])
    log(f"{sample}: iterations 0-{st['iteration']} redrawn")


# ----------------------------------------------------------------------------------------------- latest
def _clean_latest(d: Path, sheet: archive.Sheet) -> None:
    """Remove the previous iteration's files from a latest/ sheet folder; the drawing stays."""
    if not d.exists():
        return
    for p in d.iterdir():
        if p.name == f"{sheet.short}__draw.png":
            continue
        shutil.rmtree(p) if p.is_dir() else p.unlink()


def refresh_latest(sample: str, k: int) -> None:
    st = load_state(sample)
    sc = archive.load(sample)
    cl = config.section("labels")
    for split in ("training", "validation"):                    # sheets no longer in a split leave its folder
        d = latest_dir(sample, split)
        keep = {e.sheet.name for e in entries(st, sc) if e.split == split}
        if d.exists():
            for sd in d.iterdir():
                if sd.name not in keep and not any(sd.glob("*__draw.png")):
                    shutil.rmtree(sd)
    for e in entries(st, sc):
        s = e.sheet
        ld = latest_dir(sample, e.split, s)
        j = next((j for j in range(k, -1, -1)                     # the newest iteration that read this sheet
                  if (history_dir(sample, j, e.split, s) / f"{s.short}__prediction.png").exists()), None)
        if j is None:
            log(f"{s.short}: no map of A yet (`ink-iter ink9um {sample}` or `predict`): latest/ keeps its images")
            continue
        hd = history_dir(sample, j, e.split, s)
        _clean_latest(ld, s)
        ld.mkdir(parents=True, exist_ok=True)
        for p in hd.glob(f"{s.short}__*"):
            if p.is_file() and not p.name.startswith(f"{s.short}__labels"):
                shutil.copy2(p, ld / p.name)
        # the full-resolution views, latest/ only (JPEG: for looking; the same bytes every iteration)
        rd = paths.data("renders", sample, s.name)
        mb = _blank(sample, s) if e.masked else None
        valid = _view(e, _valid(sample, s), mb)
        pred = images.load_gray(hd / f"{s.short}__prediction.png")
        for v in VIEWS:
            images.save_gray(ld / f"{s.short}__{v}.jpg", _view(e, images.load_gray(rd / f"{v}.png"), mb))
        images.save_gray(ld / f"{s.short}__overlay.jpg",
                         images.overlay(_view(e, images.load_gray(rd / "ct_surface.png"), mb), pred, valid))
        if s.render is not None:                                 # the extraction's own picture of the sheet
            shutil.copy2(s.render, ld / f"{s.short}__render.jpg")
        used = history_dir(sample, k) / "labels" / s.name / f"{s.short}__labels_used.png"
        if e.split == "training" and used.exists():              # what trained this iteration's models, one image
            shutil.copy2(used, ld / used.name)
        if e.split == "validation":
            _progress(sample, e, ld)
        elif config.section("compare").get("draw_image", True) or draw_path(sample, s).exists():
            dp = draw_path(sample, s)                            # without draw_image: drawn first by grid-marks
            disp = pred
            blank = _blank(sample, s)
            if blank is not None:
                disp = disp.copy()
                disp[blank] = 0                                  # nothing can be labelled in the guard zone
            m = labels.Marks.empty(disp.shape)
            if dp.exists():
                bad = labels.unrecognised_px(dp, disp.shape, cl)
                m = labels.read_marks(dp, disp.shape, cl)
                if m.any() or bad:
                    bk = paths.iterations(sample, "drawing_backups", s.name)
                    bk.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dp, bk / f"{s.short}__draw_{time.strftime('%Y%m%d_%H%M%S')}_before_iter{k:02d}.png")
                if bad >= cl["warn_unrecognised_px"]:
                    log(f"warning: {dp.name} holds {bad} coloured pixels that are not green, orange, red or blue: they are not "
                        f"labels (see docs/METHOD.md); the drawing is kept in drawing_backups/")
            images.save_rgb(dp, labels.paint(disp, m))
    _summary(sample, k)


def _progress(sample: str, e: Entry, ld: Path) -> None:
    """The held-out map of every iteration's model so far, side by side, on one scale (a_display)."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    st = load_state(sample)

    from ink_iter import approaches

    tiles = []
    labs = [ap["label"] for ap in approaches.approach_list() if not ap.get("combine")]
    every = [lab for lab in labs if any(lab in fine_tuned(st, k) for k in range(1, st["iteration"] + 1))]
    for k in range(0, st["iteration"] + 1):                # iteration 0: every approach fine-tuned since, as stored
        for lab in (every or [approaches.main()["label"]]) if k == 0 else fine_tuned(st, k):
            ap = approaches.approach(lab)
            f = _ink9um_dir(sample, k, e.sheet, ap) / "prediction_forward.png"
            npz = _views_dir(sample, k, e.sheet) / f"{ap['id']}.npz"
            if f.exists():
                a = images.load_gray(f)
            elif npz.exists():                              # a reference in iteration 0: its maps, no reading image
                a = (np.clip(approaches.a_forward(npz, ap["views"]), 0, 1) * 255 + 0.5).astype(np.uint8)
            else:
                continue
            a = _view(e, a, None)
            tiles.append(images.titled(Image.fromarray(a_display(a, np.ones(a.shape, bool))),
                                       f"{ap['label']}, iteration {k}", 900))
    if tiles:
        images.montage(tiles, cols=len(tiles)).save(ld / f"{e.sheet.short}__progress.jpg", quality=90)


def _label_totals(sample: str, sc: archive.Scroll) -> dict:
    cl = config.section("labels")
    tot = {"partial_px": 0, "letter_px": 0, "no_ink_px": 0, "likely_px": 0, "sheets": 0}
    for s in sc.sheets:
        dp = draw_path(sample, s)
        if dp.exists():
            m = labels.read_marks(dp, images.load_gray(dp).shape, cl)
            tot["partial_px"] += int(m.partial.sum())
            tot["letter_px"] += int(m.letter.sum())
            tot["no_ink_px"] += int(m.no_ink.sum())
            tot["likely_px"] += int(m.likely.sum())
            tot["sheets"] += int(m.any())
    return tot


def _split_rows(st: dict, sc: archive.Scroll) -> list[str]:
    out = []
    for e in entries(st, sc):
        s = e.sheet
        if e.split == "validation":
            what = f"rows {e.rows[0]}:{e.rows[1]} ({st['holdout_mm2']:.0f} mm²)" if e.rows else f"{s.area_mm2:.0f} mm²"
            out.append(f"| validation | {s.short} | {what} | – | `validation/{s.name}/` |")
        else:
            g = st["guard"].get(s.name, {})
            left = g.get("labelable_mm2", max(0.0, s.area_mm2 - g.get("blank_mm2", 0.0)))
            what = "rest of the sheet" if e.masked else f"{s.area_mm2:.0f} mm²"
            guard_txt = f"{g.get('blank_mm2', 0)} mm² blanked, " if g.get("blank_mm2") else ""
            out.append(f"| training | {s.short} | {what} | {guard_txt}{left:.0f} mm² labelable | `training/{s.name}/` |")
    return out


def _summary(sample: str, k: int) -> None:
    st = load_state(sample)
    sc = archive.load(sample)
    d = made(st, k)
    what = ("every model as stored" if k == 0 else
            f"{d['model']} fine-tuned {d['steps']} steps"
            f"{': ' if ',' in d['model'] else ' from '}{d['weights']}; drawings: {d['drawings']}; automatic "
            f"labels: {d['automatic']}; the other approaches as last made")
    lines = [f"# {sample} — iteration {k} (latest)", "", f"Models: {what}. Every iteration: `history/LINEAGE.md`.",
             f"Written: {_now()}", "",
             "| split | sheet | part | labelable | folder |", "|---|---|---|---|---|", *_split_rows(st, sc), "",
             "Draw labels on the map panels (left column) of `training/<sheet>/<short>__compare.jpg` and run "
             f"`ink-iter grid-marks {sample}`, which paints them into `training/<sheet>/<short>__draw.png` (or draw "
             "there directly once it exists): green = certain ink, orange = very likely ink, red = no ink, blue = a whole "
             "letter (docs/METHOD.md). The held-out sheet in `validation/` is never labelled.",
             f"Then: `ink-iter labels {sample}` (check what training will use) and `ink-iter next {sample}`."]
    latest_dir(sample).mkdir(parents=True, exist_ok=True)
    (latest_dir(sample) / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------- labels
def base_labels(sample: str, j: int, sheet: archive.Sheet) -> tuple[np.ndarray, np.ndarray] | None:
    """The labels iteration j trained on, on one sheet: (ink, no ink) from its history/<folder>/labels/<sheet>/
    <short>__labels_used.png (ink green, no ink red: labels.training_view; the labels as compiled, before any ink-share
    cap); None when that sheet had none."""
    p = history_dir(sample, j) / "labels" / sheet.name / f"{sheet.short}__labels_used.png"
    if not p.exists():
        return None
    rgb = images.load_rgb(p)
    return (rgb == images.GREEN).all(-1), (rgb == images.RED).all(-1)


def kept_labels(sample: str, st: dict, sc: archive.Scroll, iterations, write=None,
                priority: dict | None = None) -> dict:
    """`next --labels-of K1,K2`: every training sheet's labels exactly as the newest of these iterations that labelled
    it trained on them: its main fine-tune's runs/<tag>/labels/<sheet>/ink.png and supervision.png (the drawn pixels
    at the drawn weight there), nothing compiled again -> {sheet name: (ink, supervision, stats)} like compile_all.
    priority: filled with ink9um_finetune.DRAWN on the drawn pixels (the drawn weight again in the fine-tune). write:
    sheet -> the folder the new iteration keeps its labels in (the source iteration's labels files copied)."""
    from ink_iter.ink9um_finetune import DRAWN, SUPERVISION_UNIT

    out = {}
    for e in training_entries(st, sc):
        s = e.sheet
        for j in sorted({int(x) for x in iterations}, reverse=True):
            m = st["models"].get(str(j)) or {}
            run = (m.get("ink9um") or {}).get("run")
            d = Path(run) / "labels" / s.name if run else None
            if d is None or not (d / "supervision.png").exists():
                continue
            sv = images.load_gray(d / "supervision.png")
            ink = (images.load_gray(d / "ink.png") > 0) & (sv > 0)
            if priority is not None:
                pr = np.zeros(sv.shape, np.float32)
                pr[sv > SUPERVISION_UNIT] = DRAWN
                priority[s.name] = pr
            src = history_dir(sample, j) / "labels" / s.name
            js = src / f"{s.short}__labels.json"
            stats = {**(json.loads(js.read_text(encoding="utf-8")) if js.exists() else {}), "from_iteration": j}
            if write is not None:
                w = write(s)
                w.mkdir(parents=True, exist_ok=True)
                for f in src.glob(f"{s.short}__labels*"):
                    shutil.copy2(f, w / f.name)
            out[s.name] = (ink.astype(np.uint8), (sv > 0).astype(np.uint8), stats)
            break
    if not out:
        raise SystemExit(f"--labels-of {list(iterations)}: none of these iterations kept labels")
    return out


def compile_all(sample: str, st: dict, sc: archive.Scroll, write=None, auto: str | None = None,
                ink_level: float | None = None, drawings: bool = True, auto_from: int | None = None,
                priority: dict | None = None, models=None, tier: str | None = None,
                band: float | None = None, auto_sheets=None, base: int | None = None, no_ink: dict | None = None,
                tta: dict | None = None) -> dict:
    """Every training sheet's labels (labels.py) -> {sheet name: (ink, supervision, stats)}: its drawing
    (latest/training/<sheet>/<short>__draw.png) and the automatic labels `auto` (config labels.auto: no-ink | ink | all
    | none) from the rules of the approaches `models` (auto_models; automatic ink at each one's own green threshold,
    or `ink_level` for all) as iteration `auto_from` left them (config labels.auto_from: latest = the current
    iteration); drawings=False: the automatic labels alone. Only the
    training sheets: the held-out sheet is never labelled. write: sheet -> the folder that keeps the drawing and what
    training makes of it (the new iteration's labels/, an experiment); None: <short>__labels_check.png into latest/.
    priority: filled with {sheet name: the priority map} for the fine-tune (ink9um_finetune): ink9um_finetune.DRAWN on
    every pixel you drew — green, blue, red, a whole letter's box — (your ink never leaves the loss in the ink-share
    cap, and your marks carry the drawn weight), the certainty (auto_maps) on automatic ink. band: the band around
    your green strokes kept free of automatic no ink, in mm, for this run (default config labels.partial_band_mm).
    auto_sheets: the automatic labels only on these training sheets (short or full names; the others: their drawings
    alone); None = every training sheet. base (--base-labels): the labels iteration `base` trained on (base_labels)
    stay underneath, and the drawings and automatic labels are added to them (labels.add_base). no_ink (no_ink_source:
    {"from": iteration, "models": [...], "level": threshold or None}): the automatic no ink's pool from these instead
    of the automatic ink's (--no-ink-from / --no-ink-models / --no-ink-level; e.g. 2026-10-22: F's green of
    the latest iteration + the red of A-D as stored at 0.29): their red, less what one of them calls green there, as
    auto_maps makes it; what you drew wins over the automatic labels (labels.compile_labels)."""
    from ink_iter.ink9um_finetune import DRAWN

    if tta:                                                  # the automatic labels from the TTA readings instead
        return _compile_tta(sample, st, sc, write, drawings, priority, band, tta,
                            only=auto_sheet_names(st, sc, auto_sheets))
    cl = config.section("labels")
    if band is not None:                                     # this run's band around your green strokes
        cl["partial_band_mm"] = float(band)
    auto = auto or cl["auto"]
    if auto not in AUTO:
        raise ValueError(f"auto must be one of {AUTO}")
    level = ink_level if ink_level is not None else cl.get("auto_ink_level")
    models = auto_models(models)
    ja = iteration_arg(st, auto_from if auto_from is not None else cl.get("auto_from", "latest"), "--auto-from")
    only = auto_sheet_names(st, sc, auto_sheets)
    out = {}
    for i, e in enumerate(training_entries(st, sc)):
        s = e.sheet
        dp = draw_path(sample, s)
        valid = _valid(sample, s)
        m = labels.read_marks(dp, valid.shape, cl) if draws(drawings, s) and dp.exists() else labels.Marks.empty(valid.shape)
        sheet_auto = auto if only is None or s.name in only else "none"      # --auto-sheets: drawings alone elsewhere
        maps = auto_maps(sample, s, st["pitch_um"], ja, models, level, tier) if sheet_auto != "none" else None
        if sheet_auto != "none" and maps is None:
            raise SystemExit(f"{s.short}: the automatic labels (--auto {auto}) need the maps of {', '.join(models)} up to "
                             f"iteration {ja}, which are on the GPU machine (history/*/_sheets/): run this there, or use "
                             f"--auto none")
        auto_ink = maps[0] if sheet_auto in ("ink", "all") else None
        pool = maps[2] if maps is not None else None
        if no_ink and sheet_auto in ("no-ink", "all"):        # the no-ink pool from its own source
            nm = auto_maps(sample, s, st["pitch_um"], no_ink["from"], no_ink["models"], None, tier, no_ink.get("level"))
            if nm is None:
                raise SystemExit(f"{s.short}: the automatic no ink needs the maps of {', '.join(no_ink['models'])} up "
                                 f"to iteration {no_ink['from']}, which are not on this machine")
            pool = nm[2]
        bl = base_labels(sample, base, s) if base is not None else None
        if not m.any() and (auto_ink is None or not auto_ink.any()) and bl is None:
            continue
        blank = _blank(sample, s)
        lab, sup, stats = labels.compile_labels(m, valid, blank if blank is not None else np.zeros_like(valid),
                                                st["pitch_um"], cl, auto_ink=auto_ink,
                                                no_ink_pool=pool if sheet_auto in ("no-ink", "all") else None,
                                                seed=i)
        if bl is not None:                                   # iteration `base`'s labels underneath
            lab, sup, stats = labels.add_base(lab, sup, stats, *bl, st["pitch_um"])
            stats["base_labels"] = base
        if priority is not None:
            pr = np.zeros(valid.shape, np.float32)
            if auto_ink is not None:
                pr[auto_ink] = maps[1][auto_ink]
            pr[m.ink | m.no_ink | labels.letter_boxes(m.letter, cl["letter_gap_mm"] * 1000 / st["pitch_um"])] = DRAWN
            priority[s.name] = pr
        stats["auto"] = sheet_auto
        stats["drawings"] = drawings
        stats["partial_band_mm"] = float(cl["partial_band_mm"])
        if sheet_auto != "none":
            stats["auto_from_iteration"] = ja
            stats["auto_models"] = models
            stats["auto_ink_tier"] = tier or cl.get("auto_ink_tier") or "green"
            if no_ink and sheet_auto in ("no-ink", "all"):
                stats["no_ink_source"] = no_ink
                stats["no_ink_pool_mm2"] = round(float((pool & valid).sum()) * (st["pitch_um"] / 1000) ** 2, 3)
        if auto_ink is not None and level is not None:
            stats["auto_ink_level"] = float(level)
        if stats["ink_mm2"] and not stats["no_ink_mm2"]:
            log(f"warning: {s.short} has ink labels but no no-ink labels: the fine-tune will drift towards ink everywhere "
                f"(paint red, or use --auto no-ink / all)")
        view = labels.training_view(images.load_gray(paths.data("renders", sample, s.name, "ct_surface.png")), lab, sup)
        if write is not None:
            d = write(s)
            d.mkdir(parents=True, exist_ok=True)
            if m.any():
                shutil.copy2(dp, d / f"{s.short}__labels_drawn.png")
            images.save_rgb(d / f"{s.short}__labels_used.png", view)
            (d / f"{s.short}__labels.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
        else:
            images.save_rgb(latest_dir(sample, "training", s) / f"{s.short}__labels_check.png", view)
        out[s.name] = (lab, sup, stats)
    return out


def tta_settings(tta) -> dict | None:
    """The TTA automatic labels' settings (`--tta-labels`): config tta.labels with these overrides (None = not used)."""
    if not tta:
        return None
    base = dict(config.section("tta").get("labels") or {})
    return {**base, **{k: v for k, v in (tta if isinstance(tta, dict) else {}).items() if v is not None}}


def draws(drawings, sheet) -> bool:
    """Whether a sheet's drawing trains: `drawings` True (every sheet's), False (none) or a list of sheet names (short or
    full: `--drawing-sheets`)."""
    if isinstance(drawings, (list, tuple, set)):
        return sheet.short in drawings or sheet.name in drawings
    return bool(drawings)


def _compile_tta(sample: str, st: dict, sc: archive.Scroll, write, drawings: bool, priority: dict | None,
                 band: float | None, tta: dict, marks: dict | None = None, only: set[str] | None = None,
                 no_auto_ink: set[str] | None = None) -> dict:
    """compile_all with the automatic labels from the TTA readings (tta.label_pools; docs/METHOD.md §6.2): ink where
    at least tta["ink_views"] views agree; no ink from the pixels at least tta["red_panels"] panels mark red (only
    where the whole ± labels.auto_edge_margin_mm square is the sheet's own surface: away from its edge, its holes and
    the cells filled over holes), chosen in two passes so that the no ink is about labels.no_ink_ratio (3) x the
    ink, your drawn marks counted on both sides (your red counts wherever you drew it):
      1. each sheet: its own pool, up to ratio x (its drawn + automatic ink) - its drawn no ink (red, letter boxes);
      2. with tta["borrow"]: whatever all sheets still lack for ratio x the total ink, from the sheets with pool to
         spare, in proportion to what each has spare.
    The held-out sheet is never labelled."""
    from ink_iter import tta as T
    from ink_iter.ink9um_finetune import DRAWN

    cl = config.section("labels")
    if band is not None:
        cl["partial_band_mm"] = float(band)
    pitch = float(st["pitch_um"])
    px, mm_px = (pitch / 1000) ** 2, 1000 / pitch
    ratio = float(tta.get("ratio") or cl["no_ink_ratio"])
    rows = []
    for i, e in enumerate(training_entries(st, sc)):
        s = e.sheet
        valid = _valid(sample, s)
        dp = draw_path(sample, s)
        if marks and s.name in marks:                        # an experiment's drawing instead of the sheet's own
            m = marks[s.name]
        else:
            m = labels.read_marks(dp, valid.shape, cl) if draws(drawings, s) and dp.exists() else labels.Marks.empty(valid.shape)
        if only is not None and s.name not in only:           # --auto-sheets: its drawings alone (none: not trained)
            z = np.zeros(valid.shape, bool)
            ink_auto, cert, pool = z, np.zeros(valid.shape, np.float32), z
        else:
            pools = T.label_pools(sample, int(tta["from"]), s, pitch, int(tta["ink_views"]), int(tta["red_panels"]))
            if pools is None:
                raise SystemExit(f"{s.short}: no TTA maps of iteration {tta['from']}: `ink-iter tta {sample} "
                                 f"--iteration {tta['from']}` first")
            ink_auto, cert, pool = pools
            if no_auto_ink and s.name in no_auto_ink:          # its TTA ink left out, its TTA no ink kept
                ink_auto = np.zeros_like(ink_auto)
        blank = _blank(sample, s)
        blank = blank if blank is not None else np.zeros_like(valid)
        lab, sup, _ = labels.compile_labels(m, valid, blank, pitch, cl, auto_ink=ink_auto)   # pass 1: no auto no ink
        inkm = lab > 0
        ink_px, noink_px = int(inkm.sum()), int(((sup > 0) & ~inkm).sum())
        usable = valid & ~blank & ~m.likely
        ok = pool & usable & ~inkm & ~labels._within(m.partial, cl["partial_band_mm"] * mm_px)
        need = max(0, int(round(ratio * ink_px)) - noink_px)
        own = labels.auto_no_ink(pool, inkm, m.partial, usable, pitch, cl, seed=i, target=need) if need else None
        rows.append({"e": e, "m": m, "valid": valid, "blank": blank, "ink_auto": ink_auto, "cert": cert, "pool": pool,
                     "seed": i, "inkm": inkm, "usable": usable, "ink_px": ink_px, "noink_px": noink_px, "need": need,
                     "own": int(own.sum()) if own is not None else 0, "avail": int(ok.sum())})
    total_ink = sum(r["ink_px"] for r in rows)
    short = max(0, int(round(ratio * total_ink)) - sum(r["noink_px"] + r["own"] for r in rows))
    spare = [max(0, r["avail"] - r["own"]) for r in rows]
    give = [0] * len(rows)
    if tta.get("borrow", True) and short and sum(spare):
        give = [min(sp, int(round(short * sp / sum(spare)))) for sp in spare]
    out = {}
    for r, g in zip(rows, give):
        e, m, valid = r["e"], r["m"], r["valid"]
        s = e.sheet
        target = r["own"] + g
        neg = (labels.auto_no_ink(r["pool"], r["inkm"], m.partial, r["usable"], pitch, cl, seed=r["seed"], target=target)
               if target else np.zeros_like(valid))
        if not m.any() and not r["ink_auto"].any() and not neg.any():
            continue
        lab, sup, stats = labels.compile_labels(m, valid, r["blank"], pitch, cl, auto_ink=r["ink_auto"], auto_neg=neg)
        stats.update({"auto": "tta", "drawings": drawings, "partial_band_mm": float(cl["partial_band_mm"]),
                      "tta": {**{k: tta[k] for k in ("from", "ink_views", "red_panels", "borrow") if k in tta},
                              "ratio": ratio},
                      "tta_no_ink_pool_mm2": round(r["avail"] * px, 3),
                      "tta_no_ink_needed_mm2": round(r["need"] * px, 3),
                      "tta_no_ink_own_mm2": round(r["own"] * px, 3),
                      "tta_no_ink_short_mm2": round(max(0, r["need"] - r["own"]) * px, 3),
                      "tta_no_ink_for_others_mm2": round(g * px, 3)})
        if priority is not None:
            pr = np.zeros(valid.shape, np.float32)
            pr[r["ink_auto"]] = r["cert"][r["ink_auto"]]
            pr[m.ink | m.no_ink | labels.letter_boxes(m.letter, cl["letter_gap_mm"] * mm_px)] = DRAWN
            priority[s.name] = pr
        view = labels.training_view(images.load_gray(paths.data("renders", sample, s.name, "ct_surface.png")), lab, sup)
        if write is not None:
            d = write(s)
            d.mkdir(parents=True, exist_ok=True)
            if marks and s.name in marks:
                images.save_rgb(d / f"{s.short}__labels_drawn.png", labels.paint(np.zeros(valid.shape, np.uint8), m))
            elif m.any():
                shutil.copy2(draw_path(sample, s), d / f"{s.short}__labels_drawn.png")
            images.save_rgb(d / f"{s.short}__labels_used.png", view)
            (d / f"{s.short}__labels.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
        else:
            images.save_rgb(latest_dir(sample, "training", s) / f"{s.short}__labels_check.png", view)
        out[s.name] = (lab, sup, stats)
    tot_ink = sum(v[2]["ink_mm2"] for v in out.values())
    tot_neg = sum(v[2]["no_ink_mm2"] for v in out.values())
    log(f"TTA labels: ink {tot_ink:.1f} mm², no ink {tot_neg:.1f} mm² ({tot_neg / max(tot_ink, 1e-9):.2f} x) over "
        f"{len(out)} training sheets; still short after each sheet's own pool {short * px:.1f} mm², taken from the "
        f"others {sum(give) * px:.1f} mm²")
    return out


def describe(stats: dict) -> str:
    """One line: what training will use on a sheet."""
    ink = [f"{k} {stats[f'ink_{k}_mm2']}" for k in ("partial", "letter", "auto", "base") if stats.get(f"ink_{k}_mm2")]
    neg = [f"{k.replace('_', ' ')} {stats[f'no_ink_{k}_mm2']}" for k in ("red", "letter_box", "auto", "base")
           if stats.get(f"no_ink_{k}_mm2")]
    return (f"ink {stats['ink_mm2']} mm² ({', '.join(ink) or '–'}), no ink {stats['no_ink_mm2']} mm² "
            f"({', '.join(neg) or '–'}), ignored around partial strokes {stats['ignored_band_mm2']} mm²")


def auto_sheet_names(st: dict, sc: archive.Scroll, auto_sheets) -> set[str] | None:
    """--auto-sheets (a comma list or a list of short or full names) -> the full names of those training sheets;
    None = every training sheet."""
    if not auto_sheets:
        return None
    keys = [x.strip() for x in auto_sheets.split(",")] if isinstance(auto_sheets, str) else list(auto_sheets)
    names = set()
    for key in filter(None, keys):
        try:
            s = sc.sheet(key)
        except KeyError:
            raise SystemExit(f"--auto-sheets {key}: not a sheet of {sc.sample}")
        if s.name not in st["training"]:
            raise SystemExit(f"--auto-sheets {key}: not a training sheet (the held-out sheet is never labelled)")
        names.add(s.name)
    return names


def auto_sheet_shorts(st: dict, sc: archive.Scroll, auto_sheets) -> list[str] | None:
    """The short names of --auto-sheets, in the split's order (for the record and the folder name)."""
    names = auto_sheet_names(st, sc, auto_sheets)
    return None if names is None else [sc.sheet(n).short for n in st["training"] if n in names]


def check_labels(sample: str, auto: str | None = None, ink_level: float | None = None,
                 auto_from: int | None = None, drawings: bool = True, models=None, tier: str | None = None,
                 band: float | None = None, auto_sheets=None, base: int | None = None, no_ink_from=None,
                 no_ink_models=None, no_ink_level: float | None = None, tta: dict | None = None) -> None:
    st = load_state(sample)
    sc = archive.load(sample)
    tta = tta_settings(tta)
    if base is not None:
        iteration_arg(st, base, "--base-labels")
    ja = iteration_arg(st, auto_from if auto_from is not None else config.section("labels").get("auto_from", "latest"),
                       "--auto-from")
    red = no_ink_source(st, no_ink_from, no_ink_models, no_ink_level, ja, models)
    res = compile_all(sample, st, sc, auto=auto, ink_level=ink_level, auto_from=auto_from, drawings=drawings,
                      models=models, tier=tier, band=band, auto_sheets=auto_sheets, base=base, no_ink=red, tta=tta)
    if not res:
        log("no labels: no drawing marks in latest/training/*/<short>__draw.png (and no automatic ink)")
    for name, (_, _, stats) in res.items():
        s = sc.sheet(name)
        log(f"{s.short}: {describe(stats)}"
            + (f"; the no-ink pool {stats['no_ink_pool_mm2']} mm²" if "no_ink_pool_mm2" in stats else "")
            + (f"; TTA no ink: needed {stats['tta_no_ink_needed_mm2']}, own {stats['tta_no_ink_own_mm2']}, short "
               f"{stats['tta_no_ink_short_mm2']}, for other sheets {stats['tta_no_ink_for_others_mm2']} mm² (pool "
               f"{stats['tta_no_ink_pool_mm2']})" if "tta" in stats else "")
            + (f"; marks in the guard zone {stats['marks_in_guard_mm2']} mm²" if stats["marks_in_guard_mm2"] else "")
            + f" -> latest/training/{name}/{s.short}__labels_check.png")


def steps_per(steps, labs: list[str], default: int) -> dict[str, int]:
    """The fine-tune steps of each approach in `labs`: `steps` one number for all (300 or "300"), or per approach
    ("A=300,C=300,B=500" or a dict); an approach not named, or `steps` None, takes `default`
    (config ink9um.finetune_steps)."""
    if steps is None:
        return {lab: default for lab in labs}
    if isinstance(steps, int) or str(steps).strip().isdigit():
        return {lab: int(steps) for lab in labs}
    if isinstance(steps, str):
        steps = dict(x.split("=", 1) for x in steps.split(",") if x.strip())
    per = {str(k).strip().upper(): int(v) for k, v in steps.items()}
    if set(per) - set(labs):
        raise SystemExit(f"--steps names {', '.join(sorted(set(per) - set(labs)))}, which this iteration does not "
                         f"fine-tune ({', '.join(labs)})")
    return {lab: per.get(lab, default) for lab in labs}


def next_iteration(sample: str, steps: int | None = None, auto: str | None = None,
                   ink_level: float | None = None, from_iteration: int | None = None, auto_from: int | None = None,
                   drawings: bool = True, drawn_weight: float | None = None, labelled_by: str = "you",
                   model=None, models=None, tier: str | None = None,
                   band: float | None = None, max_ink_share: float | None = None, auto_sheets=None,
                   base: int | None = None, no_ink_from=None, no_ink_models=None, no_ink_level: float | None = None,
                   batch: int | None = None, save_steps: list[int] | None = None, tta: dict | None = None,
                   read_sheets: list[str] | None = None, forward_only: bool = False,
                   labels_of: list[int] | None = None) -> None:
    """Iteration k + 1: the approaches `model` ("A", "A,C" or a list; default those iteration k fine-tuned, A at
    iteration 0; the first is the iteration's model, shown outside the grid) each fine-tuned on the same labels
    (ink9um_finetune.py; `steps`, default config ink9um.finetune_steps: one number for all, or per approach,
    steps_per), each from its weights of iteration
    `from_iteration` (start_iteration: by default its newest fine-tune, else as stored), on the training sheets' drawings (unless
    drawings=False) and the automatic labels `auto` from the rules of the approaches `models` (auto_models) as iteration
    `auto_from` left them (config labels.auto_from: latest = k) -> every sheet predicted. The labels are kept in the
    new iteration, history/iter_k+1/labels/<sheet>/. `labelled_by`: who drew the marks (LABELLERS; "llm" = the AI
    agent), recorded with the iteration and in its folder name. no_ink_from / no_ink_models / no_ink_level: the
    automatic no ink from its own source (no_ink_source). batch: the windows per step on a small GPU
    (ink9um_finetune.smaller_batch: `steps` stay the recipe's batch's, run as steps x 16 / batch). save_steps: earlier
    steps (in the units of `steps`) to keep a checkpoint at too, recorded in the fine-tune's `checkpoints`."""
    if labelled_by not in LABELLERS:
        raise ValueError(f"labelled_by must be one of {LABELLERS}")
    st = load_state(sample)
    sc = archive.load(sample)
    k = st["iteration"]
    if st.get("predicted") != k:
        raise SystemExit(f"iteration {k} has no predictions yet (an interrupted run?): `ink-iter predict {sample}` "
                         f"finishes it; then draw and run `next`")
    from ink_iter import approaches

    c9, cl = config.section("ink9um"), config.section("labels")
    if isinstance(model, str):
        model = [x.strip().upper() for x in model.split(",") if x.strip()]
    labs = list(dict.fromkeys(model or fine_tuned(st, k) or [approaches.main()["label"]]))   # the first = the model
    aps = [approaches.approach(lab) for lab in labs]
    if any(a.get("arch") and not a.get("finetune") for a in aps):   # another network: needs its fine-tune settings
        raise SystemExit(f"{', '.join(a['label'] for a in aps if a.get('arch') and not a.get('finetune'))}: another "
                         "network (arch) without `finetune` settings in config references")
    if any(a.get("combine") for a in aps):               # E: the mean of other approaches, no model to fine-tune
        raise SystemExit(f"{', '.join(a['label'] for a in aps if a.get('combine'))}: the mean of other approaches; "
                         "it has no model to fine-tune")
    ns = steps_per(steps, labs, int(c9["finetune_steps"]))
    jfs = {ap["label"]: start_iteration(st, ap, from_iteration) for ap in aps}
    inits = {ap["label"]: model_checkpoint(st, jfs[ap["label"]], ap) for ap in aps}
    ap, jf = aps[0], jfs[labs[0]]
    ja = iteration_arg(st, auto_from if auto_from is not None else cl.get("auto_from", "latest"), "--auto-from")
    auto = auto or cl["auto"]
    models = auto_models(models)
    weight = float(drawn_weight if drawn_weight is not None else c9["finetune_drawn_weight"])
    tier = tier or cl.get("auto_ink_tier") or "green"
    only = auto_sheet_shorts(st, sc, auto_sheets) if auto != "none" else None
    if base is not None:
        base = iteration_arg(st, base, "--base-labels")
    red = no_ink_source(st, no_ink_from, no_ink_models, no_ink_level, ja, models) if auto in ("no-ink", "all") else None
    tta = tta_settings(tta)
    folder = folder_name(k + 1, jf, ja if auto != "none" and not tta else None,   # TTA labels: _ttaJJ says where from
                         weight if drawings and _drawn_trained(sample, st, sc) else None, labelled_by,
                         "".join(labs), models, tier if auto in ("ink", "all") else "green",
                         float(band) if band is not None and auto in ("no-ink", "all")
                         and float(band) != float(cl["partial_band_mm"]) else None,
                         ink_level=float(ink_level) if ink_level is not None and auto in ("ink", "all") else None,
                         name_model=other_fine_tunes(st, labs), newest=start_iteration(st, ap, "latest"), base=base,
                         auto=auto, no_ink=red)
    if tta:                                                  # the automatic labels from the TTA readings (_ttaJJvNrM)
        folder = folder.replace("_noauto", "")
        folder += (f"_tta{int(tta['from']):02d}v{int(tta['ink_views'])}r{int(tta['red_panels'])}"
                   + ("" if tta.get("borrow", True) else "_own"))
    if labels_of:                                            # the labels of earlier iterations as they trained
        labels_of = sorted({int(x) for x in labels_of})
        folder = (f"iter_{k + 1:02d}_from_{jf:02d}_{''.join(labs)}_w{weight:g}_labels"
                  + "+".join(f"{j:02d}" for j in labels_of))
    ld = paths.iterations(sample, "history", folder, "labels")
    if ld.exists():
        shutil.rmtree(ld)                                    # an earlier attempt at k + 1 that did not finish
    keep = {}
    if labels_of:
        comp = kept_labels(sample, st, sc, labels_of, write=lambda sh: ld / sh.name, priority=keep)
    else:
        comp = compile_all(sample, st, sc, write=lambda sh: ld / sh.name, auto=auto, ink_level=ink_level,
                           drawings=drawings, auto_from=ja, priority=keep, models=models, tier=tier,
                           band=band, auto_sheets=only, base=base, no_ink=red, tta=tta)
    lab = {n: (a, b) for n, (a, b, s) in comp.items() if b.any()}
    if not any(a.any() for a, _ in lab.values()):
        raise SystemExit("no ink labels found: paint strokes green (certain ink) or blue (whole letters) in "
                         "latest/training/<sheet>/<short>__draw.png (docs/METHOD.md), or use --auto ink / all")
    from ink_iter import ink9um_finetune

    runs = {}
    for a in aps:                                            # the same labels for every approach, one run each
        tag = f"{folder}_ink9um" if len(aps) == 1 else f"{folder}_{a['label']}_ink9um"
        n, opts, scaled = ink9um_finetune.smaller_batch(ns[a["label"]], batch, a)
        saves = [int(round(int(s) * n / ns[a["label"]])) for s in save_steps or []]
        runs[a["label"]] = {**ink9um_finetune.run(sc, st, lab, k + 1, n, init=inits[a["label"]], tag=tag,
                                                  keep=keep, drawn_weight=weight, ap=a, max_ink_share=max_ink_share,
                                                  options=opts, save_steps=saves),
                            "from_iteration": jfs[a["label"]], **({"batch_scaled": scaled} if scaled else {})}
        ns[a["label"]] = n
    m = {"steps": ns[labs[0]] if len(set(ns.values())) == 1 else ns, "folder": folder, "approach": ap["label"], "approaches": labs, "from_iteration": jf,
         "drawings": drawings, "labelled_by": labelled_by, "auto": auto,
         "auto_models": models if auto != "none" else None,
         "auto_sheets": only, "base_labels": base,
         "auto_ink_level": float(ink_level) if ink_level is not None and auto in ("ink", "all") else None,
         "auto_from_iteration": ja if auto != "none" else None,
         **({"no_ink_source": red} if red else {}),
         "auto_ink_tier": tier if auto in ("ink", "all") else None,
         "partial_band_mm": float(band if band is not None else cl["partial_band_mm"]),
         "max_ink_share": float(max_ink_share if max_ink_share is not None else c9["finetune_max_ink_share"]),
         **({"tta_labels": tta} if tta else {}),
         **({"labels_of": labels_of} if labels_of else {}),
         **({"read_sheets": list(read_sheets)} if read_sheets else {}),
         **({"forward_only": True} if forward_only else {}),
         "ink9um": runs[ap["label"]], "fine_tunes": runs}
    m["labels"] = {sc.sheet(n).short: s for n, (_, _, s) in comp.items()}
    m["labels_from_iteration"] = k
    m["created"] = _now()
    st = load_state(sample)
    st["models"][str(k + 1)] = m
    st["iteration"] = k + 1
    save_state(sample, st)
    predict(sample, k + 1, sheets=read_sheets, forward_only=forward_only)


def promote(sample: str, name: str) -> None:
    """Experiment `name` (experiments/<name>/, made on the current iteration k) becomes iteration k + 1 exactly as it
    was made: its record (state.json: how it was made, as `next` records it, and `experiment`: name), its folder
    named as `next` would name it (folder_name), its fine-tuned model and maps (into history/<folder>/_sheets/), its
    labels (into history/<folder>/labels/); then the iteration's folders and latest/."""
    from ink_iter import approaches

    st = load_state(sample)
    sc = archive.load(sample)
    k = st["iteration"]
    if st.get("predicted") != k:
        raise SystemExit(f"iteration {k} has no predictions yet: `ink-iter predict {sample}` first")
    root = paths.iterations(sample, "experiments", name)
    doc = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    if doc.get("read_only"):
        raise SystemExit(f"experiment {name} only read the sheets with given weights (--checkpoint): nothing to promote")
    if int(doc.get("base_iteration", 0)) != k:
        raise SystemExit(f"experiment {name} was made on iteration {doc.get('base_iteration', 0)}; {sample} is at "
                         f"iteration {k}")
    ap = approaches.approach(doc.get("approach", "A"))
    shown = [e for e in entries(st, sc) if not (e.split == "training" and e.masked)]
    for e in shown:
        md = root / e.sheet.name / "_maps" / "ink9um"
        if not (md / f"{ap['id']}.npz").exists():
            raise SystemExit(f"{e.sheet.short}: the experiment's maps are not on this machine ({md}): promote on the "
                             f"GPU machine")
    f, cl = doc["finetune"], config.section("labels")
    auto, jf = doc.get("auto", "none"), int(doc.get("from_iteration", 0))
    ja = int(doc.get("auto_from_iteration") or 0) if auto != "none" else None
    tier, band, level = doc.get("auto_ink_tier") or "green", doc.get("partial_band_mm"), doc.get("auto_ink_level")
    weight = f.get("drawn_weight") if doc.get("drawings", True) and f.get("drawn_mm2") else None
    folder = folder_name(k + 1, jf, ja, weight, doc.get("labelled_by", "you"), ap["label"], doc.get("auto_models"),
                         tier if auto in ("ink", "all") else "green",
                         float(band) if band is not None and auto in ("no-ink", "all")
                         and float(band) != float(cl["partial_band_mm"]) else None,
                         ink_level=float(level) if level is not None and auto in ("ink", "all") else None,
                         name_model=other_fine_tunes(st, [ap["label"]]), newest=start_iteration(st, ap, "latest"),
                         base=doc.get("base_labels"), auto=auto, no_ink=doc.get("no_ink_source"))
    run = {**f, "checkpoint": doc["predicted_with"], "from_iteration": jf}
    st["models"][str(k + 1)] = {                             # the record first: its folder places the maps and labels
        "steps": f["steps"], "folder": folder, "approach": ap["label"], "approaches": [ap["label"]],
        "from_iteration": jf, "drawings": doc.get("drawings", True), "labelled_by": doc.get("labelled_by", "you"),
        "auto": auto, "auto_models": doc.get("auto_models"), "auto_sheets": doc.get("auto_sheets"),
        "base_labels": doc.get("base_labels"), "auto_ink_level": level, "auto_from_iteration": ja, "auto_ink_tier": tier if auto in ("ink", "all") else None,
        **({"no_ink_source": doc["no_ink_source"]} if doc.get("no_ink_source") else {}),
        "partial_band_mm": float(band if band is not None else cl["partial_band_mm"]),
        "max_ink_share": f.get("max_ink_share"), "labels": doc["per_sheet"], "labels_from_iteration": k,
        "ink9um": run, "fine_tunes": {ap["label"]: run}, "experiment": name, "created": _now()}
    save_state(sample, st)
    shutil.rmtree(history_dir(sample, k + 1), ignore_errors=True)          # an earlier attempt at k + 1
    for e in shown:
        s = e.sheet
        md = root / s.name / "_maps" / "ink9um"
        vd, d9 = _views_dir(sample, k + 1, s), _ink9um_dir(sample, k + 1, s, ap)
        vd.mkdir(parents=True, exist_ok=True)
        d9.mkdir(parents=True, exist_ok=True)
        shutil.copy2(md / f"{ap['id']}.npz", vd / f"{ap['id']}.npz")
        for fn in ("prediction_forward.png", "prediction_reverse.png"):
            shutil.copy2(md / fn, d9 / fn)
        (d9 / "ink9um.json").write_text(json.dumps({"iteration": k + 1, "approach": ap["label"], "model": ap["model"],
                                                    "experiment": name, "checkpoint": doc["predicted_with"]}, indent=1),
                                        encoding="utf-8")
    ld = history_dir(sample, k + 1) / "labels"
    if ld.exists():
        shutil.rmtree(ld)
    for e in training_entries(st, sc):
        s = e.sheet
        if not (root / s.name / f"{s.short}__labels.json").exists():
            continue
        (ld / s.name).mkdir(parents=True, exist_ok=True)
        for x in ("__labels_used.png", "__labels.json", "__labels_drawn.png"):
            if (root / s.name / f"{s.short}{x}").exists():
                shutil.copy2(root / s.name / f"{s.short}{x}", ld / s.name / f"{s.short}{x}")
    st["iteration"] = k + 1
    save_state(sample, st)
    _write_combined(sample, k + 1)                           # E again from its members' newest maps, as `predict`
    compose(sample, k + 1)
    st = load_state(sample)
    st["predicted"] = k + 1
    save_state(sample, st)
    refresh_latest(sample, k + 1)
    write_report(sample, k + 1)
    log(f"{sample}: experiment {name} is iteration {k + 1} -> {history_dir(sample, k + 1)}")


def rollback(sample: str, k: int) -> None:
    """Back to iteration k: every iteration after it is removed — its history folder, its fine-tuned models (runs/),
    its record in state.json — with the experiments made on those iterations, and latest/ is iteration k again. The
    drawing is the one iteration k + 1 was made from (history/<k + 1>/labels/<sheet>/<short>__labels_drawn.png; no
    marks on a sheet that had none). Every drawing is first copied to drawing_backups/<sheet>/
    <short>__draw_<time>_before_rollback_to_iterKK.png, so the later marks are kept there."""
    st = load_state(sample)
    K = st["iteration"]
    if not 0 <= k < K:
        raise SystemExit(f"{sample} is at iteration {K}: roll back to one of 0..{K - 1}")
    sc = archive.load(sample)
    cl = config.section("labels")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    inputs = history_dir(sample, k + 1) / "labels"
    for e in training_entries(st, sc):
        s, dp = e.sheet, draw_path(sample, e.sheet)
        if dp.exists():
            bk = paths.iterations(sample, "drawing_backups", s.name)
            bk.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dp, bk / f"{s.short}__draw_{stamp}_before_rollback_to_iter{k:02d}.png")
        src = inputs / s.name / f"{s.short}__labels_drawn.png"
        shape = _valid(sample, s).shape
        m = labels.read_marks(src, shape, cl) if src.exists() else labels.Marks.empty(shape)
        images.save_rgb(dp, labels.paint(np.zeros(shape, np.uint8), m))     # refresh_latest paints A's map under it
    runs = paths.runs(sample).resolve()
    gone = []
    for root in sorted(paths.iterations(sample, "experiments").glob("*/experiment.json")):
        if int(json.loads(root.read_text(encoding="utf-8")).get("base_iteration") or 0) > k:
            gone.append(root.parent.name)
            shutil.rmtree(root.parent)
            shutil.rmtree(runs / f"exp_{root.parent.name}_ink9um", ignore_errors=True)
    for j in range(K, k, -1):
        m = st["models"].get(str(j), {})
        for f in [m.get("ink9um") or {}, *(m.get("fine_tunes") or {}).values()]:
            r = Path(f.get("run") or "").resolve()
            if r.is_relative_to(runs) and r != runs and not r.name.startswith("exp_"):   # an experiment's run stays
                shutil.rmtree(r, ignore_errors=True)
        shutil.rmtree(history_dir(sample, j), ignore_errors=True)
    st["models"] = {key: v for key, v in st["models"].items() if int(key) <= k}
    st["iteration"] = st["predicted"] = k
    save_state(sample, st)
    write_lineage(sample)
    refresh_latest(sample, k)
    log(f"{sample}: back to iteration {k}; iterations {k + 1}-{K} removed"
        + (f", and the experiments made on them ({', '.join(gone)})" if gone else "")
        + f"; the drawings before the rollback are in drawing_backups/ (*_before_rollback_to_iter{k:02d}.png)")


def relabel(sample: str, k: int) -> None:
    """Iteration k's label images again (history/iter_k/labels/), by its record: the same automatic labels, and the
    drawings as they are now — refused for a sheet whose labels no longer come out with the recorded areas."""
    st = load_state(sample)
    sc = archive.load(sample)
    m = st["models"][str(k)]
    if m.get("no_ink_loosen"):
        raise SystemExit(f"iteration {k} loosened the no-ink thresholds, an option removed on 2026-10-14: its labels "
                         "cannot be made again")
    tmp = history_dir(sample, k) / "_relabel"
    comp = compile_all(sample, st, sc, write=lambda sh: tmp / sh.name, auto=m.get("auto") or "none",
                       ink_level=m.get("auto_ink_level"), drawings=m.get("drawings", True),
                       tier=m.get("auto_ink_tier") or "green",
                       band=m.get("partial_band_mm"),
                       auto_from=m.get("auto_from_iteration") or 0, models=m.get("auto_models"),
                       auto_sheets=m.get("auto_sheets"), base=m.get("base_labels"), no_ink=m.get("no_ink_source"))
    ld = history_dir(sample, k) / "labels"
    for name, (_, _, s) in comp.items():
        short = sc.sheet(name).short
        old = m["labels"].get(short, {})
        same = all(abs(s[x] - old.get(x, -1)) < 1e-6 for x in ("ink_mm2", "no_ink_mm2"))
        if not same:
            log(f"{short}: the labels come out differently now (ink {s['ink_mm2']} / no ink {s['no_ink_mm2']} mm², "
                f"recorded {old.get('ink_mm2')} / {old.get('no_ink_mm2')}): left as they are")
            continue
        (ld / name).mkdir(parents=True, exist_ok=True)
        shutil.copy2(tmp / name / f"{short}__labels_used.png", ld / name / f"{short}__labels_used.png")
        log(f"{short}: iteration {k}'s label image redrawn (ink {s['ink_mm2']} mm², no ink {s['no_ink_mm2']} mm², as recorded)")
    shutil.rmtree(tmp, ignore_errors=True)


def made(st: dict, k: int) -> dict:
    """How iteration k was made, in words: the model and its starting weights, the drawings, the automatic labels."""
    m = st["models"][str(k)]
    from ink_iter import approaches

    if k == 0:
        return {"model": approaches.main()["label"], "weights": "as stored", "drawings": "–", "automatic": "–",
                "steps": "–"}

    labs = fine_tuned(st, k) or [model_approach(st, k)["label"]]
    parts = []
    for lab in labs:
        ap = approaches.approach(lab)
        j = (fine_tune_record(st, k, lab) or {}).get("from_iteration", m.get("from_iteration", 0))
        w = f"{lab} as stored (`{ap['model']}/{ap['checkpoint']}`)" if j == 0 else f"iteration {j}"
        parts.append(w if len(labs) == 1 else f"{lab} from {w}")
    weights = "; ".join(parts)
    a = m.get("ink9um") or {}
    drawn = (f"marked up to iteration {m.get('labels_from_iteration', k - 1)}"     # every mark so far (draw.png)
             + (" (drawn by the AI agent)" if m.get("labelled_by") == "llm" else "")
             + (f", weight {a['drawn_weight']:g}" if a.get("drawn_mm2") else "")
             + (f"; on {', '.join(m['drawings'])} only" if isinstance(m.get("drawings"), list) else "")
             if m.get("drawings", True) else "none")
    if m.get("base_labels") is not None:                    # --base-labels: an earlier iteration's labels underneath
        drawn = f"iteration {m['base_labels']}'s labels + " + drawn
    auto, ja, lvl = m.get("auto") or "none", m.get("auto_from_iteration"), m.get("auto_ink_level")
    who = ", ".join(m.get("auto_models") or [approaches.main()["label"]])
    green = (f"{'green and orange' if m.get('auto_ink_tier') == 'orange' else 'green'} of {who}"
             + (f" at ≥ {lvl}" if lvl else ""))
    red = f"red of {who}" + (f", thresholds loosened by {m['no_ink_loosen']:g}" if m.get("no_ink_loosen") else "")
    b = m.get("partial_band_mm")
    if b is not None and float(b) != float(config.section("labels")["partial_band_mm"]):
        red += f", up to {b:g} mm from your green strokes"
    s = m.get("steps", "–")
    where = f", on {', '.join(m['auto_sheets'])} only" if m.get("auto_sheets") else ""
    srcs = []                                              # each rule's maps: its newest up to iteration ja
    for lab in (m.get("auto_models") or [approaches.main()["label"]]):
        ap = approaches.approach(lab)                      # a combined approach (E): made again from its members
        mine = {lab} | {approaches.approach(x)["label"] for x in ap.get("combine") or []}
        jm = next((j for j in range(ja or 0, 0, -1) if mine & set(fine_tuned(st, j))), 0)
        srcs.append(f"{lab} {'as stored' if not jm else f'of iteration {jm}'}")
    maps = f"from the maps of {', '.join(srcs)}"
    own = m.get("no_ink_source")                           # the automatic no ink from its own source
    if own:
        red = (f"red of {', '.join(own['models'])} of iteration {own['from']}"
               + (" (as stored)" if not own["from"] else "")
               + (f" at ≤ {own['level']:g}" if own.get("level") is not None else "")
               + f", less where one of them calls green there; up to {config.section('labels')['no_ink_ratio']:g} x the ink"
               + (f", up to {b:g} mm from your green strokes" if b is not None and float(b) != float(
                   config.section("labels")["partial_band_mm"]) else ""))
    automatic = {"none": "none", "no-ink": f"no ink ({red}), {maps}{where}",
                 "ink": f"ink ({green}), {maps}{where}",
                 "all": (f"ink ({green}), {maps}; + no ink ({red}){where}" if own
                         else f"ink ({green}) + no ink ({red}), {maps}{where}")}[auto]
    t = m.get("tta_labels")
    if t:                                                  # --tta-labels: from the 20-view readings (tta.label_pools)
        views = "any" if int(t["ink_views"]) <= 1 else f"≥ {t['ink_views']}"
        automatic = (f"from iteration {t['from']}'s 20-view readings (docs/METHOD.md §6.2): ink where {views} of the "
                     f"views (A-D x 20) are green; no ink where ≥ {t['red_panels']} of the 5 panels are red, outside "
                     f"the edge / hole margin, up to {t.get('ratio', 3):g} x the ink per sheet"
                     + (", the shortfall from the other sheets' spare" if t.get("borrow", True) else ""))
        if m.get("auto_sheets"):
            automatic += f"; on {', '.join(m['auto_sheets'])} only (the other sheets: their drawings alone)"
    if m.get("labels_of"):                                 # --labels-of: earlier iterations' labels, as they trained
        per = {sh: (v or {}).get("from_iteration") for sh, v in (m.get("labels") or {}).items()}
        drawn = "as in those iterations"
        automatic = ("the labels iterations " + " and ".join(str(j) for j in m["labels_of"]) + " trained on, exactly ("
                     + ", ".join(f"{sh} from iteration {j}" for sh, j in per.items()) + ")")
    recs = {lab: fine_tune_record(st, k, lab) or {} for lab in labs}
    if any(r.get("labels") or r.get("sheets") for r in recs.values()):   # approaches trained on different labels
        automatic += " — per approach: " + "; ".join(
            f"{lab}: its own labels ({r['labels']['kind']}, {', '.join(r['labels']['sheets'])})" if r.get("labels")
            else f"{lab}: these, {', '.join(r['sheets'])} only" if r.get("sheets")
            else f"{lab}: these, every labelled training sheet" for lab, r in recs.items())
    return {"model": ", ".join(labs), "weights": weights, "drawings": drawn, "automatic": automatic,
            "steps": ", ".join(f"{x} {v}" for x, v in s.items()) if isinstance(s, dict) else str(s),
            "experiment": m.get("experiment")}


def _made_on(sample: str, k: int) -> str | None:
    """When iteration k's maps were made (the oldest of its whole-sheet outputs), where the state does not say."""
    t = [p.stat().st_mtime for p in paths.iterations(sample, "history", iteration_folder(sample, k), "_sheets").glob(
        "*/ink9um_views/*.json")]
    return dt.datetime.fromtimestamp(min(t), dt.timezone.utc).isoformat(timespec="seconds") if t else None


def write_lineage(sample: str) -> None:
    """history/LINEAGE.md: every iteration in one table — how it was made and what the held-out sheet shows."""
    st = load_state(sample)
    sc = archive.load(sample)
    ho = sc.sheet(st["holdout"])
    tr = [sc.sheet(n).short for n in st["training"] if n != st["holdout"]]
    L = [f"# {sample} — the iterations", "",
         f"Held out (validation: never labelled, never trained on): **{ho.short}**"
         + (f" rows {st['holdout_rows'][0]}:{st['holdout_rows'][1]}" if st.get("holdout_rows") else "")
         + f". Training sheets: {', '.join(tr)}.", "",
         "Each iteration's folder: `iter_NN/` when the main approach (A; the sample's pipeline.yaml may name another) "
         "continued from iteration NN - 1 (with its automatic labels of that iteration); otherwise the name says what differs: `_from_JJ` when it started from iteration JJ's weights, "
         "`_labels_LL` when its automatic labels came from iteration LL's maps (e.g. `iter_04_from_00_labels_03/`), "
         "`_noauto` when it had none, `_C` (or `_B`) when that approach was fine-tuned instead of the main one (the others "
         "were not fine-tuned; `_A` names the main one once another approach was fine-tuned before), `_autoAC` when the automatic labels came from those approaches' rules instead of the "
         "configured ones (config / pipeline.yaml `labels.auto_models`), `_Fgreen` when the automatic labels were F's "
         "green only (every approach's green, no automatic no ink), `_green` when they were some approaches' green only, "
         "`_redJJ<approaches><level>` when the automatic no ink came from its own source: those approaches' red in "
         "iteration JJ at that threshold (e.g. `_Fgreen_red00ABCD0.29`: F's green + the red of A-D as stored at 0.29), "
         "`_orange` when their automatic ink took each one's orange "
         "tier too, `_bandX` when automatic no ink came up to X mm "
         f"from your green strokes (not the configured {config.section('labels')['partial_band_mm']:g}), `_inkL` when "
         "automatic ink was taken at the level L (automatic "
         "labels from some training sheets only are said in the table, not the name), `_wN` when it was trained on your marks with "
         "each drawn pixel weighing N automatic labels in the loss (e.g. `iter_03_w4/`), `_llm` when the marks were drawn "
         "by the AI agent. In it: `report.md` (how it was made, its numbers), `labels/<sheet>/` (the labels that trained it: "
         "training sheets only), `training/` and `validation/` (its images per sheet). Iteration 0 is the models as "
         "stored.", "",
         "The held-out columns show the fine-tuned approach (in iteration 0 the approaches fine-tuned later, as stored), "
         "so each row compares like for like.", "",
         "| iteration | made | model: weights from | drawings | automatic labels | steps | held out: share > 0.5 | held "
         "out: certain ink (mm²) |", "|---|---|---|---|---|---|---|---|"]
    from ink_iter import approaches

    later = [ap["label"] for ap in approaches.approach_list()
             if any(ap["label"] in fine_tuned(st, j) for j in range(1, st["iteration"] + 1))]
    for key in sorted(st["models"], key=int):
        k = int(key)
        if not history_dir(sample, k).exists():
            continue
        d = made(st, k)
        when = st["models"][key].get("created") or _made_on(sample, k) or st.get("created", "–")
        when = when[:10]
        a = history_dir(sample, k, "validation", ho) / f"{ho.short}__approaches.json"
        per = (json.loads(a.read_text(encoding="utf-8")) if a.exists() else {}).get("approaches", {})
        labs = (later or [approaches.main()["label"]]) if k == 0 else (fine_tuned(st, k) or
                                                                       [model_approach(st, k)["label"]])
        share = " · ".join(f"{x} {per[x]['share_above_0.5']:.1%}" for x in labs
                           if per.get(x, {}).get("share_above_0.5") is not None) or "–"
        green = " · ".join(f"{x} {per[x]['certain']['almost_certain_mm2']:g}" for x in labs
                           if (per.get(x, {}).get("certain") or {}).get("almost_certain_mm2") is not None) or "–"
        L.append(f"| [{k}]({iteration_folder(sample, k)}/report.md) | {when} | {d['model']}: {d['weights']} | "
                 f"{d['drawings']} | {d['automatic']} | "
                 f"{d['steps']}{' (experiment `' + d['experiment'] + '`)' if d.get('experiment') else ''} | "
                 f"{share} | {green} |")
    (paths.iterations(sample, "history") / "LINEAGE.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------- report
def _batch_note(a: dict) -> str:
    """A fine-tune trained at a smaller batch than the recipe's (development/add_fine_tune.py --batch): the windows it
    stands for and what was scaled."""
    b = a.get("batch_scaled")
    return (f" (= {b['recipe_steps']} x {b['recipe_batch']} windows; learning rate {b['learning_rate_rule']}, weight "
            f"average {b['ema_decay']:g} and warm-up {a.get('warmup_steps', b['warmup_steps'])} steps scaled to the "
            "batch)" if b else (f" (warm-up {a['warmup_steps']} steps)" if a.get("warmup_steps") else ""))


def write_report(sample: str, k: int) -> None:
    st = load_state(sample)
    sc = archive.load(sample)
    m = st["models"][str(k)]
    hd = history_dir(sample, k)
    lines = [f"# {sample} — iteration {k}", "", f"Written {_now()}.", ""]
    if k == 0:
        lines += ["Every model as stored, no labels of this scroll.", ""]
    else:
        w = made(st, k)
        fts = [(lab, fine_tune_record(st, k, lab)) for lab in (fine_tuned(st, k) or [model_approach(st, k)["label"]])]
        ho = sc.sheet(st["holdout"]).short
        lines += ["## How this iteration was made", "",
                  f"- **The model{'s' if len(fts) > 1 else ''}:** {w['model']}"
                  f"{': ' if len(fts) > 1 else ', from '}{w['weights']}; fine-tuned "
                  f"{w['steps']} steps"
                  + (" on the same labels" if not any(a.get("labels") or a.get("sheets") for _, a in fts)
                     else " (each on its labels: below)") + " -> " + ", ".join(f"`{a['checkpoint']}`" for _, a in fts) + ".",
                  f"- **Labels** (the training sheets only; the held-out sheet, {ho}, is never labelled): drawings: "
                  f"{w['drawings']}; automatic labels: {w['automatic']}. As used, per sheet: `labels/<sheet>/` "
                  "(`__labels_used.png`: ink green, no ink red, ignored dimmed; `__labels.json`; `__labels_drawn.png`).",
                  *([f"- **Made as experiment** `{w['experiment']}` and promoted to this iteration (`ink-iter promote`)."]
                    if w.get("experiment") else []),
                  "- **Every iteration:** `../LINEAGE.md`.", "",
                  "## The fine-tune" + ("s" if len(fts) > 1 else ""), ""]
        for lab, a in fts:
            lines += [f"{lab}: `{a['checkpoint']}` — from `{a['init']}`, {a['steps']} steps of {a.get('batch_size', '?')} "
                      f"windows{_batch_note(a)} ({a['supervised_mm2']} mm² "
                      f"supervised, {a['ink_mm2']} mm² of it ink; {a.get('optimizer', 'the official recipe`s SGD')} at {a['learning_rate']}, "
                      f"`{a['augmentation']}` augmentation"
                      + (f" with D1's geometric / contact / ink augmentation `{a['geom_aug']}`" if a.get('geom_aug') else "")
                      + f", weight average {a.get('ema_decay')} starting from "
                      f"{'the loaded weights' if a.get('ema_start') == 'checkpoint' else 'the trainer`s initialisation (before the fix of 2026-10-03)'}). "
                      + (f"Your marks ({a['drawn_mm2']} mm²) weigh {a['drawn_weight']:g} x an automatic label in the "
                         f"loss (their share of the loss weight on their sheets: "
                         f"{', '.join(f'{x} {v:.0%}' for x, v in a['drawn_loss_share'].items())}). "
                         if a.get("drawn_mm2") else "")
                      + (f"**Its own labels** ({a['labels']['kind']}): "
                         + (f"the drawing `{Path(a['labels']['drawing']).name}` " if a["labels"].get("drawing") else "")
                         + (f"made by `{a['labels']['made_by']}` " if a["labels"].get("made_by") else "")
                         + f"on {', '.join(a['labels']['sheets'])}, " + "; ".join(
                             f"{x}: ink {v['ink_mm2']} mm² (partial {v.get('ink_partial_mm2', 0)} + whole letters "
                             f"{v.get('ink_letter_mm2', 0)}), no ink {v['no_ink_mm2']} mm² (red {v.get('no_ink_red_mm2', 0)}"
                             f" + letter boxes {v.get('no_ink_letter_box_mm2', 0)})"
                             for x, v in a["labels"]["per_sheet"].items())
                         + f"; kept in `{a['labels']['kept']}`; not the iteration's labels below. " if a.get("labels")
                         else f"The iteration's labels (below){', on ' + ', '.join(a['sheets']) + ' only' if a.get('sheets') else ', every labelled training sheet'}. ")
                      + f"Training loss {_f(a.get('loss_first'), '.3f')} -> {_f(a.get('loss_last'), '.3f')}.", ""]
        fo = " in the forward depth order only (no depth-reversed reading, no cut)" if m.get("forward_only") else ""
        if m.get("read_forward_only"):
            lines += [f"Every sheet is read with this iteration's fine-tunes; {', '.join(m['read_forward_only'])} in "
                      "the forward depth order only (no depth-reversed decoy, so no label-free cut there; "
                      "development/iter2_finish.py).", ""]
        elif m.get("read_sheets"):
            lines += [f"Read with this iteration's fine-tunes{fo}: {', '.join(m['read_sheets'])} only; this iteration's "
                      "folders hold only these sheets (the others: their newest earlier iteration, and latest/).", ""]
        elif fo:
            lines += [f"Every sheet is read with this iteration's fine-tunes{fo}.", ""]
        lines += [f"Automatic labels: {'tta' if m.get('tta_labels') else m.get('auto', '–')} (docs/METHOD.md, \"Labels\").", "",
                  "| training sheet | ink: partial / whole letters / automatic / an earlier iteration's labels (mm²) | "
                  "no ink: red / letter boxes / automatic / an earlier iteration's labels (mm²) | ignored around "
                  "partial strokes (mm²) | strokes | marks in the guard zone (mm²) |",
                  "|---|---|---|---|---|---|"]
        for short, s in m["labels"].items():
            lines.append(f"| {short} | {s.get('ink_partial_mm2', 0)} / {s.get('ink_letter_mm2', 0)} / "
                         f"{s.get('ink_auto_mm2', 0)} / {s.get('ink_base_mm2', 0)} | {s.get('no_ink_red_mm2', 0)} / "
                         f"{s.get('no_ink_letter_box_mm2', 0)} / {s.get('no_ink_auto_mm2', 0)} / "
                         f"{s.get('no_ink_base_mm2', 0)} | {s.get('ignored_band_mm2', 0)} | {s['strokes']} | "
                         f"{s['marks_in_guard_mm2']} |")
        lines.append("")
    lines += ["The split:", "", "| split | sheet | part | labelable | folder |",
              "|---|---|---|---|---|", *_split_rows(st, sc), "",
              f"The map per sheet of this iteration's model, {model_approach(st, k)['label']} (`__prediction.png`; "
              + A_DISPLAY + "):", "",
              "| split | sheet | model of iteration | mean probability | share above 0.5 |", "|---|---|---|---|---|"]
    for e in entries(st, sc):
        p = history_dir(sample, k, e.split, e.sheet) / f"{e.sheet.short}__prediction.json"
        if p.exists():
            i = json.loads(p.read_text())
            lines.append(f"| {e.split} | {e.sheet.short} | {i.get('iteration', '–')} | {_f(i['mean_prob'])} | "
                         f"{_f(i['share_above_0.5'])} |")
    from ink_iter import approaches

    cc = config.section("compare")
    aps = approaches.approach_list()
    per_row = max(1, int(cc["columns"]) // 2)
    nrows = -(-len(aps) // per_row)
    lines += ["", f"The approaches, each beside its rules: {per_row} per row, {nrows} row{'s' if nrows > 1 else ''}, in "
                  f"`<split>/<sheet>/<short>__compare.jpg` ({cc['scale']:g} image pixels per voxel along each side; also "
                  "in latest/). Per approach: its map | its rules on the CT surface.", ""]
    for ap in aps:
        title = ap["title"]
        if ap.get("combine"):                                      # E: each member's newest maps up to iteration k
            src = [(mem["label"], _newest_fine_tune(st, k, mem["label"]))
                   for mem in map(approaches.approach, ap["combine"])]
            each = ", ".join(f"{lab} {f'of iteration {j}' if j else 'as stored'}" for lab, j in src)
            if any(j for _, j in src):
                title = f"{ap['label']}: mean of " + ", ".join(
                    f"{lab} ({f'iteration {j}' if j else 'as stored'})" for lab, j in src)
            model = (f"no model of its own: the mean of {', '.join(lab for lab, _ in src)}'s probabilities, each from "
                     f"its newest maps up to this iteration ({each}), forward and depth-reversed")
        else:
            model = (f"`{ap['model']}/{ap['checkpoint']}` (its newest maps up to this iteration: its fine-tune where one "
                     "was made, else as stored), each view forward and depth-reversed")
        ce = ap["certain"]
        lines.append(f"- **{title}**: {model}; views {', '.join(ap['views'])}. Rules: its probability (the mean of "
                     f"its forward views) smoothed {ce['smooth_mm']} mm at or above {ce['almost_certain']} green (almost "
                     f"certainly ink), at or above {ce['likely']} orange (very likely); at most {ce['no_ink']} everywhere "
                     f"within ± {ce['no_ink_radius_mm']} mm red (almost certainly not ink)"
                     + ("." if ap["own_rules"] else " — A's thresholds (none measured for it)."))
    lines += ["", "How each approach's thresholds were set, and what they mark on labelled data: docs/METRICS.md §5. "
                  "An approach without rules of its own would be shown with A's. Pointers for "
                  "iteration, not a claim. Each map panel is its within-sheet rank (black up to the sheet's median, "
                  "white in its top 0.5 %), so the maps mark the same share of the sheet. Cut: the approach's label-free "
                  f"cut at nominal decoy FDR {cc['cut_fdr']:g} (its depth-reversed reading as decoy), the share of the "
                  "sheet above it. Top-1 % overlap: of one approach's top 1 % of the sheet, the share also in the "
                  "other's (chance 0.01).", ""]
    labs = [ap["label"] for ap in aps]
    pairs = [(a, b) for i, a in enumerate(aps) for b in aps[i + 1:]]
    head = ([f"{l}: share > 0.5 / cut / certain ink (mm²) / very likely (mm²) / no ink (share)" for l in labs]
            + [f"{a['label']} ∩ {b['label']}" for a, b in pairs])
    lines += ["| split | sheet | " + " | ".join(head) + " |", "|---|---|" + "---|" * len(head)]
    for e in entries(st, sc):
        p = history_dir(sample, k, e.split, e.sheet) / f"{e.sheet.short}__approaches.json"
        if not p.exists():
            continue
        a = json.loads(p.read_text())
        per = a.get("approaches", {})
        cells = []
        for l in labs:
            x = per.get(l) or {}
            ce, cut = x.get("certain") or {}, x.get("cut") or {}
            cells.append(f"{_f(x.get('share_above_0.5'), '.3f')} / {_f(cut.get('share_of_sheet'), '.4f')} / "
                         f"{_f(ce.get('almost_certain_mm2'), '.2f')} / {_f(ce.get('likely_mm2'), '.2f')} / "
                         f"{_f(ce.get('no_ink_share'), '.3f')}")
        o = a.get("top1pct_overlap", {})
        cells += [_f(o.get(f"{x['id']} | {y['id']}"), ".3f") for x, y in pairs]
        lines.append(f"| {e.split} | {e.sheet.short} | " + " | ".join(cells) + " |")
    fs = []
    for e in entries(st, sc):
        p = history_dir(sample, k, e.split, e.sheet) / f"{e.sheet.short}__approaches.json"
        g = json.loads(p.read_text()).get("tier_sums") if p.exists() else None
        if g:
            fs.append((e, g))
    if fs:
        n = len(fs[0][1]["approaches"])
        lines += ["", f"F, the grid's last panel: the green (almost certainly ink) and red (almost certainly not ink) of "
                      f"{', '.join(fs[0][1]['approaches'])} added up, each pixel coloured by how many approaches mark it "
                      "(light: one ... dark: all), magenta where some mark it green and others red. Where they agree "
                      "and where they conflict; not a reading of its own, never drawn on.", "",
                  "| split | sheet | green by 1 / ... / " + f"{n} (mm²) | green: any / sum (mm²) | red by 1 / ... / {n} (mm²) "
                  "| red: any (mm²) | green by some, red by others (mm²) |", "|---|---|---|---|---|---|---|"]
        for e, g in fs:
            lines.append(f"| {e.split} | {e.sheet.short} | "
                         + " / ".join(f"{g['green_by_count_mm2'].get(str(i), 0):.2f}" for i in range(1, n + 1))
                         + f" | {g['green_any_mm2']:.2f} / {g['green_sum_mm2']:.2f} | "
                         + " / ".join(f"{g['red_by_count_mm2'].get(str(i), 0):.2f}" for i in range(1, n + 1))
                         + f" | {g['red_any_mm2']:.2f} | {g['conflict_mm2']:.2f} |")
    hd.mkdir(parents=True, exist_ok=True)
    (hd / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_lineage(sample)


def print_status(sample: str) -> None:
    st = load_state(sample)
    sc = archive.load(sample)
    rows = f" rows {st['holdout_rows'][0]}:{st['holdout_rows'][1]}" if st.get("holdout_rows") else ""
    print(f"{sample}: iteration {st['iteration']} (predicted: {st.get('predicted')}); held out (validation) "
          f"{st['holdout_short']}{rows} ({st['holdout_mm2']:.0f} mm²); labelable {st.get('trainable_mm2', 0):.0f} mm²"
          + (f"; guard {st['guard_radius_mm']} mm" if st["guard_radius_mm"] else ""))
    for line in _split_rows(st, sc):
        print("  " + " ".join(c.strip() for c in line.strip("|").split("|")))
    tot = _label_totals(sample, sc)
    px = (sc.pitch_um / 1000) ** 2
    print(f"labels drawn so far: certain ink {tot['partial_px'] * px:.2f} mm², very likely {tot['likely_px'] * px:.2f} "
          f"mm², no ink {tot['no_ink_px'] * px:.2f} mm², whole letters {tot['letter_px'] * px:.2f} mm² on "
          f"{tot['sheets']} sheets")
    print(f"images: {latest_dir(sample)}  (history: {paths.iterations(sample, 'history')})")
