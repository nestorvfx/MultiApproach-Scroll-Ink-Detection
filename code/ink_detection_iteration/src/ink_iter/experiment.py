"""`ink-iter experiment`: an approach's 9 µm model (A by default; --model) fine-tuned on the current labels, every
sheet predicted, outside the iterations (state.json, history/ and latest/ are not touched). For trying labels and step counts before an
iteration is made of them; `ink-iter promote` makes an experiment the next iteration as it is.

Labels (labels.py, docs/METHOD.md): every training sheet's drawing (green certain ink, orange very likely, red no
ink, blue whole letters; --no-drawings leaves them out) and the automatic labels of `--auto` (config labels.auto): no-ink (default;
the almost-certainly-not-ink rule's pixels, up to 3 times the ink), ink (A smoothed at or above --ink-level, the
almost-certain rule), all, none.
The fine-tune starts from the weights of iteration --from (default the current one; 0 = pipeline A's stored model)
with ink9um_finetune.py's recipe; the automatic labels come from A of iteration --auto-from (default the current one).
With --blend b (config ink9um.finetune_blend)
the sheets are predicted with the weight average (1 - b) × fine-tuned + b × A instead: a brake on drift (WiSE-FT,
Wortsman et al. 2022).
With --checkpoint the experiment only reads: those weights (of the approach --model, e.g. a model of another scroll or
of the archive) on every sheet, with the approach's views; no labels, no training, not promotable (--title names it).
With --on <scroll> it reads another scroll's sheets instead (their renders on this machine, e.g. the archive's first
extraction of the same scan), with --checkpoint or the approach as stored, into this scroll's experiments/.

Written to iterations/<sample>/experiments/<name>/:
    report.md, experiment.json            the labels per sheet, the run, its loss, every sheet's numbers
    all_sheets.jpg                        every sheet's fine-tuned A beside the rules on it, in one image
    <sheet>/<short>__labels_drawn.png     the drawing as it was (labelled sheets with marks)
    <sheet>/<short>__labels_used.png      what training used: ink green, no ink red, ignored the CT dimmed
    <sheet>/<short>__labels.json          its areas by kind
    <sheet>/<short>__ink9um_A_certain.jpg the fine-tuned A (its within-sheet rank, as in the grid) beside the rules
                                          on the CT surface (green certain ink, orange very likely, red no ink); their areas in
                                          __ink9um_certain.json
    <sheet>/<short>__ink9um_compare.jpg   the labels on CT max (CT surface on unlabelled sheets) | A in iteration 0 | the
                                          fine-tuned A, by the 9 µm display rule (p - 0.25) / 0.5
    <sheet>/<short>__ink9um_zoom.jpg      the same at full resolution around the labelled ink
    <sheet>/<short>__ink9um_prediction.png, __ink9um_overlay.jpg   the fine-tuned map, and the CT darkened by it
    <sheet>/_maps/                        the raw maps, on the machine only
The fine-tuning run: runs/<sample>/exp_<name>_ink9um/.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ink_iter import approaches, archive, config, images, ink9um_finetune, iteration, labels, paths
from ink_iter.log import log
from ink_iter.render import load_render

def _targets(st: dict, sc, sheets_of: str | None = None) -> list:
    """The sheets an experiment reads: this scroll's (the held-out one first), or every sheet of `sheets_of` (--on)
    with CT around it, split "other"."""
    if sheets_of:
        return [iteration.Entry(s, "other") for s in archive.load(sheets_of).sheets
                if not iteration.ct_empty(sheets_of, s)]
    return [e for e in iteration.entries(st, sc) if not (e.split == "training" and e.masked)]


def _where(e, rs: str) -> str:
    return {"validation": "held out, never trained on", "training": "training sheet"}.get(e.split, f"a sheet of {rs}")


def _base_a(sample: str, k: int, e: iteration.Entry, valid: np.ndarray) -> tuple[str, np.ndarray] | None:
    """The map of iteration k's model (the iteration the experiment was made on) for the entry, by the 9 µm display
    rule."""
    ap = iteration.model_approach(iteration.load_state(sample), k)
    j = iteration._ink9um_latest(sample, k, e.sheet, ap)
    p = iteration._ink9um_dir(sample, j, e.sheet, ap) / "prediction_forward.png" if j is not None else None
    if p is None or not p.exists():
        return None
    return f"{ap['label']}, iteration {j}", iteration._view(e, iteration.a_display(images.load_gray(p), valid), None)


def _show(sample: str, name: str, e: iteration.Entry, nat: np.ndarray, root: Path, background: np.ndarray,
          title: str, pitch_um: float, zoom: tuple[int, int, int, int] | None, base: int,
          rs: str | None = None) -> dict:
    """The review images of the fine-tune on one sheet (of scroll `rs`, default `sample`), and its numbers."""
    s = e.sheet
    out = root / s.name
    rd = paths.data("renders", rs or sample, s.name)
    valid_full = images.load_gray(rd / "valid.png") > 0
    valid = iteration._view(e, valid_full, None)
    nat = iteration._view(e, nat, None)
    disp = iteration.a_display(nat, valid)
    ct = iteration._view(e, images.load_gray(rd / "ct_surface.png"), None)
    images.save_gray(out / f"{s.short}__ink9um_prediction.png", disp)
    images.save_gray(out / f"{s.short}__ink9um_overlay.jpg", images.overlay(ct, disp, valid))
    a0 = _base_a(sample, base, e, valid_full) if e.split != "other" else None
    first = ("CT max with the labels" if zoom else "CT surface" + (", held out" if e.split == "validation" else ""),
             background)
    panels = [first] + ([a0] if a0 is not None else []) + [(title, disp)]
    images.preview(panels, pitch_um, out / f"{s.short}__ink9um_compare.jpg", max_width=3200)
    if zoom:
        y0, y1, x0, x1 = zoom
        images.preview([(t, a[y0:y1, x0:x1]) for t, a in panels], pitch_um, out / f"{s.short}__ink9um_zoom.jpg",
                       max_width=len(panels) * (x1 - x0 + 8))
    p = nat[valid].astype(np.float32) / 255
    return {"sheet": s.name, "split": e.split, "rows": list(e.rows) if e.rows else None,
            "mean_prob": round(float(p.mean()), 4), "share_above_0.5": round(float((p > 0.5).mean()), 4)}


def _a_beside_rule(sample: str, name: str, e, npz: Path, valid: np.ndarray, pitch_um: float, title: str,
                   ap: dict, rs: str | None = None) -> dict:
    """<short>__ink9um_A_certain.jpg: the fine-tuned model's map (as in the iteration grid: its within-sheet rank)
    beside its rules on the CT surface; the rules' areas in <short>__ink9um_certain.json."""
    with np.load(npz) as z:
        m9 = {k: z[k] for k in z.files}
    disp = approaches.display(approaches.reading(m9, ap["views"], valid), valid)
    own = iteration._sheet(rs or sample, e.sheet)                   # the rules read the sheet's own surface
    tiers, cert = approaches.certain_tiers(npz, own, pitch_um, ap["views"], ap["certain"], ap["label"])
    ct = images.load_gray(paths.data("renders", rs or sample, e.sheet.name, "ct_surface.png"))
    panels = [(f"{title} ({_where(e, rs or sample)})", iteration._view(e, disp, None)),
              (approaches.certain_title(cert, ap["label"]),
               approaches.certain_panel(iteration._view(e, ct, None), iteration._view(e, tiers, None)))]
    out = paths.iterations(sample, "experiments", name, e.sheet.name)
    approaches.compare_image(panels, pitch_um, out / f"{e.sheet.short}__ink9um_A_certain.jpg", cols=2)
    (out / f"{e.sheet.short}__ink9um_certain.json").write_text(json.dumps(cert, indent=1), encoding="utf-8")
    return cert


def _predict(sample: str, name: str, targets: list, summary: dict, blend: float, ap: dict,
             rs: str | None = None) -> tuple[dict, Path]:
    """The fine-tuned model (or its blend with the approach as stored) on every target sheet (of scroll `rs`, default
    `sample`): {sheet name: forward map uint8}, the checkpoint."""
    rs = rs or sample
    ck = Path(summary["checkpoint"])
    spec = approaches.spec(ap, ck)
    if blend > 0:
        spec = {**spec, "paths": [str(ck), str(approaches.stored_checkpoint(ap))], "weights": [1 - blend, blend],
                "soup": str(ck.with_name(f"blend_{blend:g}.pth"))}
        spec.pop("path")
    outs = {e.sheet.name: paths.iterations(sample, "experiments", name, e.sheet.name, "_maps", "ink9um")
            for e in targets}
    renders = []
    for e in targets:
        rec = load_render(rs, e.sheet)
        renders.append({"id": e.sheet.short, "dir": str(rec["dir"]), "surface_layer": int(rec["surface_layer"]),
                        "out": str(outs[e.sheet.name])})
    approaches.run_maps(renders, [spec], paths.runs(sample, "jobs", f"exp_{name}_ink9um_infer.json"))
    maps = {}
    for e in targets:
        out = outs[e.sheet.name]
        approaches.write_ink9um_pngs(out / f"{ap['id']}.npz", out, iteration._valid(rs, e.sheet), ap["views"])
        maps[e.sheet.name] = images.load_gray(out / "prediction_forward.png")
    return maps, Path(spec.get("soup") or spec["path"])


def run(sample: str, name: str, steps: int | None = None, auto: str | None = None, ink_level: float | None = None,
        blend: float | None = None, drawings: bool = True, from_iteration: int | None = None,
        auto_from: int | None = None, drawn_weight: float | None = None, model: str | None = None,
        models=None, checkpoint: str | None = None, title: str | None = None, sheets_of: str | None = None,
        auto_sheets=None, tier: str | None = None, band: float | None = None,
        max_ink_share: float | None = None, base: int | None = None, finetune: dict | None = None,
        no_ink_from=None, no_ink_models=None, no_ink_level: float | None = None) -> Path:
    """The fine-tune and reading; the label options as `next` takes them (tier: --auto-ink-tier, band:
    --partial-band-mm, max_ink_share: --max-ink-share, 0 = the cap off; base: --base-labels, an earlier iteration's
    labels underneath), so a promoted experiment is the iteration `next` would have made. finetune: the training
    options of this run (--augmentation, --depth-jitter, --anchor, --anchor-strength, --train-only, --lr;
    ink9um_finetune.finetune_options)."""
    steps = int(steps or config.section("ink9um")["finetune_steps"])
    st = iteration.load_state(sample)
    sc = archive.load(sample)
    cl, c9 = config.section("labels"), config.section("ink9um")
    cur = st["iteration"]                                  # the iteration the experiment is made on (`base` is
    ap = approaches.approach(model) if model else iteration.model_approach(st, cur)     # --base-labels)
    if checkpoint or sheets_of:
        return _read_only(sample, name, st, sc, ap, Path(checkpoint) if checkpoint else None, title, sheets_of)
    jf = iteration.start_iteration(st, ap, from_iteration)
    init = iteration.model_checkpoint(st, jf, ap)
    ja = iteration.iteration_arg(st, auto_from if auto_from is not None else cl.get("auto_from", "latest"), "--auto-from")
    auto = auto or cl["auto"]
    models = iteration.auto_models(models)
    level = float(ink_level) if ink_level is not None and auto in ("ink", "all") else None
    tier = tier or cl.get("auto_ink_tier") or "green"
    blend = float(c9.get("finetune_blend", 0.0) if blend is None else blend)
    root = paths.iterations(sample, "experiments", name)
    keep = {}
    only = iteration.auto_sheet_shorts(st, sc, auto_sheets) if auto != "none" else None
    base = iteration.iteration_arg(st, base, "--base-labels") if base is not None else None
    red = (iteration.no_ink_source(st, no_ink_from, no_ink_models, no_ink_level, ja, models)
           if auto in ("no-ink", "all") else None)
    comp = iteration.compile_all(sample, st, sc, write=lambda s: root / s.name, auto=auto, ink_level=level,
                                 drawings=drawings, auto_from=ja, priority=keep, models=models, tier=tier, band=band,
                                 auto_sheets=only, base=base, no_ink=red)
    lab = {n: (a, b) for n, (a, b, _) in comp.items() if b.any()}
    if not any(a.any() for a, _ in lab.values()):
        raise SystemExit("no ink label: paint green (certain ink) or blue (whole letters) in the training sheets' "
                         "__draw.png, or use --auto ink / all")
    for n, (_, _, s) in comp.items():
        log(f"experiment {name}: {sc.sheet(n).short}: {iteration.describe(s)}")

    summary = ink9um_finetune.run(sc, st, lab, cur + 1, steps, tag=f"exp_{name}_ink9um", init=init, keep=keep,
                                  drawn_weight=drawn_weight, ap=ap, max_ink_share=max_ink_share, options=finetune)
    targets = [e for e in iteration.entries(st, sc) if not (e.split == "training" and e.masked)]
    maps, used = _predict(sample, name, targets, summary, blend, ap)
    doc = {"sample": sample, "name": name, "approach": ap["label"], "base_iteration": cur, "from_iteration": jf,
           "auto_from_iteration": ja if auto != "none" else None, "drawings": drawings, "auto": auto,
           "auto_models": models if auto != "none" else None, "auto_sheets": only, "auto_ink_level": level,
           "auto_ink_tier": tier if auto in ("ink", "all") else None, "base_labels": base,
           **({"no_ink_source": red} if red else {}),
           "partial_band_mm": float(band if band is not None else cl["partial_band_mm"]),
           "blend": blend,
           "predicted_with": str(used),
           "per_sheet": {sc.sheet(n).short: s for n, (_, _, s) in comp.items()}, "finetune": summary}
    _finish(sample, root, doc, st, sc, lab, maps)
    log(f"experiment {name} done -> {root}")
    return root


def _read_only(sample: str, name: str, st: dict, sc, ap: dict, ck: Path | None, title: str | None,
               sheets_of: str | None = None) -> Path:
    """--checkpoint / --on: the weights `ck` (default approach `ap` as stored) on every sheet of this scroll or of
    `sheets_of`, no labels, no training."""
    stored = ck is None
    ck = approaches.stored_checkpoint(ap) if stored else ck
    if not ck.is_file():
        raise SystemExit(f"--checkpoint {ck}: no such file on this machine")
    root = paths.iterations(sample, "experiments", name)
    targets = _targets(st, sc, sheets_of)
    if not targets:
        raise SystemExit(f"--on {sheets_of}: no rendered sheet on this machine")
    maps, used = _predict(sample, name, targets, {"checkpoint": str(ck)}, 0.0, ap, sheets_of)
    doc = {"sample": sample, "name": name, "approach": ap["label"], "base_iteration": st["iteration"],
           "read_only": True, "sheets_of": sheets_of,
           "title": title or f"{ap['label']}, " + ("as stored" if stored else ck.name), "checkpoint": str(ck),
           "drawings": False, "auto": "none", "auto_models": None, "auto_ink_level": None, "blend": 0.0,
           "predicted_with": str(used), "per_sheet": {}, "finetune": None}
    _finish(sample, root, doc, st, sc, {}, maps)
    log(f"experiment {name} (read only) done -> {root}")
    return root


def redraw(sample: str, name: str) -> Path:
    """An experiment's images again from its maps (experiments/<name>/<sheet>/_maps/, on the GPU machine) with the
    current code and colours; its labels too when they were automatic only (made again the same way, seeded)."""
    root = paths.iterations(sample, "experiments", name)
    doc = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    st = iteration.load_state(sample)
    sc = archive.load(sample)
    lab = {}
    if not doc.get("drawings", True) and not doc.get("read_only"):
        comp = iteration.compile_all(sample, st, sc, write=lambda s: root / s.name, auto=doc["auto"],
                                     ink_level=doc.get("auto_ink_level"), drawings=False,
                                     auto_from=doc.get("auto_from_iteration") or 0, models=doc.get("auto_models"),
                                     auto_sheets=doc.get("auto_sheets"), no_ink=doc.get("no_ink_source"))
        lab = {n: (a, b) for n, (a, b, _) in comp.items() if b.any()}
    maps = {e.sheet.name: images.load_gray(root / e.sheet.name / "_maps" / "ink9um" / "prediction_forward.png")
            for e in _targets(st, sc, doc.get("sheets_of"))}
    _finish(sample, root, doc, st, sc, lab, maps)
    log(f"experiment {name} redrawn -> {root}")
    return root


def _finish(sample: str, root: Path, doc: dict, st: dict, sc, lab: dict, maps: dict) -> None:
    """Every sheet's images and numbers, experiment.json, report.md, all_sheets.jpg."""
    cl = config.section("labels")
    ap = approaches.approach(doc.get("approach", "A"))
    title = doc["title"] if doc.get("read_only") else f"{ap['label']} fine-tuned {doc['finetune']['steps']} steps" + (
        f", blended {doc['blend']:g} with {ap['label']}" if doc["blend"] > 0 else "")
    rs = doc.get("sheets_of") or sample
    pitch_um = archive.load(rs).pitch_um if doc.get("sheets_of") else sc.pitch_um
    sheets = []
    for e in _targets(st, sc, doc.get("sheets_of")):
        s = e.sheet
        rd = paths.data("renders", rs, s.name)
        zoom = None
        if s.name in lab:
            ink = lab[s.name][0] > 0
            m = labels.read_marks(iteration.draw_path(sample, s), ink.shape, cl) \
                if doc.get("drawings", True) and iteration.draw_path(sample, s).exists() else labels.Marks.empty(ink.shape)
            background = labels.paint(images.load_gray(rd / "ct_max.png"), m | labels.Marks(ink & ~m.ink, ink & False,
                                                                                             ink & False))
            ys, xs = np.nonzero(ink)
            mg = int(round(2000 / pitch_um))                                    # 2 mm around the labelled ink
            if ys.size:                                 # a sheet labelled with no ink only has no zoom
                zoom = (max(0, ys.min() - mg), min(ink.shape[0], ys.max() + mg + 1),
                        max(0, xs.min() - mg), min(ink.shape[1], xs.max() + mg + 1))
        else:
            background = iteration._view(e, images.load_gray(rd / "ct_surface.png"), None)
        r = _show(sample, doc["name"], e, maps[s.name], root, background, title, pitch_um, zoom,
                  doc.get("base_iteration", 0), rs)
        r["labelled"] = s.short in doc["per_sheet"]
        npz = root / s.name / "_maps" / "ink9um" / f"{ap['id']}.npz"
        r["certain"] = _a_beside_rule(sample, doc["name"], e, npz, iteration._valid(rs, s), pitch_um, title, ap, rs)
        sheets.append(r)
    doc["sheets"] = sheets
    (root / "experiment.json").write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    _report(root, doc)
    all_sheets(root)


def all_sheets(root: Path, max_width: int = 4400) -> Path:
    """<name>/all_sheets.jpg: every sheet's <short>__ink9um_A_certain.jpg (the fine-tuned A | the rules on the CT
    surface) in one image, at their common scale (1/4), held-out first, each titled with its sheet and split."""
    from PIL import Image, ImageDraw

    Image.MAX_IMAGE_PIXELS = None
    doc = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    tiles = []
    for t in doc["sheets"]:
        short = archive.sheet_short(doc.get("sheets_of") or doc["sample"], t["sheet"])
        f = root / t["sheet"] / f"{short}{'__ink9um_A_certain.jpg'}"
        if not f.exists():
            continue
        im = Image.open(f).convert("RGB")
        what = "held out, never trained on" if t["split"] == "validation" else (
            "training, labelled" if t.get("labelled") else "training, no labels") if t["split"] == "training" else (
            f"a sheet of {doc.get('sheets_of')}")
        band = 46
        tile = Image.new("RGB", (im.width, im.height + band), (255, 255, 255))
        tile.paste(im, (0, band))
        ImageDraw.Draw(tile).text((6, 8), f"{short} · {what} · > 0.5: {t['share_above_0.5']:.1%}", fill=(0, 0, 0),
                                  font=images._font(28))
        tiles.append(tile)
    gap, head = 24, 70
    rows, row, w = [], [], 0
    for t in tiles:                                     # rows filled left to right up to max_width
        if row and w + gap + t.width > max_width:
            rows.append(row)
            row, w = [], 0
        row.append(t)
        w += (gap if w else 0) + t.width
    if row:
        rows.append(row)
    W = max(sum(t.width for t in r) + gap * (len(r) - 1) for r in rows)
    H = head + sum(max(t.height for t in r) for r in rows) + gap * len(rows)
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    auto = {"no-ink": "automatic no ink", "ink": "automatic ink", "all": "automatic ink + no ink",
            "none": "no automatic labels"}[doc.get("auto", "none")]
    on = f" on the sheets of {doc['sheets_of']}" if doc.get("sheets_of") else ""
    what = f"{doc['title']}{on}, read only (no labels, no training)" if doc.get("read_only") else (
        f"{doc.get('approach', 'A')} fine-tuned {doc['finetune']['steps']} steps on {auto}"
        f"{'' if doc.get('drawings', True) else ' (no drawings)'}")
    ImageDraw.Draw(canvas).text((6, 14), f"{doc['sample']} · experiment {doc['name']}: {what} — per sheet: "
                                         "the model | its rules (green certain ink, orange very likely, "
                                         "red no ink)", fill=(0, 0, 0), font=images._font(34))
    y = head
    for r in rows:
        x = 0
        for t in r:
            canvas.paste(t, (x, y))
            x += t.width + gap
        y += max(t.height for t in r) + gap
    out = root / "all_sheets.jpg"
    canvas.save(out, quality=90)
    return out


def _sheet_rows(doc: dict) -> list[str]:
    rows = ["| sheet | split | labelled | mean probability | share above 0.5 | almost certain (mm²) | likely (mm²) |",
            "|---|---|---|---|---|---|---|"]
    for t in doc["sheets"]:
        split = {"validation": "held out", "training": "training"}.get(t["split"], f"of {doc.get('sheets_of')}")
        rows.append(f"| {archive.sheet_short(doc.get('sheets_of') or doc['sample'], t['sheet'])} | {split} | "
                    f"{'yes' if t['labelled'] else 'no'} | {t['mean_prob']} | {t['share_above_0.5']} | "
                    f"{t['certain']['almost_certain_mm2']} | {t['certain']['likely_mm2']} |")
    return rows


def _report(root: Path, doc: dict) -> None:
    if doc.get("read_only"):
        lines = [f"# Experiment {doc['name']} — {doc['sample']}", "",
                 f"Read only, made on iteration {doc.get('base_iteration', 0)}: {doc['title']} — the weights "
                 f"`{doc['checkpoint']}` read as {doc['approach']} (its views, forward and depth-reversed) on every "
                 + (f"sheet of {doc['sheets_of']} (its renders on this machine)" if doc.get("sheets_of") else "sheet")
                 + "; no labels, no training; the iterations are not touched (not promotable). The split column is "
                 "this scroll's: whether the weights ever saw a sheet depends on where they were trained.", ""]
        (root / "report.md").write_text("\n".join(lines + _sheet_rows(doc)) + "\n", encoding="utf-8")
        return
    f = doc["finetune"]
    who = ", ".join(doc.get("auto_models") or ["A"])
    auto = {"no-ink": f"automatic no ink (red of {who})", "ink": f"automatic ink (green of {who})",
            "all": f"automatic ink (green of {who}) and no ink (red of {who})", "none": "no automatic labels"}[doc["auto"]]
    jf, ja = doc.get("from_iteration", 0), doc.get("auto_from_iteration", 0)
    lines = [f"# Experiment {doc['name']} — {doc['sample']}", "",
             f"Made on iteration {doc.get('base_iteration', 0)}: {doc.get('approach', 'A')} fine-tuned from "
             + ("its stored model" if not jf else f"iteration {jf}'s model") + " on "
             + ("the drawings (green certain ink, orange very likely, red no ink, blue whole letters) and " if
                doc.get("drawings", True) else "") + f"{auto}" + (f" from iteration {ja}'s maps" if doc["auto"] != "none"
                                                                  else "")
             + " (labels.py, docs/METHOD.md); the iterations are not touched (`ink-iter promote` makes it the next "
               "iteration).", "",
             "| training sheet | ink: partial / letter / automatic (mm²) | no ink: red / letter box / automatic (mm²) | "
             "ignored around partial strokes (mm²) | strokes |", "|---|---|---|---|---|"]
    for short, s in doc["per_sheet"].items():
        lines.append(f"| {short} | {s['ink_partial_mm2']} / {s['ink_letter_mm2']} / {s['ink_auto_mm2']} | "
                     f"{s['no_ink_red_mm2']} / {s['no_ink_letter_box_mm2']} / {s['no_ink_auto_mm2']} | "
                     f"{s['ignored_band_mm2']} | {s['strokes']} |")
    lines += ["", f"- Fine-tune: {f['steps']} steps from `{f['init']}`, training loss "
                  f"{iteration._f(f.get('loss_first'), '.3f')} -> {iteration._f(f.get('loss_last'), '.3f')} "
                  f"({str(f.get('optimizer') or 'sgd').split(' ')[0].replace('sgd', 'SGD').replace('adamw', 'AdamW')} "
                  f"{f['learning_rate']}{', weight decay ' + format(f['weight_decay'], 'g') if f.get('weight_decay') else ''}, "
                  f"batch {f['batch_size']}, weight average {f['ema_decay']}, label smoothing "
                  f"{f['label_smoothing']}, {f['ink_px_left_out']} ink pixels left out of the loss by the ink-share cap); "
                  f"run `{f['run']}`.",
              f"- Training options: augmentation `{f.get('augmentation', 'spatial_only')}`, depth jitter "
              f"± {f.get('depth_jitter', 2)} layers"
              + (f", depth warp ± {f['depth_warp']:g} layers" if f.get('depth_warp') else "")
              + (f", D1's geometric / contact / ink augmentation `{f['geom_aug']}`" if f.get('geom_aug') else "")
              + (f", only {', '.join(f['train_only'])} trained"
                 + (f" ({f['hooks']['trained_parameters']:,} of {f['hooks']['all_parameters']:,} parameters)"
                    if (f.get('hooks') or {}).get('trained_parameters') else "") if f.get('train_only') else "")
              + (f", Selective Projection Decay λ {f['anchor']['strength']:g}"
                 + (f" (pulled back {f['hooks']['spd']['pulled_back']:,} of {f['hooks']['spd']['checked']:,} "
                    "tensor-steps)" if (f.get('hooks') or {}).get('spd') else "") if f.get('anchor') else "")
              + ".",
              f"- Predicted with `{doc['predicted_with']}`" + (f" (blend {doc['blend']:g} with A)." if doc["blend"] else "."),
              ""] + _sheet_rows(doc)
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
