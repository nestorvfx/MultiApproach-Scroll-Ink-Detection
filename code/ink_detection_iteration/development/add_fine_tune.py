"""One more approach fine-tuned INTO an existing iteration, on exactly that iteration's labels (2026-10-22, on
PHerc0211_Custom: "fine-tune approach D ... and approach C ... overwrite the iteration 1's rendering of them, because now
we'll have all the models fine-tuned in iteration 1"). `ink-iter next --model B,A,C,D` does the same in one go; this
adds an approach to an iteration that is already made, so the others are not trained again.

  labels    compiled as the iteration recorded them (state.json models[k]: drawings, auto, auto_models, ink level,
            auto_from, tier, band, auto sheets, base labels; iteration.compile_all) and checked against the labels it
            kept (history/<folder>/labels/<sheet>/: ink.png, supervision.png): they must be identical;
  fine-tune ink9um_finetune.run from the approach as stored (its own optimiser for D), `--steps` steps at the
            recipe's batch (config ink9um.finetune_batch_size, 16); runs/<sample>/<folder>_<approach>_ink9um/. A small GPU
            (`--batch B`, e.g. 8 on a 6 GB GPU) trains the same windows: steps x 16 / B, the learning rate scaled
            for the smaller batch (SGD linearly, Goyal et al. 2017: x B / 16; AdamW by the square root, Malladi et al.
            2022: x sqrt(B / 16)), the weight average's decay and the warm-up kept over the same windows (decay^(B / 16),
            warm-up x 16 / B): roughly the same run, not bit-for-bit;
  record    state.json models[k]: fine_tunes[<approach>], approaches (+ <approach>), steps per approach; the folder's
            approach token grows (iter_01_BA_... -> iter_01_BAC_...), history/<folder>/ renamed with it;
  reading   the approach's fine-tune on every sheet (its views, both depth directions) into the iteration's maps; E made
            again from its members' newest maps; the iteration's images, report, LINEAGE and latest/ again.
  --replace an approach the iteration fine-tuned already is fine-tuned again (e.g. longer: 2026-10-22, "fine
            tune approach A for twice as long ... and redo iteration 1"): the same labels, its record replaced (the old
            one kept in models[k]["replaced"]), its maps overwritten, the folder name unchanged; the run in
            runs/<sample>/<folder>_<approach>_s<steps>_ink9um/. With --resume <its checkpoint> the approach's run of the
            iteration is continued as a whole to --steps in all instead (the official trainer's resume).

  --dry-run   only compile and check the labels; --bench N: N steps into a throw-away run, timed, nothing recorded.
  --sheets    only these of the iteration's labelled sheets train it (the same labels there), recorded in its record.
  --drawing   its OWN labels instead of the iteration's (2026-10-25: "fine-tune approach C using those labels
              ... part of iteration 2"): the marks of this drawing alone (no automatic labels) on the one sheet --sheets
              names; kept in history/<folder>/labels_<approach>/<sheet>/, recorded as the fine-tune's `labels`, and
              said per approach in report.md / LINEAGE.md (`--dry-run`: into labels_preview/labels_<approach>/ only).
  --save-steps  earlier checkpoints of the run to keep too (in the run's steps, e.g. 1000).
usage: python development/add_fine_tune.py <sample> <approach> --steps N [--batch B] [--iteration K] [--replace]
       [--sheets S1,S2] [--drawing PNG] [--lr x] [--warmup-steps n] [--save-steps s] [--read-sheets S1,S2]
       [--dry-run] [--bench N]
  --lr / --warmup-steps  this run's learning rate (at batch 16) / warm-up; the defaults changed on 2026-10-25 (1/100 ->
              1/5 of the from-scratch peak), so re-making an earlier fine-tune needs its own values (its record's
              `recipe_learning_rate` / `warmup_steps`; or `development/rerun_job.py <its run>` repeats it exactly).
       (on Windows: source scripts/env_windows.sh; "$INK_PY" development/add_fine_tune.py ...)"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from ink_iter import approaches, archive, config, ink9um_finetune, iteration, paths
from ink_iter.log import log


def iteration_labels(sample: str, st: dict, sc, k: int) -> tuple[dict, dict]:
    """Iteration k's labels compiled again exactly as it recorded them, checked pixel for pixel against those it kept
    (labels_used): ({sheet name: (ink, supervision)}, compile_all's priority maps)."""
    m = st["models"][str(k)]
    scratch = paths.runs(sample, f"_labels_check_{m['folder']}")
    keep = {}
    comp = iteration.kept_labels(sample, st, sc, m["labels_of"], priority=keep) if m.get("labels_of") else         iteration.compile_all(sample, st, sc, write=lambda sh: scratch / sh.name, auto=m["auto"],
                                 ink_level=m.get("auto_ink_level"), drawings=m.get("drawings", True),
                                 auto_from=m.get("auto_from_iteration"), priority=keep, models=m.get("auto_models"),
                                 tier=m.get("auto_ink_tier") or "green", band=m.get("partial_band_mm"),
                                 auto_sheets=m.get("auto_sheets"), base=m.get("base_labels"),
                                 no_ink=m.get("no_ink_source"), tta=m.get("tta_labels"))
    lab = {n: (x, s) for n, (x, s, _) in comp.items() if s.any()}
    for name, (x, s) in lab.items():                         # against what the iteration trained on (labels_used)
        kept = iteration.base_labels(sample, k, sc.sheet(name))
        if kept is None:
            raise SystemExit(f"iteration {k} kept no labels for {name}")
        ink, no_ink = x > 0, (s > 0) & (x == 0)
        diff = int((ink != kept[0]).sum() + (no_ink != kept[1]).sum())
        if diff:
            raise SystemExit(f"{name}: the labels compiled now differ from iteration {k}'s by {diff} pixels; not the "
                             f"same labels (drawing or maps changed?)")
    shutil.rmtree(scratch, ignore_errors=True)
    log(f"labels of iteration {k} compiled again: " + ", ".join(
        f"{sc.sheet(n).short} ink {int(((x > 0) & s).sum()) * (sc.pitch_um / 1000) ** 2:.3f} / supervised "
        f"{int(s.sum()) * (sc.pitch_um / 1000) ** 2:.3f} mm²" for n, (x, s) in lab.items()))
    return lab, keep


def folder_name(folder: str, labs: list[str]) -> str:
    """The iteration's folder name with its approach token (the part made of approach letters only, e.g. `AB`) set to
    these approaches (`ABD`); unchanged when it has none."""
    parts = folder.split("_")
    at = next((i for i in range(2, len(parts)) if parts[i] and set(parts[i]) <= set("ABCDEF")
               and set(parts[i]) <= set(labs)), None)
    if at is None:
        return folder
    parts[at] = "".join(labs)
    return "_".join(parts)


def rename_history(sample: str, k: int, new_folder: str) -> bool:
    """history/<the iteration's folder> -> history/<new_folder>, recorded in state.json. Windows refuses while a
    window or viewer has the folder open (File Explorer inside it, WinError 5): retried for a few minutes, then the
    folder keeps its name and False (iter2_finish.py renames once at the end; nothing else depends on the name)."""
    st = iteration.load_state(sample)
    m = st["models"][str(k)]
    old = m["folder"]
    if new_folder == old:
        return True
    src, dst = paths.iterations(sample, "history", old), paths.iterations(sample, "history", new_folder)
    if dst.exists():
        raise SystemExit(f"{dst} exists")
    for wait in (5, 15, 30, 60, 0):
        try:
            src.rename(dst)
            break
        except PermissionError as err:
            if not wait:
                log(f"history/{old} is in use (a File Explorer window or viewer inside it?): it keeps its name for "
                    f"now ({new_folder} wanted)")
                return False
            log(f"{src.name}: in use ({err.strerror}); renaming again in {wait} s")
            time.sleep(wait)
    m["folder"] = new_folder
    st["models"][str(k)] = m
    iteration.save_state(sample, st)
    log(f"iteration {k}: history/{old} -> history/{new_folder}")
    return True


def dir_labels(sc, d: Path, lab_ap: str, note: str | None) -> tuple[dict, dict, dict]:
    """--labels-dir: labels made beforehand (development/tta_labels_set.py: <d>/<sheet>/labels.npz with ink, supervision,
    the loss priority; <short>__labels.json; made_by.json): ({name: (ink, supervision)}, keep, the record's labels)."""
    lab, keep, per = {}, {}, {}
    for f in sorted(d.glob("*/labels.npz")):
        n = f.parent.name
        with np.load(f) as z:
            lab[n], keep[n] = (z["ink"], z["supervision"]), z["priority"]
        js = next(f.parent.glob("*__labels.json"), None)
        per[sc.sheet(n).short] = json.loads(js.read_text(encoding="utf-8")) if js else {}
    if not lab:
        raise SystemExit(f"--labels-dir {d}: no <sheet>/labels.npz")
    mb = d / "made_by.json"
    made = json.loads(mb.read_text(encoding="utf-8")).get("command") if mb.exists() else None
    rec = {"kind": note or "own labels made beforehand", "made_by": made, "sheets": list(per),
           "kept": d.name + "/" if d.parent.parent.name == "history" else str(d), "per_sheet": per}
    log(f"{lab_ap}: its own labels from {d}: " + "; ".join(f"{k} ink {v.get('ink_mm2')} / no ink {v.get('no_ink_mm2')} mm²"
                                                         for k, v in per.items()))
    return lab, keep, rec


def drawing_labels(sample: str, st: dict, sc, k: int, drawing: Path, sheet: str, lab_ap: str,
                   dry: bool = False) -> tuple[dict, dict, dict]:
    """`--drawing`: this approach's own labels, the drawing's marks alone on one training sheet (no automatic labels;
    labels.compile_labels as for any drawing: letter boxes, the band around partial strokes ignored, the edge rim), kept
    in history/<folder>/labels_<approach>/<sheet>/ beside the iteration's labels/: ({name: (ink, supervision)}, keep,
    the record's `labels`). `dry`: into labels_preview/labels_<approach>/ instead, nothing in history."""
    from ink_iter import images, labels
    from ink_iter.ink9um_finetune import DRAWN

    s = sc.sheet(sheet)
    if s.name == st["holdout"]:
        raise SystemExit(f"{s.short} is the held-out sheet: never labelled")
    cl = config.section("labels")
    valid = iteration._valid(sample, s)
    blank = iteration._blank(sample, s)
    m = labels.read_marks(drawing, valid.shape, cl)
    lab, sup, stats = labels.compile_labels(m, valid, blank if blank is not None else np.zeros_like(valid),
                                            st["pitch_um"], cl)
    pr = np.zeros(valid.shape, np.float32)
    pr[m.ink | m.no_ink | labels.letter_boxes(m.letter, cl["letter_gap_mm"] * 1000 / st["pitch_um"])] = DRAWN
    d = (paths.iterations(sample, "labels_preview", f"labels_{lab_ap}") if dry
         else iteration.history_dir(sample, k) / f"labels_{lab_ap}") / s.name
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(drawing, d / f"{s.short}__labels_drawn.png")
    view = labels.training_view(images.load_gray(paths.data("renders", sample, s.name, "ct_surface.png")), lab, sup)
    images.save_rgb(d / f"{s.short}__labels_used.png", view)
    stats = {**stats, "auto": "none", "drawings": True, "partial_band_mm": float(cl["partial_band_mm"])}
    (d / f"{s.short}__labels.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    log(f"{lab_ap}: its own labels, the drawing {drawing.name} alone on {s.short}: ink {stats['ink_mm2']} mm², no ink "
        f"{stats['no_ink_mm2']} mm² (supervised {stats['supervised_mm2']} mm²) -> {d}")
    rec = {"kind": "drawing only (no automatic labels)", "drawing": str(d / f"{s.short}__labels_drawn.png"),
           "drawn_from": str(drawing), "sheets": [s.short],
           "kept": f"labels_{lab_ap}/", "per_sheet": {s.short: stats}}
    return {s.name: (lab, sup)}, {s.name: pr}, rec


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("sample"); a.add_argument("approach")
    a.add_argument("--steps", type=int, required=True)
    a.add_argument("--batch", type=int, default=None, help="windows per step (default config ink9um.finetune_batch_size)")
    a.add_argument("--iteration", type=int, default=None)
    a.add_argument("--replace", action="store_true", help="fine-tune again an approach the iteration fine-tuned")
    a.add_argument("--resume", default=None, help="with --replace: the approach's checkpoint in this iteration, "
                   "continued as a whole (weights, optimiser, schedule, weight average, step) to --steps in all")
    a.add_argument("--sheets", default=None, help="train on these of the iteration's labelled sheets only (comma-"
                   "separated short names; recorded with the fine-tune); default: all of them")
    a.add_argument("--forward-only", action="store_true", help="read in the forward depth order only")
    a.add_argument("--read-sheets", default=None, help="read only these sheets with the fine-tune (comma-separated "
                   "short names); default: every sheet")
    a.add_argument("--drawing", default=None, help="this approach's own labels: the marks of this drawing (a sheet's "
                   "__draw.png) alone, on the one sheet --sheets names, instead of the iteration's labels")
    a.add_argument("--labels-dir", default=None, help="its OWN labels made beforehand: <dir>/<sheet>/labels.npz "
                   "(development/tta_labels_set.py, e.g. into history/<folder>/labels_<approach>/), kept there")
    a.add_argument("--labels-note", default=None, help="with --labels-dir: what they are, for the record and report")
    a.add_argument("--lr", type=float, default=None, help="the learning rate at the recipe's batch (16; scaled for "
                   "--batch like the default); default: the approach's (config ink9um.finetune_learning_rate, D's own)")
    a.add_argument("--warmup-steps", type=int, default=None, help="the warm-up in the run's steps (default: max(config "
                   "ink9um.finetune_warmup_steps, finetune_warmup_fraction x the run's steps), scaled for --batch)")
    a.add_argument("--save-steps", default=None, help="earlier steps to keep a checkpoint at too (comma-separated, "
                   "in the run's steps)")
    a.add_argument("--dry-run", action="store_true"); a.add_argument("--bench", type=int, default=0)
    o = a.parse_args()
    sample = o.sample
    config.use_sample(sample)
    st = iteration.load_state(sample)
    sc = archive.load(sample)
    k = st["iteration"] if o.iteration is None else int(o.iteration)
    m = st["models"][str(k)]
    ap = approaches.approach(o.approach.upper())
    lab_ap = ap["label"]
    if ap.get("combine"):
        raise SystemExit(f"{lab_ap} is the mean of other approaches; it has no model to fine-tune")
    steps, options, scaled = ink9um_finetune.smaller_batch(int(o.steps), o.batch, ap, lr=o.lr)   # the same windows
    if o.warmup_steps is not None:
        options = {**(options or {}), "warmup_steps": int(o.warmup_steps)}
    again = lab_ap in (m.get("fine_tunes") or {})
    if again and not o.replace:
        raise SystemExit(f"iteration {k} already fine-tuned {lab_ap} (--replace fine-tunes it again)")
    if o.replace and not again:
        raise SystemExit(f"iteration {k} did not fine-tune {lab_ap}: nothing to replace")

    # the iteration's labels, compiled again exactly as recorded, and checked against those it kept
    old_folder = m["folder"]
    only, own = None, None
    if o.labels_dir:                                           # its own labels, made beforehand
        lab, keep, own = dir_labels(sc, Path(o.labels_dir), lab_ap, o.labels_note)
        only = own["sheets"]
        if o.dry_run:
            return 0
    elif o.drawing:                                            # its own labels: one drawing on one sheet
        if not o.sheets or "," in o.sheets:
            raise SystemExit("--drawing needs --sheets <the one sheet it was drawn on>")
        only = [o.sheets.strip()]
        lab, keep, own = drawing_labels(sample, st, sc, k, Path(o.drawing).resolve(), only[0], lab_ap, dry=o.dry_run)
        if o.dry_run:
            return 0
    else:
        lab, keep = iteration_labels(sample, st, sc, k)
    if o.sheets and not o.drawing and not o.labels_dir:        # a subset of the iteration's labelled sheets
        only = [x.strip() for x in o.sheets.split(",") if x.strip()]
        names = {sc.sheet(x).name for x in only}
        if names - set(lab):
            raise SystemExit(f"--sheets {sorted(names - set(lab))}: not labelled in iteration {k}")
        lab = {n: v for n, v in lab.items() if n in names}
        keep = {n: v for n, v in keep.items() if n in names}
        log(f"{lab_ap}: trained on {', '.join(only)} only")

    if o.dry_run:
        return 0
    if o.resume and not (o.replace and Path(o.resume).is_file()):
        raise SystemExit("--resume <checkpoint> continues the approach's own run of this iteration: with --replace")
    init = Path(o.resume).resolve() if o.resume else iteration.model_checkpoint(st, 0, ap)
    if o.bench:                                                # timing only: nothing recorded, the run removed
        t0 = time.time()
        r = ink9um_finetune.run(sc, st, lab, k, o.bench, init=init, tag=f"_bench_{lab_ap}", keep=keep, ap=ap,
                                max_ink_share=m.get("max_ink_share"), options=options)   # the run's scaled rate
        log(f"bench {lab_ap}: {o.bench} steps, batch {r['batch_size']}, {time.time() - t0:.0f} s in all "
            f"(incl. start-up; see its train.log for the step rate)")
        return 0

    # the folder name grows by the approach (its approach token); a replacement keeps it
    labs = list(m.get("approaches") or [m.get("approach", "A")])
    if not again:
        labs.append(lab_ap)
    new_folder = folder_name(old_folder, labs)

    # the fine-tune, from the approach as stored, with its own optimiser (config references <id>.finetune)
    tag = f"{new_folder}_{lab_ap}_s{steps}_ink9um" if again else f"{new_folder}_{lab_ap}_ink9um"
    run = ink9um_finetune.run(sc, st, lab, k, steps, init=init, tag=tag, keep=keep,
                              drawn_weight=None, ap=ap, max_ink_share=m.get("max_ink_share"), options=options,
                              resume=bool(o.resume),
                              save_steps=[int(x) for x in o.save_steps.split(",")] if o.save_steps else None)
    rename_history(sample, k, new_folder)                     # once the run succeeded; kept as is while in use
    st = iteration.load_state(sample)
    m = st["models"][str(k)]
    old = m.get("steps")
    per = dict(old) if isinstance(old, dict) else {x: old for x in (labs if again else labs[:-1])}
    rec = {**run, "from_iteration": 0, "added_by": "development/add_fine_tune.py", **({"sheets": only} if only else {}), **({"labels": own} if own else {}),
           **({"batch_scaled": scaled} if scaled else {})}
    if again:                                                  # the old record kept beside the new one
        m.setdefault("replaced", []).append({"approach": lab_ap, "steps": per.get(lab_ap),
                                             "record": m["fine_tunes"][lab_ap], "replaced": iteration._now()})
        if m.get("approach") == lab_ap:                        # the iteration's model: its main record too
            m["ink9um"] = rec
    m.setdefault("fine_tunes", {})[lab_ap] = rec
    m["approaches"] = labs
    per[lab_ap] = steps
    m["steps"] = per
    st["models"][str(k)] = m
    iteration.save_state(sample, st)
    log(f"iteration {k}: {lab_ap} fine-tuned {steps} steps (batch {run['batch_size']})"
        + (" again (the earlier record in replaced)" if again else "") + f" -> {run['checkpoint']}")

    # its reading of every sheet, E again, the iteration's images, report, LINEAGE and latest/
    iteration._ink9um_predict_all(sample, k, run["checkpoint"], ap=ap,
                                  sheets=o.read_sheets.split(",") if o.read_sheets else None,
                                  forward_only=o.forward_only)
    iteration._write_combined(sample, k)
    iteration.compose(sample, k)
    st = iteration.load_state(sample)
    if st["iteration"] == k:
        iteration.refresh_latest(sample, k)
    iteration.write_report(sample, k)
    iteration.write_lineage(sample)
    log(f"iteration {k} now fine-tunes {', '.join(labs)}; images and report made again")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
