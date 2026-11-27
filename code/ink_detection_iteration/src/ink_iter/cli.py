"""`ink-iter <command>` — see README.md for the order in which they are run."""
from __future__ import annotations

import argparse
import sys


def _sample(scroll: str) -> str:
    """'1218' / 'PHerc1218' -> 'PHerc1218' (the archive and folder name)."""
    return scroll if scroll.startswith("PHerc") else f"PHerc{scroll}"


def cmd_doctor(a) -> int:
    from ink_iter import doctor

    return doctor.run()


def cmd_download(a) -> int:
    from ink_iter import archive

    archive.download(_sample(a.scroll), repo=a.repo or archive.REPO, folder=a.folder, force=a.force)
    return 0


def _rows(v: str | None):
    if not v:
        return None
    a, b = v.split(":")
    return int(a), int(b)


def cmd_init(a) -> int:
    from ink_iter import iteration

    if a.add_training is not None:
        iteration.add_training(_sample(a.scroll), a.add_training or None)
        return 0
    iteration.init(_sample(a.scroll), holdout=a.holdout, force=a.force, holdout_rows=_rows(a.holdout_rows),
                   holdout_area_mm2=a.holdout_area, holdout_from=a.holdout_from, dry_run=a.dry_run)
    return 0


def cmd_render(a) -> int:
    from ink_iter import render

    render.render_scroll(_sample(a.scroll), sheets=a.sheets, force=a.force)
    return 0


def cmd_predict(a) -> int:
    from ink_iter import iteration

    iteration.predict(_sample(a.scroll), k=a.iteration, ink9um=not a.no_ink9um)
    return 0


def cmd_ink9um(a) -> int:
    from ink_iter import iteration

    iteration.ink9um(_sample(a.scroll))
    return 0


def cmd_start(a) -> int:
    from ink_iter import iteration, render

    s = _sample(a.scroll)
    render.render_scroll(s)
    iteration.init(s, holdout=a.holdout, holdout_rows=_rows(a.holdout_rows), holdout_area_mm2=a.holdout_area,
                   holdout_from=a.holdout_from)
    iteration.predict(s, k=0, ink9um=not a.no_ink9um)
    iteration.print_status(s)
    return 0


def cmd_labels(a) -> int:
    from ink_iter import iteration

    iteration.check_labels(_sample(a.scroll), auto=a.auto, ink_level=a.ink_level, auto_from=a.auto_from,
                           drawings=_drawings(a), models=a.auto_models, tier=a.auto_ink_tier,
                           band=a.partial_band_mm, auto_sheets=a.auto_sheets, base=a.base_labels,
                           no_ink_from=a.no_ink_from, no_ink_models=a.no_ink_models, no_ink_level=a.no_ink_level,
                           tta=_tta_opt(a))
    return 0


def cmd_next(a) -> int:
    from ink_iter import iteration

    iteration.next_iteration(_sample(a.scroll), steps=a.steps, auto=a.auto, ink_level=a.ink_level,
                             from_iteration=a.from_iteration, auto_from=a.auto_from, drawings=_drawings(a),
                             drawn_weight=a.drawn_weight, labelled_by=a.labelled_by, model=a.model,
                             models=a.auto_models, tier=a.auto_ink_tier,
                             band=a.partial_band_mm, max_ink_share=a.max_ink_share, auto_sheets=a.auto_sheets,
                             base=a.base_labels, no_ink_from=a.no_ink_from, no_ink_models=a.no_ink_models,
                             no_ink_level=a.no_ink_level, batch=a.batch,
                             save_steps=[int(x) for x in a.save_steps.split(",") if x.strip()] if a.save_steps else None,
                             tta=_tta_opt(a), read_sheets=a.read_sheets.split(",") if a.read_sheets else None,
                             forward_only=a.forward_only,
                             labels_of=[int(x) for x in a.labels_of.split(",") if x.strip()] if a.labels_of else None)
    return 0


def cmd_experiment(a) -> int:
    from ink_iter import experiment

    experiment.run(_sample(a.scroll), a.name, a.steps, auto=a.auto, ink_level=a.ink_level, blend=a.blend,
                   drawings=_drawings(a), from_iteration=a.from_iteration, auto_from=a.auto_from,
                   drawn_weight=a.drawn_weight, model=a.model, models=a.auto_models, checkpoint=a.checkpoint,
                   title=a.title, sheets_of=_sample(a.on) if a.on else None, auto_sheets=a.auto_sheets,
                   tier=a.auto_ink_tier, band=a.partial_band_mm, max_ink_share=a.max_ink_share,
                   base=a.base_labels, no_ink_from=a.no_ink_from, no_ink_models=a.no_ink_models,
                   no_ink_level=a.no_ink_level,
                   finetune={"augmentation": a.augmentation, "depth_jitter": a.depth_jitter,
                             "depth_warp": a.depth_warp, "geom_aug": a.geom_aug, "anchor": a.anchor,
                             "anchor_strength": a.anchor_strength, "train_only": a.train_only,
                             "learning_rate": a.lr, "optimizer": a.optimizer, "weight_decay": a.weight_decay,
                             "ema_decay": a.ema_decay})
    return 0


def cmd_promote(a) -> int:
    from ink_iter import iteration

    iteration.promote(_sample(a.scroll), a.experiment)
    return 0


def cmd_tta(a) -> int:
    from ink_iter import tta

    tta.run(_sample(a.scroll), a.iteration, a.sheets.split(",") if a.sheets else None)
    return 0


def cmd_redraw(a) -> int:
    if a.experiment:
        from ink_iter import experiment

        experiment.redraw(_sample(a.scroll), a.experiment)
    else:
        from ink_iter import iteration

        iteration.redraw(_sample(a.scroll))
    return 0


def cmd_rollback(a) -> int:
    from ink_iter import iteration

    iteration.rollback(_sample(a.scroll), a.iteration)
    return 0


def cmd_grid_marks(a) -> int:
    from ink_iter import gridmarks

    gridmarks.transfer(_sample(a.scroll), dry_run=a.dry_run)
    return 0


def cmd_status(a) -> int:
    from ink_iter import iteration

    iteration.print_status(_sample(a.scroll))
    return 0


def _auto_args(p) -> None:
    p.add_argument("--auto", choices=("no-ink", "ink", "all", "none"), default=None,
                   help="automatic labels beside the drawings (default: config labels.auto, no-ink): no-ink = the "
                        "almost-certainly-not-ink rule's pixels (up to 3 x the ink); ink = the almost-certain ink "
                        "areas; all = both; none")
    p.add_argument("--auto-models", default=None, metavar="A,C",
                   help="the approaches whose rules give the automatic labels (default: config labels.auto_models, A): "
                        "ink = any one's green, no ink = any one's red, disagreements left out")
    p.add_argument("--ink-level", type=float, default=None,
                   help="automatic ink at or above this for every approach (default: each one's own green threshold)")
    p.add_argument("--auto-from", type=int, default=None,
                   help="the iteration whose maps give the automatic labels (default: config labels.auto_from = the "
                        "current iteration)")
    p.add_argument("--no-drawings", action="store_true",
                   help="the automatic labels alone: the training sheets' drawings are left out")
    p.add_argument("--drawing-sheets", default=None, metavar="SHEET[,SHEET]",
                   help="only these training sheets' drawings (short names); the others' are left out (with "
                        "--auto-sheets the same sheets: only they train)")
    p.add_argument("--auto-sheets", default=None, metavar="SHEET[,SHEET]",
                   help="the automatic labels only on these training sheets (short names); the others train on "
                        "their drawings alone (default: every training sheet)")
    p.add_argument("--base-labels", type=int, default=None, metavar="K",
                   help="keep the labels iteration K trained on and add the drawings and automatic labels to them "
                        "(ink always wins; the folder says _baseKK)")
    p.add_argument("--no-ink-from", type=int, default=None, metavar="K",
                   help="the automatic no ink from iteration K's maps (default: --auto-from's); with --no-ink-models / "
                        "--no-ink-level it has its own source (the folder says _redKK<models><level>)")
    p.add_argument("--no-ink-models", default=None, metavar="A,B,C,D",
                   help="the approaches whose red gives the automatic no ink (default: --auto-models)")
    p.add_argument("--no-ink-level", type=float, default=None,
                   help="the automatic no ink at or below this probability for every one of them, within the rule's "
                        "± radius (default: each one's own red threshold)")


def _tta_args(p) -> None:
    p.add_argument("--tta-labels", action="store_true",
                   help="the automatic labels from the TTA readings (ink-iter tta; docs/METHOD.md 6.2) instead of "
                        "--auto: ink where >= --tta-ink-views views agree, no ink where >= --tta-red-panels panels are "
                        "red, about 3 x the ink per sheet, the shortfall borrowed from other sheets")
    p.add_argument("--tta-from", type=int, default=None, help="the iteration whose TTA maps give them (config tta.labels)")
    p.add_argument("--tta-ink-views", type=int, default=None,
                   help="ink where at least this many of the views agree (default config tta.labels, 2; 1 = any view)")
    p.add_argument("--tta-red-panels", type=int, default=None,
                   help="no ink where at least this many of AM, AU, BU, CU, DU are red (default config tta.labels, 4)")
    p.add_argument("--tta-no-borrow", action="store_true",
                   help="each sheet's no ink from its own pool only (no borrowing from other sheets)")


def _drawings(a):
    """The drawings that train: all (True), none (--no-drawings) or those of --drawing-sheets (a list of names)."""
    if getattr(a, "drawing_sheets", None):
        return [x.strip() for x in a.drawing_sheets.split(",") if x.strip()]
    return not a.no_drawings


def _tta_opt(a) -> dict | None:
    if not getattr(a, "tta_labels", False):
        return None
    return {"from": a.tta_from, "ink_views": a.tta_ink_views, "red_panels": a.tta_red_panels,
            **({"borrow": False} if a.tta_no_borrow else {})}


def _tier_args(p) -> None:
    p.add_argument("--auto-ink-tier", choices=("green", "orange"), default=None,
                   help="automatic ink from each approach's green tier (almost certain) or orange tier (very likely, "
                        "e.g. A 0.6, C 0.665) (default: config labels.auto_ink_tier, green)")
    p.add_argument("--partial-band-mm", type=float, default=None,
                   help="the band around your green strokes kept free of automatic no ink, for this run (default: "
                        "config labels.partial_band_mm, 1; e.g. 3 when the green marks are small parts of letters)")


def _steps(v: str) -> str:
    """--steps of `next`: one number for every approach, or per approach (A=300,C=300,B=500)."""
    if v.strip().isdigit():
        return v.strip()
    try:
        per = {k.strip().upper(): int(n) for k, n in (x.split("=", 1) for x in v.split(",") if x.strip())}
    except ValueError:
        per = {}
    if not per or any(k not in _trainable() or n <= 0 for k, n in per.items()):
        raise argparse.ArgumentTypeError(f"{v!r}: a number, or steps per approach, e.g. A=300,C=300,B=500")
    return ",".join(f"{k}={n}" for k, n in per.items())


def _trainable() -> list[str]:
    """The approaches with a model of their own: A, B, C, D and any other the configuration names (e.g. D1, config
    references); E is their mean, never fine-tuned."""
    from ink_iter import approaches

    return ["A"] + [r["label"].upper() for r in approaches.references() if not r.get("combine")]


def _models(v: str) -> str:
    """--model of `next`: one approach or several, comma-separated (A, B, C, D; E is their mean, never fine-tuned)."""
    labs = [x.strip().upper() for x in v.split(",") if x.strip()]
    have = _trainable()
    if not labs or any(x not in have for x in labs):
        raise argparse.ArgumentTypeError(f"{v!r}: one or more of {', '.join(have)}, comma-separated")
    return ",".join(labs)


def _model(v: str) -> str:
    """--model of `experiment`: one approach with a model of its own."""
    lab = v.strip().upper()
    if lab not in _trainable():
        raise argparse.ArgumentTypeError(f"{v!r}: one of {', '.join(_trainable())}")
    return lab


def _model_arg(p, several: bool = False) -> None:
    if several:
        p.add_argument("--model", default=None, type=_models, metavar="A[,C]",
                       help="the approaches fine-tuned, each on the same labels (e.g. A,C; the first is the "
                            "iteration's model; default: those the current iteration fine-tuned; A at iteration 0)")
    else:
        p.add_argument("--model", default=None, type=_model, metavar="A|B|C|D",
                       help="the approach fine-tuned (default: the approach of the current iteration's model; A at "
                            "iteration 0)")


def _weight_arg(p) -> None:
    p.add_argument("--drawn-weight", type=float, default=None,
                   help="the loss weight of every pixel you drew (green, blue, red, a whole letter's box) against an "
                        "automatic label's 1, for this run only (default: config ink9um.finetune_drawn_weight)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ink-iter", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("doctor", help="GPU + the 9 µm models (A, B, C, D) predict a synthetic surface")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("download", help="the scroll's extracted sheets from the dataset repo (HF_TOKEN)")
    p.add_argument("scroll")
    p.add_argument("--repo", default=None, help="the Hugging Face dataset holding the archives (default: INK_SHEETS_REPO)")
    p.add_argument("--folder", default=None, help="folder in the repo (default: prize_scrolls_first_letters/v2 for "
                                                  "<scroll>_main, else prize_scrolls_first_letters)")
    p.add_argument("--force", action="store_true", help="download and unpack again")
    p.set_defaults(fn=cmd_download)

    def split_args(p):
        p.add_argument("--holdout", default=None, help="held-out sheet (default: the largest sheet >= 4 cm2)")
        p.add_argument("--holdout-rows", default=None, metavar="A:B",
                       help="hold out only these pixel rows of that sheet; the rest of it trains")
        p.add_argument("--holdout-area", type=float, default=None, metavar="MM2",
                       help="hold out the band of rows holding this area (from --holdout-from); the rest trains")
        p.add_argument("--holdout-from", choices=("top", "bottom"), default="top")

    p = sub.add_parser("start", help="render + init + iteration 0 (the 9 µm approaches A, B, C, D)")
    p.add_argument("scroll")
    split_args(p)
    p.add_argument("--no-ink9um", action="store_true", help="skip the 9 µm approaches")
    p.set_defaults(fn=cmd_start)

    p = sub.add_parser("init", help="the training / validation split and its guard")
    p.add_argument("scroll")
    split_args(p)
    p.add_argument("--force", action="store_true", help="change the split (only before any label is drawn)")
    p.add_argument("--dry-run", action="store_true", help="print the split and the guard's numbers, change nothing")
    p.add_argument("--add-training", nargs="*", default=None, metavar="SHEET",
                   help="add these sheets outside the split (default: all of them) as training sheets; the held-out "
                        "sheet and the drawings stay (allowed after labels were drawn)")
    p.set_defaults(fn=cmd_init)

    p = sub.add_parser("render", help="fetch the CT around every sheet and render its surface volume")
    p.add_argument("scroll")
    p.add_argument("--sheets", nargs="*", default=None)
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_render)

    p = sub.add_parser("predict", help="predict every sheet with an iteration's model (default: the current one)")
    p.add_argument("scroll")
    p.add_argument("--iteration", type=int, default=None)
    p.add_argument("--no-ink9um", action="store_true", help="skip the 9 µm approaches")
    p.set_defaults(fn=cmd_predict)

    p = sub.add_parser("ink9um", help="iteration 0's 9 µm approaches on every sheet: pipeline A (config ink9um) and "
                                      "B, C and D (config references), then the comparison images")
    p.add_argument("scroll")
    p.set_defaults(fn=cmd_ink9um)

    p = sub.add_parser("labels", help="read your drawings in latest/training and report what training would use")
    _tier_args(p)
    p.add_argument("scroll")
    _auto_args(p)
    _tta_args(p)
    p.set_defaults(fn=cmd_labels)

    p = sub.add_parser("next", help="labels -> a model fine-tuned on them -> every sheet predicted: the next iteration")
    _tier_args(p)
    p.add_argument("scroll")
    _model_arg(p, several=True)
    p.add_argument("--steps", type=_steps, default=None,
                   help="fine-tuning steps: one number for every approach, or per approach (A=300,C=300,B=500) "
                        "(default: config ink9um.finetune_steps)")
    _auto_args(p)
    _tta_args(p)
    p.add_argument("--labels-of", default=None, metavar="K1,K2",
                   help="the labels these iterations trained on, exactly (runs/<tag>/labels/<sheet>/: each training sheet "
                        "from the newest of them that labelled it), instead of compiling labels")
    p.add_argument("--forward-only", action="store_true",
                   help="read the new fine-tunes in the forward depth order only (no depth-reversed reading, no cut)")
    p.add_argument("--read-sheets", default=None, metavar="S1,S2",
                   help="read only these sheets with the new fine-tunes (short names, e.g. site3s1_QX58,"
                        "site1s2_sel_v3final); the others show their newest earlier reading (default: every sheet)")
    p.add_argument("--from", dest="from_iteration", type=int, default=None,
                   help="the iteration whose weights of that approach the fine-tune starts from (default: its newest "
                        "fine-tune; 0 = as stored)")
    _weight_arg(p)
    p.add_argument("--labelled-by", default="you", choices=("you", "llm"),
                   help="who drew the marks: you (default) or llm (the AI agent; the folder name ends in _llm)")
    p.add_argument("--max-ink-share", type=float, default=None,
                   help="this run's cap on ink among the supervised pixels (default: config "
                        "ink9um.finetune_max_ink_share, 0.25); 0 = off: every label trains")
    p.add_argument("--batch", type=int, default=None,
                   help="windows per step on a small GPU (e.g. 8 on a 6 GB GPU): --steps stay the recipe batch's, "
                        "run as steps x 16 / batch, the learning rate, weight average and warm-up scaled "
                        "(ink9um_finetune.smaller_batch)")
    p.add_argument("--save-steps", default=None, metavar="S[,S]",
                   help="earlier steps (in --steps' units) to keep a checkpoint at too (runs/.../run/ckpt_<step>.pth)")
    p.set_defaults(fn=cmd_next)

    p = sub.add_parser("experiment", help="a model fine-tuned on the current labels, every sheet predicted -> "
                                          "experiments/<name>/ (iterations untouched)")
    p.add_argument("scroll")
    p.add_argument("--name", required=True, help="the experiment's folder under experiments/")
    _model_arg(p)
    p.add_argument("--steps", type=int, default=None, help="default: config ink9um.finetune_steps")
    _auto_args(p)
    _tier_args(p)
    p.add_argument("--max-ink-share", type=float, default=None,
                   help="this run's cap on ink among the supervised pixels (default: config "
                        "ink9um.finetune_max_ink_share, 0.25); 0 = off: every label trains")
    p.add_argument("--blend", type=float, default=None,
                   help="predict with (1 - b) x fine-tuned + b x the approach as stored (default: config "
                        "ink9um.finetune_blend, 0 = off)")
    p.add_argument("--from", dest="from_iteration", type=int, default=None,
                   help="the iteration whose weights of that approach the fine-tune starts from (default: its newest "
                        "fine-tune; 0 = as stored)")
    _weight_arg(p)
    p.add_argument("--checkpoint", default=None,
                   help="read only: these weights of the approach (--model) on every sheet instead of a fine-tune (no "
                        "labels, no training; e.g. a model of the archive)")
    p.add_argument("--on", default=None, metavar="SCROLL",
                   help="read only: the sheets of this scroll (its renders on this machine, e.g. the archive's first "
                        "extraction) with --checkpoint or the approach as stored, into this scroll's experiments/")
    p.add_argument("--title", default=None, help="read only: the model's name in the images and the report")
    p.add_argument("--augmentation", default=None, choices=("spatial_only", "curated", "default",
                                                             "spatial_intensity_no_clip", "none"),
                   help="the fine-tune's augmentation (default: config ink9um.finetune_augmentation, spatial_only); "
                        "curated = the graph the stored models were trained with")
    p.add_argument("--depth-jitter", type=int, default=None,
                   help="the window's random depth shift in training, ± layers (default: config "
                        "ink9um.finetune_depth_jitter, 2 = the recipe's)")
    p.add_argument("--depth-warp", type=float, default=None,
                   help="with --augmentation curated: each window re-sampled along depth by a smooth offset field of "
                        "up to ± this many layers, as a mesh drifting off the recto face (default: config "
                        "ink9um.finetune_depth_warp, 0 = off)")
    p.add_argument("--geom-aug", default=None, metavar="SPEC",
                   help="with --augmentation curated: approach D1's geometric, contact and ink augmentations "
                        "(ink9um_geom_aug.py: contact, flatten / voxel / thickness scale, oblique, ink contrast, "
                        "low-pass, depth blur, warps; at most two strong draws per window): `default` = D1's mix, a "
                        "JSON file or string overrides it, `off` (default: config ink9um.finetune_geom_aug, off)")
    p.add_argument("--anchor", default=None, choices=("none", "spd"),
                   help="keep the weights near the start: spd = Selective Projection Decay (default: config "
                        "ink9um.finetune_anchor, none)")
    p.add_argument("--anchor-strength", type=float, default=None,
                   help="SPD's λ (default: config ink9um.finetune_anchor_strength, 1: a layer's distance from the "
                        "start does not grow when its gradient disagrees; > 1 pulls it back)")
    p.add_argument("--train-only", default=None, metavar="stem|PREFIX[,PREFIX]",
                   help="only these parameters train: stem = the approach's first 3-D layers, or parameter-name "
                        "prefixes (default: config ink9um.finetune_train_only, all)")
    p.add_argument("--optimizer", default=None, choices=("sgd", "adamw"),
                   help="the fine-tune's optimiser (default: the approach's own, config references finetune; else the "
                        "recipe's SGD, momentum 0.99)")
    p.add_argument("--weight-decay", type=float, default=None,
                   help="the fine-tune's weight decay (default: the approach's own, else the recipe's)")
    p.add_argument("--ema-decay", type=float, default=None,
                   help="the weight average's decay, which the model is read with (default: config "
                        "ink9um.finetune_ema_decay, 0.99; 0.999 keeps more of the start)")
    p.add_argument("--lr", type=float, default=None,
                   help="the fine-tune's learning rate (default: the approach's, config ink9um.finetune_learning_rate)")
    p.set_defaults(fn=cmd_experiment)

    p = sub.add_parser("promote", help="an experiment made on the current iteration k becomes iteration k + 1 as it is: "
                                       "its model, maps and labels into history/iter_k+1/, its record into state.json")
    p.add_argument("scroll")
    p.add_argument("experiment", help="the experiment's folder name under experiments/")
    p.set_defaults(fn=cmd_promote)

    p = sub.add_parser("tta", help="the optional second grid (<short>__tta.jpg): AM, AU, BU, CU, DU, from 20 "
                                   "test-time views of A-D (config tta; docs/METHOD.md 5.1)")
    p.add_argument("scroll")
    p.add_argument("--iteration", type=int, default=None, help="default: the current one")
    p.add_argument("--sheets", default=None, help="only these sheets (comma-separated short names, e.g. site3s1_QX58,site1s2_sel_v3final); default: every sheet")
    p.set_defaults(fn=cmd_tta)
    p = sub.add_parser("redraw", help="every iteration's images (history/, latest/) again from their stored maps, with "
                                      "the current code and colours; with an experiment, that experiment's (its labels "
                                      "too when they were automatic only)")
    p.add_argument("scroll")
    p.add_argument("experiment", nargs="?")
    p.set_defaults(fn=cmd_redraw)

    p = sub.add_parser("rollback", help="back to an earlier iteration: the later ones are removed (history, models, "
                                        "records, the experiments made on them); latest/ is that iteration again, with "
                                        "the drawing the next iteration was made from (every drawing backed up first)")
    p.add_argument("scroll")
    p.add_argument("iteration", type=int)
    p.set_defaults(fn=cmd_rollback)

    p = sub.add_parser("grid-marks", help="marks drawn on the map panels (left column) of "
                                          "latest/<split>/<sheet>/<short>__compare.jpg or the first panel of an "
                                          "experiment's __ink9um_A_certain.jpg (green certain ink, orange very likely, "
                                          "red no ink, blue whole letter) -> the sheet's drawing __draw.png")
    p.add_argument("scroll")
    p.add_argument("--dry-run", action="store_true", help="report the marks, change nothing")
    p.set_defaults(fn=cmd_grid_marks)

    p = sub.add_parser("status", help="iteration, held-out sheet, labels, where the images are")
    p.add_argument("scroll")
    p.set_defaults(fn=cmd_status)

    a = ap.parse_args(argv)
    if getattr(a, "scroll", None):                     # the sample's pipeline.yaml, if any, on top of the defaults
        from ink_iter import config

        config.use_sample(_sample(a.scroll))
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
