"""`ink9um <command>` — see README.md for the order."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def cmd_doctor(a) -> int:
    from ink9um_train import doctor

    return doctor.run()


def cmd_data(a) -> int:
    from ink9um_train import data

    parts = a.parts or ["official-labels", "official-volumes", "extra", "fragments"]
    data.build(parts, workers=a.workers)
    print(data.disk_usage())
    return 0


def cmd_manifest(a) -> int:
    from ink9um_train import data

    print(data.write_manifest())
    return 0


def cmd_config(a) -> int:
    from ink9um_train import config

    print(config.build(a.run, iterations=a.iterations))
    return 0


def cmd_train(a) -> int:
    from ink9um_train import config, paths, train

    existing = sorted(paths.runs(a.run).glob("ckpt_*.pth")) if paths.runs(a.run).exists() else []
    if existing and not (a.resume or a.force):
        print(f"runs/{a.run} already has {len(existing)} checkpoints: --resume <checkpoint> to continue it, "
              f"--force to start it again", file=sys.stderr)
        return 2
    overrides = dict(train.SMOKE) if a.smoke else {}
    if a.resume:
        overrides["checkpoint"] = str(a.resume)          # the official trainer restores model, optimizer, schedule, step
    path = config.build(a.run, iterations=a.iterations, overrides=overrides)
    print(f"training config: {path}", flush=True)
    return train.run(path)


def cmd_evaluate(a) -> int:
    from ink9um_train import evaluate, paths

    cks = list(a.checkpoint or [])
    if a.run:
        cks += evaluate.run_checkpoints(a.run)
    if a.official:
        cks += evaluate.official_checkpoints()
    if not cks:
        print("nothing to evaluate (--run, --checkpoint or --official)", file=sys.stderr)
        return 2
    if a.on == "official-validation":
        out = paths.runs("eval", a.name or "official-validation")
        rows = evaluate.evaluate_official_regions(cks, out)
    else:
        out = paths.runs("eval", a.name or a.run or ("official" if a.official and not a.checkpoint else "checkpoints"))
        rows = evaluate.evaluate(cks, out)
    print(f"{'checkpoint':56s} {'item':16s} {'dir':8s} {'region':7s}  AUC     AP    F0.5  FP@R50")
    for r in rows:
        print(f"{r['checkpoint'][-56:]:56s} {r['item'][:16]:16s} {r['direction']:8s} {r['region'][:7]:7s} "
              f"{r['auc']:.4f} {r['ap']:.4f} {r['f05']:.4f} {r['fp_at_r50']:.4f}")
    print(out / "eval.json")
    return 0


def cmd_orient(a) -> int:
    from ink9um_train import evaluate, paths

    report = evaluate.orient(paths.runs("eval", "orientation"))
    off = {k: v["verdict"] for k, v in report.items() if v["verdict"] != "keep"}
    print(f"{'every item keeps its stored depth order' if not off else f'NOT in the official depth order: {off}'}"
          f"  ({paths.data('orientation.json')})")
    return 1 if off else 0


def cmd_archive(a) -> int:
    import os

    from ink9um_train import archive

    folder = a.folder or f"ink9um_{a.run}"
    stage, files, summary = archive.build(a.run, folder)
    print(f"staged {len(files)} files for {a.repo}/{folder}; model card: {stage / 'README.md'}", flush=True)
    if a.dry_run:
        return 0
    token = os.environ.get("HF_WRITE_TOKEN")
    if not token:
        print("HF_WRITE_TOKEN is not set: nothing uploaded", file=sys.stderr)
        return 2
    print(json.dumps(archive.upload(stage, files, folder, summary, token, a.repo)))
    return 0


def cmd_status(a) -> int:
    from ink9um_train import data, paths

    m = paths.data("manifest.json")
    if m.exists():
        rows = json.loads(m.read_text())["items"]
        by = {}
        for r in rows:
            k = r.get("scroll") or r["kind"]
            for problem in r.get("problems") or []:
                print(f"  {r['name']}: {problem}")
            by.setdefault(k, [0, 0.0, 0.0, 0])
            by[k][0] += 1
            by[k][1] += r.get("supervised_mm2", 0.0)
            by[k][2] += r.get("ink_mm2", 0.0)
            by[k][3] += int(not r.get("ready"))
        for k, (n, s, i, missing) in sorted(by.items()):
            print(f"{k:22s} {n:3d} items  {s / 100:7.2f} cm2 supervised  {i / 100:6.2f} cm2 ink"
                  + (f"  ({missing} not built)" if missing else ""))
    print(data.disk_usage())
    for r in sorted(paths.runs().glob("*/train_config.json")) if paths.runs().exists() else []:
        print("run", r.parent.name)
    return 0


def cmd_prod(a) -> int:
    """The production layout (production.py); needs INK9UM_LAYOUT=prod1 and the production INK9UM_DATA."""
    from pathlib import Path

    from ink9um_train import config, data, paths, production, train

    if paths.layout() not in ("prod1", "all1"):
        print("set INK9UM_LAYOUT=prod1 or all1 (scripts/env_prod.sh, scripts/env_all1.sh) first", file=sys.stderr)
        return 2
    if a.step == "verify":
        from ink9um_train import production_all

        print(json.dumps(production_all.verify(a.run), indent=1))
        return 0
    if a.step == "d1-lean":                                 # after `sentinel --name r3d-geom --runs all1-r3d50-geom`
        from ink9um_train import d1_lean

        print(d1_lean.run(a.name if a.name != "compare" else d1_lean.NAME))
        return 0
    if a.step == "approach-d":                              # after `sentinel --name <name> --runs all1-r3d50`
        from ink9um_train import approach_d

        name = a.name if a.name != "compare" else "r3d"
        print(approach_d.run(name, a.runs[0]) if a.runs else approach_d.run(name))   # --runs all1-r3d50-geom: D1
        return 0
    if a.step == "sentinel":
        from ink9um_train import sentinel

        print(sentinel.run(a.name if a.name != "compare" else "all1",
                           phase1_maps=Path(a.phase1_maps) if a.phase1_maps else None,
                           prod1_selection=Path(a.prod1_selection) if a.prod1_selection else None,
                           dry_run=a.dry_run, runs=a.runs))
        return 0
    if a.step == "readings":
        from ink9um_train import readings

        name = a.name if a.name != "compare" else "all1"
        if a.figures:
            print("\n".join(str(f) for f in readings.figures(name)))
            return 0
        print(readings.pipelines(name) if a.pipelines else
              readings.run(name, runs=a.runs, infer_only=a.infer_only))
        return 0
    if a.step in ("archive-refit", "hf-delete"):
        import os

        from huggingface_hub import HfApi

        from ink9um_train import archive

        token = os.environ.get("HF_WRITE_TOKEN")
        if not token:
            print("HF_WRITE_TOKEN is not set", file=sys.stderr)
            return 2
        if a.step == "hf-delete":
            if not a.folders:
                print("hf-delete needs --folders (folders of the model repo)", file=sys.stderr)
                return 2
            print(json.dumps(archive.delete_folders(a.folders, token), indent=1))
            return 0
        if not a.spec:
            print("archive-refit needs --spec (a folder spec: experiments/all1_refit/hf/*.json)", file=sys.stderr)
            return 2
        spec = json.loads(Path(a.spec).read_text())
        folder = spec["folder"]
        stage, files, summary = archive.build_folder(spec)
        need = sum(p.stat().st_size for p in files.values())
        used = archive.private_storage(HfApi(token=token))
        print(f"private storage {used / 1e9:.2f} GB + this upload {need / 1e9:.2f} GB "
              f"(limit {archive.LIMIT_BYTES / 1e9:.0f} GB)", flush=True)
        if used + need > archive.LIMIT_BYTES:
            print("ARCHIVE BLOCKED: not enough private storage", file=sys.stderr)
            return 2
        print(json.dumps(archive.upload(stage, files, folder, summary, token), indent=1))
        return 0
    if a.step == "average":
        from ink9um_train import production_all

        if not a.window:
            print("average needs --window FIRST:LAST (steps, e.g. 10000:30000)", file=sys.stderr)
            return 2
        lo, hi = (int(v) for v in a.window.split(":"))
        print(production_all.average(a.run, lo, hi))
        return 0
    if a.step == "all1-data":
        if paths.layout() != "all1":
            print("all1-data needs INK9UM_LAYOUT=all1 (scripts/env_all1.sh)", file=sys.stderr)
            return 2
        from ink9um_train import production_all

        ck = Path(a.checkpoint) if a.checkpoint else None
        rec = Path(a.recorded_checks) if a.recorded_checks else None
        if rec is not None and not rec.exists():
            print(f"{rec}: no such record", file=sys.stderr)
            return 2
        if rec is None and (ck is None or not ck.exists()):
            print("all1-data needs --checkpoint (the referee of the Diamond re-check, e.g. prod1-w256's chosen.pth) or "
                  "--recorded-checks (a run record holding that re-check, e.g. all1-w256's records/ink9um_run.json)",
                  file=sys.stderr)
            return 2
        print(json.dumps(production_all.build(Path(a.from_data) if a.from_data else None, ck, rec), indent=1))
        return 0
    if a.step == "data":
        parts = a.parts or ["official-labels", "official-volumes", "extra", "validation", "fragments", "coarse",
                            "blocks", "guard", "dls"]
        saved = data.EXTRA
        steps = {"official-labels": data.fetch_official_labels,
                 "official-volumes": lambda: data.build_official_volumes(a.workers),
                 "extra": lambda: data.build_extra(a.workers),
                 "validation": lambda: production.build_validation_fine(a.workers),
                 "fragments": lambda: production.build_fragments(a.workers),
                 "coarse": production.build_all_coarse, "blocks": production.carve_fine_blocks,
                 "guard": production.carve_same_papyrus,
                 "dls": lambda: __import__("ink9um_train.production_dls", fromlist=["x"]).build_all()}
        for part in parts:
            production.log(f"== {part}")
            if part == "extra":                                 # 0500P2 is built by the validation step
                data.EXTRA = tuple(e for e in saved if e.obj != "PHerc0500P2")
            try:
                steps[part]()
            finally:
                data.EXTRA = saved
            production.log(f"== {part} done")
        print(production.write_splits())
        print(data.write_manifest())
        print(data.disk_usage())
        return 0
    if a.step == "check-registration":
        ck = Path(a.checkpoint or paths.models("ink9um_r1", "ckpt_095000.pth"))
        if not ck.exists():
            print(f"{ck}: no such checkpoint", file=sys.stderr)
            return 2
        print(json.dumps(production.check_registration(ck), indent=1))
        production.write_splits()
        return 0
    if a.step == "archive-data":
        from ink9um_train import archive_data

        print(json.dumps(archive_data.upload(a.repo), indent=1))
        return 0
    if a.step == "select":
        from ink9um_train import select_model

        print(select_model.run(a.run, stop_at=a.stop_at or config.PROD_STOP_AT))
        return 0
    if a.step == "compare":
        from ink9um_train import compare

        models = []
        for spec in a.model or []:                       # ID=PATH[@READING]
            mid, rest = spec.split("=", 1)
            path, _, reading = rest.partition("@")
            models.append({"id": mid, "path": path, "reading": reading or "4-pass"})
        if a.refs:                                      # the references every model is read against
            off = paths.models("ink_9um")
            for sd in (42, 43):
                models.append({"id": f"official_soup{sd}_early", "soup_dir": str(paths.runs("compare", a.name, "soups")),
                               "paths": [str(off / f"hybrid_3d2d-seed{sd}" / f"step-{k:06d}.pth")
                                         for k in (10000, 20000, 30000)], "reading": "4-pass"})
            models.append({"id": "r1_095k", "path": str(paths.models("ink9um_r1", "ckpt_095000.pth")),
                           "reading": "4-pass"})
        print(compare.run(a.name, models))
        return 0
    if a.step == "audit":
        r = production.audit(a.run)
        print(json.dumps(r, indent=1))
        return 1 if r["problems"] else 0
    if a.step == "splits":
        print(production.write_splits())
        print(data.write_manifest())
        return 0
    import os                                                   # (cmd_prod binds os locally further down)

    arch_overrides = {}
    if a.arch == "r3d50" and a.step in ("config", "train"):   # the 1667 network (r3d.py): its optimizer, its init
        from ink9um_train import r3d

        os.environ[r3d.ENV] = r3d.ARCH                          # the trainer's process (and its child) builds it
        if a.r3d_checkpoint:
            os.environ[r3d.CHECKPOINT_ENV] = "1"
        if a.r3d_init:
            os.environ[r3d.KINETICS_ENV] = str(Path(a.r3d_init).resolve())
        elif not a.resume:
            print("--arch r3d50 trains from the Kinetics weights: --r3d-init <r3d50_KM_200ep.pth>", file=sys.stderr)
            return 2
        arch_overrides = dict(r3d.OPTIMIZER)

    def record_arch() -> None:
        if a.arch != "r3d50":
            return
        import hashlib

        from ink9um_train import r3d

        rp = paths.runs(a.run, "ink9um_run.json")
        rec = json.loads(rp.read_text())
        init = os.environ.get(r3d.KINETICS_ENV)
        rec["network"] = {"arch": r3d.ARCH, "module": "ink9um_train/r3d.py", "optimizer": r3d.OPTIMIZER,
                          "activation_checkpointing": os.environ.get(r3d.CHECKPOINT_ENV) == "1",
                          "kinetics_init": init, "kinetics_sha256": hashlib.sha256(Path(init).read_bytes()).hexdigest()
                          if init else None,
                          "note": "the training JSON keeps the recipe's model fields; INK9UM_ARCH=r3d50 builds this "
                                  "network in the trainer and in inference (r3d.install)"}
        rp.write_text(json.dumps(rec, indent=1))

    if a.step == "config":
        print(config.build_production(a.run, iterations=a.iterations, overrides=arch_overrides or None,
                                      patch_xy=a.patch, micro_batch=a.micro_batch))
        record_arch()
        return 0
    if a.step == "train":
        existing = sorted(paths.runs(a.run).glob("ckpt_*.pth")) if paths.runs(a.run).exists() else []
        if existing and not (a.resume or a.force):
            print(f"runs/{a.run} already has {len(existing)} checkpoints: --resume <checkpoint> to continue it, "
                  f"--force to start it again", file=sys.stderr)
            return 2
        if not a.smoke and a.run.endswith("smoke"):
            print("a run named *smoke trains with --smoke only", file=sys.stderr)
            return 2
        overrides = {**arch_overrides, **(dict(train.SMOKE) if a.smoke else {})}
        if a.resume:
            overrides["checkpoint"] = str(a.resume)
        if a.save_at:                                           # extra checkpoints (the last step always saves)
            overrides["save_iterations"] = sorted({*map(int, a.save_at.split(",")),
                                                   int(a.iterations or config.PROD_ITERATIONS)})
        path = config.build_production(a.run, iterations=a.iterations, overrides=overrides, patch_xy=a.patch,
                                       micro_batch=a.micro_batch, compile_model=a.compile, stop_at=a.stop_at)
        record_arch()
        print(f"training config: {path}", flush=True)
        acc = 2 if a.micro_batch == 32 else 1                   # iterations are micro-batches under accumulation
        stop = None if a.smoke else (a.stop_at or config.PROD_STOP_AT) * acc
        return train.run(path, stop_at=stop, compile_model=a.compile)
    return 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ink9um", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("doctor", help="GPU, the official code, the curated augmentation and the label policy")
    p.set_defaults(fn=cmd_doctor)
    p = sub.add_parser("data", help="download and build every training / validation input (resumable)")
    p.add_argument("--parts", nargs="*", choices=["official-labels", "official-volumes", "extra", "fragments"])
    p.add_argument("--workers", type=int, default=None)
    p.set_defaults(fn=cmd_data)
    p = sub.add_parser("manifest", help="rewrite data/manifest.json from what is built")
    p.set_defaults(fn=cmd_manifest)
    p = sub.add_parser("config", help="write runs/<run>/train_config.json")
    p.add_argument("--run", required=True)
    p.add_argument("--iterations", type=int, default=None)
    p.set_defaults(fn=cmd_config)
    p = sub.add_parser("train", help="write the run's config and train (the official trainer)")
    p.add_argument("--run", required=True)
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--smoke", action="store_true", help="checkpoints, validation and audits every 100 steps")
    p.add_argument("--resume", default=None, help="continue from this checkpoint (model, optimizer, schedule, step)")
    p.add_argument("--force", action="store_true", help="start again although the run already has checkpoints")
    p.set_defaults(fn=cmd_train)
    p = sub.add_parser("evaluate", help="whole-image scores on Fragment 6, or on the official validation regions")
    p.add_argument("--run", default=None, help="every checkpoint of runs/<run>")
    p.add_argument("--checkpoint", nargs="*", default=None)
    p.add_argument("--official", action="store_true", help="the official ink_9um seeds (the baseline)")
    p.add_argument("--name", default=None, help="output folder under runs/eval/")
    p.add_argument("--on", choices=["fragment6", "official-validation"], default="fragment6",
                   help="official-validation: scroll regions held out from both the official run and ours")
    p.set_defaults(fn=cmd_evaluate)
    p = sub.add_parser("orient", help="check every added item faces the official depth order (official models)")
    p.set_defaults(fn=cmd_orient)
    p = sub.add_parser("archive", help="a run's latest and best checkpoints, card and licence -> the private model "
                                       "repo (token: $HF_WRITE_TOKEN)")
    p.add_argument("--run", required=True)
    p.add_argument("--folder", default=None, help="folder in the repo (default ink9um_<run>)")
    p.add_argument("--repo", default=os.environ.get("INK9UM_MODEL_REPO"), help="a PRIVATE model repo (default: INK9UM_MODEL_REPO)")
    p.add_argument("--dry-run", action="store_true", help="stage the files and write the card, upload nothing")
    p.set_defaults(fn=cmd_archive)
    p = sub.add_parser("prod", help="the production layout (production.py): data | check-registration | splits | "
                                    "config | train | select")
    p.add_argument("step", choices=["data", "check-registration", "splits", "config", "train", "audit", "select",
                                       "compare", "archive-data", "all1-data", "average", "verify", "sentinel",
                                       "archive-refit", "hf-delete", "readings", "approach-d", "d1-lean"])
    p.add_argument("--spec", default=None, help="archive-refit: the folder spec (JSON: models, reports, card)")
    p.add_argument("--folders", nargs="*", default=None,
                   help="hf-delete: folders of the private model repo to delete (their stored files are purged)")
    p.add_argument("--phase1-maps", default=None,
                   help="sentinel: prod1-w256's cached test maps (its selection/maps), linked in for the comparison")
    p.add_argument("--prod1-selection", default=None, help="sentinel: prod1's selection.json (its stored tests)")
    p.add_argument("--dry-run", action="store_true", help="sentinel: items and the phase-1 import only, no inference")
    p.add_argument("--runs", nargs="*", default=None,
                   help="sentinel / readings: only these refits (default both)")
    p.add_argument("--infer-only", action="store_true", help="readings: only the extra views' inference")
    p.add_argument("--figures", action="store_true",
                   help="readings: small JPEG illustrations of the production pipelines on held-out items")
    p.add_argument("--pipelines", action="store_true",
                   help="readings: every pipeline (model or models x views) ranked, from the cached maps; after readings")
    p.add_argument("--window", default=None, help="average: the checkpoint window FIRST:LAST in steps")
    p.add_argument("--from-data", default=None,
                   help="all1-data: the prod1 data folder to hard-link from (omit on a tree restored from the archive)")
    p.add_argument("--parts", nargs="*", choices=["official-labels", "official-volumes", "extra", "validation",
                                                  "fragments", "coarse", "blocks", "guard", "dls"])
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--checkpoint", default=None, help="check-registration: the referee model (default r1 step 95k)")
    p.add_argument("--recorded-checks", default=None,
                   help="all1-data: a run record (ink9um_run.json, e.g. all1-w256's) whose splits hold the Diamond "
                        "re-check; it is used instead of re-running the referee")
    p.add_argument("--run", default="prod1")
    p.add_argument("--repo", default=os.environ.get("INK9UM_DATA_REPO"), help="archive-data: a PRIVATE dataset (default: INK9UM_DATA_REPO)")
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--stop-at", type=int, default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", default=None)
    p.add_argument("--save-at", default=None, help="train: also a checkpoint at these steps (comma-separated)")
    p.add_argument("--force", action="store_true", help="train: start again although the run has checkpoints")
    p.add_argument("--model", action="append", help="compare: ID=PATH[@READING] (repeat)")
    p.add_argument("--refs", action="store_true", help="compare: add the official early soups and r1")
    p.add_argument("--name", default="compare", help="compare: output folder under runs/compare/")
    p.add_argument("--patch", type=int, default=128, help="config / train: in-plane input window, px (prod1: 128)")
    p.add_argument("--micro-batch", type=int, default=None,
                   help="config / train: 32 = micro-batches of 32 with gradient accumulation to 64")
    p.add_argument("--compile", action="store_true",
                   help="train: compile the network in place (torch.compile; same parameters and checkpoints)")
    p.add_argument("--arch", choices=["unet", "r3d50"], default="unet",
                   help="config / train: the recipe's network (unet) or the PHerc. 1667 ResNet3D-50 network (r3d.py)")
    p.add_argument("--r3d-init", default=None, help="config / train --arch r3d50: r3d50_KM_200ep.pth (Kinetics)")
    p.add_argument("--r3d-checkpoint", action="store_true",
                   help="train --arch r3d50: activation checkpointing per residual block (the batch of 64 in one pass "
                        "on 32 GB: 25.4 GiB on an RTX 5090; the same gradients)")
    p.set_defaults(fn=cmd_prod)
    p = sub.add_parser("status", help="what data is built, by group; runs")
    p.set_defaults(fn=cmd_status)
    a = ap.parse_args(argv)
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
