"""ink256pt — pretraining data and masked-reconstruction pretraining for A's 256-px ink network.

  ink256pt volumes [--check]                     the volumes of configs/volumes.json (and whether S3 serves them)
  ink256pt exclusions                            configs/sentinel.json -> configs/exclusions.json
  ink256pt overview <volume>                     the axis / radii / material map from a coarse CT level
  ink256pt plan <volume>                         the ordered site list
  ink256pt extract <volume ...|all> [--jobs N]   sites -> sheets -> patches until each volume's budget is met
  ink256pt status                                accepted area, patches and disk per volume
  ink256pt pretrain --run NAME [--config C]      masked reconstruction (resumes the run if it exists)
  ink256pt export --ckpt C --out O               pretraining checkpoint -> official ink checkpoint (fresh ink head)
  ink256pt finetune-data                         A's all1 data on the restored prod1 archive (scripts/finetune_data.sh)
  ink256pt finetune --run NAME --init O          A's supervised recipe from the export (needs ink9um_train, all1)
  ink256pt evaluate [--stage prepare|1|all]      the fine-tune against A on the sentinel (docs/EVALUATION_PLAN.md)
  ink256pt qa-mesh <volume> [--meshes 4 --sites 3]   fitted sheets vs official meshes on the same scan
  ink256pt hf-push [--loop]                      extracted volumes -> HF dataset (one tar per volume)
  ink256pt selftest                              GPU checks: pool sampling, masked forward, export strict load

Paths (environment, written by scripts/setup.sh into $WORKSPACE/.env): PT_DATA (patches), PT_WORK (per-volume
overview / plan), PT_RUNS (pretraining runs), PT_LOGS.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .volumes import CONFIGS, ROOT


def _dirs():
    ws = Path(os.environ.get("WORKSPACE", "/workspace"))
    return (Path(os.environ.get("PT_DATA", ws / "pt_data")), Path(os.environ.get("PT_WORK", ws / "pt_work")),
            Path(os.environ.get("PT_RUNS", ws / "pt_runs")), Path(os.environ.get("PT_LOGS", ws / "logs")))


def cmd_volumes(a) -> int:
    from . import remote, volumes

    for v in volumes.load(only_enabled=False):
        line = f"{v.key:34s} {v.scan:7s} L{v.level} {v.pitch_um:6.3f} um  w {v.weight:.2f}  {'on ' if v.enabled else 'off'}"
        if a.check and v.enabled:
            try:
                ct = remote.ZarrArray(v.ct_url)
                m7 = remote.ZarrArray(v.m7_url) if v.m7_url else None
                same = m7 is not None and m7.shape == ct.shape
                line += f"  ct {ct.shape} {ct.dtype} chunks {ct.chunks[0]}" + \
                        (f" | m7 chunks {m7.chunks[0]} {'same grid' if same else 'GRID MISMATCH ' + str(m7.shape)}"
                         if m7 else " | no m7")
            except Exception as e:                      # noqa: BLE001
                line += f"  ERROR {e}"
        print(line, flush=True)
    return 0


def cmd_exclusions(a) -> int:
    from . import exclusions

    exclusions.build()
    return 0


def cmd_overview(a) -> int:
    from . import overview, volumes

    _, work, _, _ = _dirs()
    v = volumes.get(a.volume)
    print(json.dumps(overview.build(v, work / v.key, a.device), indent=1))
    return 0


def cmd_plan(a) -> int:
    from . import extract, plan, volumes

    _, work, _, _ = _dirs()
    v = volumes.get(a.volume)
    cfg = extract.load_config(a.config)
    ws = plan.plan(v, work / v.key, plan.PlanConfig(**cfg.get("plan", {})))
    print(f"{v.key}: {len(ws)} sites, est. {sum(w.est_area_cm2 for w in ws):.0f} cm2 of papyrus in them")
    return 0


def _volume_keys(names) -> list[str]:
    from . import volumes

    if names == ["all"]:
        return [v.key for v in volumes.load()]
    return [volumes.get(n).key for n in names]


def cmd_extract(a) -> int:
    from . import extract, volumes

    data, work, _, logs = _dirs()
    keys = _volume_keys(a.volumes)
    if a.jobs > 1 and len(keys) > 1:                     # one process per volume, a.jobs at a time
        logs.mkdir(parents=True, exist_ok=True)
        procs, todo, rc = [], list(keys), 0
        while todo or procs:
            while todo and len(procs) < a.jobs:
                k = todo.pop(0)
                cmd = [sys.executable, "-m", "ink256_pretrain.cli", "extract", k, "--jobs", "1"]
                if a.budget_cm2:
                    cmd += ["--budget-cm2", str(a.budget_cm2)]
                if a.max_sites:
                    cmd += ["--max-sites", str(a.max_sites)]
                log = open(logs / f"extract_{k}.log", "a")
                procs.append((k, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
                print(f"started {k}", flush=True)
            time.sleep(5)
            for item in list(procs):
                k, p, log = item
                if p.poll() is not None:
                    log.close()
                    procs.remove(item)
                    rc |= p.returncode
                    print(f"finished {k}: exit {p.returncode}", flush=True)
        return rc
    cfg = extract.load_config(a.config)
    if a.budget_cm2:
        cfg["area_per_volume_cm2"] = float(a.budget_cm2)
    for k in keys:
        st = extract.run_volume(volumes.get(k), cfg, data, work, a.device, a.max_sites,
                                log=lambda s: print(s, flush=True))
        print(f"{k}: {st['accepted_area_cm2']} cm2, {st['patches']} patches, complete {st.get('complete')}",
              flush=True)
    return 0


def cmd_status(a) -> int:
    from . import store

    data, _, _, _ = _dirs()
    tot_a = tot_p = tot_b = 0
    for d in sorted(p for p in data.iterdir() if p.is_dir()) if data.exists() else []:
        st = store.load_state(d)
        size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        rows = store.read_index(d)
        n_orig = sum(r.get("n_origins", 0) for r in rows)
        print(f"{d.name:34s} {st['accepted_area_cm2']:8.1f} cm2  {st.get('patches', 0):5d} patches  "
              f"{len(st['sites']):4d} sites  {n_orig:7d} crop origins  {size / 1e9:6.1f} GB"
              f"  {'complete' if st.get('complete') else ''}")
        tot_a += st["accepted_area_cm2"]
        tot_p += st.get("patches", 0)
        tot_b += size
    print(f"{'total':34s} {tot_a:8.1f} cm2  {tot_p:5d} patches  {tot_b / 1e9:.1f} GB")
    return 0


def cmd_pretrain(a) -> int:
    from . import train

    data, _, runs, _ = _dirs()
    roots = [Path(r) for r in a.data] if a.data else [data]
    return train.run(a.config, runs / a.run, roots, resume=not a.fresh, max_steps=a.max_steps, device=a.device)


def cmd_export(a) -> int:
    from . import export

    print(json.dumps(export.export(a.ckpt, a.out), indent=1))
    return 0


def cmd_finetune(a) -> int:
    from . import finetune

    return finetune.run(a.run, a.init, stop_at=a.stop_at, compile_model=not a.no_compile, micro_batch=a.micro_batch)


def cmd_evaluate(a) -> int:
    from . import evaluate

    print(evaluate.run(a.stage))
    return 0


def cmd_finetune_data(a) -> int:
    from . import finetune

    print(json.dumps(finetune.build_data(), indent=1))
    return 0


def cmd_qa_mesh(a) -> int:
    from . import extract, qa, sheetfit, volumes

    _, work, _, logs = _dirs()
    v = volumes.get(a.volume)
    cfg = extract.load_config(None)
    fit = {**cfg.get("fit", {}), **(json.loads(a.fit) if a.fit else {})}
    res = qa.check(v, a.meshes, a.sites, sheetfit.FitConfig(**fit), a.device, log=lambda s: print(s, flush=True))
    res["fit"] = fit
    out = logs / f"qa_mesh_{v.key}{('_' + a.tag) if a.tag else ''}.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["summary"], indent=1))
    return 0


def cmd_hf_push(a) -> int:
    from . import publish

    data, _, _, logs = _dirs()
    tmp = Path(os.environ.get("WORKSPACE", "/workspace")) / "hf_tmp"
    if a.loop:
        publish.loop(data, a.repo, Path(a.log), tmp, log=lambda s: print(s, flush=True))
        return 0
    publish.ensure_repo(a.repo, public=not a.private)
    for v in a.volumes:
        publish.push_volume(data, v, a.repo, tmp, log=lambda s: print(s, flush=True))
    return 0


def cmd_selftest(a) -> int:
    from . import selftest

    return selftest.run(a.device)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ink256pt", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--device", default="cuda")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("volumes")
    p.add_argument("--check", action="store_true")
    p.set_defaults(fn=cmd_volumes)
    p = sub.add_parser("exclusions")
    p.set_defaults(fn=cmd_exclusions)
    p = sub.add_parser("overview")
    p.add_argument("volume")
    p.set_defaults(fn=cmd_overview)
    p = sub.add_parser("plan")
    p.add_argument("volume")
    p.add_argument("--config", default=None)
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("extract")
    p.add_argument("volumes", nargs="+")
    p.add_argument("--config", default=None)
    p.add_argument("--budget-cm2", type=float, default=None)
    p.add_argument("--max-sites", type=int, default=None)
    p.add_argument("--jobs", type=int, default=1)
    p.set_defaults(fn=cmd_extract)
    p = sub.add_parser("status")
    p.set_defaults(fn=cmd_status)
    p = sub.add_parser("pretrain")
    p.add_argument("--run", required=True)
    p.add_argument("--config", default=str(CONFIGS / "pretrain.json"))
    p.add_argument("--data", nargs="*", default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--fresh", action="store_true", help="ignore an existing latest.pth")
    p.set_defaults(fn=cmd_pretrain)
    p = sub.add_parser("export")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_export)
    p = sub.add_parser("finetune")
    p.add_argument("--run", required=True)
    p.add_argument("--init", required=True)
    p.add_argument("--stop-at", type=int, default=40000)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--micro-batch", type=int, default=None, choices=[32, 64],
                   help="32: two accumulated halves of A's batch 64 (same updates, less GPU memory)")
    p.set_defaults(fn=cmd_finetune)
    p = sub.add_parser("evaluate", help="the fine-tune against A on the sentinel (docs/EVALUATION_PLAN.md)")
    p.add_argument("--stage", default="all", choices=["prepare", "1", "all"])
    p.set_defaults(fn=cmd_evaluate)
    p = sub.add_parser("finetune-data", help="A's all1 tree from the restored prod1 archive, checked against A's splits")
    p.set_defaults(fn=cmd_finetune_data)
    p = sub.add_parser("qa-mesh", help="fitted sheets vs official meshes on the same scan")
    p.add_argument("volume")
    p.add_argument("--meshes", type=int, default=4)
    p.add_argument("--sites", type=int, default=3)
    p.add_argument("--fit", default=None, help="JSON overrides of the fit config, e.g. {\"ratio\": 0.5}")
    p.add_argument("--tag", default="")
    p.set_defaults(fn=cmd_qa_mesh)
    p = sub.add_parser("hf-push", help="extracted volumes -> a Hugging Face dataset (one tar per volume)")
    p.add_argument("volumes", nargs="*")
    p.add_argument("--repo", default="nestorvfx/vesuvius-ink256-pretrain-sheets")
    p.add_argument("--private", action="store_true")
    p.add_argument("--loop", action="store_true", help="push each volume when the extraction log says it finished")
    p.add_argument("--log", default="/workspace/logs/extract_all.log")
    p.set_defaults(fn=cmd_hf_push)
    p = sub.add_parser("selftest")
    p.set_defaults(fn=cmd_selftest)
    a = ap.parse_args(argv)
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
