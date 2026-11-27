"""`ink256pt evaluate`: the pretrained fine-tune (run all1-w256-pt1) against A on the sentinel, the light protocol of
docs/EVALUATION_PLAN.md (rules fixed there before any score).

Everything that defines a score is ink9um_train's, unchanged: the 8 sentinel items, their sampled pixels and fixed 1 mm
block-bootstrap draws (`sentinel.items`, `sentinel.Item`), the metrics (`sentinel.evaluate`: ink found at FPR 0.5 %,
AUC, AP, the decoy-cut calibration, false ink next to strokes), the pooled-rank reading combiner (`select_model`), the
weight averages (`select_model.soup`) and the inference (`variants9.py`, every view forward and depth-reversed).

Stage 1: every pt1 checkpoint and the averages in WINDOWS, read plain, with A's production checkpoint and greedy
average (the model repo, read only) run again on the same pixels; their plain means must reproduce A's stored ones.
Stage 2: the top 3 pt1 candidates and A's two models with the views VIEWS; every single view and every pair scored;
pt1's pick = the cheapest reading within 1 paired SE of the best; the verdict against A's production pipeline.
Output: $INK9UM_RUNS/sentinel/pt1/ (maps, averages, evaluation.json, evaluation.md).
"""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

RUN = "all1-w256-pt1"
NAME = "pt1"
WINDOWS = {"avg_10k-30k": (10000, 30000), "avg_15k-30k": (15000, 30000), "avg_20k-30k": (20000, 30000),
           "avg_25k-30k": (25000, 30000)}
A_REPO = __import__("os").environ.get("INK9UM_MODEL_REPO", "")   # A's stored models (read only)
A_MODELS = {"A.ckpt_035000": "ink9um_all1-w256/A_ckpt_035000.pth",
            "A.greedy_20k-30k-35k": "ink9um_all1-w256/B_greedy_20k-30k-35k.pth"}
A_PRODUCTION = ("A.ckpt_035000", "base+rot180")
# A's stored means over the 8 items (all1_refit results/readings/all1/pipelines.json, its screen), for the
# reproduction check and the same-step table
A_STORED = {"plain": {5000: 0.1773, 10000: 0.2531, 15000: 0.2865, 20000: 0.2702, 25000: 0.2682, 30000: 0.2667,
                      35000: 0.3063, 40000: 0.2842, "greedy": 0.2778},
            "plain + 180": {5000: 0.2064, 10000: 0.2603, 15000: 0.2971, 20000: 0.285, 25000: 0.3149, 30000: 0.3038,
                            35000: 0.3227, 40000: 0.3219, "greedy": 0.3041}}
REPRO_TOL = 0.002
VIEWS = ["base", "rot180", "flipx", "flipy", "rot90"]
TOP = 3
SE_RULE = 1.0
# data workers per variants9 call: each (model, render, view, direction) starts its own loader, so the start-up cost
# grows with the worker count; with 60 (a 64-CPU budget) it was ~10 s per small render, more than the GPU work
INFER_WORKERS = int(os.environ.get("EVAL_INFER_WORKERS", "12"))


def _out() -> Path:
    from ink9um_train import paths

    return paths.runs("sentinel", NAME)


def log(msg: str) -> None:
    print(f"[evaluate {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------- models
def pt1_models(out: Path) -> list[dict]:
    from ink9um_train import paths
    from ink9um_train import select_model as S

    cks = {S._step(p): p for p in paths.runs(RUN).glob("ckpt_*.pth")}
    if 30000 not in cks:
        raise RuntimeError(f"{RUN} has no ckpt_030000.pth: training is not finished")
    ms = [{"id": f"pt1.ckpt_{k:06d}", "path": str(p), "kind": "checkpoint", "steps": [k]} for k, p in sorted(cks.items())]
    for name, (a, b) in WINDOWS.items():
        steps = list(range(a, b + 1, 5000))
        path = S.soup([cks[k] for k in steps], out / "soups" / f"pt1_{name}.pth")
        ms.append({"id": f"pt1.{name}", "path": str(path), "kind": "average", "steps": steps})
    return ms


def a_models(out: Path) -> list[dict]:
    from huggingface_hub import hf_hub_download

    tok = os.environ.get("HF_TOKEN") or os.environ.get("HF_WRITE_TOKEN")
    ms = []
    for mid, f in A_MODELS.items():
        p = hf_hub_download(A_REPO, f, token=tok, local_dir=str(out / "a_models"))
        ms.append({"id": mid, "path": p, "kind": "A", "steps": []})
    return ms


# ------------------------------------------------------------------------------------------------- inference
def _infer(models: list[dict], raw: list[dict], maps_root: Path, views: list[str], suffix: str, tag: str) -> None:
    """variants9 for these models x views on every sentinel render (forward and reversed, float16); a model whose maps
    exist for every render is skipped. One process, as ink9um_train's sentinel runs a 256-px job."""
    from ink9um_train import paths
    from ink9um_train import select_model as S
    from ink9um_train import sentinel as SN

    rs = SN.renders(raw)
    todo = [{"id": m["id"], "path": m["path"]} for m in models
            if not all((maps_root / r["id"] / f"{m['id']}{suffix}.npz").exists() for r in rs)]
    if not todo:
        return
    job = {"renders": [{**r, "out": str(maps_root / r["id"])} for r in rs], "models": todo, "variants": views,
           "suffix": suffix, "dtype": "float16", "train_pitch_um": 9.6, "batch_size": 64,
           "workers": INFER_WORKERS,
           "reference": {"dir": rs[0]["dir"], "surface_layer": rs[0]["surface_layer"]}}
    jf = maps_root / f"job_{tag}.json"
    jf.parent.mkdir(parents=True, exist_ok=True)
    jf.write_text(json.dumps(job, indent=1))
    t0 = time.time()
    subprocess.run([sys.executable, str(S.variants9()), str(jf)], check=True)
    log(f"inference {tag}: {len(todo)} models x {views}: {time.time() - t0:.0f} s")


# ------------------------------------------------------------------------------------------------- scoring
def _readings(views: list[str]) -> dict[str, list[str]]:
    """Every single view and every pair: name -> views ('base' alone is 'plain')."""
    out = {("plain" if v == "base" else v): [v] for v in views}
    for a, b in itertools.combinations(views, 2):
        out[f"{a}+{b}"] = [a, b]
    return out


_CTX: dict = {}


def _vectors(it, maps_root: Path, mid: str) -> dict:
    """The item's sampled pixels from the model's maps: its plain-pass file and every views file (`<id>_views*.npz`:
    views run later for one model are written beside the first ones)."""
    def load(map_id: str) -> dict:
        d = {}
        for f in [maps_root / map_id / f"{mid}.npz", *sorted((maps_root / map_id).glob(f"{mid}_views*.npz"))]:
            if f.exists():
                with np.load(f) as z:
                    d.update({k: z[k] for k in z.files})
        return d

    maps = [load(m) for m in it.map_ids]
    keys = set.intersection(*(set(m) for m in maps))
    return {k: np.concatenate([m[k].reshape(-1)[ix] for m, ix in zip(maps, it.idx)]) for k in keys}


def _task(args: tuple) -> list[tuple]:
    """One (model, item): every reading of `readings` scored (each view's pooled forward / reversed ranks once)."""
    from ink9um_train import select_model as S
    from ink9um_train import sentinel as SN

    mid, iid, readings = args
    it = _CTX["its"][iid]
    v = _vectors(it, _CTX["maps_root"], mid)
    need = sorted({x for vs in readings.values() for x in vs})
    pr = {x: S._pooled_rank(v[x].astype(np.float32), v[x + "|r"].astype(np.float32)) for x in need}
    out = []
    for name, vs in readings.items():
        t, d = pr[vs[0]] if len(vs) == 1 else S._pooled_rank(np.mean([pr[x][0] for x in vs], 0),
                                                              np.mean([pr[x][1] for x in vs], 0))
        r, b = SN.evaluate(it, t, d)
        out.append((f"{mid} | {name}", iid, r, b))
    return out


def score(tab, models: list[str], readings: dict[str, list[str]], maps_root: Path) -> None:
    import multiprocessing as mp

    from ink9um_train import paths

    tasks = [(m, iid, readings) for m in models for iid in tab.its]
    _CTX.update(its=tab.its, maps_root=maps_root)
    n = max(1, min(len(tasks), paths.cpu_budget() // 3))
    with mp.get_context("fork").Pool(n) as pool:
        for rows in pool.imap_unordered(_task, tasks):
            for key, iid, r, b in rows:
                tab.res.setdefault(key, {})[iid] = r
                tab.boots.setdefault(key, {})[iid] = b


def _summary(tab, key: str, all_ids: list[str], shared: list[str]) -> dict:
    m8, m6 = tab.mean(key, all_ids), tab.mean(key, shared)
    return {"mean8": round(m8[0], 4), "se8": round(float(np.std(m8[1])), 4), "mean6": round(m6[0], 4),
            "items": {i: tab.res[key][i]["tpr@fpr0.5%"] for i in all_ids}}


# ------------------------------------------------------------------------------------------------- stages
def run(stage: str = "all") -> Path:
    """stage: "prepare" (items, A's models), "1" (stage 1) or "all"."""
    from ink9um_train import paths
    from ink9um_train import sentinel as SN

    if paths.layout() != "all1":
        raise RuntimeError("evaluate needs INK9UM_LAYOUT=all1 (source ink9um_train/scripts/env_all1.sh)")
    t0 = time.time()
    out = _out()
    maps_root = out / "maps"
    rec_path = out / "evaluation.json"
    rec = json.loads(rec_path.read_text()) if rec_path.exists() else {}
    raw = SN.items()
    its = [SN.Item(it) for it in raw]
    all_ids = [it.id for it in its]
    shared = [it["id"] for it in raw if "parts" not in it]
    tab = SN.Table(its)
    log(f"items ready: {all_ids} ({time.time() - t0:.0f} s)")
    amods = a_models(out)
    if stage == "prepare":                       # items built and A's models fetched; no inference
        log(f"prepared: A's models {[m['path'] for m in amods]}")
        return rec_path
    pt1 = pt1_models(out)
    rec["models"] = {m["id"]: {k: m[k] for k in ("path", "kind", "steps")} for m in pt1 + amods}

    # stage 1: plain
    _infer(pt1 + amods, raw, maps_root, ["base"], "", "stage1")
    score(tab, [m["id"] for m in pt1 + amods], {"plain": ["base"]}, maps_root)
    s1 = {m["id"]: _summary(tab, f"{m['id']} | plain", all_ids, shared) for m in pt1 + amods}
    repro = {mid: {"ours": s1[mid]["mean8"], "stored": A_STORED["plain"][35000 if "035000" in mid else "greedy"]}
             for mid in A_MODELS}
    for v in repro.values():
        v["ok"] = abs(v["ours"] - v["stored"]) <= REPRO_TOL
    ref = f"{A_PRODUCTION[0]} | plain"
    for m in pt1:
        s1[m["id"]]["vs_A35k_plain"] = tab.diff(f"{m['id']} | plain", ref, all_ids)
    rec["stage1"] = {"plain": s1, "reproduction": repro}
    log(f"stage 1: reproduction {repro}")
    ranked = sorted((m["id"] for m in pt1), key=lambda k: s1[k]["mean8"], reverse=True)
    rec["stage1"]["ranked"] = ranked
    rec_path.write_text(json.dumps(rec, indent=1))
    if stage == "1":
        return rec_path

    # stage 2: views on the top 3 and on A's two models
    top = ranked[:TOP]
    s2_models = top + list(A_MODELS)
    _infer([m for m in pt1 + amods if m["id"] in s2_models], raw, maps_root, VIEWS[1:], "_views", "stage2")
    readings = _readings(VIEWS)
    score(tab, s2_models, readings, maps_root)
    s2 = {f"{m} | {r}": _summary(tab, f"{m} | {r}", all_ids, shared) for m in s2_models for r in readings}
    a_ref = f"{A_PRODUCTION[0]} | {A_PRODUCTION[1]}"
    for k in s2:
        s2[k]["views"] = 1 if "+" not in k.split(" | ")[1] else 2
        s2[k]["vs_A_production"] = tab.diff(k, a_ref, all_ids)
    pt1_keys = [k for k in s2 if k.startswith("pt1.")]
    best = max(pt1_keys, key=lambda k: s2[k]["mean8"])
    tied = [k for k in pt1_keys if k == best or s2[best]["mean8"] - s2[k]["mean8"]
            <= SE_RULE * tab.diff(best, k, all_ids)["se"]]
    kind = {m["id"]: m["kind"] for m in pt1}
    pick = min(tied, key=lambda k: (s2[k]["views"], kind[k.split(" | ")[0]] != "checkpoint", -s2[k]["mean8"]))
    d = tab.diff(pick, a_ref, all_ids)
    verdict = ("pretraining helps" if d["diff"] > SE_RULE * d["se"] else
               "pretraining hurts" if d["diff"] < -SE_RULE * d["se"] else "a tie (A stays)")
    best_by_cost = {}
    for n in (1, 2):
        for side in ("pt1.", "A."):
            ks = [k for k in s2 if k.startswith(side) and s2[k]["views"] == n]
            best_by_cost[f"{side.rstrip('.')} {n} view(s)"] = max(ks, key=lambda k: s2[k]["mean8"])
    detail = {k: {i: tab.res[k][i] for i in all_ids} for k in (pick, a_ref)}
    rec["stage2"] = {"top": top, "readings": s2, "best": best, "tied_with_best": tied, "pick": pick,
                     "pick_vs_A_production": d, "verdict": verdict, "best_by_cost": best_by_cost,
                     "detail": detail}
    rec["seconds"] = round(time.time() - t0)
    rec["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    rec_path.write_text(json.dumps(rec, indent=1))
    (out / "evaluation.md").write_text(report(rec, all_ids), encoding="utf-8")
    log(f"stage 2: pick {pick}, vs A's production {d}: {verdict} ({rec['seconds']} s in all)")
    return rec_path


def report(rec: dict, ids: list[str]) -> str:
    short = {i: i.replace("test_region_", "").replace("test_block_", "coarse ").replace("test_", "")
             .replace("sent_", "") for i in ids}
    L = ["# pt1 against A on the sentinel (light protocol)", "",
         "Ink found at FPR 0.5 %, mean over the 8 items (± SE); paired differences against A's models run here.", "",
         "## Stage 1: plain reading", "",
         "| Model | mean (8) | mean (6) | vs A ckpt 35k plain | " + " | ".join(short[i] for i in ids) + " |",
         "|---|---|---|---|" + "---|" * len(ids)]
    for k, v in sorted(rec["stage1"]["plain"].items(), key=lambda kv: -kv[1]["mean8"]):
        dd = v.get("vs_A35k_plain")
        vs = "" if dd is None else f"{dd['diff']:+.3f} ± {dd['se']:.3f}"
        L.append(f"| {k} | {v['mean8']:.3f} ± {v['se8']:.3f} | {v['mean6']:.3f} | {vs} | "
                 + " | ".join(f"{v['items'][i]:.3f}" for i in ids) + " |")
    L += ["", f"Reproduction of A's stored plain means: {json.dumps(rec['stage1']['reproduction'])}", ""]
    s2 = rec.get("stage2")
    if s2:
        L += ["## Stage 2: views (top 3 and A's two models)", "",
              "| Reading | views | mean (8) | mean (6) | vs A's production (35k, plain + 180°) |", "|---|---|---|---|---|"]
        for k, v in sorted(s2["readings"].items(), key=lambda kv: -kv[1]["mean8"]):
            d = v["vs_A_production"]
            L.append(f"| {k} | {v['views']} | {v['mean8']:.3f} ± {v['se8']:.3f} | {v['mean6']:.3f} | "
                     f"{d['diff']:+.3f} ± {d['se']:.3f} |")
        L += ["", f"- best: {s2['best']}; tied within {SE_RULE:g} paired SE: {len(s2['tied_with_best'])}",
              f"- **pick: {s2['pick']}**; against A's production: {s2['pick_vs_A_production']} -> **{s2['verdict']}**",
              f"- best at each cost: {json.dumps(s2['best_by_cost'])}", ""]
    return "\n".join(L) + "\n"
