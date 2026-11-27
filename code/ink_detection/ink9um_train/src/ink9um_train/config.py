"""The training JSON of a run: the official recipe (aligned21_hybrid_3d2d.json at the pinned villa commit) with
only these changed — the datasets (the official 29 at their local paths, plus sources.py's additions and the
validation fragment), the per-group batch quotas, the length (with a checkpoint at its last step), the loader
workers, the output folder, the patch index path and the description. configs/recipe.json holds the overrides.

Batch quotas: the official 29/22/11/2 of 64 for 0139/1667/Paris4/0814 scaled to 48 of 64 (22/16/8/2), the other 16
to the added groups (fragments 8, 0841 4, 0009B 2, 0500P2 2), which hold 21 % of the supervised training area.
Fragment 6 has only validation patches, so it is never in a training batch.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

from ink9um_train import augment, paths
from ink9um_train.sources import ALIGNED, EXTRA, FRAGMENT_SCROLL, FRAGMENTS, NATIVE, VALIDATION_SCROLL


def official() -> dict:
    return json.loads(paths.official_recipe().read_text(encoding="utf-8"))


def recipe() -> dict:
    return json.loads(paths.recipe().read_text(encoding="utf-8"))


def _official_datasets(base: dict) -> list[dict]:
    """The official datasets entries with their segments at local paths (sampling keys unchanged)."""
    out = []
    for d in base["datasets"]:
        folder = Path(d["segments_path"]).name
        if folder not in (ALIGNED, NATIVE):
            raise ValueError(f"unexpected official dataset folder {folder}")
        local = paths.data("labels", folder)
        e = copy.deepcopy(d)
        e["segments_path"] = str(local)
        e["surface_volume_paths"] = {s: str(local / s / "surface-volume.zarr") for s in d["segments"]}
        out.append(e)
    return out


def _added_datasets() -> list[dict]:
    out = []
    for obj in sorted({e.obj for e in EXTRA}):
        segs = [e for e in EXTRA if e.obj == obj]
        base = paths.data("extra", obj)
        out.append({"segments_path": str(base), "volume_scale": 0, "segments": [e.name for e in segs],
                    "surface_volume_paths": {e.name: str(base / e.name / "surface-volume.zarr") for e in segs},
                    "sampling_scroll": segs[0].scroll,
                    "sampling_physical_segment_keys": {e.name: f"{e.scroll}:{e.name}" for e in segs},
                    "sampling_representation_keys": {e.name: e.representation for e in segs}})
    for role, folder, scroll in (("train", "fragments", FRAGMENT_SCROLL), ("validation", "validation",
                                                                           VALIDATION_SCROLL)):
        frs = [f for f in FRAGMENTS if f.role == role]
        base = paths.data(folder)
        out.append({"segments_path": str(base), "volume_scale": 0, "segments": [f.key for f in frs],
                    "surface_volume_paths": {f.key: str(base / f.key / "surface-volume.zarr") for f in frs},
                    "sampling_scroll": scroll,
                    "sampling_physical_segment_keys": {f.key: f"{f.obj}:{f.key}" for f in frs},
                    "sampling_representation_keys": {f.key: f.representation for f in frs}})
    return out


def build(run: str, *, iterations: int | None = None, overrides: dict | None = None,
          require_data: bool = True) -> Path:
    """runs/<run>/train_config.json (the official format, read by the official trainer) and ink9um_run.json.
    Refused unless every data item is built and passes its integrity checks (data.check_ready)."""
    if require_data:
        from ink9um_train import data

        data.check_ready()
    base, ours = official(), recipe()
    cfg = copy.deepcopy(base)
    cfg["datasets"] = _official_datasets(base) + _added_datasets()
    quotas = dict(ours["target_batch_counts"])
    if sum(quotas.values()) != cfg["batch_size"]:
        raise ValueError(f"batch quotas sum to {sum(quotas.values())}, batch size is {cfg['batch_size']}")
    training_scrolls = {d["sampling_scroll"] for d in cfg["datasets"]} - {VALIDATION_SCROLL}
    if set(quotas) != training_scrolls:
        raise ValueError(f"quota keys {sorted(quotas)} != training groups {sorted(training_scrolls)}")
    cfg["fixed_scroll_prior"]["target_batch_counts"] = quotas
    cfg["num_iterations"] = int(iterations or ours["num_iterations"])
    # the official trainer saves every save_every steps only: also save the last step
    cfg["save_iterations"] = sorted({*(cfg.get("save_iterations") or []), cfg["num_iterations"]})
    cfg["dataloader_workers"] = int(ours["dataloader_workers"])
    for k, v in (overrides or {}).items():
        cfg[k] = v
    out = paths.runs(run)
    out.mkdir(parents=True, exist_ok=True)
    cfg["out_dir"] = str(out)
    # one patch index for every run: the official cache checks the patch settings and the label files (names, sizes,
    # modification times) and rebuilds itself when stale; discovery over all items takes several minutes
    cfg["patch_cache_filename"] = str(paths.data("patch_cache.json"))
    cfg["description"] = (
        f"ink9um_train: the official aligned21_hybrid_3d2d recipe on the ink_9um corpus plus PHerc0841 x3, "
        f"PHerc0009B, PHerc0500P2 and Fragments 1-5; validation Fragment 6; augmentation {augment.NAME} "
        f"(ink9um_train/augment.py) installed as preset 'default'. Official description: {base.get('description', '')}")
    (out / "train_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    manifest = paths.data("manifest.json")
    (out / "ink9um_run.json").write_text(json.dumps({
        "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run": run,
        "official_recipe": str(paths.official_recipe()), "villa_commit": _villa_commit(),
        "augmentation": augment.NAME, "quotas": quotas, "num_iterations": cfg["num_iterations"],
        "overrides": overrides or {},
        "data_manifest": json.loads(manifest.read_text()) if manifest.exists() else None}, indent=1),
        encoding="utf-8")
    return out / "train_config.json"


def _villa_commit() -> str | None:
    head = paths.villa() / ".git" / "HEAD"
    try:
        return head.read_text().strip()
    except OSError:
        return None


# ------------------------------------------------------------------------------------------------- production (prod1)
# Batch quotas (64): the official groups keep the official ratio 29 : 22 : 11 : 2 (20 / 14 / 7 / 2); fragments 6;
# 0841 7 and 0009B 8 (the only 8.64 um labelled scroll surface; ~ the intensity the official run gave 0814). Each group's
# physical surfaces share its quota equally, split over their representations (fine / coarse), so coarse patches are
# ~29 % of a batch (official ~14 %). PRODUCTION_DATA_PLAN.md §3.2.
PROD_QUOTAS = {"0139": 20, "1667": 14, "Paris4": 7, "0814": 2, "fragments": 6, "0841": 7, "0009B": 8}
PROD_ITERATIONS = 104167       # r1's schedule (cosine over 104,167 steps); the run stops at PROD_STOP_AT
PROD_STOP_AT = 40000           # early snapshots of a long schedule generalise best to unseen scrolls (checkpoints.md)
PROD_SAVE_EVERY = 5000           # checkpoints (the soups and the selection read every one): 8 to 40k
PROD_VAL_EVERY = 5000            # online validation (a monitor only), as the official recipe
# Quotas of a micro-batch of 32 (gradient accumulation 2 -> the recipe's 64): the integer split nearest PROD_QUOTAS / 2
# (Paris4 3.5 -> 4, 0841 3.5 -> 3: per 64 patches Paris4 8 instead of 7, 0841 6 instead of 7).
PROD_QUOTAS_32 = {"0139": 10, "1667": 7, "Paris4": 4, "0814": 1, "fragments": 3, "0841": 3, "0009B": 4}
PROD_DLS_MAX_SHARE = 8 / 64    # Diamond 7.91 um renders (a second X-ray source, rendered here): at most 8 of 64 patches
                               # per batch (expected, from the sampler's mass split; a decision); more refuses the config


def _prod_datasets(base: dict) -> list[dict]:
    """The production datasets (prod1). The all1 layout (production_all) differs in four ways:
    - PHerc0500P2 trains in its own group;
    - every coarse item trains;
    - its Diamond renders (production_dls.in_training);
    - the sentinel Paris 4 w02 is the only validation entry."""
    from ink9um_train import production as P

    all1 = paths.layout() == "all1"
    sentinel = None
    if all1:
        from ink9um_train import production_all as PA
    out = []
    for e in _official_datasets(base):
        keys = e.get("sampling_physical_segment_keys") or {}
        for case, phys in P.PHYSICAL_ALIASES.items():
            if case in keys:
                keys[case] = phys
        if all1 and PA.SENTINEL_CASE in e["segments"]:           # the sentinel leaves its official entry ...
            sentinel = {"segments_path": e["segments_path"], "volume_scale": e.get("volume_scale", 0),
                        "segments": [PA.SENTINEL_CASE],
                        "surface_volume_paths": {PA.SENTINEL_CASE: e["surface_volume_paths"][PA.SENTINEL_CASE]},
                        "sampling_scroll": P.VALIDATION_SCROLL,
                        "sampling_physical_segment_keys": {PA.SENTINEL_CASE: keys.get(PA.SENTINEL_CASE,
                                                                                     PA.SENTINEL_CASE)},
                        "sampling_representation_keys": {
                            PA.SENTINEL_CASE: (e.get("sampling_representation_keys") or {})[PA.SENTINEL_CASE]}}
            e["segments"] = [x for x in e["segments"] if x != PA.SENTINEL_CASE]
            for k in ("surface_volume_paths", "sampling_physical_segment_keys", "sampling_representation_keys"):
                (e.get(k) or {}).pop(PA.SENTINEL_CASE, None)
        out.append(e)
    for obj in sorted({e.obj for e in EXTRA if e.obj != "PHerc0500P2"}):
        segs = [e for e in EXTRA if e.obj == obj]
        b = paths.data("extra", obj)
        out.append({"segments_path": str(b), "volume_scale": 0, "segments": [e.name for e in segs],
                    "surface_volume_paths": {e.name: str(b / e.name / "surface-volume.zarr") for e in segs},
                    "sampling_scroll": segs[0].scroll,
                    "sampling_physical_segment_keys": {e.name: f"{e.scroll}:{e.name}" for e in segs},
                    "sampling_representation_keys": {e.name: e.representation for e in segs}})
    accepted = [c for c in P.COARSE if c.role == "train" and P.coarse_accepted(c)]
    if all1:                                                   # 0500P2's coarse render trains too (its own group)
        accepted += [c for c in P.COARSE if c.role == "validation" and P.coarse_accepted(c)]
    for obj in sorted({c.obj for c in accepted}):
        cs = [c for c in accepted if c.obj == obj]
        b = P.coarse_dir(cs[0]).parent                     # coarse/<obj>; validation/ for 0500P2's render
        out.append({"segments_path": str(b), "volume_scale": 0, "segments": [c.name for c in cs],
                    "surface_volume_paths": {c.name: str(b / c.name / "surface-volume.zarr") for c in cs},
                    "sampling_scroll": PA.GROUP_0500P2 if all1 and cs[0].role == "validation" else cs[0].scroll,
                    "sampling_physical_segment_keys": {c.name: c.physical for c in cs},
                    "sampling_representation_keys": {c.name: c.representation for c in cs}})
    frs = [f for f in FRAGMENTS if f.key != P.FRAGMENT_TEST]
    b = paths.data("fragments")
    out.append({"segments_path": str(b), "volume_scale": 0, "segments": [f.key for f in frs],
                "surface_volume_paths": {f.key: str(b / f.key / "surface-volume.zarr") for f in frs},
                "sampling_scroll": FRAGMENT_SCROLL,
                "sampling_physical_segment_keys": {f.key: f"{f.obj}:{f.key}" for f in frs},
                "sampling_representation_keys": {f.key: f.representation for f in frs}})
    from ink9um_train import production_dls as D

    phys = {}
    for d in base["datasets"]:
        phys.update(d.get("sampling_physical_segment_keys") or {})
    scroll_of = {}
    for d in base["datasets"]:
        for s in d["segments"]:
            scroll_of[s] = d["sampling_scroll"]
    dls = D.in_training()[0]
    for obj in sorted({x.obj for x in dls}):
        xs = [x for x in dls if x.obj == obj]
        b = paths.data("gated", "dls")
        out.append({"segments_path": str(b), "volume_scale": 0, "segments": [x.name for x in xs],
                    "surface_volume_paths": {x.name: str(b / x.name / "surface-volume.zarr") for x in xs},
                    "sampling_scroll": scroll_of[xs[0].case],
                    "sampling_physical_segment_keys": {x.name: phys[x.case] for x in xs},
                    "sampling_representation_keys": {x.name: x.representation for x in xs}})
    e = next(x for x in EXTRA if x.obj == "PHerc0500P2")
    c = next(x for x in P.COARSE if x.role == "validation")
    if all1:                                                   # 0500P2's fine render trains; the sentinel validates
        b = paths.data("validation")
        out.append({"segments_path": str(b), "volume_scale": 0, "segments": [e.name],
                    "surface_volume_paths": {e.name: str(b / e.name / "surface-volume.zarr")},
                    "sampling_scroll": PA.GROUP_0500P2,
                    "sampling_physical_segment_keys": {e.name: c.physical},
                    "sampling_representation_keys": {e.name: e.representation}})
        if sentinel is None:
            raise ValueError(f"the sentinel {PA.SENTINEL_CASE} is in no official dataset")
        out.append(sentinel)
        return out
    vs = [(e.name, e.representation)] + ([(c.name, c.representation)] if P.coarse_accepted(c) else [])
    b = paths.data("validation")
    out.append({"segments_path": str(b), "volume_scale": 0, "segments": [n for n, _ in vs],
                "surface_volume_paths": {n: str(b / n / "surface-volume.zarr") for n, _ in vs},
                "sampling_scroll": P.VALIDATION_SCROLL,
                "sampling_physical_segment_keys": {n: c.physical for n, _ in vs},
                "sampling_representation_keys": dict(vs)})
    return out


def expected_shares(cfg: dict) -> dict:
    """Expected patches per batch by representation family, as the official sampler splits mass: each group's quota
    equally over its physical segments, each segment's equally over its representations."""
    quotas = cfg["fixed_scroll_prior"]["target_batch_counts"]
    reps: dict[tuple[str, str], set[str]] = {}
    for d in cfg["datasets"]:
        g = d["sampling_scroll"]
        if g not in quotas:
            continue
        for seg in d["segments"]:
            reps.setdefault((g, d["sampling_physical_segment_keys"][seg]), set()).add(
                d["sampling_representation_keys"][seg])
    per_group = {g: sum(1 for k in reps if k[0] == g) for g in quotas}
    out: dict[str, float] = {}
    for (g, _), rs in reps.items():
        for r in rs:
            fam = r.split(":", 1)[0]
            out[fam] = out.get(fam, 0.0) + quotas[g] / per_group[g] / len(rs)
    return {k: round(v, 2) for k, v in sorted(out.items())}


def build_production(run: str, *, iterations: int | None = None, overrides: dict | None = None,
                     require_data: bool = True, patch_xy: int = 128, micro_batch: int | None = None,
                     compile_model: bool = False, stop_at: int | None = None) -> Path:
    """runs/<run>/train_config.json for the production layouts: r1's recipe and augmentation on r1's corpus plus the
    coarse and Diamond renders, a checkpoint every PROD_SAVE_EVERY steps; train.run stops it at PROD_STOP_AT or
    stop_at. prod1 (production.py): PHerc0500P2 is the (online) validation set, Fragment 6 and the test blocks are held
    out. all1 (production_all.py): the sentinel Paris 4 w02 validates, the rest of the sentinel is held out.
    patch_xy: the in-plane input window (128 = the recipe; the network sizes itself from it). micro_batch: a smaller
    batch per forward pass with gradient accumulation to the recipe's batch (the official trainer counts iterations in
    micro-batches and steps the schedule per update, so every step-based setting is scaled by the accumulation).
    compile_model: recorded in ink9um_run.json (train.run compiles the network)."""
    from ink9um_train import production as P

    if require_data:
        from ink9um_train import data

        data.check_ready()
    base, ours = official(), recipe()
    cfg = copy.deepcopy(base)
    cfg["datasets"] = _prod_datasets(base)
    all1 = paths.layout() == "all1"
    if all1:
        from ink9um_train import production_all as PA
    quotas = dict(PA.QUOTAS if all1 else PROD_QUOTAS)
    if sum(quotas.values()) != cfg["batch_size"]:
        raise ValueError(f"batch quotas sum to {sum(quotas.values())}, batch size is {cfg['batch_size']}")
    training = {d["sampling_scroll"] for d in cfg["datasets"]} - {P.VALIDATION_SCROLL}
    if set(quotas) != training:
        raise ValueError(f"quota keys {sorted(quotas)} != training groups {sorted(training)}")
    acc = 1
    if micro_batch and micro_batch != cfg["batch_size"]:
        if micro_batch != 32 or cfg["batch_size"] != 64:
            raise ValueError("micro-batches: only 32 (accumulation 2 to 64) is defined")
        acc, quotas = 2, dict(PA.QUOTAS_32 if all1 else PROD_QUOTAS_32)
        cfg["batch_size"], cfg["grad_acc_steps"] = micro_batch, acc
    if patch_xy != 128:
        cfg["patch_size"] = [int(cfg["patch_size"][0]), int(patch_xy), int(patch_xy)]
    cfg["fixed_scroll_prior"]["target_batch_counts"] = quotas
    shares = expected_shares(cfg)
    dls = sum(v for k, v in shares.items() if k.startswith("dls_"))
    cap = (PA.DLS_MAX_SHARE if all1 else PROD_DLS_MAX_SHARE) * cfg["batch_size"]
    if dls > cap:
        raise ValueError(f"Diamond renders would be {dls:.1f} of {cfg['batch_size']} patches per batch (cap {cap:.0f})")
    cfg["num_iterations"] = int(iterations or PROD_ITERATIONS) * acc
    cfg["save_every"] = PROD_SAVE_EVERY * acc
    cfg["val_every"] = PROD_VAL_EVERY * acc
    cfg["save_iterations"] = sorted({*(cfg.get("save_iterations") or []), cfg["num_iterations"]})
    cfg["dataloader_workers"] = max(4, min(int(ours["dataloader_workers"]), paths.cpu_budget() - 4))
    for k, v in (overrides or {}).items():
        cfg[k] = v
    out = paths.runs(run)
    out.mkdir(parents=True, exist_ok=True)
    cfg["out_dir"] = str(out)
    cfg["patch_cache_filename"] = str(paths.data("patch_cache.json" if patch_xy == 128 else
                                                  f"patch_cache_p{patch_xy}.json"))
    data_text = (
        "the ink_9um corpus, PHerc0841 x3, PHerc0009B and PHerc0500P2 (fine + coarse, test blocks restored), Fragments "
        "1-5, the official coarse renders and every Diamond 7.91 um render but Paris 4 w02; online validation Paris 4 "
        "w02 (the sentinel); held out: Fragment 6, the official regions, Paris 4 w02 in every representation"
        if all1 else
        "the ink_9um corpus, PHerc0841 x3, PHerc0009B, Fragments 1-5 and the official coarse renders of the labelled "
        "surfaces; online validation PHerc0500P2 (fine + coarse); held out: Fragment 6, the official regions, test "
        "blocks of 0009B and 0841")
    cfg["description"] = (
        f"ink9um_train production ({paths.layout()}): the official aligned21_hybrid_3d2d recipe on {data_text}; "
        f"augmentation {augment.NAME}. Official description: {base.get('description', '')}")
    (out / "train_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    splits = paths.data("splits.json")
    (out / "ink9um_run.json").write_text(json.dumps({
        "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run": run, "layout": paths.layout(),
        "official_recipe": str(paths.official_recipe()), "villa_commit": _villa_commit(),
        "augmentation": augment.NAME, "quotas": quotas, "num_iterations": cfg["num_iterations"],
        "patch_size": cfg["patch_size"], "batch_size": cfg["batch_size"], "grad_acc_steps": acc,
        "effective_batch": cfg["batch_size"] * acc, "torch_compile": bool(compile_model),
        "stop_at": (stop_at or PROD_STOP_AT) * acc, "save_every": PROD_SAVE_EVERY * acc, "overrides": overrides or {},
        "expected_patches_per_batch": shares,
        "splits": json.loads(splits.read_text()) if splits.exists() else None}, indent=1), encoding="utf-8")
    return out / "train_config.json"
