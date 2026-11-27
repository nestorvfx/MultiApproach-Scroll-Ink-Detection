"""Stage `finetune`: A's own supervised recipe, started from a pretrained export instead of random weights.

Nothing of the supervised training is reimplemented: this launcher builds the production config with ink9um_train
(the all1 layout: env_all1.sh, the data restored from the prepared archive), adds the two official keys
`checkpoint` = the export and `weights_only` = true, and runs ink9um_train's trainer (the official villa trainer with
A's GPU augmentation and optional compile, stopping at --stop-at). Everything else - data, quotas, window, schedule,
augmentation, checkpoints every 5k - is A's, so the run differs from A in its initial weights only.

Requires ink9um_train deployed beside this package and its all1 environment (INK9UM_LAYOUT=all1); see README.

`build_data` (`ink256pt finetune-data`) builds A's all1 tree from the restored prod1 archive with ink9um_train's own
`production_all.build`. Its one step that needs a model - the registration re-check of the Diamond render Paris 4 w07,
refereed by prod1-w256's chosen checkpoint, which is no longer stored - is replayed from A's run record
(configs/reference/all1-w256_ink9um_run.json: AUC 0.815 at the stored labels, best shift (-1, 0), trains). The built
splits are then compared item by item with A's recorded splits; any difference in an item or its role is an error.
"""
from __future__ import annotations

import json

from .volumes import CONFIGS

REFERENCE_RUN = CONFIGS / "reference" / "all1-w256_ink9um_run.json"


def _roles(splits: dict) -> dict:
    return {it["name"]: it["role"] for it in splits["items"]}


def compare_splits(splits: dict, reference: dict) -> list[str]:
    """Differences between a built all1 splits.json and A's: items, roles, quotas, sentinel names."""
    a, b = _roles(splits), _roles(reference)
    out = [f"{n}: {a.get(n)} (A: {b.get(n)})" for n in sorted(set(a) | set(b)) if a.get(n) != b.get(n)]
    if splits.get("quotas") != reference.get("quotas"):
        out.append(f"quotas {splits.get('quotas')} (A: {reference.get('quotas')})")
    for k in ("paris4", "paris4_dls"):
        if splits["sentinel"].get(k) != reference["sentinel"].get(k):
            out.append(f"sentinel {k}: {splits['sentinel'].get(k)} (A: {reference['sentinel'].get(k)})")
    return out


def build_data() -> dict:
    """A's all1 data on a tree restored from the prod1 archive (INK9UM_LAYOUT=all1, INK9UM_DATA = the restored tree)."""
    from ink9um_train import paths
    from ink9um_train import production_all as PA
    from ink9um_train import production_dls as D

    if paths.layout() != "all1":
        raise RuntimeError("finetune-data needs INK9UM_LAYOUT=all1 (source ink9um_train/scripts/env_all1.sh)")
    reference = json.loads(REFERENCE_RUN.read_text(encoding="utf-8"))["splits"]
    recorded = reference["build"]["steps"]["recheck_dls"]["info"]

    def replay(_checkpoint) -> dict:
        out = {}
        for x in D.candidates():
            d = D.dls_dir(x)
            if x.name not in PA.DLS_RECHECK or not (d / "dls.json").exists():
                continue
            rec = json.loads((d / "dls.json").read_text())
            rec["all1_check"] = {**recorded[x.name], "replayed_from": REFERENCE_RUN.name}
            PA._save_json(d / "dls.json", rec)
            out[x.name] = rec["all1_check"]
            PA.log(f"{x.name}: re-check replayed from A's record {rec['all1_check']}")
        missing = set(recorded) - set(out)
        if missing:
            raise RuntimeError(f"re-check items missing from the restored tree: {sorted(missing)}")
        PA._done("recheck_dls", out)
        return out

    PA.recheck_dls = replay                                   # build() calls the module's recheck_dls
    record = PA.build(None, REFERENCE_RUN)
    splits = json.loads(paths.data("splits.json").read_text())
    diff = compare_splits(splits, reference)
    if diff:
        raise RuntimeError("the built all1 splits differ from A's:\n  " + "\n  ".join(diff))
    roles = _roles(splits)
    return {"record": record, "items": len(roles), "train": sum(r == "train" for r in roles.values()),
            "same_as_A": True}


def run(run_name: str, init: str, stop_at: int = 40000, patch: int = 256, compile_model: bool = True,
        micro_batch: int | None = None, iterations: int | None = None) -> int:
    import torch

    from ink9um_train import config, paths, train   # noqa: F401  (ink9um_train must be importable)

    ck = torch.load(init, map_location="cpu", weights_only=False)
    if "pretrain" not in ck or int(ck.get("step", 0)) != -1:
        raise ValueError(f"{init} is not an export of `ink256pt export` (step -1, 'pretrain' record)")
    existing = sorted(paths.runs(run_name).glob("ckpt_*.pth")) if paths.runs(run_name).exists() else []
    if existing:
        raise FileExistsError(f"runs/{run_name} already has checkpoints; choose another run name")
    overrides = {"checkpoint": str(init), "weights_only": True}
    path = config.build_production(run_name, iterations=iterations, overrides=overrides, patch_xy=patch,
                                   micro_batch=micro_batch, compile_model=compile_model, stop_at=stop_at)
    print(f"fine-tuning config: {path} (init {init}, weights only)", flush=True)
    acc = 2 if micro_batch == 32 else 1
    return train.run(path, stop_at=stop_at * acc, compile_model=compile_model)
