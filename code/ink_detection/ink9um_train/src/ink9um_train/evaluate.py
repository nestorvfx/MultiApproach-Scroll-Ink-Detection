"""Whole-image scores with the official flat inference (villa `vesuvius.ink_detection.inference.infer`, both depth
directions) against infrared-traced or official labels on the 9.6 um grid.

- `evaluate`: any checkpoints (a run's, or the official ink_9um seeds as the baseline) on the validation fragment
  (Fragment 6, never trained on). Scores over its whole mask and over its two halves (columns below / from the middle)
  — choose a checkpoint on one half, report it on the other; the run's last checkpoint is the main number.
- `evaluate_official_regions`: checkpoints on scroll surfaces held out from both the official run and ours — the
  official online-validation regions of three segments (0.66 cm2).
- `orient`: the official seeds on every added item, both depth orders, to check each faces the official corpus'
  convention: forward (as stored) must score clearly above reversed. Two official items calibrate the check.

Scores over the supervised pixels: ROC-AUC, average precision, the best F0.5 with its precision / recall, and FP@R50 —
the false-positive rate when half the ink is found. AUC, AP and FP@R50 do not depend on calibration, so a model
trained with BCE label smoothing 0.5 (outputs in 0.25-0.75) compares directly.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ink9um_train import paths
from ink9um_train.sources import EXTRA, FRAGMENTS

BINS = 1024
MARGIN = 0.02            # orientation: one direction must beat the other by this AUC on both seeds


def _plane(path: Path) -> np.ndarray:
    import zarr

    a = zarr.open_group(str(path), mode="r")["0"]
    return np.asarray(a[a.shape[0] // 2]) > 0


def metrics(prob: np.ndarray, ink: np.ndarray, sup: np.ndarray) -> dict:
    """Exact-by-histogram (1024 score levels) threshold-free and best-F0.5 scores over the supervised pixels."""
    p = np.clip(prob[sup].astype(np.float64), 0, 1)
    y = ink[sup]
    idx = np.minimum((p * BINS).astype(np.int64), BINS - 1)
    pos = np.bincount(idx[y], minlength=BINS)[::-1].cumsum()       # thresholds from high to low
    neg = np.bincount(idx[~y], minlength=BINS)[::-1].cumsum()
    P, N = max(int(y.sum()), 1), max(int((~y).sum()), 1)
    tpr, fpr = pos / P, neg / N
    auc = float(np.trapezoid(np.concatenate([[0], tpr]), np.concatenate([[0], fpr])))
    prec = pos / np.maximum(pos + neg, 1)
    ap = float(np.sum(np.diff(np.concatenate([[0], tpr])) * prec))
    f05 = (1.25 * prec * tpr) / np.maximum(0.25 * prec + tpr, 1e-12)
    b = int(np.argmax(f05))
    r50 = int(np.searchsorted(tpr, 0.5))
    return {"auc": round(auc, 4), "ap": round(ap, 4), "f05": round(float(f05[b]), 4),
            "precision": round(float(prec[b]), 4), "recall": round(float(tpr[b]), 4),
            "fp_at_r50": round(float(fpr[min(r50, BINS - 1)]), 4), "ink_share": round(float(y.mean()), 4),
            "pixels": int(y.size)}


def regions(sup: np.ndarray) -> dict[str, np.ndarray]:
    """The whole mask and its two halves: columns left / right of the middle of the supervised columns."""
    xs = np.nonzero(sup.any(axis=0))[0]
    mid = int((xs.min() + xs.max() + 1) // 2) if xs.size else sup.shape[1] // 2
    left = np.zeros_like(sup)
    left[:, :mid] = True
    return {"all": sup, "half_a": sup & left, "half_b": sup & ~left}


def infer(volume: Path, checkpoint: Path, out_tif: Path, direction: str = "both") -> dict[str, Path]:
    """The official flat inference -> {direction: tif} (both depth directions, or only "forward")."""
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "vesuvius.ink_detection.inference.infer", str(volume), str(checkpoint),
           str(out_tif), "--direction", direction, "--overlap", "0.5", "--blend-mode", "hann", "--batch-size", "32",
           "--num-workers", "8", "--gpus", "0", "--no-compile"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    (out_tif.with_suffix(".log")).write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError(f"official inference failed (exit {r.returncode}): {r.stderr[-800:]}")
    outs = {"forward": out_tif}
    if direction == "both":
        outs["reverse"] = out_tif.with_name(out_tif.stem + "_reverse" + out_tif.suffix)
    return outs


def score_item(item_dir: Path, name: str, checkpoints: list[Path], out_dir: Path, split: bool = True) -> list[dict]:
    """Every checkpoint on one built item, both depth directions (and the halves of the mask with split)."""
    import tifffile

    ink, sup = _plane(item_dir / f"{name}_inklabels.zarr"), _plane(item_dir / f"{name}_supervision_mask.zarr")
    parts = regions(sup) if split else {"all": sup}
    rows = []
    for ck in checkpoints:
        ck = Path(ck)
        t0 = time.perf_counter()
        outs = infer(item_dir / "surface-volume.zarr", ck, out_dir / f"{name}__{ck.parent.name}__{ck.stem}.tif")
        for direction, tif in outs.items():
            prob = tifffile.imread(tif).astype(np.float32) / 255.0           # the official output is uint8
            if prob.shape != sup.shape:
                raise ValueError(f"{tif}: prediction {prob.shape} vs labels {sup.shape}")
            for region, mask in parts.items():
                rows.append({"item": name, "checkpoint": str(ck), "direction": direction, "region": region,
                             **metrics(prob, ink, mask), "seconds": round(time.perf_counter() - t0, 1)})
    return rows


def evaluate(checkpoints: list[Path], out_dir: Path) -> list[dict]:
    val = next(f for f in FRAGMENTS if f.role == "validation")
    rows = score_item(paths.data("validation", val.key), val.key, checkpoints, out_dir)
    (out_dir / "eval.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows


def evaluate_official_regions(checkpoints: list[Path], out_dir: Path) -> list[dict]:
    """Every checkpoint on the official online-validation regions of three scroll segments (sources.py
    OFFICIAL_VALIDATION), slices as stored: per segment and pooled over the three. Neither the official run nor ours
    trained on these pixels (they lie outside supervision); 1667 w029's region overlaps w028's supervision, on which
    both trained."""
    import tifffile

    from ink9um_train import data
    from ink9um_train.sources import ALIGNED

    masks = data.fetch_official_validation_masks()
    rows = []
    for ck in map(Path, checkpoints):
        probs, inks = [], []
        for case, mask_path in masks.items():
            d = paths.data("labels", ALIGNED, case)
            ink, region = _plane(d / f"{case}_inklabels.zarr"), _plane(mask_path)
            tif = infer(d / "surface-volume.zarr", ck, out_dir / f"{case}__{ck.parent.name}__{ck.stem}.tif",
                        direction="forward")["forward"]
            prob = tifffile.imread(tif).astype(np.float32) / 255.0
            if prob.shape != region.shape or ink.shape != region.shape:
                raise ValueError(f"{case}: prediction {prob.shape}, ink {ink.shape}, region {region.shape}")
            rows.append({"item": case, "checkpoint": str(ck), "direction": "forward", "region": "official_validation",
                         **metrics(prob, ink, region)})
            probs.append(prob[region])
            inks.append(ink[region])
        p, i = np.concatenate(probs), np.concatenate(inks)
        rows.append({"item": "pooled", "checkpoint": str(ck), "direction": "forward", "region": "official_validation",
                     **metrics(p, i, np.ones_like(i))})
        print(f"{ck}: pooled AUC {rows[-1]['auc']:.4f} AP {rows[-1]['ap']:.4f}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows


def orient(out_dir: Path) -> dict:
    """Depth order of every added item by the official seeds; two official items calibrate the method."""
    seeds = official_checkpoints()
    if len(seeds) < 2:
        raise RuntimeError("the official ink_9um checkpoints are missing (scripts/setup.sh step 6)")
    cases = [(paths.data("extra", e.obj, e.name), e.name, "extra") for e in EXTRA]
    cases += [(paths.data("validation" if f.role == "validation" else "fragments", f.key), f.key, "fragment")
              for f in FRAGMENTS]
    cases += [(paths.data("labels", "aligned-scrollprizeorg-21slices", c), c, "official (calibration)")
              for c in ("pherc0814-46527", "pherc0139-w035")]
    report = {}
    for d, name, kind in cases:
        rows = score_item(d, name, seeds, out_dir, split=False)
        auc = {(Path(r["checkpoint"]).parent.name, r["direction"]): r["auc"] for r in rows}
        fwd = [auc[(s.parent.name, "forward")] for s in seeds]
        rev = [auc[(s.parent.name, "reverse")] for s in seeds]
        if max(max(fwd), max(rev)) < 0.55:
            verdict = "no signal (labels misaligned, or the official model sees no ink here)"
        elif all(f >= r + MARGIN for f, r in zip(fwd, rev)):
            verdict = "keep"
        elif all(r >= f + MARGIN for f, r in zip(fwd, rev)):
            verdict = "flip"
        else:
            verdict = "inconclusive"
        report[name] = {"kind": kind, "auc_forward": fwd, "auc_reverse": rev, "verdict": verdict}
        print(f"{name:26s} {kind:24s} forward {fwd}  reverse {rev}  -> {verdict}", flush=True)
    paths.data("orientation.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def official_checkpoints() -> list[Path]:
    return sorted(paths.models("ink_9um").glob("hybrid_3d2d-seed*/step-075000.pth"))


def run_checkpoints(run: str) -> list[Path]:
    """A run's periodic checkpoints and its best one."""
    d = paths.runs(run)
    return sorted(d.glob("ckpt_*.pth"), key=lambda p: int(p.stem.split("_")[-1])) + sorted(d.glob("best_*.pth"))
