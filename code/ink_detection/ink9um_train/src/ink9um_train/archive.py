"""`ink9um archive`: a run's latest and best checkpoints in a folder of the private model repo, with a model card
(README.md), LICENSE, the run's configuration and metrics, the package source and SHA256SUMS.

- latest: the run's last saved checkpoint. best: the highest average precision on half A of Fragment 6 (slices as
  stored), so half B is its unbiased score.
- One commit, with a row for the folder in the repo's root README. Refused unless the repo is private (checked before
  and after the commit) and no file holds a token-shaped string; afterwards every file is downloaded back and
  compared by sha256.
- The write token comes from $HF_WRITE_TOKEN only.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import tarfile
import tempfile
import time
from pathlib import Path

from ink9um_train import paths

REPO = __import__("os").environ.get("INK9UM_MODEL_REPO", "")   # the model repo `ink9um archive` writes (kept private)
TOKEN_RE = re.compile(rb"hf_[A-Za-z0-9]{30,}")
INDEX_BEGIN, INDEX_END = "<!-- ink9um models -->", "<!-- /ink9um models -->"
SKIP = {".venv", "third_party", ".setup", "__pycache__", ".pytest_cache", ".ruff_cache"}


def _step(name: str) -> int:
    return int(Path(name).stem.split("_")[-1])


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def has_token(path: Path) -> bool:
    """True if the file holds a Hugging Face token-shaped string (read in overlapping blocks)."""
    tail = b""
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            if TOKEN_RE.search(tail + block):
                return True
            tail = block[-64:]
    return False


def pick(rows: list[dict]) -> tuple[str, str]:
    """(latest, best) checkpoint names from a run's eval.json rows: the highest step, and the highest AP on half A
    with slices as stored (ties: the later step)."""
    fwd = [r for r in rows if r["direction"] == "forward"]
    names = sorted({Path(r["checkpoint"]).name for r in fwd if Path(r["checkpoint"]).name.startswith("ckpt_")},
                   key=_step)
    if not names:
        raise ValueError("no periodic checkpoint was scored")
    ap = {Path(r["checkpoint"]).name: r["ap"] for r in fwd if r["region"] == "half_a"}
    return names[-1], max(names, key=lambda n: (ap[n], _step(n)))


def root_index(text: str, folder: str, summary: str) -> str:
    """The root README with this folder's row in the 'Other models' table (added or replaced)."""
    row = f"| `{folder}/` | {summary} | `{folder}/README.md` |"
    if INDEX_BEGIN in text and INDEX_END in text:
        head, rest = text.split(INDEX_BEGIN, 1)
        body, tail = rest.split(INDEX_END, 1)
        rows = [r for r in body.splitlines() if r.startswith("| `") and not r.startswith(f"| `{folder}/`")]
    else:
        at = text.find("\n## Files")
        head, tail, rows = (text, "\n", []) if at < 0 else (text[:at + 1], "\n" + text[at + 1:], [])
    block = (f"{INDEX_BEGIN}\n## Other models in this repository\n\n| Folder | Model | Card |\n|---|---|---|\n"
             + "\n".join(sorted(rows + [row])) + f"\n{INDEX_END}\n")
    return head + block + tail


def _source_tar(dst: Path) -> None:
    """The package source (no environment, villa checkout or caches); refused if a file holds a token."""
    with tarfile.open(dst, "w:gz") as tar:
        for p in sorted(paths.ROOT.rglob("*")):
            rel = p.relative_to(paths.ROOT)
            if p.is_file() and not (set(rel.parts) & SKIP):
                if has_token(p):
                    raise RuntimeError(f"token-shaped string in {rel}: no source archive written")
                tar.add(p, arcname=f"ink9um_train/{rel.as_posix()}")


def _areas(manifest: dict) -> dict[str, tuple[float, float]]:
    """Supervised and ink cm2 per kind of item: official, extra, fragment, validation."""
    out: dict[str, list[float]] = {}
    for it in manifest["items"]:
        kind = "official" if it["kind"].startswith("official_") else it["kind"]
        a = out.setdefault(kind, [0.0, 0.0])
        a[0] += it["supervised_mm2"] / 100
        a[1] += it["ink_mm2"] / 100
    return {k: (round(s, 1), round(i, 2)) for k, (s, i) in out.items()}


def _row(r: dict) -> str:
    return f"{r['auc']:.3f} | {r['ap']:.3f} | {r['f05']:.3f} | {r['fp_at_r50']:.3f}"


def card(folder: str, latest: str, best: str, run_rows: list[dict], official_rows: list[dict], cfg: dict,
         info: dict, trainer_best: dict, files: dict[str, tuple[int, str]], hours: float,
         lr_latest: float | None, region_rows: list[dict] | None = None) -> str:
    """The model card: what the model is, its files, its Fragment 6 scores against the official seeds, its data."""
    def get(rows, name, region):
        return next(r for r in rows if Path(r["checkpoint"]).name == name and r["direction"] == "forward"
                    and r["region"] == region)

    seeds = sorted({r["checkpoint"] for r in official_rows}, key=lambda c: Path(c).parent.name)
    off = {Path(c).parent.name.split("-")[-1].replace("seed", "seed "): {g: next(r for r in official_rows if r["checkpoint"] == c
                                                        and r["direction"] == "forward" and r["region"] == g)
                                                for g in ("all", "half_b")} for c in seeds}
    a = _areas(info["data_manifest"])
    train_s = sum(a[k][0] for k in ("official", "extra", "fragment"))
    train_i = sum(a[k][1] for k in ("official", "extra", "fragment"))
    q = cfg["fixed_scroll_prior"]["target_batch_counts"]
    steps = sorted({_step(Path(r["checkpoint"]).name) for r in run_rows
                    if Path(r["checkpoint"]).name.startswith("ckpt_")})
    shown = [s for s in steps if s == steps[0] or s % 10000 == 0]
    curve = {s: get(run_rows, f"ckpt_{s:06d}.pth", "all") for s in shown}
    ink_share = get(run_rows, latest, "all")["ink_share"]
    auc = [v["all"]["auc"] for v in off.values()]
    ap = [v["all"]["ap"] for v in off.values()]
    commit = str(info.get("villa_commit") or "")[:8]
    size = lambda n: f"{files[n][0] / 1e9:.2f} GB" if files[n][0] >= 1e8 else f"{files[n][0] / 1e3:.0f} kB"  # noqa: E731
    sha = lambda n: f"`{files[n][1][:12]}…`"  # noqa: E731
    best_is_latest = best == latest
    unsaved = cfg["num_iterations"] - _step(latest)
    last = ("the final step" if not unsaved else
            f"the last saved step. The trainer saves every {cfg['save_every']:,} steps; the last {unsaved:,} steps "
            + (f"ran at a learning rate of at most {lr_latest:.1e}" if lr_latest else "ran at a lower learning rate")
            + " and were not saved")
    lines = [
        f"# {folder}: the official 9 µm ink recipe, retrained on every usable labelled object (private)",
        "",
        "**Private. Do not publish.** Trained on data under the Vesuvius Challenge data agreement and CC BY-NC 4.0 "
        "data; see `LICENSE`.",
        "",
        f"The ScrollPrize/villa recipe `aligned21_hybrid_3d2d` (the recipe of `scrollprize/ink_9um`; villa `{commit}`), "
        f"trained from scratch on the official corpus plus 5 S3 segments and Fragments 1–5, Fragment 6 held out: "
        f"{cfg['num_iterations']:,} steps of {cfg['batch_size']} patches on one RTX 4090 (~{hours:.1f} h to the last "
        f"saved step), {info['written'][:10]}, with the `ink9um_train` package (`code/`). It predicts ink on flattened "
        "surface volumes at ~9.4–9.6 µm, the resolution it was trained at (the prize scans are 8.64 and 9.362 µm).",
        "",
        "## Files",
        "",
        "| File | What | Size | sha256 |",
        "|---|---|---|---|",
        f"| `{latest}` | **latest**: {last}" + ("; also the **best** (below)" if best_is_latest else "")
        + f" | {size(latest)} | {sha(latest)} |",
    ]
    if not best_is_latest:
        lines.append(f"| `{best}` | **best**: the highest AP on half A of Fragment 6; half B is its unbiased score "
                     f"| {size(best)} | {sha(best)} |")
    lines += [
        "| `train_config.json` | the exact training configuration (official format; also inside each checkpoint) | | |",
        "| `ink9um_run.json` | villa commit, augmentation, batch quotas, and the data manifest: every item with its "
        "source, shape and areas | | |",
        "| `validation_metrics.jsonl` | the trainer's online validation on Fragment 6 patches, every "
        f"{cfg['val_every']:,} steps | | |",
        f"| `trainer_best_checkpoint.json` | the trainer's own pick (balanced accuracy at threshold 0.5 on Fragment 6 "
        f"patches): step {int(trainer_best['step']):,} | | |",
        "| `eval_fragment6.json` | whole-fragment scores of every checkpoint: both depth orders; whole, half A, "
        "half B | | |",
        "| `eval_fragment6_official.json` | the same for the official `ink_9um` seeds 42 and 43 (step 75,000) | | |",
        "| `orientation.json` | the depth-order check of every added item | | |",
        *(["| `eval_official_validation.json` | scores on the official validation regions (below), per segment "
           "and pooled | | |"] if region_rows else []),
        "| `code/ink9um_train_source.tar.gz` | the package: code, configs, scripts, tests, README | | |",
        "| `SHA256SUMS`, `LICENSE` | checksums of every file; the terms | | |",
        "",
        "A checkpoint is the official trainer's payload (model, optimizer, scheduler, step, configuration). The "
        "official inference rebuilds the model and its normalisation from it, and training can resume from it.",
        "",
        f"## Results on Fragment 6 (held out; slices as stored; ink share {ink_share:.3f})",
        "",
        "| Model | Region | AUC | AP | F0.5 | FP@R50 |",
        "|---|---|---|---|---|---|",
    ]
    for seed, v in off.items():
        lines.append(f"| official `ink_9um` {seed} | whole | {_row(v['all'])} |")
    lines.append(f"| **{folder} latest** (`{latest}`) | whole | **{_row(get(run_rows, latest, 'all')).replace(' | ', '** | **')}** |")
    if not best_is_latest:
        lines.append(f"| {folder} best (`{best}`) | whole (includes half A, on which it was chosen) "
                     f"| {_row(get(run_rows, best, 'all'))} |")
    lines.append(f"| {folder} best (`{best}`) | half B (unbiased) | {_row(get(run_rows, best, 'half_b'))} |")
    for seed, v in off.items():
        lines.append(f"| official `ink_9um` {seed} | half B | {_row(v['half_b'])} |")
    lines += [
        "",
        f"- The two official seeds differ by {max(auc) - min(auc):.3f} AUC and {max(ap) - min(ap):.3f} AP: a smaller "
        "difference is within seed noise.",
        "- AUC, AP and FP@R50 do not depend on calibration. The outputs lie roughly in 0.25–0.75 (BCE with label "
        "smoothing 0.5), so choose a threshold by rank, not at 0.5. F0.5 is at each model's own best threshold; "
        "FP@R50 is the false-positive rate when half the ink is found.",
        "- The official models never trained on a fragment. This run trained on Fragments 1–5, scanned and resampled "
        "like Fragment 6, and most of its lead on Fragment 6 comes from that"
        + ("; on scroll surfaces (next section) compare the two there." if region_rows else "."),
        "- Fragment 6 is one fragment (3.9 cm² supervised). For context only, from another evaluation pipeline: the "
        "dinovol model at this repository's root scores AUC 0.888 / AP 0.580 on it.",
        "",
        *(_regions(region_rows, folder, latest, best) if region_rows else []),
        "## Training curve (whole Fragment 6, slices as stored)",
        "",
        "| Step | " + " | ".join(f"{s // 1000}k" for s in shown) + " |",
        "|---|" + "---|" * len(shown),
        "| AUC | " + " | ".join(f"{curve[s]['auc']:.3f}" for s in shown) + " |",
        "| AP | " + " | ".join(f"{curve[s]['ap']:.3f}" for s in shown) + " |",
        "",
        "## Training data",
        "",
        "| | Supervised | Ink | Batch share of 64 |",
        "|---|---|---|---|",
        f"| official `ink_9um` corpus: 29 representations of PHerc0139, PHerc1667, PHercParis4, PHerc0814 "
        f"| {a['official'][0]} cm² | {a['official'][1]} cm² | {q['0139']} + {q['1667']} + {q['Paris4']} + {q['0814']} |",
        f"| 5 official S3 segments `ink_9um` did not use: PHerc0841 ×3, PHerc0009B, PHerc0500P2 | {a['extra'][0]} cm² "
        f"| {a['extra'][1]} cm² | {q['0841']} + {q['0009B']} + {q['0500P2']} |",
        f"| Fragments 1–5 (infrared-traced labels, 3.24 µm scans resampled to 9.6 µm) | {a['fragment'][0]} cm² "
        f"| {a['fragment'][1]} cm² | {q['fragments']} |",
        f"| **training total** | **{train_s:.1f} cm²** | **{train_i:.2f} cm²** | 64 |",
        f"| Fragment 6 (PHerc0051), validation only | {a['validation'][0]} cm² | {a['validation'][1]} cm² | 0 |",
        "",
        "- The official run trained on the first row only, 78,125 steps with batch shares 29 / 22 / 11 / 2, and "
        "validated online on the validation-mask regions of three of its segments. Here those regions (0.66 cm², "
        "outside the segments' supervision) are unused, and Fragment 6 is the only validation.",
        (f"- {cfg['num_iterations']:,} steps = 78,125 × 64/48: the official corpus gets the samples it got officially."
         if cfg["num_iterations"] == round(78125 * 64 / 48) else
         f"- {cfg['num_iterations']:,} steps, not the package's default length (104,167 = 78,125 × 64/48)."),
        "- Everything else is the official recipe: `vesuvius_unet_3d_stem_2d`; 17 of 21 slices (±2 jitter), 128 × 128; "
        "robust-MAD normalisation 1–99 %; BCE (label smoothing 0.5) + Dice; SGD lr 0.01, weight decay 3e-5, cosine "
        "after 1,000 warm-up steps; grad clip 1; fp16; seed 42.",
        f"- Augmentation `{info.get('augmentation')}`: the official graph plus a free in-plane rotation (p 0.5) and a "
        "0.85–1.0 scale (p 0.3), without the image inversion and the blank-rectangle cutout.",
        "- S3 segments: the official renders' level 2 through the official 9 µm preparer; the official S3 ink labels "
        "of 2026-09-18 moved onto that grid by the official label policy. Every added item faces the official depth "
        "order (`orientation.json`).",
        "",
        "## Running it",
        "",
        "```bash",
        f"python -m vesuvius.ink_detection.inference.infer <surface-volume.zarr> {latest} <out.tif> --direction forward",
        "```",
        "",
        f"- Code: ScrollPrize/villa at commit `{info.get('villa_commit')}` (its `vesuvius` package).",
        "- Input: a flat surface volume of 21 slices at ~9.6 µm, uint8, in the official corpus' depth order. Native "
        "~9.4 µm renders work as they are; pool a 2.4 µm render first with "
        "`python -m vesuvius.ink_detection.preprocessing.prepare_9um_isotropic_input <render.zarr> <out.zarr>`.",
        "- The output is a uint8 probability image (0–255). `--direction both` also writes the reversed depth order.",
        "",
        "## Limitations",
        "",
        "- Scroll labels are partly model-shaped (hand strokes refined by earlier models); only the fragments' labels "
        "are infrared truth.",
        "- Not validated on the prize scrolls: their real 8.64 / 9.362 µm scans differ from the pooled 2.4 µm renders "
        "most training data come from.",
        "- One seed; the official seeds' spread (above) is the noise to expect between runs.",
        "",
        "## Licence",
        "",
        "The weights: CC BY-NC 4.0 (kept private until Vesuvius Challenge approves publishing them). The terms of the "
        "training data and code are in `LICENSE`: the Vesuvius Challenge data agreement, the EduceLab-Scrolls citation "
        "requirements, CC BY-NC 4.0 for the S3 open data, MIT for the villa code and for this package.",
        "",
    ]
    return "\n".join(lines)


def _regions(rows: list[dict], folder: str, latest: str, best: str) -> list[str]:
    """The card section on the scroll regions held out from both the official run and ours."""
    cases = list(dict.fromkeys(r["item"] for r in rows if r["item"] != "pooled"))
    cks = list(dict.fromkeys(r["checkpoint"] for r in rows))
    by = {(r["checkpoint"], r["item"]): r for r in rows}

    def label(ck: str) -> str:
        name = Path(ck).name
        if name == latest:
            return f"**{folder} latest** (`{name}`)"
        if name == best:
            return f"{folder} best (`{name}`)"
        return f"official `ink_9um` {Path(ck).parent.name.split('-')[-1].replace('seed', 'seed ')}"

    pooled = by[(cks[0], "pooled")]
    lines = [
        "## Results on scroll surfaces held out from both runs",
        "",
        f"The official run's online-validation regions on {', '.join(cases)}: "
        f"{pooled['pixels'] * 9.596e-3 ** 2 / 100:.2f} cm², ink share {pooled['ink_share']:.3f}, pooled; slices as "
        "stored. They lie outside their segments' supervision, so neither run trained on these pixels. Both trained "
        "on the rest of these segments, and 1667 w029's region overlaps w028's supervision: this measures unseen "
        "parts of known scrolls, not a new scroll.",
        "",
        "| Model | AUC | AP | F0.5 | FP@R50 | " + " | ".join(f"AP {c}" for c in cases) + " |",
        "|---|---|---|---|---|" + "---|" * len(cases),
    ]
    for ck in cks:
        lines.append(f"| {label(ck)} | {_row(by[(ck, 'pooled')])} | "
                     + " | ".join(f"{by[(ck, c)]['ap']:.3f}" for c in cases) + " |")
    seeds = [by[(ck, "pooled")] for ck in cks if Path(ck).name not in (latest, best)]
    ours = next((by[(ck, "pooled")] for ck in cks if Path(ck).name == latest), None)
    if len(seeds) >= 2 and ours:
        def where(key: str) -> str:
            lo, hi = min(s[key] for s in seeds), max(s[key] for s in seeds)
            return "within" if lo <= ours[key] <= hi else ("above" if ours[key] > hi else "below")

        lines += ["", f"- The official seeds differ by {max(s['auc'] for s in seeds) - min(s['auc'] for s in seeds):.3f}"
                  f" AUC and {max(s['ap'] for s in seeds) - min(s['ap'] for s in seeds):.3f} AP here; {folder} latest "
                  f"lies {where('auc')} their range in AUC and {where('ap')} it in AP."]
    return lines + [""]


LICENSE = """\
{folder}: model weights, metrics and source archive
Copyright (c) {year} Mihajlo Nestorović

The weights are licensed under the Creative Commons Attribution-NonCommercial 4.0 International licence
(CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/legalcode). They are kept private until Vesuvius
Challenge approves publishing them (item 1 below).

The weights were trained on data licensed under the terms below. Any use or sharing of these files must respect
those terms; check them before publishing anything derived from this folder.

1. Vesuvius Challenge data agreement (https://dl.ash2txt.org/LICENSE.txt): the ink_9um labels (Hugging Face bucket
   scrollprize/datasets) and Fragments 1-6. Among its terms:
   - "I will not redistribute the data without the written approval of Vesuvius Challenge."
   - "I agree not to disclose, publish, or otherwise make public - outside of the official Vesuvius Challenge
     Discord - any revelation of hidden text or related code without the express written consent of the Vesuvius
     Challenge and its Papyrology Team. This restriction applies to full or partial transcriptions, translations,
     interpretations, ink label images, and any discussions or commentary related to textual revelations derived
     from data provided by the Vesuvius Challenge."
   - "Vesuvius Challenge reserves the right to use in any way, including in an academic or other publication, all
     submissions or results produced from this dataset."

2. EduceLab-Scrolls Dataset (Fragments 1-6; copyrighted by EduceLab/The University of Kentucky): all publications
   and presentations must cite "EduceLab-Scrolls" in the abstract and reference: Parsons, S., Parker, C. S.,
   Chapman, C., Hayashida, M., & Seales, W. B. (2023). EduceLab-Scrolls: Verifiable Recovery of Text from
   Herculaneum Papyri using X-ray CT. ArXiv [Cs.CV]. https://doi.org/10.48550/arXiv.2304.02084.

3. Vesuvius Challenge open data on S3 (https://vesuvius-challenge-open-data.s3.amazonaws.com: the surface volumes
   and the S3 ink labels): Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0,
   https://creativecommons.org/licenses/by-nc/4.0/): non-commercial use, with attribution to Vesuvius Challenge.

4. Code: the training and inference code is ScrollPrize/villa (https://github.com/ScrollPrize/villa) at commit
   {commit}, MIT License, Copyright (c) 2024 Vesuvius Challenge; it is not included here.
   code/ink9um_train_source.tar.gz is the package that runs it: MIT License, Copyright (c) {year} Mihajlo Nestorović.
"""


def build(run: str, folder: str) -> tuple[Path, dict[str, Path], str]:
    """Stage the generated files; return the stage, {path in folder: local file} and the root README summary."""
    rd = paths.runs(run)
    run_rows = json.loads(paths.runs("eval", run, "eval.json").read_text())
    official_rows = json.loads(paths.runs("eval", "official", "eval.json").read_text())
    latest, best = pick(run_rows)
    cfg = json.loads((rd / "train_config.json").read_text())
    info = json.loads((rd / "ink9um_run.json").read_text())
    stage = paths.runs("archive", folder)
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "code").mkdir(parents=True)
    _source_tar(stage / "code" / "ink9um_train_source.tar.gz")
    (stage / "LICENSE").write_text(LICENSE.format(folder=folder, year=info["written"][:4],
                                                  commit=info.get("villa_commit")), encoding="utf-8")
    files = {latest: rd / latest, best: rd / best, "train_config.json": rd / "train_config.json",
             "ink9um_run.json": rd / "ink9um_run.json", "validation_metrics.jsonl": rd / "validation_metrics.jsonl",
             "trainer_best_checkpoint.json": rd / "best_checkpoint.json",
             "eval_fragment6.json": paths.runs("eval", run, "eval.json"),
             "eval_fragment6_official.json": paths.runs("eval", "official", "eval.json"),
             "orientation.json": paths.data("orientation.json"),
             "code/ink9um_train_source.tar.gz": stage / "code" / "ink9um_train_source.tar.gz",
             "LICENSE": stage / "LICENSE"}
    regions = paths.runs("eval", "official-validation", "eval.json")
    region_rows = json.loads(regions.read_text()) if regions.exists() else None
    if region_rows:
        files["eval_official_validation.json"] = regions
    meta = {name: (p.stat().st_size, _sha256(p)) for name, p in files.items()}
    hours =((rd / latest).stat().st_mtime - (rd / "train_config.json").stat().st_mtime) / 3600
    lr = {int(v["step"]): float(v["learning_rate"]) for v in
          (json.loads(line) for line in (rd / "validation_metrics.jsonl").read_text().splitlines() if line.strip())}
    (stage / "README.md").write_text(card(folder, latest, best, run_rows, official_rows, cfg, info,
                                          json.loads((rd / "best_checkpoint.json").read_text()), meta, hours,
                                          lr.get(_step(latest)), region_rows), encoding="utf-8")
    files["README.md"] = stage / "README.md"
    sums = {name: (_sha256(p) if name == "README.md" else meta[name][1]) for name, p in files.items()}
    (stage / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sorted(sums.items())), encoding="utf-8")
    files["SHA256SUMS"] = stage / "SHA256SUMS"
    whole = next(r for r in run_rows if Path(r["checkpoint"]).name == latest and r["direction"] == "forward"
                 and r["region"] == "all")
    summary = (f"the official 9 µm ink recipe (`scrollprize/ink_9um`) retrained on its corpus + 5 S3 segments + "
               f"Fragments 1–5; Fragment 6 held out (AUC {whole['auc']:.3f} / AP {whole['ap']:.3f})")
    if region_rows:
        r = next(r for r in region_rows if r["item"] == "pooled" and Path(r["checkpoint"]).name == latest)
        summary += f"; official validation regions AUC {r['auc']:.3f} / AP {r['ap']:.3f}"
    return stage, files, summary


# ------------------------------------------------------------------------------------------------- the all1 refits
REFIT_LOGS = ("all1*.log", "start_all1*.log", "after_all1*.log", "index_*.log", "finish_d.log", "transfer_all1*.log",
              "pull_p128.log", "sentinel*.log", "box_d/*.log", "box_b/*.log")
LIMIT_BYTES = 100e9                 # the account's private storage (free plan)


def build_folder(spec: dict) -> tuple[Path, dict[str, Path], str]:
    """A model folder from a spec (experiments/all1_refit/hf/*.json):
    - "models": {file name: {"path"}}: each saved weights only (model, config, step, soup_of);
    - "full": an optional complete checkpoint (model, optimizer, schedule, step), copied as it is;
    - "reports": {file name: path}: reports and run records, copied as they are;
    - "card": the folder's README (a markdown file), to which the files table is added;
    - "summary": the folder's row in the repository's root README;
    - "logs" / "logs_dir": optional glob patterns and their folder for logs.tar.gz (default REFIT_LOGS in paths.logs());
    plus the boxes' logs, the package source, LICENSE and SHA256SUMS."""
    import torch

    folder = spec["folder"]
    stage = paths.runs("archive", folder)
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "code").mkdir(parents=True)
    files: dict[str, Path] = {}
    for name, m in spec["models"].items():
        ck = torch.load(m["path"], map_location="cpu", weights_only=False)
        torch.save({k: ck[k] for k in ("model", "config", "step", "soup_of") if k in ck}, stage / name)
        files[name] = stage / name
    if spec.get("full"):
        files[Path(spec["full"]).stem + "_full.pth"] = Path(spec["full"])
    for name, src in spec.get("reports", {}).items():
        files[name] = Path(src)
    logs = stage / "logs.tar.gz"
    with tarfile.open(logs, "w:gz") as tar:
        root = Path(spec.get("logs_dir") or paths.logs())
        for pattern in spec.get("logs") or REFIT_LOGS:
            for p in sorted(root.glob(pattern)):
                if not has_token(p):
                    tar.add(p, arcname=f"logs/{p.relative_to(root).as_posix()}")
    files["logs.tar.gz"] = logs
    _source_tar(stage / "code" / "ink9um_train_source.tar.gz")
    files["code/ink9um_train_source.tar.gz"] = stage / "code" / "ink9um_train_source.tar.gz"
    commit = next((json.loads(Path(p).read_text()).get("villa_commit") for n, p in spec.get("reports", {}).items()
                   if n.endswith("ink9um_run.json")), None)
    (stage / "LICENSE").write_text(LICENSE.format(folder=folder, year=time.strftime("%Y"), commit=commit),
                                   encoding="utf-8")
    files["LICENSE"] = stage / "LICENSE"
    meta = {name: (p.stat().st_size, _sha256(p)) for name, p in files.items()}
    size = lambda n: f"{meta[n][0] / 1e6:.0f} MB" if meta[n][0] >= 1e6 else f"{meta[n][0] / 1e3:.0f} kB"  # noqa: E731
    table = ["", "## Files", "", "| File | Size | sha256 |", "|---|---|---|"]
    table += [f"| `{n}` | {size(n)} | `{meta[n][1][:12]}…` |" for n in files]
    card = Path(spec["card"]).read_text(encoding="utf-8").rstrip() + "\n" + "\n".join(table) + "\n"
    (stage / "README.md").write_text(card, encoding="utf-8")
    files["README.md"] = stage / "README.md"
    sums = {name: (_sha256(p) if name == "README.md" else meta[name][1]) for name, p in files.items()}
    (stage / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sorted(sums.items())), encoding="utf-8")
    files["SHA256SUMS"] = stage / "SHA256SUMS"
    return stage, files, spec["summary"]


def private_storage(api) -> float:
    """Bytes the plan bills: every stored LFS object of each private repo (history included) plus its other files."""
    used = 0
    for kind, lister, info_fn in (("dataset", api.list_datasets, api.dataset_info),
                                  ("model", api.list_models, api.model_info)):
        for r in lister(author=REPO.split("/")[0]):
            info = info_fn(r.id, files_metadata=True)
            if info.private:
                used += sum(f.size for f in api.list_lfs_files(r.id, repo_type=kind))
                used += sum(s.size or 0 for s in info.siblings if not s.lfs)
    return used


def delete_folders(folders: list[str], token: str, repo: str = REPO) -> dict:
    """Folders of the private model repo deleted in one commit (their rows leave the root README index); then every
    stored LFS object no file at HEAD references is purged, since the plan bills history too."""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download

    api = HfApi(token=token)
    if not api.repo_info(repo, repo_type="model").private:
        raise RuntimeError(f"{repo} is not private: nothing changed")
    names = [s.rfilename for s in api.model_info(repo, files_metadata=True).siblings]
    gone = [f for f in folders if not any(n.startswith(f"{f}/") for n in names)]
    if gone:
        raise RuntimeError(f"no such folders in {repo}: {gone}")
    with tempfile.TemporaryDirectory() as tmp:
        text = Path(hf_hub_download(repo, "README.md", token=token, local_dir=tmp)).read_text(encoding="utf-8")
    keep = "\n".join(line for line in text.splitlines()
                     if not any(line.startswith(f"| `{f}/`") for f in folders)) + "\n"
    ops = [CommitOperationDelete(path_in_repo=f"{f}/", is_folder=True) for f in folders]
    if keep != text:
        ops.append(CommitOperationAdd("README.md", keep.encode("utf-8")))
    commit = api.create_commit(repo, operations=ops, commit_message=f"delete {', '.join(folders)}", repo_type="model")
    cur = {s.lfs.sha256 for s in api.model_info(repo, files_metadata=True).siblings if s.lfs}
    stale = [f for f in api.list_lfs_files(repo) if f.file_oid not in cur]
    freed = sum(f.size for f in stale)
    if stale:
        api.permanently_delete_lfs_files(repo, stale)
    left = [n for n in (s.rfilename for s in api.model_info(repo).siblings) if n.split("/")[0] in folders]
    if left:
        raise RuntimeError(f"still present after {commit.oid}: {left}")
    return {"repo": repo, "deleted": folders, "commit": commit.oid, "purged_objects": len(stale),
            "purged_gb": round(freed / 1e9, 3)}


def upload(stage: Path, files: dict[str, Path], folder: str, summary: str, token: str, repo: str = REPO) -> dict:
    """One commit to `repo`; refused unless private; verified by downloading every file back (sha256)."""
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download

    api = HfApi(token=token)

    def private() -> bool:
        return bool(api.repo_info(repo, repo_type="model").private)

    if not private():
        raise RuntimeError(f"{repo} is not private: nothing uploaded")
    leaks = [n for n, p in files.items() if has_token(p)]
    if leaks:
        raise RuntimeError(f"token-shaped string in {leaks}: nothing uploaded")
    root = Path(hf_hub_download(repo, "README.md", token=token, local_dir=str(stage / ".root")))
    readme = root_index(root.read_text(encoding="utf-8"), folder, summary).encode("utf-8")
    ops = [CommitOperationAdd(f"{folder}/{name}", str(p)) for name, p in files.items()]
    ops.append(CommitOperationAdd("README.md", readme))
    commit = api.create_commit(repo, operations=ops, commit_message=f"{folder}: latest and best checkpoints, card",
                               repo_type="model")
    if not private():
        raise RuntimeError(f"{repo} is NOT private after the commit {commit.oid}: make it private now")
    with tempfile.TemporaryDirectory(dir=stage) as tmp:
        snapshot_download(repo, revision=commit.oid, allow_patterns=[f"{folder}/*", "README.md"], local_dir=tmp,
                          token=token)
        bad = [n for n, p in files.items() if _sha256(Path(tmp, folder, n)) != _sha256(p)]
        if hashlib.sha256(Path(tmp, "README.md").read_bytes()).hexdigest() != hashlib.sha256(readme).hexdigest():
            bad.append("README.md (root)")
    if bad:
        raise RuntimeError(f"verification failed for {bad} (commit {commit.oid})")
    return {"repo": repo, "folder": folder, "commit": commit.oid, "files": len(files) + 1, "verified": "sha256",
            "private": True}
