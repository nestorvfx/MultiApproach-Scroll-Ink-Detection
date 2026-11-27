"""`ink9um prod archive-data`: the prepared production dataset -> a private Hugging Face dataset, so a new machine
downloads ~60 GB of ready data instead of rebuilding it (~200 GB of downloads and the official preparer).

Layout of the repository:
    <folder>.tar.zst.partNN   one stream per top-level folder of $INK9UM_DATA (labels, extra, coarse, fragments,
                          validation, test, official_validation, gated): tar of the folder, zstd level 3 (the zarr
                          chunks are already compressed; the official labels are ~362k small files, which a tar packs
                          into one stream), split into 10 GB parts (Hugging Face's per-file limit is 50 GB)
    splits.json, manifest.json, ink_9um_README.md     the split, the integrity record, the official corpus README
    code_ink9um_train.tar.gz                          the package that built it (src, configs, scripts, tests)
    README.md                                         what is where, how it was built, how to restore
Restore: hf download <repo> --repo-type dataset --local-dir D; per folder: cat D/<f>.tar.zst.part* | zstd -dc | tar x.
The upload (resumable, huggingface_hub upload_large_folder) is refused unless the repository is private; every file is
checked by size afterwards.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from ink9um_train import paths

FOLDERS = ("labels", "extra", "coarse", "fragments", "validation", "test", "official_validation", "gated")
FILES = ("splits.json", "manifest.json", "ink_9um_README.md")
PART = "10G"


PER_ITEM = {"gated": "gated/dls"}      # one stream per item: a later change re-packs one item, not the folder


def units(root: Path) -> list[tuple[str, str]]:
    """(archive name, folder relative to $INK9UM_DATA) of every stream."""
    out = []
    for f in FOLDERS:
        if not (root / f).exists():
            continue
        if f in PER_ITEM:
            sub = root / PER_ITEM[f]
            out += [(f"{PER_ITEM[f].replace('/', '-')}-{d.name}", f"{PER_ITEM[f]}/{d.name}")
                    for d in sorted(sub.iterdir()) if d.is_dir()]
        else:
            out.append((f, f))
    return out


def pack(stage: Path, only: set[str] | None = None) -> list[Path]:
    """Every stream (or only those named), skipping streams already packed (their .done marker)."""
    stage.mkdir(parents=True, exist_ok=True)
    out = []
    root = paths.data()
    for f, rel in units(root):
        if only is not None and f not in only:
            continue
        done = stage / f"{f}.tar.zst.done"
        if not done.exists():
            for old in stage.glob(f"{f}.tar.zst.part*"):
                old.unlink()
            t0 = time.time()
            tar = subprocess.Popen(["tar", "cf", "-", "-C", str(root), rel], stdout=subprocess.PIPE)
            zst = subprocess.Popen(["zstd", "-T0", "-3", "-q", "-c"], stdin=tar.stdout, stdout=subprocess.PIPE)
            tar.stdout.close()
            subprocess.run(["split", "-b", PART, "-d", "-a", "2", "-", str(stage / f"{f}.tar.zst.part")],
                           stdin=zst.stdout, check=True)
            if tar.wait() != 0 or zst.wait() != 0:
                raise RuntimeError(f"tar | zstd {f} failed")
            parts = sorted(stage.glob(f"{f}.tar.zst.part*"))
            subprocess.run(f"cat {' '.join(map(str, parts))} | zstd -t -q", shell=True, check=True)   # integrity
            done.write_text(json.dumps({p.name: p.stat().st_size for p in parts}))
            print(f"[archive] {f}: {sum(p.stat().st_size for p in parts) / 1e9:.2f} GB in {len(parts)} parts, "
                  f"{time.time() - t0:.0f} s", flush=True)
        out += sorted(stage.glob(f"{f}.tar.zst.part*"))
    if only is not None:
        return out
    for f in FILES:
        if (root / f).exists():
            (stage / f).write_bytes((root / f).read_bytes())
            out.append(stage / f)
    code = stage / "code_ink9um_train.tar.gz"
    subprocess.run(["tar", "czf", str(code), "-C", str(paths.ROOT.parent), "--exclude=.venv", "--exclude=third_party",
                    "--exclude=__pycache__", "--exclude=.setup", paths.ROOT.name], check=True)
    out.append(code)
    return out


def _f(v, nd=3):
    return "–" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def readme(stage: Path, repo: str) -> Path:
    """The dataset card, generated from splits.json and manifest.json: contents, splits, every coarse / Diamond item's
    registration and model check, what was excluded and why, the same-papyrus guard, restore and training steps."""
    splits = json.loads(paths.data("splits.json").read_text())
    rows = json.loads(paths.data("manifest.json").read_text())["items"]
    role = {it["name"]: it["role"] for it in splits["items"]}
    L = ["---", "license: other", "license_name: vesuvius-challenge-data-licence", "---",
         "# Production 9 µm ink training data (prod1)", "",
         "The prepared dataset of the production run of `ink9um_train`: the official `scrollprize/ink_9um` recipe on "
         "the official ink_9um corpus, PHerc0841 ×3 and PHerc0009B (official S3 labels), Fragments 1–5, the official "
         "coarse renders of the labelled surfaces and Diamond 7.91 µm renders of the labelled Paris 4 / 1667 surfaces. "
         "Plan and reasons: `ink_detection/research/PRODUCTION_DATA_PLAN.md`; code: `code_ink9um_train.tar.gz` "
         "(`src/ink9um_train/production.py`, `production_dls.py`). Built "
         f"{splits['written']} on one RTX 3090 box.", "",
         "**Private.** Derivatives of official Vesuvius Challenge data only (no community data): open-data CT, meshes "
         "and labels (CC BY-NC 4.0) and data under the dl.ash2txt registration terms (Fragments 1–6, the ink_9um bucket "
         "labels, the Diamond 7.91 µm scans), which may not be redistributed without written approval.", "",
         "## Files", "",
         "| file | restores to `$INK9UM_DATA/` | what |", "|---|---|---|",
         "| `labels.tar.zst.part00–03` | `labels/` | the official ink_9um corpus: 24 aligned + 5 native cases, labels as "
         "published, volumes built by the official preparer (some training labels cut by the same-papyrus guard) |",
         "| `extra.tar.zst.part00` | `extra/` | PHerc0841 ×3, PHerc0009B fine renders (test block + 2 mm gap removed) |",
         "| `coarse.tar.zst.part00` | `coarse/` | official coarse renders of labelled surfaces, labels transferred |",
         "| `fragments.tar.zst.part00` | `fragments/` | Fragments 1–5 at 9.6 µm |",
         "| `validation.tar.zst.part00` | `validation/` | PHerc0500P2 fine + coarse (selection set) |",
         "| `test.tar.zst.part00` | `test/` | Fragment 6; held-out block / region labels (`test/blocks/<item>/labels.npz`) |",
         "| `official_validation.tar.zst.part00` | `official_validation/` | the three official region masks |",
         "| `gated-dls-<item>.tar.zst.part00` | `gated/dls/<item>/` | one Diamond render each (roles below) |",
         "| `splits.json`, `manifest.json`, `ink_9um_README.md` | same | split and every item's record; integrity; the "
         "official corpus README |", "",
         "`splits.json` holds the authoritative record of every coarse and Diamond item (registration, model check, "
         "role). Streams packed while checks were still running may carry an older record for excluded items "
         "(Paris 4 w02, w03, w07); restore their `dls.json` from `splits.json` if they are ever needed.", "",
         "## Items the trainer reads (manifest.json)", "", "| kind | items | supervised cm² | ink cm² |", "|---|---|---|---|"]
    by: dict[str, list] = {}
    if paths.data("manifest.json").stat().st_mtime >= paths.data("splits.json").stat().st_mtime - 60:
        for r in rows:
            by.setdefault(r.get("kind", "?"), []).append(r)
        for kind, rs in sorted(by.items()):
            L.append(f"| {kind} | {len(rs)} | {sum(r.get('supervised_mm2', 0) for r in rs) / 100:.2f} | "
                     f"{sum(r.get('ink_mm2', 0) for r in rs) / 100:.2f} |")
    else:                                     # the manifest predates the final split: counts from splits.json only
        for it in splits["items"]:
            by.setdefault(f"{it['kind']} ({it['role']})", []).append(it)
        for kind, rs in sorted(by.items()):
            L.append(f"| {kind} | {len(rs)} | – | – |")
        L += ["", "`manifest.json` (areas, integrity) is not in this upload yet: `ink9um prod splits` writes it from the "
              "restored data."]
    L += ["", "Validation items (kind `validation`) give validation patches only; their sampling group has no batch "
          "quota.", "", "## Held out", "",
          "- **Validation (selection):** PHerc0500P2, fine + coarse — the trainer's online validation and the model / "
          "averaging choice after training.",
          "- **Test (never used for a choice):** Fragment 6 (`test/frag6`); the official regions of pherc0139-w016, "
          "pherc0814-46527, pherc1667-w029 (scored on the fine items with `official_validation/`, and as coarse "
          "versions); ~30 % blocks of PHerc0009B and each PHerc0841 surface, fine and coarse (`test/blocks/`). Every "
          f"held-out area left the training labels with a {splits['gap_mm']} mm gap.",
          "- **Excluded:** PHerc0343P (its infrared label canvas does not register rigidly to the S3 render).", ""]
    L += ["## Coarse renders (official S3, labels transferred here)", "",
          "Transfer: level-2 labels sampled through an affine map (scale, global phase correlation, per-tile affine "
          "field); model check: r1 (step 95k) on the render, forward / reversed, labels shifted ±6 px (and ±18 px "
          "when the optimum lay on the edge). Accepted at AUC ≥ 0.65 with forward ≥ reversed + 0.02.", "",
          "| item | role | supervised mm² | train mm² | test mm² | shift px | tile residual p90 px | AUC | reversed | "
          "best shift | status |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in splits.get("coarse", {}).items():
        mc, rg = r.get("model_check") or {}, r.get("registration") or {}
        L.append(f"| {name} | {r.get('role')} | {_f(r.get('supervised_mm2'), 1)} | {_f(r.get('train_supervised_mm2'), 1)}"
                 f" | {_f(r.get('test_scored_mm2'), 1)} | {rg.get('global_shift_px')} | {_f(rg.get('residual_px_p90'), 2)}"
                 f" | {_f(mc.get('auc_final'))} | {_f(mc.get('auc_reversed_at_best'))} | {mc.get('best_shift')} | "
                 f"{role.get(name)} |")
    L += ["", "## Diamond 7.91 µm renders (rendered here along the official meshes)", "",
          "Each shares its fine surface's physical key (the sampler splits that surface's share). Gates: registration "
          "peak ≥ 0.02, |shift| ≤ 24 px, tile residual p90 ≤ 3 px, depth-profile correlation ≥ 0.5; then the model check "
          "(above). The 8 / 64 batch cap leaves out the smallest accepted items when exceeded.", "",
          "| item | role | supervised mm² | tile residual p90 px | profile corr | AUC | reversed | best shift | note |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, r in splits.get("dls", {}).items():
        mc, rg = r.get("model_check") or {}, r.get("registration") or {}
        wide = r.get("model_check_wide")
        note = r.get("build_refused") or ""
        if mc and not mc.get("passed"):
            note = f"model check AUC {mc.get('auc_final')} < 0.65"
        if wide:
            note = (note + "; " if note else "") + f"±18 px re-check: best {wide['best_shift']} (+{wide['auc_best'] - wide['auc_stored']:.3f}), not moved"
        corr = max((r.get("profile_corr") or {"": None}).values(), default=None)
        L.append(f"| {name} | {role.get(name)} | {_f(r.get('supervised_mm2'), 1)} | {_f(rg.get('residual_px_p90'), 2)} | "
                 f"{_f(corr, 2)} | {_f(mc.get('auc_final'))} | {_f(mc.get('auc_reversed_at_best'))} | "
                 f"{mc.get('best_shift', '–')} | {note} |")
    g = splits.get("same_papyrus_guard") or {}
    cut = [p for p in g.get("pairs", []) if p.get("removed_px")]
    L += ["", "## Same-papyrus guard", "",
          f"Supervised pixels of another segment whose mesh points lie within {g.get('same_papyrus_um')} µm of a held-out "
          f"area, in connected areas ≥ {g.get('min_dup_mm2')} mm², left that segment's training labels (fine and coarse). "
          f"{len(g.get('pairs', []))} comparisons; cuts:", ""]
    L += [f"- {p['target']}: {p['removed_mm2']} mm² (traces {p['area']} again)" for p in cut] or ["- none"]
    L += ["", "## Restore and train on a new machine", "", "```bash",
          "# code: deploy ink9um_train (or unpack code_ink9um_train.tar.gz) and ink_detection_iteration (variants9 for "
          "`prod select`)",
          "HF_TOKEN=<read token> bash scripts/setup.sh           # environment, official checkpoints, tests",
          f"hf download {repo} --repo-type dataset --local-dir /workspace/prod_archive",
          "source scripts/env_prod.sh                           # INK9UM_LAYOUT=prod1, INK9UM_DATA=/workspace/ink9um_prod/data",
          "mkdir -p $INK9UM_DATA && cd /workspace/prod_archive && for f in $(ls *.tar.zst.part* | sed 's/.part[0-9]*$//' "
          "| sort -u); do cat $f.part* | zstd -dc | tar x -C $INK9UM_DATA; done",
          "cp splits.json manifest.json ink_9um_README.md $INK9UM_DATA/",
          "ink9um prod splits && ink9um status                  # every item must read ready",
          "ink9um prod train --run prod1-smoke --iterations 300 --smoke && ink9um prod audit --run prod1-smoke",
          "ink9um prod train --run prod1                        # stops at 40k; a checkpoint every 5k",
          "ink9um prod select --run prod1                       # model + reading on 0500P2; the tests, once",
          "```", ""]
    p = stage / "README.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p


def upload(repo: str) -> dict:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_WRITE_TOKEN")
    if not token:
        raise RuntimeError("HF_WRITE_TOKEN is not set")
    stage = paths.data().parent / "archive"
    files = pack(stage)
    files.append(readme(stage, repo))
    api = HfApi(token=token)
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.dataset_info(repo).private:
        raise RuntimeError(f"{repo} is not private: refusing to upload")
    api.upload_large_folder(repo_id=repo, repo_type="dataset", folder_path=str(stage),
                            ignore_patterns=["*.done", ".cache/**"], num_workers=16)
    info = api.dataset_info(repo, files_metadata=True)
    remote = {s.rfilename: s.size for s in info.siblings}
    bad = {f.name: (f.stat().st_size, remote.get(f.name)) for f in stage.iterdir()
           if f.is_file() and not f.name.endswith(".done") and remote.get(f.name) != f.stat().st_size}
    if bad:
        raise RuntimeError(f"size mismatch after upload: {bad}")
    return {"repo": repo, "private": info.private, "files": len(remote),
            "gb": round(sum(v or 0 for v in remote.values()) / 1e9, 2)}
