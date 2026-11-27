"""The all-data layout (`all1`): the refit's data (research/NEXT_9UM_TRAINING.md §8, step 3), built from the prod1
data. Both refits (128 px and 256 px) train on it.

Held out (the sentinel, never trained):
- **The three official regions** (PHerc0139 w016, PHerc0814 46527, PHerc1667 w029). As in prod1: outside their fine
  items' supervision; removed with a 2 mm gap from their coarse versions; removed from segments that trace the same
  papyrus again (the prod1 guard).
- **Fragment 6** (`test/`, not in the training config).
- **Paris 4 w02, every representation.** Its fine item becomes a validation item (validation mask = its supervision:
  the online validation set), and its Diamond render stays out. The same-papyrus guard removes its papyrus (with a
  2 mm margin) from the other Paris 4 segments on its volume and from their Diamond renders.

Everything else trains:
- prod1's training data;
- **PHerc0500P2, fine and coarse** (prod1's validation object; its validation masks are dropped);
- **the 0009B / 0841 test blocks:**
  - fine labels rebuilt from the official S3 labels, as `data.build_extra` builds them;
  - coarse labels re-sampled through each item's stored registration, as `production.build_coarse` builds them;
- **every Diamond render except w02:**
  - Paris 4 w01 / w03 / w05 / w06, which prod1 left out at its visibility floor;
  - w07, after a registration re-check with a stronger referee (`recheck_dls`).

Not built: the Diamond renders of 1667 w028 / w029. They were never rendered, and they hold the held-out 1667 w029
region.

The tree is a hard-linked copy of the prod1 data (`cp -al`). Every change writes new files: label arrays are staged and
swapped in, and records are unlinked before they are written. So the prod1 tree is never modified. Run as
`ink9um prod all1-data` with INK9UM_LAYOUT=all1 (scripts/env_all1.sh)."""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from ink9um_train import labels, paths

LAYOUT = "all1"
SENTINEL_CASE = "phercparis4-w02"
SENTINEL_DLS = "phercparis4-w02-dls791"
GROUP_0500P2 = "0500P2"
# Batch quotas (64): the official groups keep prod1's 20 / 14 / 7 / 2 and fragments 6. prod1's added survey scrolls
# (0841 7, 0009B 8) share their 15 with PHerc0500P2: 0841 5 (three surfaces), 0009B 6, 0500P2 4.
QUOTAS = {"0139": 20, "1667": 14, "Paris4": 7, "0814": 2, "fragments": 6, "0841": 5, "0009B": 6, GROUP_0500P2: 4}
QUOTAS_32 = {"0139": 10, "1667": 7, "Paris4": 4, "0814": 1, "fragments": 3, "0841": 2, "0009B": 3, GROUP_0500P2: 2}
DLS_MAX_SHARE = 12 / 64        # Diamond patches per batch: at most this (expected ~6 of 64 with every render)
DLS_RECHECK = ("phercparis4-w07-dls791",)   # trains only if the re-check confirms its registration
RECORD = "all1.json"           # the build record, at the data root


def log(msg: str) -> None:
    print(f"[all1 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _save_json(path: Path, obj) -> None:
    """Write a record without touching a hard-linked prod1 copy: unlink first, then write a new file."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        path.unlink()
    path.write_text(json.dumps(obj, indent=1))


def _unlink_tree(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _record() -> dict:
    p = paths.data(RECORD)
    return json.loads(p.read_text()) if p.exists() else {"layout": LAYOUT, "steps": {}}


def _done(step: str, info) -> None:
    rec = _record()
    rec["steps"][step] = {"written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "info": info}
    _save_json(paths.data(RECORD), rec)


def link_from(prod1_data: Path) -> None:
    """The all1 tree as a hard-linked copy of the prod1 data, without prod1's derived files (patch indexes, splits,
    manifest, the build caches)."""
    dst = paths.data()
    if (dst / RECORD).exists():
        return
    if dst.exists() and any(dst.iterdir()):
        raise RuntimeError(f"{dst} is not empty and holds no {RECORD}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.rmdir()
    subprocess.run(["cp", "-al", str(prod1_data), str(dst)], check=True)
    for name in ("splits.json", "manifest.json", "patch_cache.json", "patch_cache_p256.json", "cache"):
        _unlink_tree(dst / name)
    _done("link", {"from": str(prod1_data)})
    log(f"linked {prod1_data} -> {dst}")


def drop_derived() -> None:
    """On a tree restored from the archive (no link step): the prod1 derived files go, as link_from drops them."""
    for name in ("splits.json", "manifest.json", "patch_cache.json", "patch_cache_p256.json", "cache"):
        _unlink_tree(paths.data(name))
    if not paths.data(RECORD).exists():
        _done("restored", {"from": "the prod1 archive"})


def fetch_dls(prod1_splits: Path) -> dict:
    """The Diamond renders this tree lacks (prod1's box restored only those it trained), from the archive
    (INK9UM_DATA_REPO, one `gated-dls-<item>` stream each). Their dls.json comes from prod1's
    splits.json (authoritative: streams packed while checks were running carry an older record for some)."""
    import os

    from huggingface_hub import hf_hub_download

    from ink9um_train import production_dls as D
    from ink9um_train.sources import PROD_DATA_REPO

    records = json.loads(Path(prod1_splits).read_text())["dls"]
    out = {}
    for x in D.candidates():
        d = D.dls_dir(x)
        rec = records.get(x.name)
        if not rec or not rec.get("supervised_mm2"):
            continue                                              # never built (1667 w028 / w029)
        if not (d / "surface-volume.zarr").exists():
            part = hf_hub_download(PROD_DATA_REPO, f"gated-dls-{x.name}.tar.zst.part00", repo_type="dataset",
                                   token=os.environ.get("HF_TOKEN") or os.environ.get("HF_WRITE_TOKEN"),
                                   local_dir=str(paths.data("cache", "all1_dls")))
            subprocess.run(f"zstd -dc '{part}' | tar xf - -C '{paths.data()}'", shell=True, check=True)
            Path(part).unlink()
            out[x.name] = "fetched"
        else:
            out[x.name] = "present"
        _save_json(d / "dls.json", rec)
    shutil.rmtree(paths.data("cache", "all1_dls"), ignore_errors=True)
    _done("fetch_dls", out)
    log(f"Diamond renders: {out}")
    return out


def restore_blocks() -> dict:
    """The 0009B / 0841 test blocks back into training: fine labels from the official S3 labels (data.build_extra's
    policy), coarse labels re-sampled through the stored registration (production.build_coarse's path) without the
    block and its gap. Their test records go."""
    from ink9um_train import data
    from ink9um_train import production as P

    out = {}
    for name in P.TEST_BLOCKS:
        e = next(x for x in data.EXTRA if x.name == name)
        d = paths.data("extra", e.obj, name)
        cache = paths.data("cache", "all1", name)
        for z in ("inklabels.zarr", "supervision.zarr"):
            data.fetch_s3(f"{e.labels}/{z}", cache / z)
        ink0 = np.asarray(data._open_local(cache / "inklabels.zarr")[...]) > 0
        sup0 = np.asarray(data._open_local(cache / "supervision.zarr")[...]) > 0
        H2, W2 = (int(v) for v in P._open(d / "surface-volume.zarr").shape[1:])
        if labels.pooled_shape(ink0.shape, 4) != (H2, W2) or sup0.shape != ink0.shape:
            raise RuntimeError(f"{name}: labels {ink0.shape} do not pool to the item grid {(H2, W2)}")
        ink2 = labels.pool_integer(ink0.astype(np.float32) * 255, 4)
        sup2 = labels.pool_integer(sup0.astype(np.float32) * 255, 4)
        del ink0, sup0
        ink, sup, stats = labels.official_policy(ink2, sup2)
        P._rewrite(d, name, {"inklabels": ink & sup, "supervision_mask": sup},
                   {"layout": LAYOUT, "test_block_restored": True, "policy": stats})
        px = (e.pitch_um * 4 / 1000) ** 2
        info = {"fine_supervised_mm2": round(float(sup.sum()) * px, 2)}
        for c in P.COARSE:
            if c.fine != name:
                continue
            cd = P.coarse_dir(c)
            crec = json.loads((cd / "coarse.json").read_text())
            y0, y1, x0, x1 = crec["crop_yx"]
            fit = lambda a: np.pad(a, ((0, max(0, H2 - a.shape[0])), (0, max(0, W2 - a.shape[1]))))[:H2, :W2]  # noqa: E731
            on = lambda a: P.sample_affine(fit(a), np.array(crec["affine_A"]), np.array(crec["affine_b"]),  # noqa: E731
                                           (y1 - y0, x1 - x0), (y0, x0))
            cink, csup, cstats = labels.official_policy(on(ink2), on(sup2))
            P._rewrite(cd, c.name, {"inklabels": cink & csup, "supervision_mask": csup},
                       {"layout": LAYOUT, "test_block_restored": True, "policy": cstats})
            cpx = (c.pitch_um / 1000) ** 2
            crec.update({"train_supervised_mm2": round(float(csup.sum()) * cpx, 2), "test_scored_mm2": 0.0,
                         "layout": LAYOUT, "test_block_restored": True})
            _save_json(cd / "coarse.json", crec)
            _unlink_tree(cd / "heldout.npz")
            _unlink_tree(paths.data("test", "blocks", c.name))
            info[c.name] = crec["train_supervised_mm2"]
        _unlink_tree(paths.data("test", "blocks", name))
        shutil.rmtree(cache, ignore_errors=True)
        out[name] = info
        log(f"{name}: test block back in training: {info}")
    _done("restore_blocks", out)
    return out


def release_0500p2() -> dict:
    """PHerc0500P2 (fine and coarse) becomes training data: its validation masks go (the trainer reads a segment's
    `_validation_mask` file as held-out patches)."""
    removed = [str(p) for p in paths.data("validation").glob("pherc0500p2-1*/*_validation_mask.zarr")]
    for p in removed:
        _unlink_tree(Path(p))
    _done("release_0500p2", removed)
    log(f"0500P2: validation masks removed: {removed}")
    return {"removed": removed}


def sentinel_dir() -> Path:
    from ink9um_train.sources import ALIGNED

    return paths.data("labels", ALIGNED, SENTINEL_CASE)


def hold_out_sentinel() -> dict:
    """Paris 4 w02 held out: a validation mask over its whole supervision (the trainer then draws none of its patches
    for training; they form the online validation set)."""
    from ink9um_train import production as P

    d = sentinel_dir()
    vm = d / f"{SENTINEL_CASE}_validation_mask.zarr"
    if not vm.exists():
        sup = P._centre(d / f"{SENTINEL_CASE}_supervision_mask.zarr") > 0
        labels.write_label(vm, sup, {"role": "sentinel (all1): never trained", "layout": LAYOUT},
                           depth=int(P._open(d / "surface-volume.zarr").shape[0]))
    info = {"validation_mask": str(vm)}
    _done("hold_out_sentinel", info)
    log(f"{SENTINEL_CASE}: validation mask written")
    return info


def guard_sentinel() -> dict:
    """The same-papyrus guard for the sentinel (production.carve_same_papyrus's rule): the other Paris 4 segments on
    its volume lose supervised pixels within SAME_PAPYRUS_UM of its papyrus (its supervision plus GAP_MM), in
    connected areas of at least MIN_DUP_MM2; their Diamond renders lose the same pixels, mapped through their
    registration."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    from ink9um_train import production as P
    from ink9um_train import production_dls as D

    segs = P._segments()
    a = segs[SENTINEL_CASE]
    sup = P._centre(a["dir"] / f"{SENTINEL_CASE}_supervision_mask.zarr") > 0
    area = ndimage.distance_transform_edt(~sup) <= P.GAP_MM * 1000 / (a["pitch"] * a["factor"])
    pa, _ = P._mesh_points(P._mesh(a["segment"], a["volume"]), area, a["factor"], (0, 0), a["pitch"])
    if not len(pa):
        raise RuntimeError(f"{SENTINEL_CASE}: no point on its mesh")
    tree = cKDTree(pa)
    pairs, unchecked = [], []
    for n, s in segs.items():
        if n == SENTINEL_CASE or s["obj"] != a["obj"] or s["kind"] == "validation":
            continue
        if s["volume"] != a["volume"]:
            unchecked.append(n)
            continue
        ssup = P._centre(s["dir"] / f"{n}_supervision_mask.zarr") > 0
        pb, idx = P._mesh_points(P._mesh(s["segment"], s["volume"]), ssup, s["factor"], (0, 0), s["pitch"])
        dist, _ = tree.query(pb, distance_upper_bound=P.SAME_PAPYRUS_UM, workers=-1)
        near = np.zeros(ssup.size, bool)
        near[idx[np.isfinite(dist)]] = True
        near = near.reshape(ssup.shape)
        lab, k = ndimage.label(ndimage.binary_closing(near, iterations=2) & ssup)
        size = np.bincount(lab.ravel(), minlength=k + 1)
        big = size >= P.MIN_DUP_MM2 * 1e6 / (s["pitch"] * s["factor"]) ** 2
        big[0] = False
        dup = big[lab]
        row = {"area": SENTINEL_CASE, "target": n, "near_px": int(near.sum()), "removed_px": int(dup.sum()),
               "removed_mm2": round(float(dup.sum()) * (s["pitch"] * s["factor"] / 1000) ** 2, 3)}
        if dup.any():
            P._remove_from_item(n, s, dup, f"all1 sentinel {SENTINEL_CASE}")
            for x in D.candidates():
                if x.case != n or not (D.dls_dir(x) / "dls.json").exists():
                    continue
                xd = D.dls_dir(x)
                xrec = json.loads((xd / "dls.json").read_text())
                y0, y1, x0, x1 = xrec["crop_yx"]
                hit = P.sample_affine(dup.astype(np.float32) * 255, xrec["affine_A"], xrec["affine_b"],
                                      (y1 - y0, x1 - x0), (y0, x0)) > 0
                xs = (P._centre(xd / f"{x.name}_supervision_mask.zarr") > 0) & ~hit
                xi = (P._centre(xd / f"{x.name}_inklabels.zarr") > 0) & xs
                P._rewrite(xd, x.name, {"inklabels": xi, "supervision_mask": xs},
                           {"same_papyrus_removed_all1": SENTINEL_CASE})
                row[x.name] = int(hit.sum())
        pairs.append(row)
        log(f"guard: {SENTINEL_CASE} -> {n}: {row}")
    out = {"pairs": pairs, "unchecked_other_volume": unchecked}
    _save_json(paths.data("guard", "guard_all1.json"), out)
    _done("guard_sentinel", out)
    return out


def recorded_checks(path: Path) -> dict:
    """{item: all1_check} from a run record (ink9um_run.json: its splits list every item with its all1_check)."""
    rec = json.loads(Path(path).read_text())
    items = (rec.get("splits") or rec).get("items", [])
    return {it["name"]: it["all1_check"] for it in items if it.get("all1_check")}


def recheck_dls(checkpoint: Path | None, recorded: Path | None = None) -> dict:
    """The Diamond renders whose prod1 model check failed (DLS_RECHECK) re-checked with a stronger referee
    (`checkpoint`): trains only if the registration is confirmed. The labels' best shift must lie within 1 px of
    where they are stored, and the forward reading must beat the reversed one by ORIENT_MARGIN. No AUC floor applies:
    a low AUC measures how faint the ink is in that scan, not where the labels are. With `recorded` (a run record
    holding the re-check, e.g. all1-w256's ink9um_run.json) that result is used as recorded, with its source noted:
    the referee (prod1-w256's chosen model) is no longer stored."""
    from ink9um_train import production as P
    from ink9um_train import production_dls as D

    known = recorded_checks(recorded) if recorded else {}
    out = {}
    for x in D.candidates():
        if x.name not in DLS_RECHECK or not (D.dls_dir(x) / "dls.json").exists():
            continue
        d = D.dls_dir(x)
        rec = json.loads((d / "dls.json").read_text())
        if rec.get("all1_check"):
            out[x.name] = rec["all1_check"]
            continue
        if x.name in known:
            rec["all1_check"] = {**known[x.name], "source": f"recorded: {recorded}"}
            _save_json(d / "dls.json", rec)
            out[x.name] = rec["all1_check"]
            log(f"{x.name}: re-check as recorded {rec['all1_check']}")
            continue
        if checkpoint is None:
            raise SystemExit(f"{x.name}: no recorded re-check in {recorded}; --checkpoint <referee> is needed")
        r = P._model_scores(x, d, checkpoint)
        grid, best = r["grid"], r["best"]
        ok = (max(abs(best[0]), abs(best[1])) <= 1 and grid[best] - r["auc_reversed_at_best"] >= P.ORIENT_MARGIN
              and rec.get("gate_ok", True))
        res = {"checkpoint": str(checkpoint), "auc_stored": grid[(0, 0)], "best_shift": list(best),
               "auc_best": grid[best], "auc_reversed_at_best": r["auc_reversed_at_best"], "trains": bool(ok)}
        rec["all1_check"] = res
        _save_json(d / "dls.json", rec)
        out[x.name] = res
        log(f"{x.name}: re-check {res}")
    _done("recheck_dls", out)
    return out


def dls_in_training() -> tuple[list, list]:
    """Diamond renders that train in all1: every render that passed its build gates, except the sentinel's; a render in
    DLS_RECHECK only if its re-check confirmed it. The batch share must stay within DLS_MAX_SHARE."""
    from ink9um_train import production_dls as D

    keep, out = [], []
    for x in D.candidates():
        p = D.dls_dir(x) / "dls.json"
        if not p.exists():
            continue
        rec = json.loads(p.read_text())
        ok = rec.get("gate_ok", True) and not rec.get("build_refused") and x.name != SENTINEL_DLS
        if x.name in DLS_RECHECK:
            ok = ok and bool((rec.get("all1_check") or {}).get("trains"))
        else:
            ok = ok and bool(rec.get("accepted"))
        (keep if ok else out).append(x)
    return keep, out


DLS_TRAIN = ("pherc1667-w013-dls791", "pherc1667-w018-dls791", "pherc1667-w023-dls791", "pherc1667-w031-dls791",
             "phercparis4-w00-dls791", "phercparis4-w01-dls791", "phercparis4-w03-dls791", "phercparis4-w05-dls791",
             "phercparis4-w06-dls791", "phercparis4-w07-dls791", "phercparis4-w09-dls791")


def verify(run: str) -> dict:
    """The run's training config against the all1 split, from the config and the label files themselves:
    - what trains: 0500P2 fine and coarse, the restored 0009B / 0841 blocks, exactly DLS_TRAIN;
    - what validates: the sentinel only, its validation mask equal to its supervision;
    - what never appears: Fragment 6, the sentinel's Diamond render; no official region pixel in any supervision;
    - no other validation mask in a training folder.
    Writes runs/<run>/data_check.json; raises on any failure."""
    from ink9um_train import production as P

    cfg = json.loads(paths.runs(run, "train_config.json").read_text())
    train, val = {}, {}
    for d in cfg["datasets"]:
        for seg in d["segments"]:
            path = Path(d["surface_volume_paths"][seg]).parent
            (val if d["sampling_scroll"] == P.VALIDATION_SCROLL else train)[seg] = {"dir": path,
                                                                                  "group": d["sampling_scroll"]}
    fails, checks = [], {}

    def check(name, ok, detail=""):
        checks[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            fails.append(f"{name}: {detail}")

    check("validation is the sentinel only", list(val) == [SENTINEL_CASE], str(list(val)))
    sd = val.get(SENTINEL_CASE, {}).get("dir")
    if sd:
        vm, sm = sd / f"{SENTINEL_CASE}_validation_mask.zarr", sd / f"{SENTINEL_CASE}_supervision_mask.zarr"
        check("sentinel validation mask = its supervision", vm.exists() and np.array_equal(P._centre(vm) > 0,
                                                                                          P._centre(sm) > 0))
    check("sentinel not trained", SENTINEL_CASE not in train and SENTINEL_DLS not in train)
    check("Fragment 6 not in the config", P.FRAGMENT_TEST not in train and P.FRAGMENT_TEST not in val)
    for n in ("pherc0500p2-1", "pherc0500p2-1-c936"):
        check(f"{n} trains in group {GROUP_0500P2}", train.get(n, {}).get("group") == GROUP_0500P2,
              str(train.get(n, {}).get("group")))
    for name in P.TEST_BLOCKS:
        restored = name in train and "test_block_restored" in P._attrs(
            train[name]["dir"] / f"{name}_supervision_mask.zarr")
        check(f"{name}: test block restored and trained", restored)
    dls = sorted(n for n in train if n.endswith("-dls791"))
    check("Diamond renders trained = the 11 expected", dls == sorted(DLS_TRAIN), str(dls))
    stray = [n for n, x in train.items() if (x["dir"] / f"{n}_validation_mask.zarr").exists()]
    check("no validation mask in a training folder", not stray, str(stray))
    for case in P.OFFICIAL_REGIONS:
        region = P._centre(paths.data("official_validation", case, f"{case}_validation_mask.zarr")) > 0
        sup = P._centre(train[case]["dir"] / f"{case}_supervision_mask.zarr") > 0 if case in train else None
        inside = int((region & sup).sum()) if sup is not None and sup.shape == region.shape else -1
        check(f"official region {case}: no supervised pixel inside", inside == 0, f"{inside} px")
    out = {"run": run, "layout": paths.layout(), "ok": not fails, "checks": checks, "train_items": len(train),
           "groups": sorted({x["group"] for x in train.values()}), "quotas": cfg["fixed_scroll_prior"]
           ["target_batch_counts"], "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    _save_json(paths.runs(run, "data_check.json"), out)
    if fails:
        raise RuntimeError("the all1 split check failed:\n  " + "\n  ".join(fails))
    return out


def average(run: str, first: int, last: int) -> Path:
    """The refit's model: the uniform weight average of the run's checkpoints from step `first` to `last` (the window
    fixed beforehand from prod1 / prod1-w256's selections; the refit has no selection set). Written to
    runs/<run>/final/chosen.pth with final.json."""
    from ink9um_train import select_model as S

    run_dir = paths.runs(run)
    members = sorted((p for p in run_dir.glob("ckpt_*.pth") if first <= S._step(p) <= last), key=S._step)
    steps = [S._step(p) for p in members]
    expected = list(range(first, last + 1, 5000))
    if steps != expected:
        raise RuntimeError(f"{run}: checkpoints {steps} do not cover {expected}")
    out = run_dir / "final" / "chosen.pth"
    if out.exists():
        out.unlink()
    S.soup(members, out)
    _save_json(run_dir / "final" / "final.json",
               {"run": run, "layout": LAYOUT, "average_of_steps": steps, "reading": "4-pass",
                "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    log(f"{run}: average of steps {steps} -> {out}")
    return out


def write_splits() -> Path:
    """splits.json of the all1 layout: every item's role, the sentinel, the build record."""
    from ink9um_train import data
    from ink9um_train import production as P
    from ink9um_train import production_dls as D
    from ink9um_train.sources import ALIGNED

    items = []
    for c in data.official_cases():
        role = "sentinel (online validation; never trained)" if c["case"] == SENTINEL_CASE else "train"
        items.append({"name": c["case"], "role": role, "kind": "official_" + ("aligned" if c["set"] == ALIGNED
                                                                              else "native"),
                      "dir": str(paths.data("labels", c["set"], c["case"]))})
    for e in data.EXTRA:
        val = e.obj == "PHerc0500P2"
        items.append({"name": e.name, "role": "train", "kind": "fine_s3", "representation": e.representation,
                      "group": GROUP_0500P2 if val else e.scroll,
                      "dir": str(P.fine_dir("validation" if val else "extra", e.name))})
    for c in P.COARSE:
        state = P.coarse_state(c)
        items.append({"name": c.name, "role": "train" if state else ("excluded" if state is False else "pending"),
                      "kind": "coarse", "representation": c.representation, "physical": c.physical,
                      "group": GROUP_0500P2 if c.role == "validation" else c.scroll, "dir": str(P.coarse_dir(c))})
    for f in data.FRAGMENTS:
        items.append({"name": f.key, "role": "sentinel (test)" if f.key == P.FRAGMENT_TEST else "train",
                      "kind": "fragment",
                      "dir": str(paths.data("test" if f.key == P.FRAGMENT_TEST else "fragments", f.key))})
    keep, out = dls_in_training()
    for x in keep + out:
        rec = json.loads((D.dls_dir(x) / "dls.json").read_text())
        role = "train" if x in keep else ("sentinel (never trained)" if x.name == SENTINEL_DLS else "excluded")
        items.append({"name": x.name, "role": role, "kind": "dls_7p91", "representation": rec.get("representation"),
                      "model_check": rec.get("model_check"), "all1_check": rec.get("all1_check"),
                      "dir": str(D.dls_dir(x))})
    sentinel = {"official_regions": {c: str(paths.data("official_validation", c)) for c in P.OFFICIAL_REGIONS},
                "fragment": str(paths.data("test", P.FRAGMENT_TEST)), "paris4": SENTINEL_CASE,
                "paris4_dls": SENTINEL_DLS}
    guard = paths.data("guard", "guard_all1.json")
    rec = {"layout": LAYOUT, "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "items": items,
           "sentinel": sentinel, "quotas": QUOTAS, "build": _record(),
           "same_papyrus_guard_prod1": json.loads(paths.data("guard", "guard.json").read_text())
           if paths.data("guard", "guard.json").exists() else None,
           "same_papyrus_guard_sentinel": json.loads(guard.read_text()) if guard.exists() else None,
           "notes": ["all1: the refit's data (NEXT_9UM_TRAINING.md §8 step 3). Sentinel never trained: the official "
                     "regions, Fragment 6, Paris 4 w02 in every representation. Everything else trains.",
                     "Not built: the Diamond renders of 1667 w028 / w029 (never rendered; they hold the held-out "
                     "1667 w029 region)."]}
    p = paths.data("splits.json")
    _save_json(p, rec)
    return p


def build(prod1_data: Path | None, checkpoint: Path | None, recorded: Path | None = None) -> dict:
    """Every step, each once (the record at the data root lists what is done): link (or the restored archive), the
    blocks, 0500P2, the sentinel and its guard, the Diamond re-check; then splits and manifest."""
    from ink9um_train import data
    from ink9um_train import production as P

    if prod1_data is not None:
        link_from(prod1_data)
        prod1_splits = Path(prod1_data) / "splits.json"
    else:
        prod1_splits = paths.data("splits.json")              # the archive's splits.json, read before it is replaced
        if prod1_splits.exists() and not paths.data("splits_prod1.json").exists():
            shutil.copyfile(prod1_splits, paths.data("splits_prod1.json"))
        prod1_splits = paths.data("splits_prod1.json")
        drop_derived()
    steps = _record()["steps"]
    if "fetch_dls" not in steps:
        fetch_dls(prod1_splits)
    if "restore_blocks" not in steps:
        restore_blocks()
    if "release_0500p2" not in steps:
        release_0500p2()
    if "hold_out_sentinel" not in steps:
        hold_out_sentinel()
    if "guard_sentinel" not in steps:
        guard_sentinel()
    if "recheck_dls" not in steps:
        recheck_dls(checkpoint, recorded)
    for name in ("splits.json", "manifest.json"):
        _unlink_tree(paths.data(name))
    write_splits()
    data.write_manifest()
    keep, out = dls_in_training()
    log(f"Diamond renders training: {[x.name for x in keep]}; out: {[x.name for x in out]}")
    return _record()
