"""`ink9um prod select`: after the production run, choose the model and its inference, then report the tests once
(PRODUCTION_DATA_PLAN.md, Read-first §E).

1. Candidates: every checkpoint of the run (every 5k steps); uniform weight averages ("soups") over the windows
   SOUP_WINDOWS; a greedy soup (Wortsman et al. 2022: checkpoints in order of their own validation score, each kept
   if the average improves).
2. Each candidate runs plain and with the 4-pass (the mean of pooled ranks over: the render, in-plane x0.7, depth
   x1.25 with in-plane x0.8, a 180-degree turn), forward and reversed, on the validation object PHerc0500P2's coarse
   render (its fine render when the coarse one was refused). Inference: ink_consensus/variants9.py (the official
   inference pieces). Scores use a fixed random sample per item: up to 3M scored pixels plus 1M others.
3. Score: ink found at FPR 0.5 % (TPR on the scored pixels) on the coarse render (the prize format), with a 1 mm block
   bootstrap (BOOT draws of whole blocks, the same draws for every candidate, so differences are paired). The choice:
   the best; a candidate whose paired difference to the best is within one bootstrap SE of that difference ties with
   it, and ties go to the pre-registered default DEFAULT (the 10k-30k soup with the 4-pass) when it is among them.
4. Calibration: the true FDR at nominal decoy FDR 1 / 2 / 5 / 10 % for the chosen model and reading; the production
   cut is the largest nominal level whose true FDR is at most 5 % (a level with no detection is not achieved).
5. Tests, reported once and never used for a choice: Fragment 6, the official regions (fine), the coarse versions of
   the official regions, the 0009B / 0841 blocks (fine and coarse); for the chosen model, the official early soups
   (4-pass) and r1 (4-pass) on identical pixels.
Output: runs/<run>/selection/ (selection.json, selection.md, chosen.pth, the variant maps).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ink9um_train import paths

POLICY = ["base", "xy0.7", "rs1.25_0.8", "rot180"]
SOUP_WINDOWS = {"soup_10k-30k": (10000, 30000), "soup_10k-40k": (10000, 40000), "soup_20k-40k": (20000, 40000),
                "soup_5k-20k": (5000, 20000)}
DEFAULT = ("soup_10k-30k", "4-pass")
FPR = 0.005
BLOCK_MM = 1.0
BOOT = 500
BINS = 8192               # bootstrap: per-block histograms of the pooled-rank score (exact point estimates)
QS = (0.01, 0.02, 0.05, 0.10)
FDR_TARGET = 0.05
SCORE_SAMPLE = 3_000_000  # scored pixels per item (a fixed random sample; the rank reference adds 1M unscored ones)
GREEDY_MAX = 5            # the greedy average considers the best GREEDY_MAX single checkpoints


def variants9() -> Path:
    """The consensus package's variants9.py, vendored here (infer9/VENDORED.md: ink_detection_iteration removed the
    package on 2026-10-08)."""
    p = Path(__file__).with_name("infer9") / "variants9.py"
    if not p.exists():
        raise FileNotFoundError(f"{p}: missing (infer9/VENDORED.md)")
    return p


# ------------------------------------------------------------------------------------------------- render adapters
def render_dir(item_dir: Path, name: str, pitch_um: float, scored: np.ndarray | None = None) -> Path:
    """variants9's render layout for an item: surface.zarr (a link to the item's volume array), valid.tif (the
    volume's non-empty surface layer), render.json."""
    import tifffile
    import zarr

    rd = paths.runs("select_renders", name)
    if (rd / "render.json").exists():
        return rd
    rd.mkdir(parents=True, exist_ok=True)
    arr = item_dir / "surface-volume.zarr" / "0"
    link = rd / "surface.zarr"
    if not link.exists():
        link.symlink_to(arr, target_is_directory=True)
    v = zarr.open_array(str(arr), mode="r")
    valid = np.asarray(v[v.shape[0] // 2]) > 0
    tifffile.imwrite(rd / "valid.tif", valid.astype(np.uint8) * 255)
    (rd / "render.json").write_text(json.dumps({"surface_layer": int(v.shape[0] // 2), "pitch_um": pitch_um,
                                                "layers": int(v.shape[0]), "item": str(item_dir)}))
    return rd


def run_variants(models: list[dict], renders: list[dict], variants: list[str], out_root: Path, tag: str,
                 workers: int | None = None) -> None:
    """One variants9 process: every model x render x variant, forward and reversed, float16 maps. workers: its data
    loader processes (default: the CPU budget less 4)."""
    ref = renders[0]
    job = {"renders": [{**r, "out": str(out_root / r["id"])} for r in renders], "models": models,
           "variants": variants, "suffix": "", "dtype": "float16", "train_pitch_um": 9.6, "batch_size": 64,
           "workers": workers or max(4, paths.cpu_budget() - 4),
           "reference": {"dir": ref["dir"], "surface_layer": ref["surface_layer"]}}
    jf = out_root / f"job_{tag}.json"
    jf.parent.mkdir(parents=True, exist_ok=True)
    jf.write_text(json.dumps(job, indent=1))
    subprocess.run([sys.executable, str(variants9()), str(jf)], check=True)


# ------------------------------------------------------------------------------------------------- scoring
def _pooled_rank(t: np.ndarray, d: np.ndarray):
    s = np.sort(np.concatenate([t, d]))
    n = 2.0 * s.size
    q = lambda x: (np.searchsorted(s, x, "left") + np.searchsorted(s, x, "right")) / n  # noqa: E731
    return q(t), q(d)


def signal(maps: dict, valid, reading: str):
    """(target, decoy) rank vectors over the valid pixels (a mask, or flat indices) for a reading ("plain" or
    "4-pass")."""
    names = ["base"] if reading == "plain" else POLICY
    pick = (lambda a: a.reshape(-1)[valid]) if np.asarray(valid).dtype != bool else (lambda a: a[valid])  # noqa: E731
    pr = [_pooled_rank(pick(maps[v]).astype(np.float32), pick(maps[v + "|r"]).astype(np.float32)) for v in names]
    t, d = np.mean([a for a, _ in pr], 0), np.mean([b for _, b in pr], 0)
    return _pooled_rank(t, d)


def tpr_at_fpr(s: np.ndarray, y: np.ndarray, fpr: float = FPR) -> float:
    neg = np.sort(s[~y])[::-1]
    if neg.size == 0 or y.sum() == 0:
        return float("nan")
    k = max(1, int(np.floor(fpr * neg.size)))
    thr = neg[k - 1]
    return float((s[y] > thr).mean())


def decoy_cut(t: np.ndarray, d: np.ndarray, q: float) -> float:
    st, sd = np.sort(t), np.sort(d)
    levels = st[(np.concatenate([np.linspace(0.5, 0.99, 400), np.linspace(0.99, 0.99999, 400)]) * (st.size - 1))
                .astype(int)]
    nt = st.size - np.searchsorted(st, levels, "left")
    nd = sd.size - np.searchsorted(sd, levels, "left")
    ok = ((nd + 1) / np.maximum(nt, 1) <= q) & (nt >= 50)
    return float(levels[np.argmax(ok)]) if ok.any() else float("inf")


def _tpr_hist(pos: np.ndarray, neg: np.ndarray, fpr: float = FPR) -> np.ndarray:
    """TPR at FPR from score histograms (..., BINS), ascending bins: the threshold keeps whole top bins whose negatives
    stay within fpr."""
    cn, cp = neg[..., ::-1].cumsum(-1), pos[..., ::-1].cumsum(-1)
    N, P = cn[..., -1:], cp[..., -1:]
    k = (cn <= fpr * N).sum(-1)
    got = np.take_along_axis(cp, np.maximum(k - 1, 0)[..., None], -1)[..., 0]
    return np.where(k > 0, got, 0) / np.maximum(P[..., 0], 1)


_DRAWS: dict[tuple[str, int], np.ndarray] = {}


def _draws(item_id: str, n_blocks: int) -> np.ndarray:
    """(BOOT, n_blocks) block counts of the bootstrap draws of an item: fixed per item, shared by every candidate.
    Cached per (item, number of blocks): one item id can be scored on two cuts (depth_search's box and the whole
    render), and the draws depend on both."""
    if (item_id, n_blocks) not in _DRAWS:
        import zlib

        rng = np.random.default_rng(zlib.crc32(item_id.encode()))
        _DRAWS[(item_id, n_blocks)] = np.stack([np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks)
                                                for _ in range(BOOT)]).astype(np.float64)
    return _DRAWS[(item_id, n_blocks)]


def score(t, d, scored, y, blocks, item_id: str) -> tuple[dict, np.ndarray]:
    """TPR at FPR on the scored pixels with its block-bootstrap SE (and the bootstrap draws, for paired comparisons);
    tpr and true FDR at the nominal decoy levels."""
    s, yy = t[scored], y[scored]
    _, inv = np.unique(blocks[scored], return_inverse=True)
    nb = int(inv.max()) + 1
    q = np.minimum((s * BINS).astype(np.int64), BINS - 1)
    pos = np.bincount(inv[yy] * BINS + q[yy], minlength=nb * BINS).reshape(nb, BINS).astype(np.float64)
    neg = np.bincount(inv[~yy] * BINS + q[~yy], minlength=nb * BINS).reshape(nb, BINS).astype(np.float64)
    W = _draws(item_id, nb)
    boots = _tpr_hist(W @ pos, W @ neg)
    out = {"tpr@fpr0.5%": round(tpr_at_fpr(s, yy), 4), "se": round(float(np.std(boots)), 4)}
    for lv in QS:
        c = decoy_cut(t, d, lv)
        h = (t >= c)[scored]
        tp, fp = float((h & yy).sum()), float((h & ~yy).sum())
        out[f"q{lv:g}"] = {"tpr": round(tp / max(float(yy.sum()), 1), 4),
                           "true_fdr": round(fp / (tp + fp), 4) if tp + fp else None}
    return out, boots


def _blocks(shape, pitch_um: float) -> np.ndarray:
    bpx = max(1, int(round(BLOCK_MM * 1000 / pitch_um)))
    yy, xx = np.indices(shape)
    return (yy // bpx) * (shape[1] // bpx + 1) + xx // bpx


# ------------------------------------------------------------------------------------------------- soups
def soup(ckpts: list[Path], dst: Path) -> Path:
    import torch

    if dst.exists():
        return dst
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in ckpts]
    key = "model"
    sd, tied = {}, {}
    for k, v in cks[0][key].items():
        alias = (v.untyped_storage().data_ptr(), v.storage_offset(), tuple(v.shape), tuple(v.stride()))
        if alias in tied:                       # one tensor under two names (a module registered twice): kept as one
            sd[k] = sd[tied[alias]]
            continue
        tied[alias] = k
        sd[k] = (sum(c[key][k].double() for c in cks) / len(cks)).to(v.dtype) if v.is_floating_point() else v
    out = {k: v for k, v in cks[0].items() if k in ("config", "step")}           # no optimizer / schedule
    out["model"] = sd
    out["soup_of"] = [str(p) for p in ckpts]
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)
    return dst


def patch_of(ckpt) -> int:
    """The in-plane input window of a checkpoint (its training config's patch size)."""
    import torch

    cfg = torch.load(ckpt, map_location="cpu", weights_only=False).get("config") or {}
    ps = cfg.get("patch_size") if isinstance(cfg, dict) else None
    return int(ps[-1]) if ps else 128


def _step(p: Path) -> int:
    return int(p.stem.split("_")[-1])


# ------------------------------------------------------------------------------------------------- items
def _centre(path: Path) -> np.ndarray:
    import zarr

    node = zarr.open(str(path), mode="r")
    a = node["0"] if hasattr(node, "keys") else node
    return np.asarray(a[a.shape[0] // 2])


def _item(name: str, vol_dir: Path, pitch_um: float, ink: np.ndarray, scored: np.ndarray, crop: bool) -> dict:
    """A scoring item: its render (cropped to the scored area + 512 px when crop), labels on the render grid."""
    import tifffile
    import zarr

    arr = zarr.open_array(str(vol_dir / "surface-volume.zarr" / "0"), mode="r")
    box = (0, int(arr.shape[1]), 0, int(arr.shape[2]))
    if crop:
        ys, xs = np.nonzero(scored)
        box = (max(0, int(ys.min()) - 512), min(int(arr.shape[1]), int(ys.max()) + 513),
               max(0, int(xs.min()) - 512), min(int(arr.shape[2]), int(xs.max()) + 513))
    rd = paths.runs("select_renders", name)
    y0, y1, x0, x1 = box
    if not (rd / "render.json").exists():
        rd.mkdir(parents=True, exist_ok=True)
        if crop:
            v = np.asarray(arr[:, y0:y1, x0:x1])
            z = zarr.open_array(str(rd / "surface.zarr"), mode="w", shape=v.shape, chunks=(v.shape[0], 256, 256),
                                dtype="uint8")
            z[:] = v
        else:
            (rd / "surface.zarr").symlink_to(vol_dir / "surface-volume.zarr" / "0", target_is_directory=True)
            v = arr
        valid = np.asarray(v[v.shape[0] // 2]) > 0
        tifffile.imwrite(rd / "valid.tif", valid.astype(np.uint8) * 255)
        (rd / "render.json").write_text(json.dumps({"surface_layer": int(v.shape[0] // 2), "pitch_um": pitch_um,
                                                    "box_yx": list(box), "item": str(vol_dir)}))
    rec = json.loads((rd / "render.json").read_text())
    if list(rec.get("box_yx", box)) != list(box) or rec.get("item") != str(vol_dir):
        import shutil

        shutil.rmtree(rd)                                      # the labels moved since the render was cut: cut it again
        return _item(name, vol_dir, pitch_um, ink, scored, crop)
    return {"id": name, "dir": str(rd), "surface_layer": rec["surface_layer"], "pitch_um": pitch_um,
            "ink": ink[y0:y1, x0:x1], "scored": scored[y0:y1, x0:x1]}


def validation_items() -> list[dict]:
    from ink9um_train import production as P

    vc = next(c for c in P.COARSE if c.role == "validation")
    sets = [("fine", P.fine_dir("validation", "pherc0500p2-1"), "pherc0500p2-1", 2.215 * 4)]
    if P.coarse_accepted(vc):                        # the coarse render, unless its gates refused it
        sets.append(("coarse", P.coarse_dir(vc), vc.name, vc.pitch_um))
    out = []
    for kind, d, name, pitch in sets:
        sup = _centre(d / f"{name}_supervision_mask.zarr") > 0
        ink = _centre(d / f"{name}_inklabels.zarr") > 0
        it = _item(f"val_{kind}", d, pitch, ink & sup, sup, crop=False)
        out.append(it)
    return out


def test_items() -> list[dict]:
    from ink9um_train import production as P
    from ink9um_train.sources import ALIGNED, EXTRA

    out = []
    d = paths.data("test", P.FRAGMENT_TEST)
    sup = _centre(d / f"{P.FRAGMENT_TEST}_supervision_mask.zarr") > 0
    ink = _centre(d / f"{P.FRAGMENT_TEST}_inklabels.zarr") > 0
    out.append(_item("test_frag6", d, 9.596, ink & sup, sup, crop=False))
    for case in ("pherc0139-w016", "pherc0814-46527", "pherc1667-w029"):
        d = paths.data("labels", ALIGNED, case)
        region = _centre(paths.data("official_validation", case, f"{case}_validation_mask.zarr")) > 0
        ink = _centre(d / f"{case}_inklabels.zarr") > 0
        out.append(_item(f"test_region_{case}", d, 9.596, ink & region, region, crop=True))
    for t in sorted(paths.data("test", "blocks").glob("*/labels.npz")):
        name = t.parent.name
        z = np.load(t)
        coarse = next((c for c in P.COARSE if c.name == name), None)
        if coarse and not P.coarse_accepted(coarse):
            continue                                     # its labels failed the model check: no fair test
        if coarse:
            d, pitch = P.coarse_dir(coarse), coarse.pitch_um
        else:
            e = next(e for e in EXTRA if e.name == name)
            d, pitch = P.fine_dir("extra", name), e.pitch_um * 4
        out.append(_item(f"test_block_{name}", d, pitch, z["ink"] & z["scored"], z["scored"], crop=True))
    return out


def _maps(out_root: Path, item_id: str, model_id: str) -> dict:
    with np.load(out_root / item_id / f"{model_id}.npz") as z:
        return {k: z[k] for k in z.files}


BOOTS: dict[tuple[str, str, str], np.ndarray] = {}         # (model, reading, item) -> bootstrap draws


_SAMPLES: dict[str, np.ndarray] = {}


def _sample(it: dict) -> np.ndarray:
    """Flat pixel indices an item is scored on, fixed per item: up to SCORE_SAMPLE scored pixels and 1M others (the
    rank reference of the decoy cut, as on a whole sheet). Millions of pixels give scores to about +-0.001."""
    if it["id"] not in _SAMPLES:
        import zlib

        rng = np.random.default_rng(zlib.crc32(it["id"].encode()))
        sc = np.flatnonzero(it["scored"].ravel())
        other = np.flatnonzero(~it["scored"].ravel())
        sc = sc if len(sc) <= SCORE_SAMPLE else rng.choice(sc, SCORE_SAMPLE, replace=False)
        other = other if len(other) <= 1_000_000 else rng.choice(other, 1_000_000, replace=False)
        _SAMPLES[it["id"]] = np.sort(np.concatenate([sc, other]))
    return _SAMPLES[it["id"]]


def _evaluate(out_root: Path, items: list[dict], model_id: str) -> dict:
    res = {}
    for it in items:
        m = _maps(out_root, it["id"], model_id)
        idx = _sample(it)
        blocks = _blocks(it["scored"].shape, it["pitch_um"]).ravel()[idx]
        scored, ink = it["scored"].ravel()[idx], it["ink"].ravel()[idx]
        for reading in ("plain", "4-pass"):
            t, d = signal(m, idx, reading)
            r, boots = score(t, d, scored, ink, blocks, it["id"])
            res.setdefault(reading, {})[it["id"]] = r
            BOOTS[(model_id, reading, it["id"])] = boots
    return res


# ------------------------------------------------------------------------------------------------- run
def run(run_name: str, stop_at: int = 40000) -> Path:
    import shutil

    out = paths.runs(run_name, "selection")
    maps_root = out / "maps"
    ckpts = sorted((p for p in paths.runs(run_name).glob("ckpt_*.pth") if 0 < _step(p) <= stop_at), key=_step)
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints in {paths.runs(run_name)}")
    val = validation_items()
    sel = "val_coarse" if any(it["id"] == "val_coarse" for it in val) else "val_fine"   # the selection item
    val = [it for it in val if it["id"] == sel]          # candidates are read on the selection item only
    renders = [{k: it[k] for k in ("id", "dir", "surface_layer", "pitch_um")} for it in val]
    models = [{"id": p.stem, "path": str(p)} for p in ckpts]
    for name, (a, b) in SOUP_WINDOWS.items():
        members = [p for p in ckpts if a <= _step(p) <= b]
        if members:
            models.append({"id": name, "path": str(soup(members, out / "soups" / f"{name}.pth"))})
    t0 = time.time()
    run_variants(models, renders, POLICY, maps_root, "candidates")
    table = {m["id"]: _evaluate(maps_root, val, m["id"]) for m in models}

    def key(mid: str, reading: str = "4-pass") -> float:
        return table[mid][reading][sel]["tpr@fpr0.5%"]

    # greedy soup over the single checkpoints, in order of their own coarse 4-pass score
    order = sorted((m["id"] for m in models if m["id"].startswith("ckpt_")), key=key, reverse=True)[:GREEDY_MAX]
    kept, best = [order[0]], key(order[0])
    for cand in order[1:]:
        trial = kept + [cand]
        mid = f"greedy{len(trial)}_{cand}"
        path = soup([paths.runs(run_name, f"{k}.pth") for k in trial], out / "soups" / f"{mid}.pth")
        run_variants([{"id": mid, "path": str(path)}], renders, POLICY, maps_root, mid)
        table[mid] = _evaluate(maps_root, val, mid)
        if key(mid) > best:
            kept, best = trial, key(mid)
    greedy = soup([paths.runs(run_name, f"{k}.pth") for k in kept], out / "soups" / "greedy.pth")
    paths_by_id = {m["id"]: m["path"] for m in models}
    paths_by_id.update({mid: str(out / "soups" / f"{mid}.pth") for mid in table if mid.startswith("greedy")})
    # the choice: ties (paired bootstrap difference to the best within one SE) go to the pre-registered default
    cands = [(mid, reading) for mid in table for reading in ("plain", "4-pass")]
    point = {c: table[c[0]][c[1]][sel]["tpr@fpr0.5%"] for c in cands}
    best_c = max(cands, key=point.get)
    tie = []
    for c in cands:
        diff = BOOTS[(*best_c, sel)] - BOOTS[(*c, sel)]
        if point[best_c] - point[c] <= float(np.std(diff)):
            tie.append(c)
    chosen = DEFAULT if DEFAULT in tie else best_c
    calib = table[chosen[0]][chosen[1]][sel]
    ok = [q for q in QS if calib[f"q{q:g}"]["true_fdr"] is not None and calib[f"q{q:g}"]["true_fdr"] <= FDR_TARGET]
    cut = max(ok) if ok else None
    shutil.copyfile(paths_by_id.get(chosen[0], str(greedy)), out / "chosen.pth")
    # tests, once: the chosen model, the official early soups and r1, each with its reading
    tests = test_items()
    t_renders = [{k: it[k] for k in ("id", "dir", "surface_layer", "pitch_um")} for it in tests]
    off = paths.models("ink_9um")
    baselines = [{"id": "chosen", "path": str(out / "chosen.pth")},
                 *({"id": f"official_soup{s}_early", "soup_dir": str(out / "soups"),
                    "paths": [str(off / f"hybrid_3d2d-seed{s}" / f"step-{k:06d}.pth") for k in (10000, 20000, 30000)]}
                   for s in (42, 43)),
                 {"id": "r1_095k", "path": str(paths.models("ink9um_r1", "ckpt_095000.pth"))}]
    baselines = [b for b in baselines if all(Path(p).exists() for p in b.get("paths", [b.get("path", "")]))]
    for f in maps_root.glob("*/chosen.npz"):                    # maps of an earlier choice
        f.unlink()
    groups: dict[int, list] = {}                              # one inference job per input window (patch size)
    for bl in baselines:
        groups.setdefault(patch_of(bl.get("paths", [bl.get("path")])[0]), []).append(bl)
    for patch, members in sorted(groups.items()):
        run_variants(members, t_renders, POLICY, maps_root, f"tests_p{patch}")
    test_table = {b["id"]: _evaluate(maps_root, tests, b["id"]) for b in baselines}
    rec = {"run": run_name, "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "candidates": table,
           "selection_item": sel, "greedy_members": kept, "chosen": {"model": chosen[0], "reading": chosen[1],
                                              "within_se_of_best": [list(c) for c in tie]},
           "production_cut_nominal_fdr": cut, "calibration": calib, "tests": test_table,
           "seconds": round(time.time() - t0)}
    (out / "selection.json").write_text(json.dumps(rec, indent=1))
    _report(out, rec)
    return out / "selection.md"


def _report(out: Path, rec: dict) -> None:
    cut = rec["production_cut_nominal_fdr"]
    cut_s = f"nominal decoy FDR {cut:.0%}" if cut is not None else (
        f"none (no nominal level reached a true FDR <= {FDR_TARGET:.0%} on the validation object)")
    L = [f"# Model selection, run {rec['run']}", "",
         f"Chosen: **{rec['chosen']['model']}**, reading **{rec['chosen']['reading']}**; production cut: {cut_s}. "
         f"Greedy soup members: {', '.join(rec['greedy_members'])}.", "",
         "## Validation (PHerc0500P2): ink found at FPR 0.5 % (block-bootstrap SE)", "",
         "| candidate | plain coarse | 4-pass coarse | plain fine | 4-pass fine |", "|---|---|---|---|---|"]
    for mid, r in rec["candidates"].items():
        cell = [f"{r[rd][it]['tpr@fpr0.5%']:.3f} ± {r[rd][it]['se']:.3f}" if it in r[rd] else "–"
                for rd, it in (("plain", "val_coarse"), ("4-pass", "val_coarse"), ("plain", "val_fine"),
                               ("4-pass", "val_fine"))]
        L.append(f"| {mid} | " + " | ".join(cell) + " |")
    models = list(rec["tests"])
    reading = {m: rec["chosen"]["reading"] if m == "chosen" else "4-pass" for m in models}
    L += ["", "## Tests (never used for a choice): ink found at FPR 0.5 % (block-bootstrap SE)", "",
          "Each model with its reading: " + ", ".join(f"{m} {reading[m]}" for m in models) + ".", "",
          "| test | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for it in next(iter(rec["tests"].values()))["4-pass"]:
        L.append(f"| {it} | " + " | ".join(f"{rec['tests'][m][reading[m]][it]['tpr@fpr0.5%']:.3f} ± "
                                         f"{rec['tests'][m][reading[m]][it]['se']:.3f}" for m in models) + " |")
    (out / "selection.md").write_text("\n".join(L) + "\n", encoding="utf-8")
