"""`ink9um prod sentinel`: the all1 refits scored on the sentinel (production_all.py: never trained), with the
selection protocol of phase 1 (select_model.py), and their models chosen by rules fixed before the results
(experiments/all1_refit/README.md, "Evaluation").

Items:
- the six phase-1 test items still held out (select_model.test_items() in the all1 layout): Fragment 6, the three
  official regions (fine), the coarse versions of 0139 w016 and 0814 46527. Same ids, pixels and bootstrap draws as in
  phase 1, so its numbers and cached maps compare directly;
- Paris 4 w02, fine and Diamond, over their whole supervision. Each render is cut into disjoint crops around its
  labelled areas with MARGIN_PX of context, and inference runs only where the labels are (dilated by DILATE_PX): every
  labelled pixel gets the prediction a whole-surface run would give. The crops are scored together as one item.

Models: every checkpoint of each refit; uniform weight averages over WINDOWS; the greedy average (Wortsman et al.
2022) over the best GREEDY_MAX checkpoints, its members chosen from the cached maps (`_greedy`) and its weight
average inferred once; the ensemble of the two refit models (the mean of their 4-pass ranks).
Phase 1 without new inference: prod1-w256's chosen model and the references (official early averages, r1) from the
maps its selection cached on the six shared items; prod1's stored test numbers on the same pixels (unpaired).

Per item: ink found at FPR 0.5 % with a 1 mm block bootstrap, AUC, AP, the decoy-cut calibration, the halo ratio.
Summary: the mean over items; its SE from the bootstrap draws, which are fixed per item, so differences are paired.

Rules:
1. Each refit's model is its pre-registered average (DEFAULT) with the 4-pass, unless another candidate's mean over
   all eight items is higher by more than MARGIN_SE paired SE.
2. The production reading is the ensemble of the two models if its mean is at least each model's.
3. Phase 1 is replaced (its archives on Hugging Face) only if each refit's model has a higher mean than its phase-1
   counterpart over the six items fair to both. Paris 4 w02 is left out of it: phase 1 trained on w02's fine render.
Output: runs/sentinel/<name>/ (sentinel.json, sentinel.md, the maps, the averages); runs/<run>/final/ (the chosen
model and final.json).
"""
from __future__ import annotations

import json
import shutil
import time
import os
import zlib
from pathlib import Path

import numpy as np

from ink9um_train import paths
from ink9um_train import select_model as S

RUNS = {"all1-w256": 256, "all1-p128": 128, "all1-r3d50": 256, "all1-r3d50-geom": 256}
# all1-r3d50-geom (approach D1, 2026-11-12): all1-r3d50 with INK9UM_GEOM_AUG=default, one 60k cosine annealed to
# its end; its windows fixed before any score (experiments/all1_r3d50_geom/README.md): the second half and later
# all1-r3d50 (2026-10-11): the PHerc. 1667 network (r3d.py) on all1-w256's data, window, augmentation and
# schedule; scored on the same items with the same windows, so its numbers sit beside all1-w256's recorded ones
# (experiments/all1_refit/results/sentinel/all1/; A's checkpoints 5k-30k are not stored, so that comparison is unpaired)
# Each run was scored, then resumed (2026-10-02): all1-w256 at 25k (15k-25k won) to 40k, all1-p128 at 40k (the
# 30k + 35k greedy average won) to 60k. Each planned model was fixed before any score past the first stop: 15k-40k and
# 30k-60k. The windows scored at the first stop stay candidates; new windows that start early (they lost every time)
# are not added.
WINDOWS = {"all1-w256": {"avg_15k-40k": (15000, 40000), "avg_20k-40k": (20000, 40000), "avg_25k-40k": (25000, 40000),
                         "avg_10k-25k": (10000, 25000), "avg_5k-25k": (5000, 25000), "avg_15k-25k": (15000, 25000)},
           "all1-p128": {"avg_30k-60k": (30000, 60000), "avg_40k-60k": (40000, 60000), "avg_50k-60k": (50000, 60000),
                         "avg_20k-40k": (20000, 40000), "avg_10k-40k": (10000, 40000), "avg_30k-40k": (30000, 40000)},
           # all1-r3d50: only the late windows (experiments/all1_r3d50/README.md: the early ones lost every time for A)
           "all1-r3d50": {"avg_15k-40k": (15000, 40000), "avg_20k-40k": (20000, 40000), "avg_25k-40k": (25000, 40000)},
           "all1-r3d50-geom": {"avg_30k-60k": (30000, 60000), "avg_40k-60k": (40000, 60000),
                               "avg_50k-60k": (50000, 60000)}}
DEFAULT = {"all1-w256": "avg_15k-40k", "all1-p128": "avg_30k-60k", "all1-r3d50": "avg_15k-40k",
           "all1-r3d50-geom": "avg_30k-60k"}
INFER_JOBS = {256: 1, 128: 1}  # concurrent variants9 jobs per input window: one. GPU memory peaks on the large Paris 4
                               # w02 crops, where every job transforms the whole crop: a 256-px job reached ~18 GB, and
                               # two or three 128-px jobs ran out of an RTX 4090's 24 GB there (2026-10-02)
COUNTERPART = {"all1-w256": "prod1-w256", "all1-p128": "prod1"}
PHASE1_IDS = {"chosen": "p1_prod1-w256", "official_soup42_early": "official_soup42_early",
              "official_soup43_early": "official_soup43_early", "r1_095k": "r1_095k"}
GREEDY_MAX = 5
MARGIN_SE = 2.0
MARGIN_PX = 512             # context around a crop's labels (a 256-px tile at xy0.7 reaches 366 px)
DILATE_PX = 8               # inference mask: the labels dilated, so the resized passes interpolate real predictions
READING = "4-pass"


# ------------------------------------------------------------------------------------------------- items
def _crops(scored: np.ndarray, margin: int = MARGIN_PX) -> list[tuple[int, int, int, int]]:
    """Disjoint boxes (y0, y1, x0, x1) that hold every scored pixel with `margin` px of context: each labelled area's
    box plus the margin, merged while two overlap."""
    from scipy import ndimage

    lab, _ = ndimage.label(scored)
    H, W = scored.shape
    boxes = [[max(0, s[0].start - margin), min(H, s[0].stop + margin), max(0, s[1].start - margin),
              min(W, s[1].stop + margin)] for s in ndimage.find_objects(lab) if s is not None]
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]:
                    boxes[i] = [min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return sorted(tuple(int(v) for v in b) for b in boxes)


def _part(pid: str, vol_dir: Path, box, ink: np.ndarray, scored: np.ndarray, pitch_um: float) -> dict:
    """One crop of a large item as a variants9 render: the volume crop, valid.tif = its labels dilated by DILATE_PX on
    the papyrus (inference runs only there)."""
    import tifffile
    import zarr
    from scipy import ndimage

    y0, y1, x0, x1 = box
    sc = scored[y0:y1, x0:x1]
    rd = paths.runs("select_renders", pid)
    rec = json.loads((rd / "render.json").read_text()) if (rd / "render.json").exists() else {}
    if rec.get("box_yx") != list(box) or rec.get("item") != str(vol_dir):
        shutil.rmtree(rd, ignore_errors=True)
        rd.mkdir(parents=True)
        v = np.asarray(zarr.open_array(str(vol_dir / "surface-volume.zarr" / "0"), mode="r")[:, y0:y1, x0:x1])
        z = zarr.open_array(str(rd / "surface.zarr"), mode="w", shape=v.shape, chunks=(v.shape[0], 256, 256),
                            dtype="uint8")
        z[:] = v
        valid = ndimage.binary_dilation(sc, iterations=DILATE_PX) & (v[v.shape[0] // 2] > 0)
        tifffile.imwrite(rd / "valid.tif", valid.astype(np.uint8) * 255)
        rec = {"surface_layer": int(v.shape[0] // 2), "pitch_um": pitch_um, "box_yx": list(box), "item": str(vol_dir),
               "valid": f"labels dilated by {DILATE_PX} px, on the papyrus"}
        (rd / "render.json").write_text(json.dumps(rec))
    valid = tifffile.imread(rd / "valid.tif") > 0
    sc = sc & valid                                      # a labelled pixel off the papyrus has no prediction
    return {"id": pid, "dir": str(rd), "surface_layer": rec["surface_layer"], "pitch_um": pitch_um,
            "ink": ink[y0:y1, x0:x1] & sc, "scored": sc, "valid": valid}


def _w02_items() -> list[dict]:
    from ink9um_train import production_all as PA

    out = []
    for iid, d, name, pitch in (("sent_w02_fine", PA.sentinel_dir(), PA.SENTINEL_CASE, 9.596),
                                ("sent_w02_dls", paths.data("gated", "dls", PA.SENTINEL_DLS), PA.SENTINEL_DLS, 7.91)):
        sup = S._centre(d / f"{name}_supervision_mask.zarr") > 0
        ink = S._centre(d / f"{name}_inklabels.zarr") > 0
        parts = [_part(f"{iid}_{k:02d}", d, box, ink & sup, sup, pitch) for k, box in enumerate(_crops(sup))]
        out.append({"id": iid, "pitch_um": pitch, "parts": parts,
                    "dropped_off_papyrus": int(sup.sum() - sum(int(p["scored"].sum()) for p in parts))})
    return out


def items() -> list[dict]:
    """The sentinel: the six held-out phase-1 test items, then Paris 4 w02 fine and Diamond."""
    from ink9um_train import production as P

    if paths.layout() != "all1":
        raise RuntimeError("the sentinel is the all1 layout's (INK9UM_LAYOUT=all1)")
    shared = S.test_items()
    want = {"test_frag6", *(f"test_region_{c}" for c in P.OFFICIAL_REGIONS),
            "test_block_pherc0139-w016-c936", "test_block_pherc0814-46527-c936"}
    got = {it["id"] for it in shared}
    if got != want:
        raise RuntimeError(f"the held-out test items are {sorted(got)}, expected {sorted(want)}")
    return shared + _w02_items()


def renders(its: list[dict]) -> list[dict]:
    keys = ("id", "dir", "surface_layer", "pitch_um")
    return [{k: p[k] for k in keys} for it in its for p in it.get("parts", [it])]


# ------------------------------------------------------------------------------------------------- sampled vectors
class Item:
    """An item's sampled pixels: the scored ones (up to S.SCORE_SAMPLE) and up to 1M others (the rank reference of
    the decoy cut); per pixel its label, its bootstrap block and its distance to labelled ink."""

    def __init__(self, it: dict):
        from scipy import ndimage

        self.id = it["id"]
        self.parts = it.get("parts")
        if self.parts is None:                            # a phase-1 item: its exact phase-1 sample
            self.idx = [S._sample(it)]
            blocks = [S._blocks(it["scored"].shape, it["pitch_um"]).ravel()[self.idx[0]]]
            arrs = [it]
        else:
            rng = np.random.default_rng(zlib.crc32(self.id.encode()))
            sc = [np.flatnonzero(p["scored"].ravel()) for p in self.parts]
            ot = [np.flatnonzero((p["valid"] & ~p["scored"]).ravel()) for p in self.parts]
            keep_sc = self._thin(sc, S.SCORE_SAMPLE, rng)
            keep_ot = self._thin(ot, 1_000_000, rng)
            self.idx = [np.sort(np.concatenate([a, b])) for a, b in zip(keep_sc, keep_ot)]
            blocks, off = [], 0
            for p, ix in zip(self.parts, self.idx):
                b = S._blocks(p["scored"].shape, p["pitch_um"]).ravel()[ix]
                blocks.append(b + off)
                off += int(S._blocks(p["scored"].shape, p["pitch_um"]).max()) + 1
            arrs = self.parts
        self.scored = np.concatenate([a["scored"].ravel()[ix] for a, ix in zip(arrs, self.idx)])
        self.ink = np.concatenate([a["ink"].ravel()[ix] for a, ix in zip(arrs, self.idx)])
        self.blocks = np.concatenate(blocks)
        self.dist_mm = np.concatenate([(ndimage.distance_transform_edt(~a["ink"]) * a["pitch_um"] / 1000).ravel()[ix]
                                       for a, ix in zip(arrs, self.idx)])
        self.map_ids = [self.id] if self.parts is None else [p["id"] for p in self.parts]

    @staticmethod
    def _thin(groups: list[np.ndarray], n: int, rng) -> list[np.ndarray]:
        total = sum(len(g) for g in groups)
        if total <= n:
            return groups
        keep = np.zeros(total, bool)
        keep[rng.choice(total, n, replace=False)] = True
        out, o = [], 0
        for g in groups:
            out.append(g[keep[o:o + len(g)]])
            o += len(g)
        return out

    def vectors(self, maps_root: Path, model_id: str) -> dict:
        maps = [S._maps(maps_root, mid, model_id) for mid in self.map_ids]
        return {k: np.concatenate([m[k].reshape(-1)[ix] for m, ix in zip(maps, self.idx)]) for k in maps[0]}

    def has(self, maps_root: Path, model_id: str) -> bool:
        return all((maps_root / mid / f"{model_id}.npz").exists() for mid in self.map_ids)


def auc_ap(s: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    order = np.argsort(-s, kind="stable")
    ys = y[order]
    prec = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    ap = float((prec * ys).sum() / max(ys.sum(), 1))
    ranks = np.empty(len(s))
    ranks[np.argsort(s, kind="stable")] = np.arange(1, len(s) + 1)
    npos, nneg = ys.sum(), len(ys) - ys.sum()
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1)), ap


def evaluate(it: Item, t: np.ndarray, d: np.ndarray) -> tuple[dict, np.ndarray]:
    from ink9um_train import compare

    r, boots = S.score(t, d, it.scored, it.ink, it.blocks, it.id)
    auc, ap = auc_ap(t[it.scored], it.ink[it.scored])
    r.update({"auc": round(auc, 4), "ap": round(ap, 4), "halo": compare.halo(t, it.scored, it.ink, it.dist_mm)})
    return r, boots


# ------------------------------------------------------------------------------------------------- models
def _ckpts(run: str) -> dict[int, Path]:
    return {S._step(p): p for p in paths.runs(run).glob("ckpt_*.pth")}


def _stop(run: str) -> int:
    return int(json.loads(paths.runs(run, "ink9um_run.json").read_text())["stop_at"])


FINAL_STOP = {"all1-r3d50": 40000, "all1-r3d50-geom": 60000}   # a run scored at its intermediate stops: complete only at its planned end (its
                                     # ink9um_run.json records the stop of the current leg, e.g. 10k)


def _complete(run: str) -> bool:
    if not paths.runs(run, "ink9um_run.json").exists():
        return False
    return FINAL_STOP.get(run, _stop(run)) in _ckpts(run)


STEPS_ENV = "INK9UM_SENTINEL_STEPS"   # e.g. "25000,15000,20000": only these checkpoints, inferred in this order


def candidates(run: str, out: Path) -> list[dict]:
    """The run's checkpoints, its complete window averages (an average needs every member) and every greedy average
    an earlier pass chose (a run resumed after a scoring keeps what that scoring found as candidates). With
    INK9UM_SENTINEL_STEPS, only those checkpoints, in that order (a lean pass; the averages need all their members)."""
    cks = _ckpts(run)
    if os.environ.get(STEPS_ENV):
        order = [int(x) for x in os.environ[STEPS_ENV].split(",") if x.strip()]
        return [{"id": f"{run}.{cks[k].stem}", "path": str(cks[k]), "run": run, "kind": "checkpoint", "steps": [k]}
                for k in order if k in cks]
    ms = [{"id": f"{run}.{p.stem}", "path": str(p), "run": run, "kind": "checkpoint", "steps": [k]}
          for k, p in sorted(cks.items())]
    for name, (a, b) in WINDOWS[run].items():
        steps = list(range(a, b + 1, 5000))
        if all(k in cks for k in steps):
            path = S.soup([cks[k] for k in steps], out / "soups" / f"{run}_{name}.pth")
            ms.append({"id": f"{run}.{name}", "path": str(path), "run": run, "kind": "average", "steps": steps})
    for p in sorted((out / "soups").glob(f"{run}.greedy_*.pth")):
        steps = [int(s.rstrip("k")) * 1000 for s in p.stem.split("greedy_", 1)[1].split("-")]
        if all(k in cks for k in steps):
            ms.append({"id": p.stem, "path": str(p), "run": run, "kind": "greedy", "steps": steps})
    return ms


def infer(models: list[dict], its: list[dict], maps_root: Path, tag: str) -> None:
    """variants9 on every render, per input window INFER_JOBS concurrent jobs (the models split between them: the GPU
    works while another job does its CPU part); maps already written are kept."""
    from concurrent.futures import ThreadPoolExecutor

    todo = [m for m in models if not all((maps_root / r["id"] / f"{m['id']}.npz").exists() for r in renders(its))]
    groups: dict[int, list] = {}
    for m in todo:
        groups.setdefault(RUNS[m["run"]], []).append({"id": m["id"], "path": m["path"]})
    for patch, members in sorted(groups.items()):
        k = max(1, min(INFER_JOBS.get(patch, 1), len(members)))
        chunks = [members[j::k] for j in range(k)]
        workers = max(4, (paths.cpu_budget() - 4) // k)
        with ThreadPoolExecutor(k) as ex:
            list(ex.map(lambda jc: S.run_variants(jc[1], renders(its), S.POLICY, maps_root,
                                                  f"{tag}_p{patch}_{jc[0]}", workers=workers), enumerate(chunks)))


def import_phase1(maps_root: Path, phase1_maps: Path, shared: list[dict]) -> dict:
    """prod1-w256's cached test maps (its chosen model and the references) linked in under PHASE1_IDS, after a shape
    check against the all1 items."""
    out = {}
    for it in shared:
        for src, dst in PHASE1_IDS.items():
            f = phase1_maps / it["id"] / f"{src}.npz"
            g = maps_root / it["id"] / f"{dst}.npz"
            if not f.exists():
                out.setdefault("missing", []).append(str(f))
                continue
            if not g.exists():
                g.parent.mkdir(parents=True, exist_ok=True)
                with np.load(f) as z:
                    if z["base"].shape != it["scored"].shape:
                        raise RuntimeError(f"{f}: map {z['base'].shape} != item {it['scored'].shape}")
                g.hardlink_to(f)
            out.setdefault("linked", []).append(f"{it['id']}/{dst}")
    return out


# ------------------------------------------------------------------------------------------------- summary
class Table:
    """Per (candidate, item): the result and the bootstrap draws; summaries over item sets."""

    def __init__(self, its: list[Item]):
        self.its = {it.id: it for it in its}
        self.res: dict[str, dict] = {}
        self.boots: dict[str, dict] = {}

    def mean(self, cid: str, item_ids: list[str]) -> tuple[float, np.ndarray] | None:
        if not all(i in self.res.get(cid, {}) for i in item_ids):
            return None
        point = float(np.mean([self.res[cid][i]["tpr@fpr0.5%"] for i in item_ids]))
        return point, np.mean([self.boots[cid][i] for i in item_ids], 0)

    def diff(self, a: str, b: str, item_ids: list[str]) -> dict | None:
        ma, mb = self.mean(a, item_ids), self.mean(b, item_ids)
        if ma is None or mb is None:
            return None
        return {"diff": round(ma[0] - mb[0], 4), "se": round(float(np.std(ma[1] - mb[1])), 4)}


def _signal(it: Item, maps_root: Path, mid: str, reading: str = READING) -> tuple[np.ndarray, np.ndarray]:
    v = it.vectors(maps_root, mid)
    return S.signal(v, np.arange(len(it.scored)), reading)


def _ensemble(sigs: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    return S._pooled_rank(np.mean([t for t, _ in sigs], 0), np.mean([d for _, d in sigs], 0))


_CTX: dict = {}                     # the items and the maps folder, inherited by the forked scoring workers


def _task(args: tuple) -> tuple:
    """One (candidate, item): the 4-pass of one model, or the mean-rank ensemble of several, scored on the item."""
    key, mids, iid = args
    it = _CTX["its"][iid]
    sigs = [_signal(it, _CTX["maps_root"], m) for m in mids]
    t, d = sigs[0] if len(sigs) == 1 else _ensemble(sigs)
    r, b = evaluate(it, t, d)
    return key, iid, r, b


def _score(tab: Table, jobs: list[tuple[str, list[str], list[str]]], maps_root: Path) -> None:
    """jobs: (candidate id, its member models, item ids). Every (candidate, item) is scored in a forked worker pool
    (the same computation as one process, in parallel); the table keeps the jobs' order."""
    import multiprocessing as mp

    for key, _, _ in jobs:
        tab.res.setdefault(key, {})
        tab.boots.setdefault(key, {})
    tasks = [(key, mids, iid) for key, mids, iids in jobs for iid in iids]
    if not tasks:
        return
    _CTX.update(its=tab.its, maps_root=maps_root)
    n = max(1, min(len(tasks), paths.cpu_budget() // 3))
    with mp.get_context("fork").Pool(n) as pool:
        for key, iid, r, b in pool.imap_unordered(_task, tasks):
            tab.res[key][iid] = r
            tab.boots[key][iid] = b


def _greedy(run: str, models: list[dict], tab: Table, its: list[Item], maps_root: Path,
            ids: list[str]) -> tuple[list[str], list[dict]]:
    """The greedy average's members (Wortsman et al. 2022), chosen without inference: the run's best GREEDY_MAX
    checkpoints by their own mean, each added if the prediction average of the members (the mean of their 4-pass
    ranks, from the cached maps) raises the mean over the items. Checkpoints of one run average alike in weights and
    in predictions, so this picks the members; their weight average is then inferred and scored as a candidate."""
    singles = sorted((m["id"] for m in models if m["run"] == run and m["kind"] == "checkpoint"),
                     key=lambda c: tab.mean(c, ids)[0], reverse=True)[:GREEDY_MAX]
    kept, best, trace = [singles[0]], tab.mean(singles[0], ids)[0], []
    for c in singles[1:]:
        trial = kept + [c]
        proxy = Table(its)
        _score(proxy, [("trial", trial, ids)], maps_root)
        score = proxy.mean("trial", ids)[0]
        trace.append({"members": trial, "proxy_mean": round(score, 4), "kept": score > best})
        if score > best:
            kept, best = trial, score
    return kept, trace


def _cut(rows: list[dict]) -> float | None:
    """The production cut: the largest nominal decoy FDR whose true FDR, averaged over the items with a detection, is
    at most S.FDR_TARGET (and at least half the items detect)."""
    ok = []
    for q in S.QS:
        f = [r[f"q{q:g}"]["true_fdr"] for r in rows if r[f"q{q:g}"]["true_fdr"] is not None]
        if len(f) >= len(rows) / 2 and float(np.mean(f)) <= S.FDR_TARGET:
            ok.append(q)
    return max(ok) if ok else None


def run(name: str = "all1", phase1_maps: Path | None = None, prod1_selection: Path | None = None,
        dry_run: bool = False, runs: list[str] | None = None) -> Path:
    """dry_run: the items, the phase-1 import and its reproduction only (no inference, no GPU). runs: score only these
    refits (default both); maps already written for the others are reused when they are scored later."""
    t0 = time.time()
    out = paths.runs("sentinel", name)
    maps_root = out / "maps"
    raw = items()
    shared_ids = [it["id"] for it in raw if "parts" not in it]
    all_ids = [it["id"] for it in raw]
    its = [Item(it) for it in raw]
    rec: dict = {"name": name, "items": {it["id"]: {"scored_px": int(it["scored"].sum()) if "parts" not in it else
                                                    int(sum(p["scored"].sum() for p in it["parts"])),
                                                    "crops": len(it.get("parts") or []) or None,
                                                    "dropped_off_papyrus": it.get("dropped_off_papyrus")}
                                         for it in raw}}
    if phase1_maps is not None:
        rec["phase1_import"] = import_phase1(maps_root, Path(phase1_maps), [it for it in raw if "parts" not in it])
    present = [] if dry_run else [r for r in (runs or RUNS) if _ckpts(r)]
    models = [m for r in present for m in candidates(r, out)]
    infer(models, raw, maps_root, "candidates")
    tab = Table(its)
    phase1 = [mid for mid in PHASE1_IDS.values() if all(it.has(maps_root, mid) for it in its if it.id in shared_ids)]
    _score(tab, [(m["id"], [m["id"]], all_ids) for m in models] + [(mid, [mid], shared_ids) for mid in phase1],
           maps_root)
    if phase1_maps is not None and (Path(phase1_maps).parent / "selection.json").exists():
        stored = json.loads((Path(phase1_maps).parent / "selection.json").read_text())["tests"]
        rec["phase1_import"]["reproduced"] = {                # the same pixels and draws: phase 1's numbers again
            dst: all(abs(tab.res[dst][i]["tpr@fpr0.5%"] - stored[src]["4-pass"][i]["tpr@fpr0.5%"]) < 1e-4
                     for i in shared_ids)
            for src, dst in PHASE1_IDS.items() if dst in tab.res and src in stored}
    by_id = {m["id"]: m for m in models}
    chosen, rec["runs"] = {}, {}
    for r in present:
        rr = {"complete": _complete(r), "stop_at": _stop(r) if paths.runs(r, "ink9um_run.json").exists() else None}
        if rr["complete"]:
            kept, rr["greedy_proxy"] = _greedy(r, models, tab, its, maps_root, all_ids)
            if len(kept) > 1:                              # the chosen members' weight average: inferred once
                steps = sorted(s for k in kept for s in by_id[k]["steps"])
                gid = f"{r}.greedy_" + "-".join(f"{s // 1000}k" for s in steps)
                path = S.soup([Path(by_id[k]["path"]) for k in kept], out / "soups" / f"{gid}.pth")
                m = {"id": gid, "path": str(path), "run": r, "kind": "greedy", "steps": steps}
                infer([m], raw, maps_root, gid)
                _score(tab, [(gid, [gid], all_ids)], maps_root)
                by_id[gid] = m
            rr["greedy_members"] = kept
            default = f"{r}.{DEFAULT[r]}"
            pool = [c for c in tab.res if c.startswith(f"{r}.")]
            top = max(pool, key=lambda c: tab.mean(c, all_ids)[0])
            d = tab.diff(top, default, all_ids)
            pick = top if d["diff"] > MARGIN_SE * d["se"] else default
            rr.update({"default": default, "best_mean": top, "best_vs_default": d, "chosen": pick,
                       "chosen_steps": by_id[pick]["steps"]})
            chosen[r] = pick
        rec["runs"][r] = rr
    if {"all1-w256", "all1-p128"} <= set(chosen):        # rule 2: the ensemble of A's two models
        a, b = chosen["all1-w256"], chosen["all1-p128"]
        _score(tab, [("ensemble", [a, b], all_ids)], maps_root)
        da, db = tab.diff("ensemble", a, all_ids), tab.diff("ensemble", b, all_ids)
        prod = "ensemble" if da["diff"] >= 0 and db["diff"] >= 0 else max((a, b), key=lambda c: tab.mean(c, all_ids)[0])
        rec["production"] = {"reading": prod, "members": [a, b] if prod == "ensemble" else [prod],
                             "ensemble_vs_w256": da, "ensemble_vs_p128": db,
                             "cut_nominal_fdr": _cut([tab.res[prod][i] for i in all_ids])}
    rec["phase1"] = _phase1(tab, chosen, shared_ids, prod1_selection)
    for r, c in chosen.items():                           # runs/<run>/final: the chosen model
        fd = paths.runs(r, "final")
        fd.mkdir(parents=True, exist_ok=True)
        dst = fd / "chosen.pth"
        if dst.exists():
            dst.unlink()
        shutil.copyfile(by_id[c]["path"], dst)
        (fd / "final.json").write_text(json.dumps(
            {"run": r, "model": c, "steps": by_id[c]["steps"], "kind": by_id[c]["kind"], "reading": READING,
             "rule": rec["runs"][r], "sentinel": str(out / "sentinel.md"),
             "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))
    rec.update({"results": tab.res, "means": {c: {"all": _m(tab, c, all_ids), "shared": _m(tab, c, shared_ids)}
                                             for c in tab.res},
                "item_ids": {"all": all_ids, "shared": shared_ids}, "seconds": round(time.time() - t0),
                "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    out.mkdir(parents=True, exist_ok=True)                  # (a dry run writes no maps, so nothing created it)
    (out / "sentinel.json").write_text(json.dumps(rec, indent=1, default=str))
    _report(out, rec)
    return out / "sentinel.md"


def _m(tab: Table, cid: str, ids: list[str]) -> dict | None:
    m = tab.mean(cid, ids)
    return None if m is None else {"mean": round(m[0], 4), "se": round(float(np.std(m[1])), 4)}


def _phase1(tab: Table, chosen: dict, shared: list[str], prod1_selection: Path | None) -> dict:
    """Rule 3 on the six shared items: all1-w256 vs prod1-w256 paired (cached maps), all1-p128 vs prod1 by prod1's
    stored test numbers on the same pixels (unpaired)."""
    out: dict = {}
    if prod1_selection is not None and Path(prod1_selection).exists():
        sel = json.loads(Path(prod1_selection).read_text())
        rd = sel["chosen"]["reading"]
        rows = sel["tests"]["chosen"][rd]
        out["prod1_stored"] = {i: {"tpr@fpr0.5%": rows[i]["tpr@fpr0.5%"], "se": rows[i]["se"]} for i in shared}
        out["prod1_mean"] = {"mean": round(float(np.mean([rows[i]["tpr@fpr0.5%"] for i in shared])), 4),
                             "se": round(float(np.sqrt(sum(rows[i]["se"] ** 2 for i in shared))) / len(shared), 4)}
    w, p = chosen.get("all1-w256"), chosen.get("all1-p128")
    if w and "p1_prod1-w256" in tab.res:
        out["w256_vs_prod1-w256"] = tab.diff(w, "p1_prod1-w256", shared)
    if p and "prod1_mean" in out:
        mp = tab.mean(p, shared)
        out["p128_vs_prod1"] = {"diff": round(mp[0] - out["prod1_mean"]["mean"], 4),
                                "se": round(float(np.hypot(np.std(mp[1]), out["prod1_mean"]["se"])), 4)}
    a, b = out.get("w256_vs_prod1-w256"), out.get("p128_vs_prod1")
    out["replace"] = bool(a and b and a["diff"] > 0 and b["diff"] > 0) if a and b else None
    return out


def _report(out: Path, rec: dict) -> None:
    res, means = rec["results"], rec["means"]
    items_ = rec["item_ids"]["all"]
    short = {i: i.replace("test_region_", "region ").replace("test_block_", "").replace("test_", "")
             .replace("sent_", "") for i in items_}
    L = [f"# Sentinel evaluation ({rec['name']})", "",
         "Ink found at FPR 0.5 % per item, 4-pass; the means over all eight items and over the six shared with phase 1 "
         "(± block-bootstrap SE). Items never trained by the refits.", ""]
    for r, rr in rec["runs"].items():
        if "chosen" in rr:
            L.append(f"- **{r}:** chosen {rr['chosen']} (default {rr['default']}; best mean {rr['best_mean']}, "
                     f"{rr['best_vs_default']['diff']:+.3f} ± {rr['best_vs_default']['se']:.3f} vs default; "
                     f"greedy members {', '.join(rr['greedy_members'])}).")
        else:
            L.append(f"- **{r}:** not complete yet.")
    if "production" in rec:
        p = rec["production"]
        L.append(f"- **Production reading:** {p['reading']} ({' + '.join(p['members'])}); ensemble vs 256 "
                 f"{p['ensemble_vs_w256']['diff']:+.3f} ± {p['ensemble_vs_w256']['se']:.3f}, vs 128 "
                 f"{p['ensemble_vs_p128']['diff']:+.3f} ± {p['ensemble_vs_p128']['se']:.3f}; production cut: nominal "
                 f"decoy FDR {p['cut_nominal_fdr']}.")
    ph = rec["phase1"]
    if ph.get("replace") is not None:
        a, b = ph["w256_vs_prod1-w256"], ph["p128_vs_prod1"]
        L.append(f"- **Phase 1 (six shared items):** 256 refit vs prod1-w256 {a['diff']:+.3f} ± {a['se']:.3f} "
                 f"(paired); 128 refit vs prod1 {b['diff']:+.3f} ± {b['se']:.3f} (unpaired); replace phase 1: "
                 f"**{ph['replace']}**.")
    L += ["", "| model | " + " | ".join(short[i] for i in items_) + " | mean (8) | mean (6) |",
          "|---|" + "---|" * (len(items_) + 2)]
    rows = list(res)
    if "prod1_stored" in ph:
        rows.append("prod1 (stored)")
    for c in rows:
        if c == "prod1 (stored)":
            cells = [f"{ph['prod1_stored'][i]['tpr@fpr0.5%']:.3f}" if i in ph["prod1_stored"] else "–" for i in items_]
            m6 = ph["prod1_mean"]
            L.append(f"| {c} | " + " | ".join(cells) + f" | – | {m6['mean']:.3f} ± {m6['se']:.3f} |")
            continue
        cells = [f"{res[c][i]['tpr@fpr0.5%']:.3f}" if i in res[c] else "–" for i in items_]
        m8, m6 = means[c]["all"], means[c]["shared"]
        f = lambda m: f"{m['mean']:.3f} ± {m['se']:.3f}" if m else "–"  # noqa: E731
        L.append(f"| {c} | " + " | ".join(cells) + f" | {f(m8)} | {f(m6)} |")
    L += ["", "## AUC / AP per item", "", "| model | " + " | ".join(short[i] for i in items_) + " |",
          "|---|" + "---|" * len(items_)]
    for c in res:
        L.append(f"| {c} | " + " | ".join(f"{res[c][i]['auc']:.3f} / {res[c][i]['ap']:.3f}" if i in res[c] else "–"
                                          for i in items_) + " |")
    L += ["", "## Decoy cut at nominal FDR 1 / 2 / 5 %: true FDR per item (models chosen and the ensemble)", "",
          "| model | " + " | ".join(short[i] for i in items_) + " |", "|---|" + "---|" * len(items_)]
    keep = [c for c in res if c == "ensemble" or any(c == rr.get("chosen") for rr in rec["runs"].values())]
    for c in keep:
        cells = []
        for i in items_:
            q = [res[c][i][f"q{v:g}"]["true_fdr"] for v in (0.01, 0.02, 0.05)]
            cells.append(" / ".join("–" if x is None else f"{x:.3f}" for x in q))
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L += ["", "## False ink next to strokes (legibility)", "",
          "Share of no-ink pixels 0.1–0.5 mm from labelled ink marked as ink, at the threshold where 0.5 % of all "
          "no-ink pixels are: lower means crisper strokes, ink that does not bleed into the papyrus between them. Part "
          "of that band is label-edge disagreement, so compare models rather than read it absolutely. (The ratio to "
          "the far false-positive rate is not used: at this threshold the far rate is often zero.)", "",
          "| model | " + " | ".join(short[i] for i in items_) + " |", "|---|" + "---|" * len(items_)]
    for c in res:
        L.append(f"| {c} | " + " | ".join(f"{res[c][i]['halo']['fpr_near']:.3f}" if i in res[c] else "–"
                                          for i in items_) + " |")
    (out / "sentinel.md").write_text("\n".join(L) + "\n", encoding="utf-8")
