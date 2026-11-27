"""tta_wide: about 200 views of D1 on tiny crops of the sentinel items (2026-11-13: "a huge variety of
inferences, around 200 of them ... harsher augmentations ... if just like 5 out of 200 uncover the ink, the median
... will likely just suppress that ... figuring out what combination, if any combination, would yield ... just on
the small subset"). README.md has the plan and the result.

D1 = the weight average of checkpoints 20k + 25k (../d1_eval). The crops: per item the window with the most labelled
ink (768 px on the ESRF items, 512 px on Paris 4 w02; a second window on Fragment 6 and PHerc1667, the hardest), cut
from its render with 128 px of context, about 6 % of the items' area.

    crops      the crop renders and their parts (labels cut to the window)          python tta_wide.py crops
    infer      every view of LIBRARY on the crops, the views split over the GPUs    python tta_wide.py infer <gpu> <n>
    validate   the crops against the full items: the plain map on the window, and the ranking of the 56 views
               ../tta_more scored on the full items                                  python tta_wide.py validate
    score      every view alone; families; random subsets; what each view adds to the production reading (the
               union of the two at the same false-positive rate; the ink only it finds); order statistics; greedy
               and top-n selection; a learned per-pixel combination of all views (logistic and a small network),
               each chosen or trained on four scrolls and scored on the fifth; labels   python tta_wide.py score
Output: $DS_ROOT/tta_wide/ (crops/, maps/, validate.json, score.json).
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for d in ("approach_g", "d1_eval", "tta20", "tta_more"):
    sys.path.insert(0, str(HERE.parent / d))
import approach_g as AG
import tta_more as TM
import union_veto as U

SYM8 = ["base", "rot90", "rot180", "rot270", "flipx", "flipy", "transpose", "transverse"]
LIBRARY = {
    # geometry (exact, or inverted on the map)
    "symmetries": SYM8,
    "rotations": [f"ra{a:g}" for a in (15, 22.5, 30, 45, 60, 67.5, 75, 105, 135, 165, 195, 225, 255, 285, 315, 345)],
    "in-plane scale": [f"xy{f:g}" for f in (0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.5)],
    "voxel size": [f"rs{f:g}_{f:g}" for f in (0.65, 0.7, 0.8, 0.9, 1.1, 1.12, 1.25, 1.4, 1.55)],
    "thickness": [f"rs{f:g}_1" for f in (0.62, 0.7, 0.8, 0.85, 0.9, 1.1, 1.15, 1.25, 1.4, 1.6)]
    + ["rs1.25_0.8", "rs0.8_1.25"],
    "anisotropic": ["an1.25_0.8", "an0.8_1.25", "an1.2_0.85", "an0.85_1.2", "an1.15_0.87", "an0.87_1.15",
                    "an1.25_1", "an1_1.25", "an0.8_1", "an1_0.8"],
    "shear": ["skx0.1", "skx-0.1", "skx0.15", "skx0.2", "skx-0.2", "sky0.1", "sky-0.1", "sky0.15", "sky0.2",
              "sky-0.2"],
    "elastic": ["el20_1", "el20_4", "el30_5", "el30_6", "el40_2", "el40_7", "el60_8", "el60_9", "el80_3", "el80_10"],
    "flatten draws": [f"fw{i}" for i in range(1, 13)],
    "window grid": ["sft32", "sft64", "sft96"],
    # depth
    "depth shift": ["dz-2", "dz-1", "dz1", "dz2", "zs-2.5", "zs-1.5", "zs-0.5", "zs0.5", "zs1.5",
                    "zs2.5"],
    "depth warp": ["dw0.5_6", "dw0.75_1", "dw0.75_2", "dw1_3", "dw1.5_4", "dw0.75_5",
                   "rip0.5_16", "rip0.75_16", "rip0.5_32", "rip0.75_32", "rip1_32", "rip1_64"],
    "tilt": ["shx-12", "shx12", "shy-12", "shy12", "ob0_8", "ob45_12", "ob90_16", "ob135_12", "ob180_8", "ob225_12",
             "ob270_16", "ob315_24"],
    # scan and intensity
    "gamma": [f"gamma{g:g}" for g in (0.6, 0.7, 0.8, 0.9, 1.1, 1.25, 1.4, 1.6)]
    + [f"gi{g:g}" for g in (0.6, 0.7, 0.8, 0.9, 1.25, 1.5)],
    "blur and sharpen": [f"blur{s:g}" for s in (0.5, 0.8, 1.2, 1.6, 2)] + [f"zblur{s:g}" for s in (0.5, 0.8, 1.2, 1.6, 2.2)]
    + [f"sharp{a:g}" for a in (0.3, 0.5, 1, 1.5)] + ["med3"],
    "scan resolution": [f"pg{b:g}" for b in (0.5, 1, 1.5, 3, 5, 8)] + [f"lr{s:g}" for s in (0.35, 0.5, 0.7)],
    "noise and gain": ["nz3_1", "nz3_2", "nz6_1", "il0.15_1", "il0.15_2", "gr0.2_1", "gr0.2_2"],
    "harsh": ["inv", "eq", "zr"],
    # the best single views combined with the symmetries (decorrelated, each strong)
    "symmetry x scale or warp": [f"{s}*{v}" for s in ("rot90", "rot180", "rot270", "flipx", "flipy", "transpose",
                                                      "transverse") for v in ("xy1.3", "xy0.9", "el20_1")],
}
VIEWS = list(dict.fromkeys(v for vs in LIBRARY.values() for v in vs))
FAMILY = {v: k for k, vs in LIBRARY.items() for v in vs}
TTA20 = AG.TTA20
MARGIN = 128
SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
N_SUBSETS = 40
GREEDY_MAX = 16


def log(m):
    print(f"[tta_wide {time.strftime('%H:%M:%S')}] {m}", flush=True)


def root() -> Path:
    o = AG.root() / "tta_wide"
    o.mkdir(parents=True, exist_ok=True)
    return o


def _cost(v: str) -> float:
    """Inference windows of a view relative to the plain one (its canvas's area)."""
    c = 1.0
    for part in v.split("*"):
        if part.startswith("xy"):
            c *= float(part[2:]) ** 2
        elif part.startswith("rs"):
            c *= float(part[2:].split("_")[1]) ** 2
        elif part.startswith("ra"):
            a = np.radians(float(part[2:]))
            c *= (abs(np.cos(a)) + abs(np.sin(a))) ** 2
        elif part.startswith("an"):
            sy, sx = (float(x) for x in part[2:].split("_"))
            c *= sy * sx
        elif part.startswith("fw"):
            c *= 1.6
    return c


def split(n: int) -> list[list[str]]:
    """The views over n GPUs, balanced by cost (largest first, to the lightest bin)."""
    bins: list[list[str]] = [[] for _ in range(n)]
    load = [0.0] * n
    for v in sorted(VIEWS, key=_cost, reverse=True):
        j = int(np.argmin(load))
        bins[j].append(v)
        load[j] += _cost(v)
    return bins


# ------------------------------------------------------------------------------------------------- crops
def crops() -> Path:
    import zarr
    from PIL import Image

    from ink9um_train import depth_score as DSC
    from ink9um_train import depth_search as DS

    Image.MAX_IMAGE_PIXELS = None
    its = DSC.box_items(DS.items())
    dirs = {p["id"]: Path(p["dir"]) for p in DS.parts_of(DS.items())}
    out_items, renders = [], []
    for it in its:
        S = 512 if it["id"].startswith("sent_") else 768
        nwin = 2 if it["id"] in ("test_frag6", "test_region_pherc1667-w029") else 1
        used: dict = {}
        parts = []
        for j in range(nwin):
            best = None
            for p in it["parts"]:
                w = p["ink"].astype(np.float64) + 0.2 * (p["scored"] & ~p["ink"])
                if p["id"] in used:
                    w[used[p["id"]]] = 0
                bh, bw = w.shape
                sy, sx = min(S, bh), min(S, bw)
                cs = np.pad(w.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
                tot = cs[sy:, sx:] - cs[:-sy, sx:] - cs[sy:, :-sx] + cs[:-sy, :-sx]
                k = np.unravel_index(int(np.argmax(tot)), tot.shape)
                if best is None or tot[k] > best[0]:
                    best = (float(tot[k]), p, int(k[0]), int(k[1]), sy, sx)
            _, p, wy, wx, sy, sx = best
            used.setdefault(p["id"], np.zeros(p["ink"].shape, bool))[max(0, wy - sy):wy + 2 * sy,
                                                                      max(0, wx - sx):wx + 2 * sx] = True
            ry0, _, rx0, _ = p["box"]
            src = dirs[p["id"]]
            z = zarr.open_array(str(src / "surface.zarr"), mode="r")
            L, Hr, Wr = z.shape
            Y0, Y1 = max(0, ry0 + wy - MARGIN), min(Hr, ry0 + wy + sy + MARGIN)
            X0, X1 = max(0, rx0 + wx - MARGIN), min(Wr, rx0 + wx + sx + MARGIN)
            cid = f"{p['id']}_w{j}"
            dst = root() / "crops" / cid
            dst.mkdir(parents=True, exist_ok=True)
            arr = np.asarray(z[:, Y0:Y1, X0:X1])
            zo = zarr.open_array(str(dst / "surface.zarr"), mode="w", shape=arr.shape, chunks=(L, 256, 256),
                                 dtype="uint8")
            zo[:] = arr
            valid = np.asarray(Image.open(src / "valid.png")) > 0
            Image.fromarray((valid[Y0:Y1, X0:X1] * 255).astype(np.uint8)).save(dst / "valid.png")
            rj = json.loads((src / "render.json").read_text())
            (dst / "render.json").write_text(json.dumps(rj, indent=1))
            parts.append({"id": cid, "src": p["id"], "pitch_um": p["pitch_um"], "kind": p.get("kind"),
                          "scored": p["scored"][wy:wy + sy, wx:wx + sx].copy(),
                          "ink": p["ink"][wy:wy + sy, wx:wx + sx].copy(),
                          "valid": p["valid"][wy:wy + sy, wx:wx + sx].copy(),
                          "box": (ry0 + wy - Y0, ry0 + wy + sy - Y0, rx0 + wx - X0, rx0 + wx + sx - X0),
                          "src_box": (ry0 + wy, ry0 + wy + sy, rx0 + wx, rx0 + wx + sx)})
            renders.append({"id": cid, "dir": str(dst), "surface_layer": int(rj["surface_layer"])})
            log(f"{cid}: window {sy} x {sx}, ink {int(parts[-1]['ink'].sum())}, scored "
                f"{int(parts[-1]['scored'].sum())}, crop {Y1 - Y0} x {X1 - X0}")
        out_items.append({"id": it["id"], "pitch_um": it["pitch_um"], "parts": parts})
    with open(root() / "crops" / "items.pkl", "wb") as f:
        pickle.dump(out_items, f)
    (root() / "crops" / "renders.json").write_text(json.dumps(renders, indent=1))
    tot = sum((r_[1] - r_[0]) * (r_[3] - r_[2]) for it in out_items for r_ in [p["box"] for p in it["parts"]])
    log(f"{len(renders)} crops, windows {tot / 1e6:.2f} Mpx")
    return root() / "crops"


# ------------------------------------------------------------------------------------------------- inference
def infer(gpu: int, n: int) -> None:
    ws = Path(os.environ.get("WORKSPACE", "/workspace"))
    views = split(n)[gpu]
    renders = [{**r, "out": str(root() / "maps" / r["id"])}
               for r in json.loads((root() / "crops" / "renders.json").read_text())]
    spec = {"id": f"d1w{gpu}", "paths": [str(ws / "d1/ckpt_020000.pth"), str(ws / "d1/ckpt_025000.pth")],
            "soup": str(ws / "d1/soups" / f"{AG.D1_ID}.pth"), "views": views, "directions": ["f"], "stored": True,
            "arch": "r3d50"}
    log(f"GPU {gpu}: {len(views)} views, cost {sum(_cost(v) for v in views):.0f}")
    AG._engine([spec], renders, f"tta_wide_{gpu}")


def _items():
    with open(root() / "crops" / "items.pkl", "rb") as f:
        return pickle.load(f)


def _maps(cid: str, box) -> dict:
    y0, y1, x0, x1 = box
    out = {}
    for f in sorted((root() / "maps" / cid).glob("d1w*.npz")):
        with np.load(f) as z:
            for v in z.files:
                out[v] = z[v][y0:y1, x0:x1]
    return out


# ------------------------------------------------------------------------------------------------- validate
def validate() -> Path:
    """(a) The plain view and production's mean on the window: from the crop against from the full render. (b) The
    56 views ../tta_more scored on the full items, scored here on the crops: does the crop rank them alike?"""
    from scipy.stats import pearsonr, spearmanr

    from ink9um_train import sentinel as SN
    from ink9um_train.readings import _tpr

    items = _items()
    rec: dict = {"maps": {}}
    for it in items:
        for p in it["parts"]:
            m = _maps(p["id"], p["box"])
            y0, y1, x0, x1 = p["src_box"]
            with np.load(AG.map_file("D1", p["src"])) as z:
                full = {v: z[v][y0:y1, x0:x1].astype(np.float32) for v in ["base"] + TTA20}
            ok = p["valid"]
            a, b = m["base"].astype(np.float32)[ok], full["base"][ok]
            pa = np.mean([m[v].astype(np.float32) for v in TTA20], 0)[ok]
            pb = np.mean([full[v] for v in TTA20], 0)[ok]
            rec["maps"][p["id"]] = {"plain_corr": round(float(np.corrcoef(a, b)[0, 1]), 4),
                                    "plain_mean_abs": round(float(np.abs(a - b).mean()), 4),
                                    "production_corr": round(float(np.corrcoef(pa, pb)[0, 1]), 4),
                                    "production_mean_abs": round(float(np.abs(pa - pb).mean()), 4)}
            log(f"{p['id']}: {rec['maps'][p['id']]}")
    full_rows = json.loads((AG.root() / "tta_more" / "score.json").read_text())["rows"]
    common = [v for v in TM.ALL if v in VIEWS]
    sit = {it["id"]: SN.Item({"id": it["id"], "parts": it["parts"]}) for it in items}
    sampled = {}                                        # item -> view -> sampled pixels (each part's maps read once)
    for it in items:
        si = sit[it["id"]]
        ms = [_maps(p["id"], p["box"]) for p in it["parts"]]
        sampled[it["id"]] = {v: np.concatenate([m[v].astype(np.float32).reshape(-1)[ix] for m, ix in zip(ms, si.idx)])
                             for v in common}
    crop = {v: float(np.mean([_tpr(sampled[i][v][sit[i].scored], sit[i].ink[sit[i].scored]) for i in sampled]))
            for v in common}
    full = {v: full_rows[v]["mean"] for v in common}
    xs, ys = [full[v] for v in common], [crop[v] for v in common]
    rec["ranking"] = {"views": len(common), "spearman": round(float(spearmanr(xs, ys)[0]), 3),
                      "pearson": round(float(pearsonr(xs, ys)[0]), 3),
                      "per_view": {v: {"full": round(full[v], 4), "crop": round(crop[v], 4)} for v in common}}
    log(f"ranking of {len(common)} views, crop vs full: spearman {rec['ranking']['spearman']}, "
        f"pearson {rec['ranking']['pearson']}")
    f = root() / "validate.json"
    f.write_text(json.dumps(rec, indent=1))
    return f


# ------------------------------------------------------------------------------------------------- score
def _stack_fit(X, y, kind: str, dev, seed: int = 0):
    """A per-pixel combination of the views' logits on the GPU: logistic (L2) or a small network (one hidden layer of
    32), class-balanced, on standardised features. X (n, d) float32 and y (n,) bool, torch on `dev` (X is
    standardised in place). Returns predict(Xn (m, d) torch) -> probability (m,) torch."""
    import torch

    torch.manual_seed(seed)
    yt = y.float()
    mu, sd = X.mean(0), X.std(0).clamp(min=1e-3)
    X.sub_(mu).div_(sd)
    d = X.shape[1]
    net = (torch.nn.Linear(d, 1) if kind == "logistic" else
           torch.nn.Sequential(torch.nn.Linear(d, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))).to(dev)
    pw = (1 - yt.mean()) / yt.mean().clamp(min=1e-3)
    opt = torch.optim.Adam(net.parameters(), lr=0.01 if kind == "logistic" else 0.003,
                           weight_decay=1e-4 if kind == "logistic" else 1e-3)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    n = X.shape[0]
    for _ in range(400 if kind == "logistic" else 1500):
        ix = torch.randint(0, n, (min(n, 262144),), device=dev)
        opt.zero_grad()
        lossf(net(X[ix])[:, 0], yt[ix]).backward()
        opt.step()

    def predict(Xn):
        with torch.no_grad():
            return torch.sigmoid(net((Xn - mu) / sd)[:, 0])

    return predict


def _logit_t(a):
    """Probabilities (any float dtype, torch) -> float32 logits."""
    import torch

    p = a.float().clamp(1e-4, 1 - 1e-4)
    return torch.log(p / (1 - p))


def _feat(L, stats: bool):
    """The features of the views' logits L (n_views, n), torch: every logit (n, n_views), or 8 per-pixel statistics
    (mean, std, min, 10 / 50 / 90 % quantiles, max, production's mean: tta20 comes first)."""
    import torch

    if not stats:
        return L.T.contiguous()
    s = torch.sort(L, 0).values
    n = L.shape[0]

    def q(f):
        return s[int(round(f * (n - 1)))]

    return torch.stack([L.mean(0), L.std(0), s[0], q(0.1), q(0.5), q(0.9), s[-1], L[:len(TTA20)].mean(0)], 1)


FPRS = (0.001, 0.005, 0.02)                                # ink found at these false-positive rates (0.5 % the main)


def _tpr_rows(R, y, chunk: int = 48):
    """Ink found at FPRS for every row of R (m, n) at once, on R's device: the threshold is the k-th largest no-ink
    value, k = max(1, floor(fpr x no-ink)), as readings._tpr. -> (m, len(FPRS)) float."""
    import torch

    out = []
    neg_ix, pos_ix = torch.nonzero(~y)[:, 0], torch.nonzero(y)[:, 0]
    nn = neg_ix.numel()
    ks = [max(1, int(np.floor(f * nn))) for f in FPRS]
    for r0 in range(0, R.shape[0], chunk):
        r = R[r0:r0 + chunk].float()
        neg = r.index_select(1, neg_ix)
        top = torch.topk(neg, max(ks), dim=1).values                 # (c, kmax), descending
        pos = r.index_select(1, pos_ix)
        out.append(torch.stack([(pos > top[:, k - 1:k]).float().mean(1) for k in ks], 1))
        del r, neg, top, pos
    return torch.cat(out).cpu().numpy()


def score() -> Path:
    """Every reading scored on the GPU in batches (point estimates on the sampled pixels); the paired bootstrap
    (sentinel.evaluate) for the short list; labels for consensus, union and the learned combinations."""
    import torch
    from d1_eval import recorded_reference
    from scipy import ndimage

    from ink9um_train import approach_d as AD
    from ink9um_train import sentinel as SN

    t_start = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    items = _items()
    ids = [it["id"] for it in items]
    sit = {it["id"]: SN.Item({"id": it["id"], "parts": it["parts"]}) for it in items}
    order = TTA20 + [v for v in VIEWS if v not in TTA20]          # production's 20 first
    vix = {v: j for j, v in enumerate(order)}
    nv = len(order)
    full: dict = {}                                               # part id -> (nv, h, w) float16
    A: dict = {}                                                  # item -> (nv, n_sampled) float16 on the GPU
    Y: dict = {}                                                  # item -> label of the scored sampled pixels
    SC: dict = {}                                                 # item -> scored mask of the sampled pixels
    for it in items:
        cols = []
        for p, ix in zip(it["parts"], sit[it["id"]].idx):
            cf = root() / "cache" / f"{p['id']}.npy"              # the maps decompressed once, in this order
            ok = cf.exists() and json.loads(cf.with_suffix(".json").read_text()) == order
            if not ok:
                m = _maps(p["id"], p["box"])
                missing = [v for v in order if v not in m]
                if missing:
                    raise SystemExit(f"{p['id']}: {len(missing)} views missing, e.g. {missing[:5]}")
                cf.parent.mkdir(parents=True, exist_ok=True)
                np.save(cf, np.stack([m[v] for v in order]))
                cf.with_suffix(".json").write_text(json.dumps(order))
            full[p["id"]] = np.load(cf)
            cols.append(full[p["id"]].reshape(nv, -1)[:, ix])
        si = sit[it["id"]]
        A[it["id"]] = torch.from_numpy(np.concatenate(cols, 1)).to(dev)
        SC[it["id"]] = torch.from_numpy(si.scored).to(dev)
        Y[it["id"]] = torch.from_numpy(si.ink[si.scored]).to(dev)
    log(f"loaded {nv} views on {len(full)} crops ({time.time() - t_start:.0f} s)")

    def pt(fn, rows: int = 1) -> np.ndarray:
        """fn(item) -> (rows, n_sampled) readings; -> (len(ids), rows, len(FPRS)) ink found."""
        return np.stack([_tpr_rows(fn(i)[:, SC[i]], Y[i]) for i in ids])

    point: dict = {}                                              # reading -> (items, FPRS)

    def add(name, per_item_rows):                                 # per_item_rows: (items, FPRS)
        point[name] = per_item_rows

    prod = "production (mean of tta20)"
    add(prod, pt(lambda i: A[i][:20].float().mean(0, keepdim=True))[:, 0])
    sv = pt(lambda i: A[i])                                       # every view alone
    for v in order:
        add(v, sv[:, vix[v]])
    for fam, vs in LIBRARY.items():
        ix = torch.tensor([vix[v] for v in vs], device=dev)
        add(f"mean of {fam} ({len(vs)})", pt(lambda i, ix=ix: A[i].index_select(0, ix).float().mean(0, keepdim=True))[:, 0])
    add(f"mean of all {nv}", pt(lambda i: A[i].float().mean(0, keepdim=True))[:, 0])
    # order statistics: every k-th largest of a pool at once (sorted along the views), and trimmed means
    POOLS = {"tta20": TTA20, "symmetries": SYM8, "older 36": TM.TTA20 + TM.D1EVAL16, f"all {nv}": order,
             "symmetry x scale or warp": LIBRARY["symmetry x scale or warp"],
             "in-plane geometry": [v for f in ("symmetries", "rotations", "in-plane scale", "anisotropic", "shear",
                                               "elastic", "flatten draws", "window grid", "symmetry x scale or warp")
                                   for v in LIBRARY[f]]}
    kth: dict = {}
    for pn, vs in POOLS.items():
        ix = torch.tensor([vix[v] for v in vs], device=dev)
        r = pt(lambda i, ix=ix: torch.sort(A[i].index_select(0, ix), dim=0, descending=True).values)
        kth[pn] = r                                               # (items, len(vs), FPRS): row k-1 = k-th largest
        for k in range(len(vs)):
            add(f"{pn}: {k + 1}-th largest of {len(vs)}", r[:, k])
        for c in (0.1, 0.25):
            m = int(c * len(vs))
            if m:
                add(f"{pn}: trimmed mean ({c:.0%})", pt(lambda i, ix=ix, m=m, n_=len(vs): torch.sort(
                    A[i].index_select(0, ix).float(), dim=0).values[m:n_ - m].mean(0, keepdim=True))[:, 0])
    log(f"singles, families, order statistics: {len(point)} readings ({time.time() - t_start:.0f} s)")
    # what each view adds to production: union at matched FPR (each row mapped to the CDF of its own no-ink values)
    adds = {}
    U_rows = {}
    for i in ids:
        a = A[i][:, SC[i]].float()
        y = Y[i]
        negs = torch.sort(a[:, ~y], dim=1).values
        q = torch.searchsorted(negs.contiguous(), a.contiguous()).float() / negs.shape[1]   # (nv, n)
        p = a[:20].mean(0, keepdim=True)
        pn = torch.sort(p[:, ~y], dim=1).values
        qp = torch.searchsorted(pn.contiguous(), p.contiguous()).float() / pn.shape[1]
        U_rows[i] = _tpr_rows(torch.maximum(q, qp), y)
        # the ink only a view finds, and the no-ink only it marks (each at its own FPR 0.5 % threshold)
        k = max(1, int(np.floor(0.005 * negs.shape[1])))
        thr = negs[:, -k:-k + 1] if k > 1 else negs[:, -1:]
        tp_v = a > thr
        tp_p = p > pn[:, -k:-k + 1] if k > 1 else p > pn[:, -1:]
        only = tp_v & ~tp_p
        U_rows[i] = (U_rows[i], (only & y).float().sum(1).cpu().numpy() / max(1, int(y.sum())),
                     (only & ~y).float().sum(1).cpu().numpy() / max(1, int((~y).sum())))
        del a, negs, q
    for v in order:
        j = vix[v]
        add(f"production OR {v}", np.stack([U_rows[i][0][j] for i in ids]))
        adds[v] = {"union_ink_found": round(float(np.mean([U_rows[i][0][j][1] for i in ids])), 4),
                   "union_gain": round(float(np.mean([U_rows[i][0][j][1] for i in ids]) - point[prod][:, 1].mean()), 4),
                   "ink_only_it_finds": round(float(np.mean([U_rows[i][1][j] for i in ids])), 4),
                   "no_ink_only_it_marks": round(float(np.mean([U_rows[i][2][j] for i in ids])), 5)}
    log(f"unions with production ({time.time() - t_start:.0f} s)")
    # random subsets: means of n random views, 40 draws per n, as one matrix product per item
    rng = np.random.default_rng(11)
    draws = [(n_, rng.choice(nv, n_, replace=False)) for n_ in SIZES if n_ <= nv for _ in range(N_SUBSETS)]
    M = torch.zeros((len(draws), nv), device=dev)
    for r_, (n_, ix) in enumerate(draws):
        M[r_, ix] = 1.0 / n_
    sub = pt(lambda i: M @ A[i].float())                          # (items, draws, FPRS)
    curve = {}
    for n_ in sorted({d[0] for d in draws}):
        rows = [r_ for r_, d in enumerate(draws) if d[0] == n_]
        m8 = sub[:, rows, 1].mean(0)
        curve[str(n_)] = {"mean": round(float(m8.mean()), 4), "p10": round(float(np.percentile(m8, 10)), 4),
                          "p90": round(float(np.percentile(m8, 90)), 4)}
    log("curve: " + ", ".join(f"{k}:{c['mean']}" for k, c in curve.items()))
    # selections on four scrolls, scored on the fifth: greedy (batched over every candidate), top-n, and the best
    # fixed reading of everything above
    def greedy(train):
        sums = {i: torch.zeros(A[i].shape[1], device=dev) for i in train}
        sel, path = [], []
        for step in range(GREEDY_MAX):
            sc = np.mean([_tpr_rows((sums[i][None] + A[i].float())[:, SC[i]] / (step + 1), Y[i])[:, 1]
                          for i in train], 0)
            j = int(np.argmax(sc))
            sel.append(j)
            for i in train:
                sums[i] += A[i][j].float()
            path.append((list(sel), float(sc[j])))
        return max(path, key=lambda q: q[1])[0], [(len(s), round(c, 4)) for s, c in path]

    fixed = [k for k in point if not k.startswith("production OR")] + [k for k in point if k.startswith("production OR")]
    ipos = {i: n_ for n_, i in enumerate(ids)}
    folds = {"all items": ids} | {s: [i for i in ids if i not in hid] for s, hid in AD.SCROLLS.items()}
    sel = {}
    for fn, train in folds.items():
        g, path = greedy(train)
        single = np.mean([[point[v][ipos[i], 1] for v in order] for i in train], 0)
        rank = [int(x) for x in np.argsort(-single)]
        tn = {n_: float(np.mean([_tpr_rows(A[i][torch.tensor(rank[:n_], device=dev)].float().mean(0, keepdim=True)
                                           [:, SC[i]], Y[i])[0, 1] for i in train])) for n_ in (2, 4, 8, 16, 32, 64)}
        nbest = max(tn, key=tn.get)
        best_fixed = max(fixed, key=lambda k: np.mean([point[k][ipos[i], 1] for i in train]))
        sel[fn] = {"greedy_ix": g, "greedy": [order[j] for j in g], "path": path, "top_n": nbest,
                   "top_n_ix": [int(x) for x in rank[:nbest]], "best_fixed": best_fixed}
    held = {}
    for s, hid in AD.SCROLLS.items():
        f = sel[s]
        h = {"greedy": f["greedy"], "top_n": f["top_n"], "best_fixed": f["best_fixed"], "n": len(hid)}
        for nm, ix in (("greedy", f["greedy_ix"]), ("top_n", f["top_n_ix"])):
            ti = torch.tensor(ix, device=dev)
            h[nm + "_held_out"] = float(np.mean([_tpr_rows(A[i][ti].float().mean(0, keepdim=True)[:, SC[i]], Y[i])[0, 1]
                                                 for i in hid]))
        h["best_fixed_held_out"] = float(np.mean([point[f["best_fixed"]][ipos[i], 1] for i in hid]))
        h["production"] = float(np.mean([point[prod][ipos[i], 1] for i in hid]))
        held[s] = h
    nn_ = sum(h["n"] for h in held.values())
    held_mean = {k: sum(h[k] * h["n"] for h in held.values()) / nn_
                 for k in ("greedy_held_out", "top_n_held_out", "best_fixed_held_out", "production")}
    log(f"selections held out: {held_mean} ({time.time() - t_start:.0f} s)")
    # learned per-pixel combinations, held out by scroll, on the GPU
    KINDS = {"logistic, all views": ("logistic", False), "network, all views": ("network", False),
             "logistic, 8 statistics": ("logistic", True)}
    stacked = {k: {} for k in KINDS}
    stacked_full = {k: {} for k in KINDS}
    Yall = {}
    for i in ids:
        Yall[i] = torch.zeros(A[i].shape[1], dtype=torch.bool, device=dev)
        Yall[i][SC[i]] = Y[i]
    gen = torch.Generator().manual_seed(7)

    def predict_cols(pred, M, st, chunk=400_000):
        return torch.cat([pred(_feat(_logit_t(M[:, c:c + chunk]), st)) for c in range(0, M.shape[1], chunk)]).cpu().numpy()

    parts_of = {it["id"]: it["parts"] for it in items}
    for s, hid in AD.SCROLLS.items():
        train = [i for i in ids if i not in hid]
        cols, ys = [], []
        for i in train:
            sc = torch.nonzero(SC[i])[:, 0]
            take = sc[torch.randperm(sc.numel(), generator=gen)[:300_000].to(dev)]
            cols.append(A[i][:, take])
            ys.append(Yall[i][take])
        Lt, yt = torch.cat(cols, 1), torch.cat(ys)
        for k, (kind, st) in KINDS.items():
            pred = _stack_fit(_feat(_logit_t(Lt), st), yt, kind, dev)
            for i in hid:
                stacked[k][i] = predict_cols(pred, A[i], st)
                for p in parts_of[i]:
                    F = torch.from_numpy(full[p["id"]]).to(dev).reshape(nv, -1)
                    stacked_full[k][p["id"]] = predict_cols(pred, F, st).reshape(full[p["id"]].shape[1:])
                    del F
        del Lt, yt
        torch.cuda.empty_cache()
    for k in stacked:
        add(f"{k} (held out by scroll)",
            np.stack([_tpr_rows(torch.from_numpy(stacked[k][i][None]).to(dev)[:, SC[i]], Y[i])[0] for i in ids]))
    log(f"learned combinations ({time.time() - t_start:.0f} s)")
    # the paired bootstrap for the short list
    by05 = sorted(point, key=lambda k: -point[k][:, 1].mean())
    short = list(dict.fromkeys(
        [prod, f"mean of all {nv}"] + [k for k in point if k.startswith("mean of ")]
        + [k for k in by05 if k in vix][:10] + [k for k in by05 if k.startswith("production OR")][:8]
        + [k for k in by05 if "-th largest" in k or "trimmed" in k][:10]
        + [f"all {nv}: 1-th largest of {nv}", f"all {nv}: {nv}-th largest of {nv}", f"all {nv}: {nv // 2}-th largest of {nv}"]
        + [k for k in point if "held out" in k]))
    tab = SN.Table(list(sit.values()))

    def reading_vec(name, i):
        if name in stacked or name.endswith("(held out by scroll)"):
            return stacked[name.replace(" (held out by scroll)", "")][i]
        a = A[i]
        if name == prod:
            return a[:20].float().mean(0)
        if name in vix:
            return a[vix[name]].float()
        if name == f"mean of all {nv}":
            return a.float().mean(0)
        if name.startswith("mean of "):
            fam = name[len("mean of "):].rsplit(" (", 1)[0]
            return a[[vix[v] for v in LIBRARY[fam]]].float().mean(0)
        if name.startswith("production OR "):
            v = name[len("production OR "):]
            y = Y[i]
            sc = SC[i]
            out = []
            for row in (a[:20].float().mean(0), a[vix[v]].float()):
                negs = torch.sort(row[sc][~y]).values
                out.append(torch.searchsorted(negs, row.contiguous()).float() / negs.numel())
            return torch.maximum(*out)
        pn, rest = name.split(": ", 1)
        ix = [vix[v] for v in POOLS[pn]]
        if "trimmed" in rest:
            c = float(rest.split("(")[1].rstrip("%)")) / 100
            m = int(c * len(ix))
            return torch.sort(a[ix].float(), dim=0).values[m:len(ix) - m].mean(0)
        k = int(rest.split("-th")[0])
        return torch.sort(a[ix].float(), dim=0, descending=True).values[k - 1]

    for nm in short:
        tab.res[nm], tab.boots[nm] = {}, {}
        for i in ids:
            t = reading_vec(nm, i)
            t = t.cpu().numpy() if hasattr(t, "cpu") else np.asarray(t)
            t = t.astype(np.float32)
            r, b = SN.evaluate(sit[i], t, np.zeros_like(t))
            tab.res[nm][i] = {"tpr@fpr0.5%": r["tpr@fpr0.5%"], "auc": r["auc"], "ap": r["ap"],
                              "halo": r["halo"]["fpr_near"]}
            tab.boots[nm][i] = b
    log(f"bootstrap of {len(short)} readings ({time.time() - t_start:.0f} s)")
    # labels: the most green (sure ink) and red (sure no ink) at A's recorded purity, for consensus / union rules
    lab_readings: dict = {prod: ("mean", TTA20), f"mean of all {nv}": ("mean", order),
                          f"median of all {nv}": ("median", order)}
    for pn, vs in POOLS.items():
        n_ = len(vs)
        for k in sorted({1, 2, max(1, round(0.05 * n_)), max(1, round(0.1 * n_)), max(1, round(0.25 * n_))}):
            lab_readings[f"{pn}: green where all but {k - 1} of {n_} agree"] = ("kth_smallest", vs, k)
            lab_readings[f"{pn}: red where all but {k - 1} of {n_} agree"] = ("kth_largest", vs, k)
    groups = {g: AD.GROUPS[g] for g in ("six ESRF items", "Paris 4 w02")}
    ref = recorded_reference("A")
    TG = torch.tensor(U.T_GRID, dtype=torch.float32, device=dev)
    RG = torch.tensor(U.R_GRID, dtype=torch.float32, device=dev)

    def ge_counts(V, grid):                                       # V (m, n): per row, how many >= each grid value
        srt = torch.sort(V, dim=1).values
        return V.shape[1] - torch.searchsorted(srt, grid.expand(V.shape[0], -1).contiguous(), right=False)

    def le_counts(V, grid):                                       # per row, how many <= each grid value
        srt = torch.sort(V, dim=1).values
        return torch.searchsorted(srt, grid.expand(V.shape[0], -1).contiguous(), right=True)

    label_names = list(lab_readings) + [k + " (held out)" for k in stacked_full]
    data, gsc, rsc = {}, {}, {}
    for it in items:
        gl, rl, yl, fl = [], [], [], []
        for p in it["parts"]:
            F = torch.from_numpy(full[p["id"]]).to(dev)
            valid = torch.from_numpy(p["valid"]).to(dev)
            s_ = torch.from_numpy(np.flatnonzero(p["scored"].ravel())).to(dev)
            g_rows, r_rows = [], []
            for nm in label_names:
                if nm in lab_readings:
                    spec = lab_readings[nm]
                    sub_ = F.index_select(0, torch.tensor([vix[v] for v in spec[1]], device=dev)).float()
                    if spec[0] == "mean":
                        m = sub_.mean(0)
                    elif spec[0] == "median":
                        m = sub_.median(0).values
                    elif spec[0] == "kth_smallest":
                        m = torch.kthvalue(sub_, spec[2], dim=0).values
                    else:
                        m = torch.kthvalue(sub_, sub_.shape[0] - spec[2] + 1, dim=0).values
                    del sub_
                else:
                    m = torch.from_numpy(stacked_full[nm[:-len(" (held out)")]][p["id"]].astype(np.float32)).to(dev)
                gi, rn = U.rule_scores_t(m, valid, p["pitch_um"])
                g_rows.append(gi.reshape(-1)[s_])
                r_rows.append(rn.reshape(-1)[s_])
            gl.append(torch.stack(g_rows))
            rl.append(torch.stack(r_rows))
            sc_np = np.flatnonzero(p["scored"].ravel())
            yl.append(p["ink"].ravel()[sc_np])
            fl.append((ndimage.distance_transform_edt(~p["ink"]) * p["pitch_um"] / 1000 > 0.1).ravel()[sc_np])
            del F
        i = it["id"]
        y = np.concatenate(yl)
        far = np.concatenate(fl)
        data[i] = {"y": y, "pitch": it["pitch_um"]}
        G_, R_ = torch.cat(gl, 1), torch.cat(rl, 1)               # (readings, scored pixels)
        yt_, ft_ = torch.from_numpy(y).to(dev), torch.from_numpy(far).to(dev)
        gsc[i] = torch.stack([ge_counts(G_[:, yt_], TG), ge_counts(G_[:, ~yt_], TG), ge_counts(G_[:, ~yt_ & ft_], TG)],
                             2).cpu().numpy()                     # (readings, T, 3): right, wrong, wrong past the fringe
        rsc[i] = torch.stack([le_counts(R_[:, ~yt_], RG), le_counts(R_[:, yt_], RG)], 2).cpu().numpy()
        del G_, R_
    counts = {"green": {}, "red": {}}
    for j, nm in enumerate(label_names):
        if " red where " not in nm:
            counts["green"][nm] = {i: gsc[i][j] for i in ids}
        if " green where " not in nm:
            counts["red"][nm] = {i: rsc[i][j] for i in ids}
    lab: dict = {}
    for side, grid in (("green", U.T_GRID), ("red", U.R_GRID)):
        for nm, c in counts[side].items():
            b = U.choose({nm: c}, data, groups, ref, side)
            r = None if not b else {"threshold": float(grid[b[1]]), **U.pooled({nm: c}, data, ids, nm, b[1], side)}
            tot = None
            for hid in AD.SCROLLS.values():
                gs = {g: [i for i in v if i not in hid] for g, v in groups.items()}
                gs = {g: v for g, v in gs.items() if v}
                bb = U.choose({nm: c}, data, gs, {g: ref[g] for g in gs}, side)
                if not bb:
                    continue
                w = {i: (data[i]["pitch"] / 1000) ** 2 for i in hid}
                cc = sum(c[i][bb[1]] * w[i] for i in hid)
                cls = sum(int((data[i]["y"] if side == "green" else ~data[i]["y"]).sum()) * w[i] for i in hid)
                tot = (cc, cls) if tot is None else (tot[0] + cc, tot[1] + cls)
            ho = None
            if tot:
                cc, cls = tot
                m = cc[0] + cc[1]
                ho = {"found": cc[0] / cls, "wrong": cc[1] / m if m else None}
                if side == "green":
                    ho["real_errors"] = cc[2] / m if m else None
            lab.setdefault(nm, {})[side] = r
            lab[nm][side + "_held_out"] = ho
        # the rule itself chosen on four scrolls, scored on the fifth
        tot = None
        picks = {}
        for s, hid in AD.SCROLLS.items():
            gs = {g: [i for i in v if i not in hid] for g, v in groups.items()}
            gs = {g: v for g, v in gs.items() if v}
            b = U.choose(counts[side], data, gs, {g: ref[g] for g in gs}, side)
            if not b:
                continue
            picks[s] = {"rule": b[0], "threshold": float(grid[b[1]])}
            w = {i: (data[i]["pitch"] / 1000) ** 2 for i in hid}
            cc = sum(counts[side][b[0]][i][b[1]] * w[i] for i in hid)
            cls = sum(int((data[i]["y"] if side == "green" else ~data[i]["y"]).sum()) * w[i] for i in hid)
            tot = (cc, cls) if tot is None else (tot[0] + cc, tot[1] + cls)
        cc, cls = tot
        m = cc[0] + cc[1]
        lab[f"[{side}: the rule chosen on four scrolls, scored on the fifth]"] = {
            "picks": picks, "found": cc[0] / cls, "wrong": cc[1] / m if m else None}
    log(f"labels of {len(label_names)} readings ({time.time() - t_start:.0f} s)")
    rows = {}
    for k, v in point.items():
        rows[k] = {"family": FAMILY.get(k), "ink_found": {f"fpr{f:.1%}": round(float(v[:, j].mean()), 4)
                                                          for j, f in enumerate(FPRS)},
                   "per_item": {i: round(float(v[n_, 1]), 4) for n_, i in enumerate(ids)}}
        if k in tab.res:
            m = tab.mean(k, ids)
            rows[k]["bootstrap"] = {"mean": round(m[0], 4), "se": round(float(np.std(m[1])), 4),
                                    "vs_production": tab.diff(k, prod, ids),
                                    "auc": round(float(np.mean([tab.res[k][i]["auc"] for i in ids])), 4),
                                    "ap": round(float(np.mean([tab.res[k][i]["ap"] for i in ids])), 4),
                                    "false_ink_by_strokes": round(float(np.mean([tab.res[k][i]["halo"] for i in ids])), 5)}
    rec = {"items": ids, "views": order, "library": LIBRARY, "pools": POOLS, "fprs": FPRS, "rows": rows,
           "adds_to_production": adds, "curve": curve,
           "selection": {k: {kk: vv for kk, vv in v.items() if not kk.endswith("_ix")} for k, v in sel.items()},
           "leave_one_scroll_out": held, "held_out_item_mean": held_mean, "labels": lab,
           "seconds": round(time.time() - t_start), "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    f = root() / "score.json"
    f.write_text(json.dumps(rec, indent=1, default=float))
    log(f"wrote {f} ({time.time() - t_start:.0f} s)")
    return f


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "crops":
        crops()
    elif cmd == "infer":
        infer(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "validate":
        validate()
    elif cmd == "score":
        score()
    else:
        raise SystemExit(cmd)
