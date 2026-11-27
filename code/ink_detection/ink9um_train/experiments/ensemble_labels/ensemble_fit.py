"""ensemble_labels: a learned combiner of A, B, C and D's depth-0 readings for the automatic labels (README.md here).

Data: the eight sentinel items read at depth 0 by the four approaches (depth_search's maps: every production view of
each, forward and depth-reversed = 18 maps) with their labels, on depth_search's pixels (each part's render box).
Combiners, each fitted and thresholded leaving one scroll out (5 folds; a fold's combiner and thresholds never see the
scroll it is scored on):
- mean:   the mean of the four approaches' probabilities (only the thresholds are fitted);
- linear: per-pixel logistic regression on the 18 maps' log-odds and the surface mask;
- conv:   a small dilated fully convolutional net on the same inputs (receptive field 63 px, about 0.6 mm): how it uses
          the neighbourhood and the models together is learned.
Tiers, two modes on the combined probability p: raw (green / orange: p >= t; red: p <= t) and rules (A's production
rule structure: green / orange on p smoothed 0.05 mm; red on its maximum within +-0.27 mm).
Thresholds per fold and mode (green, orange band, red): from the training scrolls' out-of-fold predictions (an inner
leave-one-scroll-out), the loosest at which each tier is at least as pure as A's production tier on those scrolls,
every scroll weighing the same. The held-out predictions are kept in preds/. Scored on each held-out scroll as label_detail.py scores (correct / wrong of each tier's marks, the
wrong split by distance to labelled ink, the share covered), plus detection (ink found at FPR 0.5 % against the same
combiner on the swapped forward / reversed maps = its decoy) and the decoy's own green.

    (box) INK9UM_DATA=/workspace/de/data INK9UM_RUNS=/workspace/de/runs INK9UM_LAYOUT=all1 \\
        python ensemble_fit.py
"""
import json
import time
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

from ink9um_train import approach_d as AD
from ink9um_train import depth_score as DSC
from ink9um_train import depth_search as DS
from ink9um_train import select_model as S
from ink9um_train import sentinel as SN

APPS = ("A", "B", "C", "D")
VIEWS = [(a, v) for a in APPS for v in DS.APPROACHES[a]["views"]]
NV = len(VIEWS)                     # 9 views: forward channels 0..8, reversed 9..17, the surface mask 18
CIN = 2 * NV + 1
SWAP = list(range(NV, 2 * NV)) + list(range(NV)) + [2 * NV]     # the decoy: forward and reversed exchanged
OUT = DS.ROOT / "results" / "ensemble"
DEV = "cuda"
PAD, PATCH, CORE = 96, 192, 128     # training crops: the loss on the central 128 px, 32 px of context each side
STEPS = {"linear": 600, "conv": 1500}
BATCH = 24
NBIN = 1000
DIST_BINS = [0.0, 0.1, 0.25, 0.5, np.inf]
A_THR = DS.APPROACHES["A"]["thr"]


def log(m: str) -> None:
    print(f"[ensemble {time.strftime('%H:%M:%S')}] {m}", flush=True)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p)).astype(np.float32)


# ------------------------------------------------------------------------------------------------- data
class Part:
    """One part on its render box: the 18 maps as model inputs (on the GPU, padded), labels, A's production tiers,
    the four approaches' mean probability, distances to labelled ink / no-ink."""

    def __init__(self, p: dict, item: str, scroll: str):
        self.id, self.item, self.scroll, self.pitch = p["id"], item, scroll, p["pitch_um"]
        self.ink, self.scored, self.valid = p["ink"], p["scored"], p["valid"]
        self.h, self.w = self.valid.shape
        f, r = [], []
        for a in APPS:
            with np.load(DS.maps_dir(p["id"], DSC.ZERO) / f"{a}.npz") as z:
                for v in DS.APPROACHES[a]["views"]:
                    f.append(z[v].astype(np.float32))
                    r.append(z[v + "|r"].astype(np.float32))
        f, r = np.stack(f), np.stack(r)
        vm = self.valid.astype(np.float32)

        def approach_mean(m, a):              # an approach's probability: the mean of its views, as depth_score
            idx = [i for i, (b, _) in enumerate(VIEWS) if b == a]
            return np.mean(m[idx], 0).astype(np.float16).astype(np.float32)

        self.a_f, self.a_r = approach_mean(f, "A"), approach_mean(r, "A")
        self.mean_f = np.mean([approach_mean(f, a) for a in APPS], 0)
        self.mean_r = np.mean([approach_mean(r, a) for a in APPS], 0)
        self.a_si, self.a_sn = AD._rule_scores(self.a_f, self.valid, self.pitch)
        self.a_si_dec = AD._rule_scores(self.a_r, self.valid, self.pitch)[0]
        x = np.concatenate([logit(f) * vm, logit(r) * vm, vm[None]])
        self.X = F.pad(torch.from_numpy(x).to(DEV, torch.float16), (PAD, PAD, PAD, PAD))
        self.Y = F.pad(torch.from_numpy(self.ink.astype(np.float32)).to(DEV, torch.float16), (PAD, PAD, PAD, PAD))
        self.M = F.pad(torch.from_numpy(self.scored.astype(np.float32)).to(DEV, torch.float16), (PAD, PAD, PAD, PAD))
        self.sc_idx = np.flatnonzero(self.scored.ravel())
        self.d_ink = (ndimage.distance_transform_edt(~self.ink) * self.pitch / 1000).astype(np.float32)
        self.d_noink = (ndimage.distance_transform_edt(self.ink) * self.pitch / 1000).astype(np.float32)
        del f, r, x


# ------------------------------------------------------------------------------------------------- models
class Conv(nn.Module):
    """Dilated residual stack: 1x1 in, five 3x3 blocks at dilations 1-16 (receptive field 63 px), 1x1 out."""

    def __init__(self, ch: int = 16, dil=(1, 2, 4, 8, 16)):
        super().__init__()
        self.inp = nn.Conv2d(CIN, ch, 1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(ch, ch, 3, padding=d, dilation=d), nn.GELU(),
                                                   nn.Conv2d(ch, ch, 1)) for d in dil])
        self.out = nn.Conv2d(ch, 1, 1)

    def forward(self, x):
        h = F.gelu(self.inp(x))
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)[:, 0]


class Linear(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(CIN, 1, 1)

    def forward(self, x):
        return self.c(x)[:, 0]


def train(kind: str, parts: list[Part], seed: int):
    """The combiner on these parts' scored pixels: crops centred on scored pixels, every scroll drawn equally often
    (then a part by its scored pixels), random 90-degree turns and flips; BCE on the crop's centre."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    by_scroll: dict = {}
    for P in parts:
        by_scroll.setdefault(P.scroll, []).append(P)
    scrolls = sorted(by_scroll)
    net = (Conv() if kind == "conv" else Linear()).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS[kind])
    m0 = (PATCH - CORE) // 2
    for step in range(STEPS[kind]):
        xs, ys, ms = [], [], []
        for _ in range(BATCH):
            ps = by_scroll[scrolls[rng.integers(len(scrolls))]]
            wt = np.array([len(P.sc_idx) for P in ps], np.float64)
            P = ps[rng.choice(len(ps), p=wt / wt.sum())]
            cy, cx = divmod(int(P.sc_idx[rng.integers(len(P.sc_idx))]), P.w)
            y0, x0 = cy + PAD - PATCH // 2, cx + PAD - PATCH // 2
            xs.append(P.X[:, y0:y0 + PATCH, x0:x0 + PATCH])
            ys.append(P.Y[y0:y0 + PATCH, x0:x0 + PATCH])
            ms.append(P.M[y0:y0 + PATCH, x0:x0 + PATCH])
        x, y, m = torch.stack(xs).float(), torch.stack(ys).float(), torch.stack(ms).float()
        k = int(rng.integers(4))
        x, y, m = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (1, 2)), torch.rot90(m, k, (1, 2))
        if rng.random() < 0.5:
            x, y, m = x.flip(3), y.flip(2), m.flip(2)
        out = net(x)[:, m0:m0 + CORE, m0:m0 + CORE]
        y, m = y[:, m0:m0 + CORE, m0:m0 + CORE], m[:, m0:m0 + CORE, m0:m0 + CORE]
        bce = F.binary_cross_entropy_with_logits(out, y, reduction="none")
        loss = ((bce * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return net.eval(), float(loss)


@torch.no_grad()
def predict(net, P: Part, swap: bool = False, tile: int = 1024, margin: int = 64) -> np.ndarray:
    """The combiner's probability on the whole part (tiles with margin; the decoy with swap)."""
    out = np.zeros((P.h, P.w), np.float32)
    X = P.X[SWAP] if swap else P.X
    for y0 in range(0, P.h, tile):
        for x0 in range(0, P.w, tile):
            y1, x1 = min(P.h, y0 + tile), min(P.w, x0 + tile)
            t = X[:, PAD + y0 - margin:PAD + y1 + margin, PAD + x0 - margin:PAD + x1 + margin].float()[None]
            o = torch.sigmoid(net(t))[0, margin:margin + y1 - y0, margin:margin + x1 - x0]
            out[y0:y1, x0:x1] = o.cpu().numpy()
    return np.where(P.valid, out, 0)


# ------------------------------------------------------------------------------------------------- thresholds
def weights(parts: list[Part]) -> dict:
    """Every scroll weighs the same: a pixel's weight is 1 / its scroll's scored pixels."""
    n: dict = {}
    for P in parts:
        n[P.scroll] = n.get(P.scroll, 0) + int(P.scored.sum())
    return {P.id: 1.0 / n[P.scroll] for P in parts}


def hists(parts: list[Part], scores: dict) -> tuple[np.ndarray, np.ndarray]:
    """Weighted histograms (NBIN bins of [0, 1]) of a score on labelled ink and on labelled no-ink."""
    w = weights(parts)
    hi, hn = np.zeros(NBIN), np.zeros(NBIN)
    for P in parts:
        s, y = scores[P.id][P.scored], P.ink[P.scored]
        b = np.clip((s * NBIN).astype(int), 0, NBIN - 1)
        hi += np.bincount(b[y], minlength=NBIN) * w[P.id]
        hn += np.bincount(b[~y], minlength=NBIN) * w[P.id]
    return hi, hn


def a_targets(parts: list[Part]) -> dict:
    """A's production tiers' weighted purity on these parts: green, the orange band, red."""
    w = weights(parts)
    acc = np.zeros((3, 2))
    for P in parts:
        y = P.ink[P.scored]
        si, sn = P.a_si[P.scored], P.a_sn[P.scored]
        g, o, r = si >= A_THR["green"], (si >= A_THR["orange"]) & (si < A_THR["green"]), sn <= A_THR["red"]
        acc[0] += [w[P.id] * (g & y).sum(), w[P.id] * g.sum()]
        acc[1] += [w[P.id] * (o & y).sum(), w[P.id] * o.sum()]
        acc[2] += [w[P.id] * (r & ~y).sum(), w[P.id] * r.sum()]
    return {"green": acc[0, 0] / acc[0, 1], "orange": acc[1, 0] / acc[1, 1], "red": acc[2, 0] / acc[2, 1]}


def pick(hi: np.ndarray, hn: np.ndarray, tg: dict, hi_r: np.ndarray, hn_r: np.ndarray) -> dict:
    """The loosest thresholds at which green (score >= g), the orange band (o <= score < g) and red (red score <= r)
    are at least as pure as the targets."""
    tp, fp = hi[::-1].cumsum()[::-1], hn[::-1].cumsum()[::-1]           # marks at bin >= k
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1e-12), 0)
    ok = np.flatnonzero((prec >= tg["green"]) & (tp > 0))
    kg = int(ok.min()) if ok.size else NBIN - 1
    ko = kg
    for k in range(kg - 1, -1, -1):                                     # the band [k, kg)
        bt, bf = hi[k:kg].sum(), hn[k:kg].sum()
        if bt + bf > 0 and bt / (bt + bf) >= tg["orange"]:
            ko = k
    tn, fn = hn_r.cumsum(), hi_r.cumsum()                               # marks at bin <= k
    npv = np.where(tn + fn > 0, tn / np.maximum(tn + fn, 1e-12), 0)
    okr = np.flatnonzero((npv >= tg["red"]) & (tn > 0))
    kr = int(okr.max()) if okr.size else -1
    return {"green": kg / NBIN, "orange": ko / NBIN, "red": (kr + 1) / NBIN if kr >= 0 else -1.0}


MODES = ("raw", "rules")


def tier_scores(mode: str, P: Part, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The scores the tiers threshold: raw = the combined probability itself (green / orange >= t, red <= t); rules =
    A's production rule structure on it (green / orange: smoothed 0.05 mm; red: the maximum within +-0.27 mm)."""
    if mode == "raw":
        return p, p
    return AD._rule_scores(p, P.valid, P.pitch)


def thresholds(parts: list[Part], probs: dict, tg: dict, mode: str) -> dict:
    g, r = {}, {}
    for P in parts:
        g[P.id], r[P.id] = tier_scores(mode, P, probs[P.id])
    return pick(*hists(parts, g), tg, *hists(parts, r))


# ------------------------------------------------------------------------------------------------- scoring
def tier_counts(P: Part, green: np.ndarray, band: np.ndarray, red: np.ndarray) -> dict:
    sc, y = P.scored, P.ink[P.scored]
    di, dn = P.d_ink[sc], P.d_noink[sc]
    out = {"ink_px": int(y.sum()), "noink_px": int((~y).sum())}
    for name, mk in (("green", green[sc]), ("orange", band[sc])):
        out[name] = [int((mk & y).sum()), int((mk & ~y).sum()), *np.histogram(di[mk & ~y], DIST_BINS)[0].tolist()]
    mk = red[sc]
    wr = mk & y
    out["red"] = [int((mk & ~y).sum()), int(wr.sum()), int((wr & (dn <= 0.1)).sum()), int((wr & (dn > 0.1)).sum())]
    return out


def add(a: dict | None, b: dict) -> dict:
    if a is None:
        return {k: (list(v) if isinstance(v, list) else v) for k, v in b.items()}
    return {k: ([x + y for x, y in zip(a[k], b[k])] if isinstance(b[k], list) else a[k] + b[k]) for k in a}


def shares(c: dict) -> dict:
    """Correct / wrong of each tier's marks (= 100 %), the wrong split by distance, the share covered."""
    out = {}
    for t in ("green", "orange"):
        right, wrong, *bins = c[t]
        m = right + wrong
        out[t] = {"correct": right / m if m else None, "wrong": wrong / m if m else None,
                  "wrong_fringe_le0.1mm": bins[0] / m if m else None,
                  "wrong_beyond_0.1mm": (wrong - bins[0]) / m if m else None,
                  "wrong_beyond_0.5mm": bins[3] / m if m else None, "covers_ink": right / max(c["ink_px"], 1)}
    right, wrong, edge, inside = c["red"]
    m = right + wrong
    out["red"] = {"correct": right / m if m else None, "wrong": wrong / m if m else None,
                  "wrong_stroke_edge": edge / m if m else None, "wrong_stroke_inside": inside / m if m else None,
                  "covers_noink": right / max(c["noink_px"], 1)}
    return out


def run() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "preds").mkdir(exist_ok=True)
    scroll_of = {i: s for s, ids in AD.SCROLLS.items() for i in ids}
    raw = DSC.box_items(DS.items())
    parts = [Part(p, it["id"], scroll_of[it["id"]]) for it in raw for p in it["parts"]]
    log(f"{len(parts)} parts loaded ({time.time() - t0:.0f} s)")
    scrolls = sorted({P.scroll for P in parts})
    of = lambda ss: [P for P in parts if P.scroll in ss]  # noqa: E731
    kinds = ("mean", "linear", "conv")
    pred = {k: {} for k in kinds}
    dec = {k: {} for k in kinds}
    thr = {f"{k}+{m}": {} for k in kinds for m in MODES}
    fold_log: dict = {}
    for held in scrolls:
        train_s = [s for s in scrolls if s != held]
        tg = a_targets(of(train_s))
        fold_log[held] = {"targets_A_purity_on_training_scrolls": tg}
        for kind in kinds:
            if kind == "mean":                              # nothing to fit but the thresholds
                oof = {P.id: P.mean_f for P in of(train_s)}
                for P in of([held]):
                    pred[kind][P.id], dec[kind][P.id] = P.mean_f, P.mean_r
            else:
                oof = {}
                for inner in train_s:                       # out-of-fold predictions on the training scrolls
                    net, _ = train(kind, of([s for s in train_s if s != inner]),
                                   seed=zlib.crc32(f"{held}|{inner}".encode()))
                    for P in of([inner]):
                        oof[P.id] = predict(net, P)
                net, loss = train(kind, of(train_s), seed=zlib.crc32(held.encode()))
                torch.save(net.state_dict(), OUT / f"{kind}_held_{held.replace(' ', '_')}.pt")
                fold_log[held][f"{kind}_final_loss"] = loss
                for P in of([held]):
                    pred[kind][P.id], dec[kind][P.id] = predict(net, P), predict(net, P, swap=True)
                    np.savez_compressed(OUT / "preds" / f"{kind}__{P.id}.npz", p=pred[kind][P.id].astype(np.float16),
                                        decoy=dec[kind][P.id].astype(np.float16))
            for m in MODES:
                thr[f"{kind}+{m}"][held] = thresholds(of(train_s), oof, tg, m)
            log(f"{held}: {kind} done; thresholds raw {thr[kind + '+raw'][held]}, rules {thr[kind + '+rules'][held]} "
                f"({time.time() - t0:.0f} s)")
        log(f"{held}: A's purity targets {tg}")
    # ---- scoring: every item by its fold's combiner and thresholds
    rec: dict = {"views": VIEWS, "steps": STEPS, "modes": MODES, "thresholds": thr, "folds": fold_log, "items": {},
                 "pooled": {}}
    its = {it["id"]: SN.Item(it) for it in raw}
    entries = ["A"] + [f"{k}+{m}" for k in kinds for m in MODES]
    pooled = {e: None for e in entries}
    det: dict = {e: {} for e in entries}
    for it in raw:
        iid, held = it["id"], scroll_of[it["id"]]
        mine = [P for P in parts if P.item == iid]
        item = its[iid]
        rec["items"][iid] = {"scroll": held}
        px_mm2 = (it["pitch_um"] / 1000) ** 2
        detect = {}
        for k in ["A", *kinds]:                             # detection: the probability against its decoy
            tv, dv = [], []
            for P, ix in zip(mine, item.idx):
                f_, d_ = (P.a_f, P.a_r) if k == "A" else (pred[k][P.id], dec[k][P.id])
                tv.append(f_.reshape(-1)[ix])
                dv.append(d_.reshape(-1)[ix])
            tt, dd = S._pooled_rank(np.concatenate(tv), np.concatenate(dv))
            detect[k] = SN.evaluate(item, tt, dd)
        for e in entries:
            k, m = (e, None) if e == "A" else e.split("+")
            c, cd = None, 0
            for P in mine:
                if k == "A":
                    si, sn, sdec = P.a_si, P.a_sn, P.a_si_dec
                    t = A_THR
                else:
                    si, sn = tier_scores(m, P, pred[k][P.id])
                    sdec = tier_scores(m, P, dec[k][P.id])[0]
                    t = thr[e][held]
                g = (si >= t["green"]) & P.valid
                b = (si >= t["orange"]) & ~g & P.valid
                r = (sn <= t["red"]) & P.valid
                cd += int((P.valid & (sdec >= t["green"])).sum())
                c = add(c, tier_counts(P, g, b, r))
            r_, boots = detect[k]
            det[e][iid] = (r_, boots)
            rec["items"][iid][e] = {"counts": c, "shares": shares(c), "ink_found_fpr0.5": r_["tpr@fpr0.5%"],
                                    "auc": r_["auc"], "ap": r_["ap"],
                                    "decoy_cut_1pct_true_fdr": r_["q0.01"]["true_fdr"],
                                    "green_mm2": (c["green"][0] + c["green"][1]) * px_mm2,
                                    "decoy_green_mm2": cd * px_mm2}
            pooled[e] = add(pooled[e], c)
    ids = [it["id"] for it in raw]
    ma = np.mean([det["A"][i][1] for i in ids], 0)
    for e in entries:
        m = np.mean([det[e][i][1] for i in ids], 0)
        mean = float(np.mean([det[e][i][0]["tpr@fpr0.5%"] for i in ids]))
        rec["pooled"][e] = {"shares": shares(pooled[e]), "ink_found_fpr0.5": mean, "se": float(np.std(m)),
                            "minus_A": mean - float(np.mean([det["A"][i][0]["tpr@fpr0.5%"] for i in ids])),
                            "paired_se_vs_A": float(np.std(m - ma)),
                            "decoy_green_mm2": float(sum(rec["items"][i][e]["decoy_green_mm2"] for i in ids)),
                            "green_mm2": float(sum(rec["items"][i][e]["green_mm2"] for i in ids))}
    rec["seconds"] = round(time.time() - t0)
    (OUT / "ensemble.json").write_text(json.dumps(rec, indent=1, default=float))
    log(f"done in {rec['seconds']} s: {OUT / 'ensemble.json'}")


if __name__ == "__main__":
    run()
