"""finetune_on_e, steps 2-5 (ink9um_train environment; README.md here): approach E's automatic labels on the item's
training area -> approach A fine-tuned on them as ink_detection_iteration fine-tunes it -> read on the item's render ->
scored on the held-out region against A as stored (iteration 0) and E.

    labels  E (the mean of A-D's depth-0 readings of the item's own render) -> the pipeline's automatic labels on the
            training area: ink = E smoothed 0.05 mm >= 0.60 (green + orange), no ink = E <= 0.30 within +-0.27 mm in
            1-mm discs up to 3x the ink (loosened by 0.02 when short), both only where the whole +-0.27 mm square is
            training area; compiled by ink_iter.labels.compile_labels, ink share capped at 25 % (least certain first)
    train   ink_iter's fine-tune job (ink9um_job.py, the official trainer) from A_ckpt_035000.pth, the config's
            recipe (SGD 1e-4, warm-up 30, batch 16, EMA 0.99, spatial_only), held-out region + gap blanked
    infer   the fine-tuned A on the item's render, A's views (plain + 180 deg), forward and depth-reversed
    score   on the held-out region's labelled pixels: ink found at FPR 0.5 % (paired bootstrap against A as stored),
            AUC / AP, decoy-cut true FDR, and A's label rules (0.75 / 0.60 / 0.28) correct / wrong / covers

    matched the same on equal terms: how much ink the green rule covers at a given purity (and red of the no ink),
            each reading at its own threshold for that purity
    figure  the held-out part: CT surface | labelled ink | A as stored | A fine-tuned | E (held_out_compare.png)

    python run.py <step> <item id> <root>         step: labels | train | infer | score | matched | figure
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from ink9um_train import depth_score as DSC
from ink9um_train import depth_search as DS
from ink9um_train import select_model as S
from ink9um_train import sentinel as SN

ITER = Path(__file__).resolve().parents[4] / "ink_detection_iteration"
sys.path.insert(0, str(ITER / "src"))
from ink_iter import ink9um_finetune as FT          # noqa: E402  cap_ink_share, supervision_values
from ink_iter import labels as L                    # noqa: E402

APPS = ("A", "B", "C", "D")
E = {"smooth_mm": 0.05, "green": 0.70, "orange": 0.60, "red": 0.30, "radius_mm": 0.27}   # config references E
A_THR = DS.APPROACHES["A"]["thr"]
SAMPLE = {"test_region_pherc1667-w029": "PHerc1667", "test_region_pherc0139-w016": "PHerc0139",
          "test_region_pherc0814-46527": "PHerc0814", "test_block_pherc0139-w016-c936": "PHerc0139",
          "test_frag6": "Fragment6"}


def log(msg: str) -> None:
    print(f"[finetune_on_e {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cfg() -> dict:
    import yaml

    return yaml.safe_load((ITER / "config" / "iteration.yaml").read_text(encoding="utf-8"))


def e_prob(item: str, rev: bool = False) -> np.ndarray:
    """E: the mean of A-D's probabilities (each the mean of its views) on the item's own render."""
    return np.mean([DSC.prob(item, DS.OFFICIAL, a, rev) for a in APPS], 0)


def rules(prob: np.ndarray, own: np.ndarray, pitch: float, red: float) -> tuple[np.ndarray, np.ndarray]:
    """approaches.smoothed_a and certain_no_ink over `own` (rules_min_surface 0.5)."""
    sig = E["smooth_mm"] * 1000 / pitch
    num = ndimage.gaussian_filter(np.where(own, prob, 0).astype(np.float32), sig)
    den = ndimage.gaussian_filter(own.astype(np.float32), sig)
    sm = np.where(own, num / np.maximum(den, 1e-6), 0)
    size = 2 * int(round(E["radius_mm"] * 1000 / pitch)) + 1
    mx = ndimage.maximum_filter(np.where(own, prob, 0), size=size)
    on = ndimage.uniform_filter(own.astype(np.float32), size=size)
    return sm, (mx <= red) & own & (on >= 0.5)


def official_labels(item: str, shape) -> tuple[np.ndarray, np.ndarray] | None:
    """The segment's official ink / supervision on the item's canvas (aligned regions only; A trained on them outside
    the region's 2 mm gap)."""
    rec = json.loads((DS.depth_dir(item, DS.OFFICIAL) / "render.json").read_text())
    src = json.loads((Path(rec["official"]) / "render.json").read_text())
    d = Path(src.get("item", ""))
    case = d.name
    if not (d / f"{case}_supervision_mask.zarr").exists():
        return None
    y0, y1, x0, x1 = src["box_yx"]
    ink = S._centre(d / f"{case}_inklabels.zarr")[y0:y1, x0:x1] > 0
    sup = S._centre(d / f"{case}_supervision_mask.zarr")[y0:y1, x0:x1] > 0
    assert ink.shape == tuple(shape), (ink.shape, shape)
    return ink & sup, sup


def labels(item: str, root: Path) -> dict:
    o = root / item
    sp = np.load(o / "split.npz")
    held, gap, train, valid = sp["held"], sp["gap"], sp["train"], sp["valid"]
    pitch = json.loads((o / "split.json").read_text())["pitch_um"]
    c = cfg()
    cl = c["labels"]
    size = 2 * int(round(float(cl["auto_edge_margin_mm"]) * 1000 / pitch)) + 1
    own = valid & train
    core = ndimage.uniform_filter(own.astype(np.float32), size=size, mode="constant") > 1 - 1e-4
    p = e_prob(item)
    blank = (held | gap) & valid
    rec = {"item": item, "auto_ink": f"E smoothed {E['smooth_mm']} mm >= {E['orange']} (green + orange)",
           "ink_share_cap": c["ink9um"]["finetune_max_ink_share"]}
    for loosen in (0.0, 0.02):
        sm, red = rules(p, own, pitch, E["red"] + loosen)
        ink = (sm >= E["orange"]) & own
        both = ink & red
        auto, pool = ink & ~both & core, red & ~both & core
        lab, sup, st = L.compile_labels(L.Marks.empty(valid.shape), valid, blank, pitch, cl, auto, pool, seed=0)
        if st["no_ink_mm2"] >= cl["no_ink_ratio"] * st["ink_mm2"] - 1e-6:
            break
    rec.update({"no_ink_loosen": loosen, "no_ink_rule": f"E <= {E['red'] + loosen:.2f} within +-{E['radius_mm']} mm",
                "compiled": st})
    cert = np.where(auto, sm - E["orange"], 0).astype(np.float32)
    sup2, dropped = FT.cap_ink_share(lab, sup, float(c["ink9um"]["finetune_max_ink_share"]), seed=0, priority=cert)
    px = (pitch / 1000) ** 2
    lab_ink, lab_no = (lab > 0) & sup2, (lab == 0) & sup2
    rec["trained"] = {"ink_mm2": round(float(lab_ink.sum()) * px, 2), "no_ink_mm2": round(float(lab_no.sum()) * px, 2),
                      "ink_share": round(float(lab_ink.sum()) / max(1, int(sup2.sum())), 3),
                      "ink_px_left_out": dropped,
                      "green_mm2": round(float((lab_ink & (sm >= E["green"])).sum()) * px, 2)}
    off = official_labels(item, valid.shape)
    if off is not None:                       # the automatic labels against the official ones, where those exist
        oink, osup = off
        q = {}
        for name, m, truth in (("ink", lab_ink, oink), ("no_ink", lab_no, osup & ~oink)):
            on = m & osup
            q[name] = {"on_official_mm2": round(float(on.sum()) * px, 2),
                       "correct_pct": round(100 * float((on & truth).sum()) / max(1, int(on.sum())), 1),
                       "covers_pct_of_official": round(100 * float((m & truth & train).sum())
                                                       / max(1, int((truth & train).sum())), 1)}
        q["official_ink_in_train_mm2"] = round(float((oink & train).sum()) * px, 2)
        q["official_no_ink_in_train_mm2"] = round(float((osup & ~oink & train).sum()) * px, 2)
        rec["vs_official_labels"] = q
    d = o / "labels"
    d.mkdir(parents=True, exist_ok=True)
    Image.fromarray(lab_ink.astype(np.uint8) * 255).save(d / "ink.png")
    Image.fromarray(FT.supervision_values(sup2, np.zeros_like(sup2), float(c["ink9um"]["finetune_drawn_weight"]))).save(
        d / "supervision.png")
    view = np.zeros(valid.shape + (3,), np.uint8)
    view[valid] = 60
    view[blank] = (0, 0, 90)
    view[lab_no] = (220, 40, 40)
    view[lab_ink] = (40, 220, 40)
    Image.fromarray(view).resize((valid.shape[1] // 4, valid.shape[0] // 4), Image.NEAREST).save(d / "labels_view.png")
    (o / "labels.json").write_text(json.dumps(rec, indent=1))
    log(json.dumps(rec))
    return rec


def train(item: str, root: Path, steps: int = 400) -> None:
    o = root / item
    c = cfg()["ink9um"]
    rd = DS.depth_dir(item, DS.OFFICIAL)
    out = o / "ft"
    out.mkdir(parents=True, exist_ok=True)
    job = {"out_dir": str(out),
           "recipe": str(ITER / "villa/vesuvius/src/vesuvius/ink_detection/configs/aligned21_hybrid_3d2d.json"),
           "init_checkpoint": os.path.join(os.environ.get("INK_MODELS", "/workspace/models"), c["model"], c["checkpoint"]),
           "steps": steps, "learning_rate": c["finetune_learning_rate"], "warmup_steps": c["finetune_warmup_steps"],
           "batch_size": c["finetune_batch_size"], "ema_decay": c["finetune_ema_decay"],
           "augmentation": c["finetune_augmentation"], "sample": SAMPLE[item], "workers": c["finetune_workers"],
           "supervision_weight_unit": FT.SUPERVISION_UNIT, "seed": 42,
           "surfaces": [{"name": item.replace("test_", ""), "render": str(rd / "surface.zarr"),
                         "surface_layer": json.loads((rd / "render.json").read_text())["surface_layer"],
                         "ink_png": str(o / "labels/ink.png"), "supervision_png": str(o / "labels/supervision.png"),
                         "blank_png": str(o / "blank.png")}]}
    (out / "job.json").write_text(json.dumps(job, indent=1))
    t0 = time.time()
    with open(out / "train.log", "w") as fh:
        r = subprocess.run([str(ITER / ".venv-official/bin/python"), str(ITER / "src/ink_iter/ink9um_job.py"),
                            str(out / "job.json")], stdout=fh, stderr=subprocess.STDOUT)
    log(f"train exit {r.returncode} in {time.time() - t0:.0f} s")


def infer(item: str, root: Path, steps: int = 400) -> None:
    o = root / item
    rd = DS.depth_dir(item, DS.OFFICIAL)
    ck = o / "ft" / "run" / f"ckpt_{steps:06d}.pth"
    job = {"models": [{"id": "A_ft", "path": str(ck), "views": DS.APPROACHES["A"]["views"], "directions": ["f", "r"],
                       "stored": False}],
           "renders": [{"id": item, "dir": str(rd), "out": str(o / "maps"),
                        "surface_layer": json.loads((rd / "render.json").read_text())["surface_layer"]}],
           "batch_size": 64, "compress": 1}
    (o / "infer_job.json").write_text(json.dumps(job, indent=1))
    t0 = time.time()
    r = subprocess.run([str(ITER / ".venv-official/bin/python"), str(ITER / "src/ink_iter/ink9um_infer.py"),
                        str(o / "infer_job.json")])
    log(f"infer exit {r.returncode} in {time.time() - t0:.0f} s")


def tiers(prob: np.ndarray, valid: np.ndarray, pitch: float, thr: dict, ink: np.ndarray, scored: np.ndarray) -> dict:
    """A label rule's marks on the held-out labelled pixels: green / orange band / red, correct %, covers %, and
    the wrong ink marks beyond the stroke's 0.1 mm fringe."""
    sig = E["smooth_mm"] * 1000 / pitch
    num = ndimage.gaussian_filter(np.where(valid, prob, 0).astype(np.float32), sig)
    den = ndimage.gaussian_filter(valid.astype(np.float32), sig)
    sm = np.where(valid, num / np.maximum(den, 1e-6), 0)
    size = 2 * int(round(E["radius_mm"] * 1000 / pitch)) + 1
    mx = ndimage.maximum_filter(np.where(valid, prob, 0), size=size)
    on = ndimage.uniform_filter(valid.astype(np.float32), size=size)
    g = (sm >= thr["green"]) & valid
    ob = (sm >= thr["orange"]) & ~g & valid
    r = (mx <= thr["red"]) & valid & (on >= 0.5)
    y, n = ink & scored, ~ink & scored
    d_ink = ndimage.distance_transform_edt(~ink) * pitch / 1000
    px = (pitch / 1000) ** 2
    out = {}
    for name, m, truth, total in (("green", g, y, y), ("orange_band", ob, y, y), ("red", r, n, n)):
        ms = m & scored
        out[name] = {"marked_mm2": round(float(ms.sum()) * px, 3),
                     "correct_pct": round(100 * float((ms & truth).sum()) / max(1, int(ms.sum())), 1),
                     "covers_pct": round(100 * float((ms & truth).sum()) / max(1, int(total.sum())), 1)}
        if name != "red":
            out[name]["wrong_beyond_fringe_mm2"] = round(float((ms & ~truth & (d_ink > 0.1)).sum()) * px, 3)
    return out


def score(item: str, root: Path) -> dict:
    o = root / item
    it = next(i for i in DS.items() if i["id"] == item)
    held = np.load(o / "split.npz")["held"]
    part = {**it["parts"][0]}
    part["scored"], part["ink"] = part["scored"] & held, part["ink"] & held        # the held-out pixels only
    it = {**it, "parts": [part]}
    item_s = SN.Item(it)
    ix = item_s.idx[0]
    pitch = it["pitch_um"]
    with np.load(o / "maps" / "A_ft.npz") as z:
        ft = [np.mean([z[v + s].astype(np.float32) for v in DS.APPROACHES["A"]["views"]], 0) for s in ("", "|r")]
    maps = {"A (iteration 0)": (DSC.prob(item, DS.OFFICIAL, "A", False), DSC.prob(item, DS.OFFICIAL, "A", True)),
            "E (iteration 0)": (e_prob(item), e_prob(item, True)),
            "A fine-tuned on E's labels": tuple(m.astype(np.float16).astype(np.float32) for m in ft)}
    rec = {"item": item, "held_out_ink_mm2": round(float(part["ink"].sum()) * (pitch / 1000) ** 2, 2),
           "held_out_mm2": round(float(part["scored"].sum()) * (pitch / 1000) ** 2, 2), "readings": {}}
    boots = {}
    for name, (pf, pr) in maps.items():
        t, d = S._pooled_rank(pf.reshape(-1)[ix], pr.reshape(-1)[ix])
        r, boots[name] = SN.evaluate(item_s, t, d)
        thr = A_THR if name.startswith("A") else {"green": E["green"], "orange": E["orange"], "red": E["red"]}
        rec["readings"][name] = {"ink_found_fpr0.5": r["tpr@fpr0.5%"], "se": r["se"], "auc": r["auc"], "ap": r["ap"],
                                 "decoy_cut_1pct": r["q0.01"],
                                 "rules": tiers(pf, part["valid"], pitch, thr, part["ink"], part["scored"]),
                                 "rules_at": thr}
    a0, aft = boots["A (iteration 0)"], boots["A fine-tuned on E's labels"]
    rec["fine_tuned_minus_iteration0"] = {
        "ink_found": round(rec["readings"]["A fine-tuned on E's labels"]["ink_found_fpr0.5"]
                           - rec["readings"]["A (iteration 0)"]["ink_found_fpr0.5"], 4),
        "paired_se": round(float(np.std(aft - a0)), 4)}
    (o / "score.json").write_text(json.dumps(rec, indent=1))
    log(json.dumps(rec))
    return rec


def matched(item: str, root: Path) -> dict:
    """Like for like (the fine-tune moves the probability scale, so fixed thresholds compare different operating
    points): on the held-out labelled pixels, how much of the ink the green rule covers at a given purity, and of the
    no ink the red rule, each reading's threshold set to reach that purity (the loosest that does)."""
    o = root / item
    sp = np.load(o / "split.npz")
    held, valid, ink = sp["held"], sp["valid"], sp["ink"]
    pitch = json.loads((o / "split.json").read_text())["pitch_um"]
    with np.load(o / "maps" / "A_ft.npz") as z:
        ft = np.mean([z[w].astype(np.float32) for w in DS.APPROACHES["A"]["views"]], 0)
    maps = {"A (iteration 0)": DSC.prob(item, DS.OFFICIAL, "A", False), "E (iteration 0)": e_prob(item),
            "A fine-tuned on E's labels": ft.astype(np.float16).astype(np.float32)}
    y, n = ink & held, ~ink & held
    sig = E["smooth_mm"] * 1000 / pitch
    size = 2 * int(round(E["radius_mm"] * 1000 / pitch)) + 1
    on = ndimage.uniform_filter(valid.astype(np.float32), size=size) >= 0.5
    rec = {"green_purity": [0.975, 0.95, 0.90], "red_purity": [0.999, 0.995], "readings": {}}
    for name, p in maps.items():
        num = ndimage.gaussian_filter(np.where(valid, p, 0).astype(np.float32), sig)
        sm = np.where(valid, num / np.maximum(ndimage.gaussian_filter(valid.astype(np.float32), sig), 1e-6), 0)
        mx = np.where(on, ndimage.maximum_filter(np.where(valid, p, 0), size=size), 1.0)
        out = {}
        s, t = sm[held], y[held]                         # green: smoothed >= g, the loosest g at the purity
        order = np.argsort(-s, kind="stable")
        tp = np.cumsum(t[order])
        prec = tp / np.arange(1, len(order) + 1)
        for q in rec["green_purity"]:
            ok = np.flatnonzero(prec >= q)
            k = int(ok.max()) if ok.size else -1
            out[f"green_covers_at_{q:g}"] = round(100 * float(tp[k]) / max(1, int(t.sum())), 1) if k >= 0 else 0.0
            out[f"green_threshold_at_{q:g}"] = round(float(s[order][k]), 3) if k >= 0 else None
        s, t = mx[held], n[held]                         # red: maximum within +-0.27 mm <= r
        order = np.argsort(s, kind="stable")
        tp = np.cumsum(t[order])
        prec = tp / np.arange(1, len(order) + 1)
        for q in rec["red_purity"]:
            ok = np.flatnonzero(prec >= q)
            k = int(ok.max()) if ok.size else -1
            out[f"red_covers_at_{q:g}"] = round(100 * float(tp[k]) / max(1, int(t.sum())), 1) if k >= 0 else 0.0
        out["forward_mean_on_held"] = round(float(p[held].mean()), 3)
        rec["readings"][name] = out
    (o / "matched.json").write_text(json.dumps(rec, indent=1))
    log(json.dumps(rec))
    return rec


def figure(item: str, root: Path, scale: int = 2) -> None:
    """The held-out part side by side (1/scale): CT surface | labelled ink | A as stored | A fine-tuned | E, each map
    its probability 0-1 as black-white, held-out rows only."""
    import zarr
    from PIL import ImageDraw

    o = root / item
    sp = np.load(o / "split.npz")
    held, valid, ink = sp["held"], sp["valid"], sp["ink"]
    ys = np.flatnonzero(held.any(1))
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    rd = DS.depth_dir(item, DS.OFFICIAL)
    k = json.loads((rd / "render.json").read_text())["surface_layer"]
    ct = np.asarray(zarr.open_array(str(rd / "surface.zarr"), mode="r")[k - 1:k + 2, y0:y1]).astype(np.float32).mean(0)
    v = valid[y0:y1]
    lo, hi = np.percentile(ct[v], [1, 99])
    with np.load(o / "maps" / "A_ft.npz") as z:
        ft = np.mean([z[w].astype(np.float32) for w in DS.APPROACHES["A"]["views"]], 0)
    panels = [("CT surface", np.clip((ct - lo) / (hi - lo), 0, 1)), ("labelled ink", ink[y0:y1].astype(np.float32)),
              ("A as stored", DSC.prob(item, DS.OFFICIAL, "A", False)[y0:y1]), ("A fine-tuned on E", ft[y0:y1]),
              ("E", e_prob(item)[y0:y1])]
    ims = []
    for title, a in panels:
        im = Image.fromarray((np.where(v, a, 0) * 255).astype(np.uint8))
        im = im.resize((im.width // scale, im.height // scale), Image.BOX)
        ImageDraw.Draw(im).text((8, 8), title, fill=255)
        ims.append(im)
    gap = 12
    canvas = Image.new("L", (sum(i.width for i in ims) + gap * (len(ims) - 1), ims[0].height), 128)
    x = 0
    for im in ims:
        canvas.paste(im, (x, 0))
        x += im.width + gap
    canvas.save(o / "held_out_compare.png")
    log(f"figure {o / 'held_out_compare.png'}")


if __name__ == "__main__":
    step, item, root = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    {"labels": labels, "train": train, "infer": infer, "score": score, "matched": matched,
     "figure": figure}[step](item, root)
