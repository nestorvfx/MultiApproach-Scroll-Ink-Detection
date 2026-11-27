"""approach_g: the best combination of the approaches for the most letters with the fewest wrong marks (2026-11-13: "D and D1 are the same architecture ... averages of them ... ensembles ... should we include D1 in E, or
create approach G ... the most amount of letters with the least amount of incorrectly detected stuff").

On the eight held-out sentinel items (../tta20's parts and pixels; forward reading; the 1 mm block bootstrap, draws
fixed per item, so every difference is paired):

    members   A, B, C, D as stored (their recorded 20-view maps, ../tta20) and D1 (the 20k + 25k weight average,
              ../d1_eval), each read with its production views ("A" ...) or the mean of the 20 views ("A20" ...);
              D1's production reading is its 20-view mean ("D1"); and D (x) D1 weight averages (one network: D's
              5k + 20k + 25k average and D1's 20k + 25k average mixed with D1 weights 0.25 / 0.5 / 0.75; "S25" ...,
              read with D's views and with the 20)
    readings  every member alone and every equal-weight mean of 2-5 members' probabilities (as E is made), from the
              pool {A, B, C, D, D1, S50} with production readings and with 20-view readings; E (= A, B, C, D) and
              E + D1 always scored
    rule      the best 8-item mean of ink found at FPR 0.5 %; the cheapest (inference passes) within one paired SE of
              it; the whole selection repeated leaving each scroll out (held-out estimate)
    labels    for the leaders: thresholds by C's rule against A's recorded production purity (green / orange real
              errors, red wrong share, per group; ../d1_eval choose_thresholds), the green found at that purity; and
              F-style agreement (green where >= k members mark green at their own thresholds, red where >= k mark red
              and none green), for {A, B, C, D, E} (the delivery's F) and with D1 added

    python approach_g.py infer d1 | infer soups | check_d | score | soups (the averages alone)
Output: $DS_ROOT/approach_g/ (maps/, g.json, gsoups.json).
"""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tta20"))
sys.path.insert(0, str(HERE.parent / "d1_eval"))

TTA20 = ["base", "rot90", "rot180", "rot270", "flipx", "flipy", "transpose", "transverse", "xy0.8", "xy0.9", "xy1.15",
         "xy1.3", "rs1.25_0.8", "rs0.85_1", "rs1.15_1", "dz-2", "dz-1", "dz1", "dz2", "blur0.8"]
PROD_VIEWS = {"A": ["base", "rot180"], "B": ["base", "rot180"], "C": ["rot180", "flipy"],
              "D": ["base", "rs1.25_0.8", "rot180"], "D1": TTA20}
OWN_THR = {"A": (0.75, 0.6, 0.28), "B": (0.743, 0.6, 0.307), "C": (0.765, 0.665, 0.27), "D": (0.75, 0.615, 0.26),
           "D1": (0.785, 0.625, 0.245), "E": (0.70, 0.60, 0.30)}
SOUP_W = {"S25": 0.25, "S50": 0.5, "S75": 0.75}              # D1's weight in the D (x) D1 average
D1_ID = "d1_avg_20k-25k"
MARGIN_SE = 1.0
SHORTLIST = 16


def log(m: str) -> None:
    print(f"[approach_g {time.strftime('%H:%M:%S')}] {m}", flush=True)


def root() -> Path:
    from ink9um_train import depth_search as DS

    return DS.ROOT


def out() -> Path:
    return root() / "approach_g"


def map_file(member: str, pid: str) -> Path:
    """Where a member's 20-view maps of a part are."""
    if member in "ABCD":
        return root() / "tta20" / member / "maps" / pid / f"{member}.npz"
    if member == "D1":
        return root() / "d1_eval" / "maps" / pid / f"{D1_ID}.npz"
    return out() / "maps" / pid / f"{member}.npz"


def reading_views(name: str) -> tuple[str, list[str]]:
    """"A" -> (A, its production views); "A20" -> (A, the 20); "S50" -> (S50, D's views); "S5020" -> (S50, 20)."""
    if name.endswith("20") and name not in ("S20",):
        base = name[:-2]
        return base, TTA20
    if name.startswith("S"):
        return name, PROD_VIEWS["D"]
    return name, PROD_VIEWS[name]


def cost(name: str) -> int:
    return len(reading_views(name)[1])


# ------------------------------------------------------------------------------------------------- inference
def _renders() -> list[dict]:
    import tta20 as T

    out_ = []
    for p in T.parts():
        T._valid_png(Path(p["dir"]))
        out_.append({"id": p["id"], "dir": str(p["dir"]), "out": str(out() / "maps" / p["id"]),
                     "surface_layer": int(json.loads((Path(p["dir"]) / "render.json").read_text())["surface_layer"])})
    return out_


def _engine(specs: list[dict], renders: list[dict], tag: str) -> None:
    from ink9um_train import depth_search as DS

    jf = out() / "jobs" / f"{tag}.json"
    jf.parent.mkdir(parents=True, exist_ok=True)
    jf.write_text(json.dumps({"models": specs, "renders": renders, "batch_size": int(os.environ.get("BATCH", "32")),
                              "compress": 1}, indent=1))
    t0 = time.time()
    subprocess.run([str(DS.INFER_PY), str(DS.INFER), str(jf)], check=True)
    log(f"infer {tag}: {len(specs)} models in {time.time() - t0:.0f} s")


def infer(which: str) -> None:
    ws = Path(os.environ.get("WORKSPACE", "/workspace"))
    d1 = {"id": D1_ID, "paths": [str(ws / "d1/ckpt_020000.pth"), str(ws / "d1/ckpt_025000.pth")],
          "soup": str(ws / "d1/soups" / f"{D1_ID}.pth")}
    if which == "d1":                      # D1's 20 views into d1_eval's maps folder (where map_file looks)
        rs = [{**r, "out": str(root() / "d1_eval" / "maps" / r["id"])} for r in _renders()]
        _engine([{**d1, "views": TTA20, "directions": ["f"], "stored": True, "arch": "r3d50"}], rs, "d1")
        return
    if which == "soups":
        import importlib.util

        it = Path(os.environ.get("ITER", str(HERE.parents[3] / "ink_detection_iteration")))
        spec = importlib.util.spec_from_file_location("ink9um_infer", it / "src" / "ink_iter" / "ink9um_infer.py")
        dD = ws / "dD" / "D_greedy_5k-20k-25k.pth"
        d1s = Path(d1["soup"])
        specs = [{"id": k, "paths": [str(dD), str(d1s)], "weights": [1 - w, w],
                  "soup": str(out() / "soups" / f"{k}.pth"), "views": TTA20, "directions": ["f"], "stored": True,
                  "arch": "r3d50"} for k, w in SOUP_W.items()
                 if k in os.environ.get("SOUPS", ",".join(SOUP_W)).split(",")]
        _engine(specs, _renders(), "soups_" + "_".join(s["id"] for s in specs))
        return
    if which == "check_d":                 # the rebuilt D average against D's recorded maps (one small part)
        rs = [r for r in _renders() if r["id"].startswith("test_region_pherc0814")]
        rs = [{**r, "out": str(out() / "check_d" / r["id"])} for r in rs]
        _engine([{"id": "D", "path": str(ws / "dD" / "D_greedy_5k-20k-25k.pth"), "views": ["base", "rot180"],
                  "directions": ["f"], "stored": True, "arch": "r3d50"}], rs, "check_d")
        for r in rs:
            with np.load(Path(r["out"]) / "D.npz") as a, np.load(map_file("D", r["id"])) as b:
                for v in ("base", "rot180"):
                    x, y = a[v].astype(np.float32), b[v].astype(np.float32)
                    log(f"check D {r['id']} {v}: max |rebuilt - recorded| {np.abs(x - y).max():.4f}, "
                        f"mean {np.abs(x - y).mean():.6f}")
        return
    raise SystemExit(which)


# ------------------------------------------------------------------------------------------------- scoring
class G:
    """The items (box crops), their sampled pixels, and every reading's map per part (float16, built once)."""

    def __init__(self, readings: list[str]):
        from ink9um_train import depth_score as DSC
        from ink9um_train import depth_search as DS
        from ink9um_train import sentinel as SN

        self.its = DSC.box_items(DS.items())
        self.items = {it["id"]: SN.Item({"id": it["id"], "parts": it["parts"]}) for it in self.its}
        self.ids = [it["id"] for it in self.its]
        self.pitch = {it["id"]: it["pitch_um"] for it in self.its}
        self.maps: dict = {}                       # (reading, part id) -> float16 map (box crop)
        self.vec: dict = {}                        # (reading, item id) -> float16 sampled vector
        members = sorted({reading_views(r)[0] for r in readings})
        for it in self.its:
            for p, ix in zip(it["parts"], self.items[it["id"]].idx):
                y0, y1, x0, x1 = p["box"]
                for m in members:
                    with np.load(map_file(m, p["id"])) as z:
                        for r in readings:
                            mm, views = reading_views(r)
                            if mm != m:
                                continue
                            a = np.mean([z[v][y0:y1, x0:x1].astype(np.float32) for v in views], 0)
                            self.maps[(r, p["id"])] = a.astype(np.float16)
                for r in readings:
                    self.vec.setdefault((r, it["id"]), []).append(self.maps[(r, p["id"])].astype(np.float32).reshape(-1)[ix])
            for r in readings:
                self.vec[(r, it["id"])] = np.concatenate(self.vec[(r, it["id"])]).astype(np.float16)
            log(f"loaded {it['id']}")

    def combo(self, members: tuple[str, ...], iid: str) -> np.ndarray:
        return np.mean([self.vec[(m, iid)].astype(np.float32) for m in members], 0)

    def combo_map(self, members: tuple[str, ...], pid: str) -> np.ndarray:
        return np.mean([self.maps[(m, pid)].astype(np.float32) for m in members], 0)

    def screen(self, members: tuple[str, ...], ids: list[str]) -> float:
        from ink9um_train.readings import _tpr

        v = []
        for i in ids:
            it, t = self.items[i], self.combo(members, i)
            v.append(_tpr(t[it.scored], it.ink[it.scored]))
        return float(np.mean(v))


def _key(members: tuple[str, ...]) -> str:
    return " + ".join(members)


def _evaluate(g: G, tab, members: tuple[str, ...]) -> None:
    from ink9um_train import sentinel as SN

    k = _key(members)
    if k in tab.res and all(i in tab.res[k] for i in g.ids):
        return
    tab.res.setdefault(k, {})
    tab.boots.setdefault(k, {})
    for i in g.ids:
        t = g.combo(members, i)
        r, b = SN.evaluate(g.items[i], t, np.zeros_like(t))
        tab.res[k][i] = {kk: r[kk] for kk in ("tpr@fpr0.5%", "auc", "ap")} | {"halo": r["halo"]["fpr_near"]}
        tab.boots[k][i] = b


def candidates() -> dict[str, tuple[str, ...]]:
    out_: dict[str, tuple[str, ...]] = {}
    soups = not os.environ.get("NO_SOUPS")            # NO_SOUPS=1: A-D and D1 only (before the averages are read)
    pools = (["A", "B", "C", "D", "D1", "S50"], ["A20", "B20", "C20", "D20", "D1", "S5020"])
    for pool in (pools if soups else tuple([m for m in p if not m.startswith("S")] for p in pools)):
        for n in range(1, 6):
            for c in itertools.combinations(pool, n):
                if "S50" in " ".join(c) and ("D" in c or "D20" in c or "D1" in c):
                    continue                     # the average replaces D and D1, it does not join them
                out_[_key(c)] = c
    for s in (SOUP_W if soups else ()):
        out_[s] = (s,)
        out_[s + "20"] = (s + "20",)
    return out_


def _select(g: G, tab, cands: dict, ids: list[str]) -> dict:
    from d1_eval import pick_reading

    screen = {k: g.screen(c, ids) for k, c in cands.items()}
    must = ["A + B + C + D", "A + B + C + D + D1", "D1", "D", "C"]
    short = list(dict.fromkeys([m for m in must if m in cands] +
                               sorted(screen, key=screen.get, reverse=True)[:SHORTLIST]))
    for k in short:
        _evaluate(g, tab, cands[k])
    means = {k: tab.mean(k, ids)[0] for k in short}
    best = max(means, key=means.get)
    paired = {k: (lambda d: (d["diff"], d["se"]))(tab.diff(best, k, ids)) for k in short}
    pick, tied = pick_reading(means, paired, {k: sum(cost(m) for m in cands[k]) for k in short})
    return {"screen": screen, "shortlist": short, "means": means, "best": best, "tied": tied, "pick": pick}


def _labels(g: G, members: tuple[str, ...]) -> dict:
    """C's rule against A's recorded purity on the combination's probability, and its tables."""
    import tta20 as T
    from d1_eval import choose_thresholds, full_thresholds, recorded_reference
    from scipy import ndimage

    from ink9um_train import approach_d as AD
    from ink9um_train import depth_score as DSC

    sw = {}
    for it in g.its:
        for p in it["parts"]:
            sw[it["id"]] = DSC._add(sw.get(it["id"]), DSC._label_counts(g.combo_map(members, p["id"]), p))
    groups = {k: AD.GROUPS[k] for k in ("six ESRF items", "Paris 4 w02")}
    ref = recorded_reference("A")
    own = choose_thresholds(sw, g.pitch, groups, ref, AD.GRID)
    loso = {}
    for held, hid in AD.SCROLLS.items():
        gs = {k: [i for i in v if i not in hid] for k, v in groups.items()}
        gs = {k: v for k, v in gs.items() if v}
        loso[held] = choose_thresholds(sw, g.pitch, gs, {k: ref[k] for k in gs}, AD.GRID)
    thr = full_thresholds(own)
    acc = {}
    for it in g.its:
        a = None
        for p in it["parts"]:
            m = g.combo_map(members, p["id"])
            _, _, gr, o, rd = T._tiers(m, p, thr)
            ink, sc = p["ink"], p["scored"]
            d_ink = (ndimage.distance_transform_edt(~ink) * p["pitch_um"] / 1000)[sc]
            d_no = (ndimage.distance_transform_edt(ink) * p["pitch_um"] / 1000)[sc]
            a = DSC._add(a, T._count(gr[sc], o[sc], rd[sc], ink[sc], d_ink, d_no))
        acc[it["id"]] = a
    # held out: each scroll's items labelled at the thresholds chosen without them; counts pooled over the folds (mm^2)
    tot = {"g_right": 0.0, "g_wrong": 0.0, "g_far": 0.0, "ink": 0.0, "r_right": 0.0, "r_wrong": 0.0, "noink": 0.0}
    for held, hid in AD.SCROLLS.items():
        t = full_thresholds(loso[held])
        kg = int(np.argmin(np.abs(AD.GRID["ink"] - t["green"])))
        kr = int(np.argmin(np.abs(AD.GRID["noink"] - t["red"])))
        for i in hid:
            w = (g.pitch[i] / 1000) ** 2
            tot["g_right"] += sw[i]["ink"][kg, 0] * w
            tot["g_wrong"] += sw[i]["ink"][kg, 1] * w
            tot["g_far"] += sw[i]["ink"][kg, 2] * w
            tot["ink"] += sw[i]["ink_px"] * w
            tot["r_right"] += sw[i]["noink"][kr, 0] * w
            tot["r_wrong"] += sw[i]["noink"][kr, 1] * w
            tot["noink"] += sw[i]["noink_px"] * w
    gm, rm = tot["g_right"] + tot["g_wrong"], tot["r_right"] + tot["r_wrong"]
    held_out = {"green_found": tot["g_right"] / tot["ink"], "green_wrong": tot["g_wrong"] / gm if gm else None,
                "green_real_errors": tot["g_far"] / gm if gm else None, "red_found": tot["r_right"] / tot["noink"],
                "red_wrong": tot["r_wrong"] / rm if rm else None}
    return {"own_thresholds": own, "leave_one_scroll_out": loso, "held_out": held_out,
            "table": T._label_table(acc, g.its)}


def _agreement(g: G, members: list[str], own: dict) -> dict:
    """F-style: each member's own rule; green where >= k members mark green, red where >= k mark red and none green."""
    import tta20 as T
    from scipy import ndimage

    from ink9um_train import depth_score as DSC

    ks = list(range(1, len(members) + 1))
    acc = {k: {} for k in ks}
    for it in g.its:
        a = {k: None for k in ks}
        for p in it["parts"]:
            gc = np.zeros(p["scored"].shape, np.uint8)
            rc = np.zeros(p["scored"].shape, np.uint8)
            for m in members:
                gt, ot, rt = own[m]
                mp = g.combo_map(tuple(m.split("|")) if "|" in m else (m,), p["id"])
                _, _, gr, _, rd = T._tiers(mp, p, {"green": gt, "orange": ot, "red": rt})
                gc += gr
                rc += rd
            ink, sc = p["ink"], p["scored"]
            d_ink = (ndimage.distance_transform_edt(~ink) * p["pitch_um"] / 1000)[sc]
            d_no = (ndimage.distance_transform_edt(ink) * p["pitch_um"] / 1000)[sc]
            for k in ks:
                gr, rd = gc >= k, (rc >= k) & (gc == 0)
                a[k] = DSC._add(a[k], T._count(gr[sc], np.zeros_like(gr[sc]), rd[sc], ink[sc], d_ink, d_no))
        for k in ks:
            acc[k][it["id"]] = a[k]
    return {f"F>={k} of {len(members)}": T._label_table(acc[k], g.its)["all 8 items"] for k in ks}


def score() -> Path:
    from ink9um_train import approach_d as AD
    from ink9um_train import sentinel as SN

    cands = candidates()
    readings = sorted({m for c in cands.values() for m in c})
    g = G(readings)
    tab = SN.Table(list(g.items.values()))
    sel = _select(g, tab, cands, g.ids)
    log(f"pick {sel['pick']} ({sel['means'][sel['pick']]:.4f}); best {sel['best']} ({sel['means'][sel['best']]:.4f})")
    held = {}
    for scroll, hid in AD.SCROLLS.items():
        train = [i for i in g.ids if i not in hid]
        s = _select(g, tab, cands, train)
        held[scroll] = {"pick": s["pick"], "n": len(hid),
                        "held_out": {k: float(np.mean([tab.res[k][i]["tpr@fpr0.5%"] for i in hid]))
                                     for k in dict.fromkeys([s["pick"], "A + B + C + D", "A + B + C + D + D1", "D1",
                                                             "D", "C"]) if k in tab.res}}
        log(f"held out {scroll}: pick {s['pick']}")
    n = sum(h["n"] for h in held.values())
    by_item = {"selection": sum(h["held_out"][h["pick"]] * h["n"] for h in held.values()) / n}
    for k in ("A + B + C + D", "A + B + C + D + D1", "D1", "D", "C"):
        by_item[k] = sum(h["held_out"][k] * h["n"] for h in held.values()) / n
    fixed = ["D", "D1", "A + B + C + D", "A + B + C + D + D1", "C + D + D1", "C20 + D20 + D1", "A20 + C20 + D20 + D1",
             "A20 + D20", "S50", "S5020", "A + B + C + S50", "C + S50", "C20 + S5020", "A20 + C20 + S5020"]
    for k in fixed:                                   # always scored, with labels: the candidates worth comparing
        if k in cands:
            _evaluate(g, tab, cands[k])
    rows = {k: {"members": list(cands[k]) if k in cands else k.split(" + "), "passes": sum(cost(m) for m in k.split(" + ")),
                "mean": round(tab.mean(k, g.ids)[0], 4), "se": round(float(np.std(tab.mean(k, g.ids)[1])), 4),
                "vs_pick": tab.diff(k, sel["pick"], g.ids),
                "auc": round(float(np.mean([tab.res[k][i]["auc"] for i in g.ids])), 4),
                "ap": round(float(np.mean([tab.res[k][i]["ap"] for i in g.ids])), 4),
                "false_ink_by_strokes": round(float(np.mean([tab.res[k][i]["halo"] for i in g.ids])), 5),
                "per_item": {i: round(tab.res[k][i]["tpr@fpr0.5%"], 4) for i in g.ids}} for k in tab.res}
    leaders = list(dict.fromkeys([sel["pick"], sel["best"]] + [k for k in fixed if k in rows] +
                                 sorted(rows, key=lambda k: -rows[k]["mean"])[:4]))
    labels = {}
    for k in leaders:
        labels[k] = _labels(g, tuple(k.split(" + ")))
        log(f"labels {k}: {labels[k]['own_thresholds']}")
    # F-style agreement: the delivery's F (A-E at their own thresholds) and with D1 added
    for k in ("A + B + C + D",):
        g.maps.update({("E", p["id"]): g.combo_map(tuple(k.split(" + ")), p["id"]).astype(np.float16)
                       for it in g.its for p in it["parts"]})
    agree = {"F of A, B, C, D, E (the delivery's)": _agreement(g, ["A", "B", "C", "D", "E"], OWN_THR),
             "F of A, B, C, D, E, D1": _agreement(g, ["A", "B", "C", "D", "E", "D1"], OWN_THR),
             "F of C, D, D1": _agreement(g, ["C", "D", "D1"], OWN_THR)}
    rec = {"items": g.ids, "selection": {k: sel[k] for k in ("best", "tied", "pick", "means")},
           "screen_top40": dict(sorted(sel["screen"].items(), key=lambda kv: -kv[1])[:40]), "rows": rows,
           "leave_one_scroll_out": held, "held_out_item_mean": by_item, "labels": labels, "agreement": agree,
           "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    f = out() / f"g{os.environ.get('G_TAG', '')}.json"
    f.write_text(json.dumps(rec, indent=1, default=float))
    log(f"wrote {f}")
    return f


def score_soups() -> Path:
    """The D (x) D1 weight averages alone, beside D and D1 on the same draws: each with D's views and with the 20
    (score() screens them only among all candidates and keeps the top 40) -> gsoups.json."""
    from ink9um_train import sentinel as SN

    readings = ["D", "D20", "D1"] + [s + v for s in SOUP_W for v in ("", "20")]
    g = G(readings)
    tab = SN.Table(list(g.items.values()))
    for r in readings:
        _evaluate(g, tab, (r,))
    rows = {}
    for r in readings:
        m = tab.mean(r, g.ids)
        rows[r] = {"d1_weight": {"D": 0.0, "D20": 0.0, "D1": 1.0}.get(r, SOUP_W.get(r[:3])), "passes": cost(r),
                   "mean": round(m[0], 4), "se": round(float(np.std(m[1])), 4),
                   "vs_D": tab.diff(r, "D", g.ids), "vs_D1": tab.diff(r, "D1", g.ids),
                   "auc": round(float(np.mean([tab.res[r][i]["auc"] for i in g.ids])), 4),
                   "false_ink_by_strokes": round(float(np.mean([tab.res[r][i]["halo"] for i in g.ids])), 5),
                   "per_item": {i: round(tab.res[r][i]["tpr@fpr0.5%"], 4) for i in g.ids}}
        log(f"{r}: {rows[r]['mean']:.4f} +- {rows[r]['se']:.4f}; vs D {rows[r]['vs_D']}; vs D1 {rows[r]['vs_D1']}")
    f = out() / "gsoups.json"
    f.write_text(json.dumps({"items": g.ids, "rows": rows,
                             "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1, default=float))
    log(f"wrote {f}")
    return f


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "infer":
        infer(sys.argv[2])
    elif cmd == "score":
        score()
    elif cmd == "soups":
        score_soups()
    else:
        raise SystemExit(cmd)
