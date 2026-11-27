"""Score the comparison's maps with the sentinel protocol (ink9um_train.sentinel: Item, evaluate; fixed bootstrap draws
per item, so differences are paired). Readings: A, B, C, D at their production views (mean of probabilities), D1 the
mean of its 20 views, E the mean of A-D, OFF43 the official seed-43 10k-30k average through the 4-pass (the mean of each
view's rank; forward maps only), RV3 Reader V3 plain.
    python score_compare.py <maps root (holds items/, pherc1447/)> <out.json>

The maps root: items/meta/<item>.npz + .json (each part's ink, scored and valid masks on its scored box), items/maps/
<part>/<model>.npz (one array per view), pherc1447/meta/<w>.npz, pherc1447/maps/<w>/<model>.npz; the jobs that made the
maps are ../records/runs.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ink_detection" / "ink9um_train" / "src"))
from ink9um_train import select_model as S  # noqa: E402
from ink9um_train import sentinel as SN  # noqa: E402

ROOT, OUTF = Path(sys.argv[1]), Path(sys.argv[2])
OURS = ["A", "B", "C", "D", "D1"]
READINGS = OURS + ["E", "OFF43", "RV3"]
ESRF = ["test_frag6", "test_region_pherc0139-w016", "test_region_pherc0814-46527", "test_region_pherc1667-w029",
        "test_block_pherc0139-w016-c936", "test_block_pherc0814-46527-c936"]
ORDER = ESRF + ["sent_w02_fine", "sent_w02_dls"]


def reading(z, model: str, sl, ix):
    """One part's sampled signal for one model (crop sl, sampled flat indices ix)."""
    keys = [k for k in z.files if "|" not in k]
    v = [z[k][sl].reshape(-1)[ix].astype(np.float32) for k in keys]
    if model == "OFF43":                                  # the 4-pass: the mean of the views' ranks
        return np.mean([S._pooled_rank(t, t)[0] for t in v], 0), keys
    return np.mean(v, 0), keys


def score_item(item_id: str, parts: list[dict], maps_of) -> dict:
    item = SN.Item({"id": item_id, "parts": parts})
    vec = {r: [] for r in READINGS}
    for p, ix in zip(parts, item.idx):
        for m in OURS + ["OFF43", "RV3"]:
            z, sl = maps_of(p, m)
            t, keys = reading(z, m, sl, ix)
            vec[m].append(t)
        vec["E"].append(np.mean([vec[m][-1] for m in ["A", "B", "C", "D"]], 0))
    res, boots = {}, {}
    for r in READINGS:
        t = np.concatenate(vec[r])
        out, b = SN.evaluate(item, t, np.zeros_like(t))
        res[r] = {k: out[k] for k in ("tpr@fpr0.5%", "se", "auc", "ap")} | {"halo": out["halo"]["fpr_near"]}
        boots[r] = b
    return res, boots


def items():
    base = ROOT / "items"
    for iid in ORDER:
        rec = json.loads((base / "meta" / f"{iid}.json").read_text())
        z = np.load(base / "meta" / f"{iid}.npz")
        parts = [{"id": p["id"], "pitch_um": rec["pitch_um"], "box": p["box"],
                  **{k: z[f"{p['id']}__{k}"] for k in ("ink", "scored", "valid")}} for p in rec["parts"]]

        def maps_of(p, m):
            y0, y1, x0, x1 = p["box"]
            return np.load(base / "maps" / p["id"] / f"{m}.npz"), (slice(y0, y1), slice(x0, x1))
        yield iid, parts, maps_of


def pherc1447():
    base = ROOT / "pherc1447"
    for w in ("w058", "w060"):
        z = np.load(base / "meta" / f"{w}.npz")
        parts = [{"id": w, "pitch_um": 8.64, **{k: z[k] for k in ("ink", "scored", "valid")}}]

        def maps_of(p, m):
            return np.load(base / "maps" / p["id"] / f"{m}.npz"), (slice(None), slice(None))
        yield f"pherc1447_{w}", parts, maps_of


def summary(per: dict, boots: dict, ids: list[str]) -> dict:
    out = {}
    for r in READINGS:
        bm = np.mean([boots[i][r] for i in ids], 0)
        out[r] = {"ink_found": round(float(np.mean([per[i][r]["tpr@fpr0.5%"] for i in ids])), 4),
                  "se": round(float(np.std(bm)), 4),
                  "auc": round(float(np.mean([per[i][r]["auc"] for i in ids])), 4),
                  "ap": round(float(np.mean([per[i][r]["ap"] for i in ids])), 4)}
    diffs = {}
    for a in ["A", "B", "C", "D", "D1", "E"]:
        for b in ["OFF43", "RV3"]:
            d = np.mean([boots[i][a] - boots[i][b] for i in ids], 0)
            diffs[f"{a}-{b}"] = {"diff": round(out[a]["ink_found"] - out[b]["ink_found"], 4), "se": round(float(np.std(d)), 4)}
    for a, b in [("D", "E"), ("E", "D1"), ("D", "D1"), ("D", "C"), ("RV3", "OFF43")]:
        d = np.mean([boots[i][a] - boots[i][b] for i in ids], 0)
        diffs[f"{a}-{b}"] = {"diff": round(out[a]["ink_found"] - out[b]["ink_found"], 4), "se": round(float(np.std(d)), 4)}
    return {"readings": out, "paired": diffs}


per, boots = {}, {}
for gen in (items, pherc1447):
    for iid, parts, maps_of in gen():
        per[iid], boots[iid] = score_item(iid, parts, maps_of)
        print(iid, {r: per[iid][r]["tpr@fpr0.5%"] for r in READINGS}, flush=True)
res = {"per_item": per,
       "items8": summary(per, boots, ORDER),
       "esrf6": summary(per, boots, ESRF),
       "pherc1447": summary(per, boots, ["pherc1447_w058", "pherc1447_w060"])}
OUTF.write_text(json.dumps(res, indent=1))
for k in ("items8", "esrf6", "pherc1447"):
    print(k, {r: (v["ink_found"], v["se"], v["auc"], v["ap"]) for r, v in res[k]["readings"].items()})
