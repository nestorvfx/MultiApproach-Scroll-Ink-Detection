# The crop screen's leading readings that also exist among ../tta_more's full-item maps (the 56 views), scored on
# the full items (no inference): run on the box after ../tta_more and tta_wide score -> confirm_full56.json.
import sys, json, numpy as np
sys.path.insert(0, "/workspace/repo/local_pipeline/ink_detection/ink9um_train/experiments/tta_more")
import tta_more as TM
from ink9um_train import sentinel as SN


def main():
    SYM = TM.SYM8
    specs = [{"name": "symmetries: 7th largest of 8", "views": SYM, "stat": "k7"},
             {"name": "symmetries: min of 8", "views": SYM, "stat": "k8"},
             {"name": "symmetries: 6th largest of 8", "views": SYM, "stat": "k6"}]
    its, items, data = TM._collect(specs, labels=False)
    ids = [it["id"] for it in its]
    tab = SN.Table(list(items.values()))
    def ev(name, per):
        tab.res[name], tab.boots[name] = {}, {}
        for i in ids:
            t = per[i].astype(np.float32); r, b = SN.evaluate(items[i], t, np.zeros_like(t))
            tab.res[name][i] = {"tpr@fpr0.5%": r["tpr@fpr0.5%"]}; tab.boots[name][i] = b
    mean = lambda vs: {i: np.mean([data[i]["vec"][v].astype(np.float32) for v in vs], 0) for i in ids}
    ev("production", mean(TM.TTA20)); ev("mean of symmetries", mean(SYM))
    for s in specs: ev(s["name"], {i: data[i]["vec"][s["name"]] for i in ids})
    for v in ("rot180", "flipx", "transpose", "flipy"):
        ev(v, {i: data[i]["vec"][v] for i in ids})
        # union with production at matched FPR: each mapped to the CDF of its own no-ink values
        per = {}
        for i in ids:
            it = items[i]; y = it.ink[it.scored]
            out = []
            for t in (np.mean([data[i]["vec"][w].astype(np.float32) for w in TM.TTA20], 0), data[i]["vec"][v].astype(np.float32)):
                neg = np.sort(t[it.scored][~y]); out.append(np.searchsorted(neg, t) / neg.size)
            per[i] = np.maximum(*out)
        ev(f"production OR {v}", per)
    rec = {}
    for k in tab.res:
        m = tab.mean(k, ids); d = tab.diff(k, "production", ids)
        rec[k] = {"mean": round(m[0], 4), "vs_production": d}
        print(f"{k:34s} {m[0]:.4f}  vs production {d['diff']:+.4f} ± {d['se']:.4f}", flush=True)
    json.dump(rec, open("/workspace/de/tta_wide/confirm_full56.json", "w"), indent=1)


if __name__ == '__main__':
    main()
