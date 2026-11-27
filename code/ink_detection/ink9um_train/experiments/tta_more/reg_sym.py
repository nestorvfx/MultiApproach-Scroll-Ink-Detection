# The registration test of check() on views whose inverse is exact by construction (the 90-degree turns and the
# mirrors) and on xy1.3, ra45 and fw3, for comparison: run on the box after tta_more.py infer -> reg_sym.json.
import sys, json, collections
import numpy as np
sys.path.insert(0, "/workspace/repo/local_pipeline/ink_detection/ink9um_train/experiments/tta_more")
import tta_more as T
from ink9um_train import depth_score as DSC
from ink9um_train import depth_search as DS
its = DSC.box_items(DS.items())
out = {}
for v in ["rot90", "rot180", "transpose", "flipx", "flipy", "xy1.3", "ra45", "fw3"]:
    res = []
    for it in its:
        for p in it["parts"]:
            y0, y1, x0, x1 = p["box"]
            with np.load(T.AG.map_file("D1", p["id"])) as z:
                a = z["base"][y0:y1, x0:x1].astype(np.float32)
                b = z[v][y0:y1, x0:x1].astype(np.float32)
            ok = p["valid"]
            h, w = a.shape
            cy, cx, r = h // 2, w // 2, min(384, h // 2 - 4, w // 2 - 4)
            best, bs, c00 = -2.0, (0, 0), None
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    aa = a[cy - r + dy:cy + r + dy, cx - r + dx:cx + r + dx]
                    bb = b[cy - r:cy + r, cx - r:cx + r]
                    m = ok[cy - r:cy + r, cx - r:cx + r]
                    if m.sum() < 1000:
                        continue
                    c = float(np.corrcoef(aa[m], bb[m])[0, 1])
                    if (dy, dx) == (0, 0):
                        c00 = c
                    if c > best:
                        best, bs = c, (dy, dx)
            res.append((p["id"][:24], bs, round(best, 4), None if c00 is None else round(c00, 4)))
    out[v] = res
    print(v, dict(collections.Counter(r[1] for r in res)), flush=True)
    print("   ESRF:", [(r[0][:18], r[1], r[2], r[3]) for r in res if not r[0].startswith("sent")], flush=True)
json.dump(out, open("/workspace/de/tta_more/reg_sym.json", "w"), indent=1)
