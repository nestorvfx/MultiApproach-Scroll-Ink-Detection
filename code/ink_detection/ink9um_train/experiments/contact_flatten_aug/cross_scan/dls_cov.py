import sys
sys.path.insert(0, "/workspace/geom/repo/experiments/contact_flatten_aug")
import numpy as np, zarr, covariates as C
from PIL import Image
from scipy import ndimage
for name, K, um in (("w02fine", 10, 9.6), ("w02dls", 15, 7.91)):
    d = f"/workspace/an/ft/data/{name}"
    v = np.asarray(zarr.open_array(d + "/base.zarr", mode="r")[:])
    sup = np.asarray(Image.open(d + "/supervision.png")) > 0
    valid = (v > 0).all(0)
    c = C.covariates(v, K, valid)
    m = C.half(sup & valid) & c["valid"]
    fo = c["face_off"][m] * um
    fs = ndimage.median_filter(c["face_off"], 5)
    # local spread of the face depth within 128-px (full-res) windows
    H, W = fs.shape; sds = []
    for y in range(0, H - 64, 64):
        for x in range(0, W - 64, 64):
            mm = m[y:y + 64, x:x + 64]
            if mm.mean() > 0.3:
                sds.append(fs[y:y + 64, x:x + 64][mm].std() * um)
    print(f"{name}: face offset (um) p10/25/50/75/90 {np.percentile(fo, [10, 25, 50, 75, 90]).round(1)} | within-window sd (um) median {np.median(sds) if sds else float("nan"):.1f} (n {len(sds)}) supervised share {m.mean():.2f} | openness median {np.median(c['openness'][m]):.2f} | body_rel median {np.median(c['body_rel'][m]):.2f} | thick (um) median {np.nanmedian(c['thick'][m]) * um:.0f}")
