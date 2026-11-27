import sys
sys.path.insert(0, "/workspace/geom/repo/experiments/contact_flatten_aug")
import numpy as np
from PIL import Image
from verify_items import auc
Image.MAX_IMAGE_PIXELS = None
def load(name, model):
    d = f"/workspace/an/ft/data/{name}"
    ink = np.asarray(Image.open(d + "/ink.png")) > 0
    sup = np.asarray(Image.open(d + "/supervision.png")) > 0
    valid = np.asarray(Image.open(f"/workspace/geom/dls/{name}/base/valid.png")) > 0
    with np.load(f"/workspace/geom/dls/{name}/base/maps/{model}.npz") as z:
        p = z["base"].astype(np.float32)
    return p, ink, sup & valid
def score(p, ink, sup, dy, dx):
    i2, s2 = np.roll(ink, (dy, dx), (0, 1)), np.roll(sup, (dy, dx), (0, 1))
    s = s2 & sup
    return auc(p[s & i2], p[s & ~i2])
for m in ("A", "D"):
    p, ink, sup = load("w02fine", m)
    print(m, "fine: label shift cost:", " ".join(f"{d}px {score(p, ink, sup, d, 0):.3f}" for d in (0, 2, 3, 4, 6)))
    p, ink, sup = load("w02dls", m)
    best = max(((score(p, ink, sup, dy, dx), dy, dx) for dy in range(-8, 9, 2) for dx in range(-8, 9, 2)))
    print(m, f"Diamond: as registered {score(p, ink, sup, 0, 0):.3f}; best shift within +-8 px: {best[0]:.3f} at ({best[1]}, {best[2]})")
