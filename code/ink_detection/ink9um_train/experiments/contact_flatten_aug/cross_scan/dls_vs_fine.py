"""Paris 4 w02: the same papyrus scanned at ESRF (fine, pooled to 9.6 um) and at Diamond (7.91 um, 53 keV). Per item:
the ink's contrast profile through depth (mean ink - mean no-ink per layer, labelled pixels, in grey levels and in units
of the item's noise), the air-papyrus span, and a trivial classifier's AUC per layer (raw intensity, and intensity
smoothed 2 px) -- how much ink information is physically there at each depth."""
import sys
sys.path.insert(0, "/workspace/geom/repo/experiments/contact_flatten_aug")
import numpy as np, zarr
from PIL import Image
from scipy import ndimage
from verify_items import auc
Image.MAX_IMAGE_PIXELS = None
for name, K in (("w02fine", 10), ("w02dls", 15)):
    d = f"/workspace/an/ft/data/{name}"
    v = np.asarray(zarr.open_array(d + "/base.zarr", mode="r")[:]).astype(np.float32)
    ink = np.asarray(Image.open(d + "/ink.png")) > 0
    sup = np.asarray(Image.open(d + "/supervision.png")) > 0
    valid = (v > 0).all(0)
    sup &= valid
    s = v[:, ::4, ::4][:, valid[::4, ::4]]
    a, p = np.percentile(s, [2, 98])
    diff = (v[K + 7] - v[K + 8])[valid & (v[K + 7] < (a + p) / 2)]
    sd = 1.4826 * np.median(np.abs(diff)) / np.sqrt(2)
    print(f"== {name}: layers {v.shape[0]} K {K}, air {a:.0f} papyrus {p:.0f}, noise sd {sd:.2f}, span/noise {(p - a) / sd:.1f}, ink share {ink[sup].mean():.2f}")
    rows = []
    for k in range(max(0, K - 6), min(v.shape[0], K + 9)):
        lay = v[k]
        sm = ndimage.gaussian_filter(lay, 2.0)
        c = lay[sup & ink].mean() - lay[sup & ~ink].mean()
        rows.append((k - K, c, c / sd, auc(lay[sup & ink], lay[sup & ~ink]), auc(sm[sup & ink], sm[sup & ~ink])))
    print("  k-K   contrast  /noise  AUC raw  AUC smoothed 2px")
    for r in rows:
        print(f"  {r[0]:+3d}   {r[1]:+7.1f}  {r[2]:+6.2f}  {r[3]:.3f}    {r[4]:.3f}")
