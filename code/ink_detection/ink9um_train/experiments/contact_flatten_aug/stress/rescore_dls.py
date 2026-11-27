"""The Diamond render inferred under the sentinel's rule (dlsfwd/ref_dls): AUC on the old cross-scan mask's subset
(every one of the 31 layers > 0: no masked air within +-15 layers, i.e. packed) vs the rest of the supervision."""
import sys
sys.path.insert(0, "/workspace/geom/repo/experiments/contact_flatten_aug")
import numpy as np, zarr
from PIL import Image
from verify_items import auc
Image.MAX_IMAGE_PIXELS = None
d = "/workspace/an/ft/data/w02dls"
v = zarr.open_array(f"{d}/base.zarr", mode="r")
allnz = np.ones(v.shape[1:], bool)
for k in range(v.shape[0]):
    allnz &= np.asarray(v[k]) > 0
front_air = np.zeros(v.shape[1:], bool)
for k in range(16, 24):                                 # K+1..K+8
    front_air |= np.asarray(v[k]) == 0
z = np.load("/workspace/geom/dlsfwd/ref_dls/labels.npz")
ink, sc = z["ink"].astype(bool), z["scored"].astype(bool)
for m in ("A", "C", "D"):
    with np.load(f"/workspace/geom/dlsfwd/ref_dls/maps/{m}.npz") as mz:
        p = mz["base"].astype(np.float32)
    line = f"{m}:"
    for lab, msk in (("all", sc), ("old mask (no air in 31 layers)", sc & allnz), ("the rest", sc & ~allnz),
                     ("air within 8 layers in front", sc & front_air), ("no air in front", sc & ~front_air)):
        line += f" {lab} {auc(p[msk & ink], p[msk & ~ink]):.3f} ({msk.sum() / sc.sum():.2f}) |"
    print(line)
