"""The ink's contrast profile through depth, in noise units, on every labelled training-like part: (mean ink - mean no-ink) per layer / the item's noise, in micrometres from the mesh."""
import sys
sys.path.insert(0, "/workspace/geom/repo/experiments/contact_flatten_aug")
import numpy as np, zarr, common
from pathlib import Path
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
def prof(v, ink, sup, K, um, label):
    s = v[:, ::4, ::4][:, sup[::4, ::4]].astype(np.float32)
    a, p = np.percentile(s, [2, 98])
    k1 = min(v.shape[0] - 2, K + 7)
    diff = (v[k1].astype(np.float32) - v[k1 + 1])[sup & (v[k1] < (a + p) / 2)]
    sd = 1.4826 * np.median(np.abs(diff)) / np.sqrt(2)
    ks = [k for k in range(K - 6, K + 9) if 0 <= k < v.shape[0]]
    c = [(v[k][sup & ink].astype(np.float32).mean() - v[k][sup & ~ink].astype(np.float32).mean()) / sd for k in ks]
    near = [x for k, x in zip(ks, c) if -1 <= k - K <= 4]
    print(f"{label:34s} um/layer {um:4.2f} | face band (K-1..K+4) mean {np.mean(near):+.2f}, min {min(near):+.2f}, max {max(near):+.2f} | " + " ".join(f"{x:+.1f}" for x in c), flush=True)
for part in common.parts("/workspace/an/gc"):
    v, valid, ink, sup, K = common.load_item(part)
    z = np.load(part / "labels.npz")
    um = 9.36 if v.shape[0] == 28 else 9.6
    prof(v, ink & valid, sup & valid, K, um, part.name)
