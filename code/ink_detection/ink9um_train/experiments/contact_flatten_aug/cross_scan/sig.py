"""The sheet's mean depth profile (relative to the air-papyrus span) and the ink contrast profile in noise units, for
the Diamond and fine renders of Paris 4 w02, and for the fine render under label-free depth filters. Layer positions in
micrometres from the mesh (fine 9.6 um/layer, Diamond 7.91), so the two scans line up physically."""
import numpy as np, zarr
from PIL import Image
from scipy import ndimage
Image.MAX_IMAGE_PIXELS = None

def load(name):
    d = f"/workspace/an/ft/data/{name}"
    v = np.asarray(zarr.open_array(d + "/base.zarr", mode="r")[:]).astype(np.float32)
    ink = np.asarray(Image.open(d + "/ink.png")) > 0
    sup = np.asarray(Image.open(d + "/supervision.png")) > 0
    valid = (v > 0).all(0)
    return v, ink, sup & valid

def profile(v, ink, sup, K, um, label):
    s = v[:, ::4, ::4][:, sup[::4, ::4]]
    a, p = np.percentile(s, [2, 98])
    diff = (v[K + 7] - v[K + 8])[sup & (v[K + 7] < (a + p) / 2)]
    sd = 1.4826 * np.median(np.abs(diff)) / np.sqrt(2)
    ks = range(max(0, K - 7), min(v.shape[0], K + 9))
    mean = [((v[k][sup].mean() - a) / (p - a)) for k in ks]
    con = [(v[k][sup & ink].mean() - v[k][sup & ~ink].mean()) / sd for k in ks]
    print(f"  {label:26s} um:  " + " ".join(f"{(k - K) * um:+5.0f}" for k in ks))
    print(f"  {'':26s} sheet " + " ".join(f"{x:5.2f}" for x in mean))
    print(f"  {'':26s} ink   " + " ".join(f"{x:+5.2f}" for x in con))

vd, ikd, spd = load("w02dls")
profile(vd, ikd, spd, 15, 7.91, "Diamond")
vf, ikf, spf = load("w02fine")
profile(vf, ikf, spf, 10, 9.6, "fine")
sh = lambda v, s: np.concatenate([v[:1].repeat(s, 0), v[:-s]]) if s > 0 else np.concatenate([v[-s:], v[-1:].repeat(-s, 0)])  # noqa: E731
for name, t in (("fine, depth deriv +2", vf + 2 * (sh(vf, -1) - sh(vf, 1)) / 2),
                ("fine, depth deriv -2", vf - 2 * (sh(vf, -1) - sh(vf, 1)) / 2),
                ("fine, depth unsharp a2 s2", vf + 2 * (vf - ndimage.gaussian_filter1d(vf, 2.0, axis=0))),
                ("fine, depth low-pass s1.5", ndimage.gaussian_filter1d(vf, 1.5, axis=0)),
                ("fine, in-plane low-pass s1", ndimage.gaussian_filter(vf, (0, 1.0, 1.0)))):
    profile(t, ikf, spf, 10, 9.6, name)
