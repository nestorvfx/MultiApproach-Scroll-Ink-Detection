"""Paris 4 w02 fine render: the ink's stroke-scale contrast scaled by g (texture and noise kept), alone and on the
over-retrieved (b 8) render: does weak ink reproduce the Diamond scan's reading of the same papyrus?"""
import sys, json
sys.path.insert(0, "/workspace/geom/repo/experiments/contact_flatten_aug")
import numpy as np, torch, zarr
from pathlib import Path
from PIL import Image
from scipy import ndimage
from verify_items import write_render
from ink9um_train import geom_aug as G
dev = "cuda"
ink = np.asarray(Image.open("/workspace/an/ft/data/w02fine/ink.png")) > 0
K = 10
def weaken(v, g):
    x = torch.from_numpy(v).to(dev).float()
    ik = torch.from_numpy(ink).to(dev).float()[None, None]
    noink = (1 - torch.from_numpy(ndimage.binary_dilation(ink, iterations=3)).to(dev).float())[None, None]
    M = G.blur_yx(ik, 1.0)[0, 0]
    out = x.clone()
    for k in range(max(0, K - 5), min(x.shape[0], K + 7)):
        lay = x[k][None, None]
        bg = G.blur_yx(lay * noink, 10.0) / G.blur_yx(noink, 10.0).clamp(min=1e-3)
        R = lay - bg
        Rl = G.blur_yx(R, 2.0)
        out[k] = (bg + (R - Rl) + (1 + (g - 1) * M) * Rl)[0, 0].clamp(1, 255)
    return torch.where(x > 0, out, x).round().byte().cpu().numpy()
renders = []
out = Path("/workspace/geom/dls/w02fine__inkneg")
srcs = {"plain": "/workspace/an/ft/data/w02fine/base.zarr", "b8": "/workspace/geom/dls/w02fine__pag/a0b8/surface.zarr"}
for sname, sp in srcs.items():
    v = np.asarray(zarr.open_array(sp, mode="r")[:])
    valid = (v > 0).all(0)
    for g in (-0.5, -1.0):
        name = f"{sname}_g{g}"
        write_render(out / name, weaken(v, g), valid)
        renders.append({"id": f"w02fine__inkneg/{name}", "dir": str(out / name), "surface_layer": K, "out": str(out / name / "maps")})
models = [{"id": "A", "path": "/workspace/fl/2_models/A_ink9um_all1-w256/A_ckpt_035000.pth"},
          {"id": "C", "path": "/workspace/fl/2_models/C_ink9um_all1-w256-pt1/C_pt1_avg_20k-30k.pth"},
          {"id": "D", "path": "/workspace/fl/2_models/D_ink9um_all1-r3d50/D_greedy_5k-20k-25k.pth", "arch": "r3d50"}]
models = [{**m, "views": ["base"], "directions": ["f"]} for m in models]
Path("/workspace/geom/dls/job_inkneg.json").write_text(json.dumps({"models": models, "renders": renders, "batch_size": 64}, indent=1))
print("ok")
