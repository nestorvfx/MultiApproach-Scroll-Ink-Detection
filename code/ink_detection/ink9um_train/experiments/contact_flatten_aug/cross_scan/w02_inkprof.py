"""Paris 4 w02 fine render with the training's ink edit (geom_aug.ink_contrast: the ink's excess depth profile scaled by
g, per 256-px tile, papyrus structure kept), alone and on the over-retrieved (b 8) render: does the ink's contrast
reversed reproduce the Diamond scan's reading of the same papyrus? (Round 4 re-test: round 3's w02_inkneg.py used a
per-layer residual edit that also cut through the sheet's own relief.)"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/workspace/geom/repo/experiments/contact_flatten_aug")
sys.path.insert(0, "/workspace/geom/repo/src")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import zarr  # noqa: E402
from PIL import Image  # noqa: E402

from ink9um_train import geom_aug as G  # noqa: E402
from verify_items import ink_tiles, write_render  # noqa: E402

dev = "cuda"
D = Path("/workspace/an/ft/data/w02fine")
ink = np.asarray(Image.open(D / "ink.png")) > 0
sup = np.asarray(Image.open(D / "supervision.png")) > 0
K = 10
cfg = G.load_spec(None)["ink"]
geo = G.GeomAugment(G.load_spec(None), seed=1, device=dev)
renders = []
out = Path("/workspace/geom/dls/w02fine__inkprof")
srcs = {"plain": D / "base.zarr", "b8": Path("/workspace/geom/dls/w02fine__pag/a0b8/surface.zarr")}
for sname, sp in srcs.items():
    v = np.asarray(zarr.open_array(str(sp), mode="r")[:])
    valid = (v > 0).all(0)
    x = torch.from_numpy(v).to(dev).float()[None]
    lv, sd = geo.levels(x)
    H, W = v.shape[1:]
    ik, su = ink[:H, :W], (sup & valid)[:H, :W]
    for g in ((-1.0, -0.5, 0.0, 0.5) if sname == "plain" else (-1.0,)):
        name = f"{sname}_g{g}"
        xi = ink_tiles(x, ik, su, g, lv, cfg)
        write_render(out / name, xi[0].round().clamp(0, 255).byte().cpu().numpy(), valid)
        renders.append({"id": f"w02fine__inkprof/{name}", "dir": str(out / name), "surface_layer": K,
                        "out": str(out / name / "maps")})
        print(name, "mean |change| on the ink (noise units)",
              round(float((xi - x)[0][:, torch.from_numpy(ik & su).to(dev)].abs().mean() / sd[0]), 2), flush=True)
        del xi
        torch.cuda.empty_cache()
models = [{"id": "A", "path": "/workspace/fl/2_models/A_ink9um_all1-w256/A_ckpt_035000.pth"},
          {"id": "C", "path": "/workspace/fl/2_models/C_ink9um_all1-w256-pt1/C_pt1_avg_20k-30k.pth"},
          {"id": "D", "path": "/workspace/fl/2_models/D_ink9um_all1-r3d50/D_greedy_5k-20k-25k.pth", "arch": "r3d50"}]
models = [{**m, "views": ["base"], "directions": ["f"]} for m in models]
Path("/workspace/geom/dls/job_inkprof.json").write_text(json.dumps({"models": models, "renders": renders,
                                                                    "batch_size": 64}, indent=1))
print("ok")
