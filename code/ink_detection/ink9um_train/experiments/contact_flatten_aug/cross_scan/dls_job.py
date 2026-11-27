import json, os
from pathlib import Path
import numpy as np, zarr
from PIL import Image
out = Path("/workspace/geom/dls")
renders = []
for name, K in (("w02fine", 10), ("w02dls", 15)):
    rd = out / name / "base"; rd.mkdir(parents=True, exist_ok=True)
    src = Path(f"/workspace/an/ft/data/{name}/base.zarr")
    if not (rd / "surface.zarr").exists():
        os.symlink(src, rd / "surface.zarr")
    v = zarr.open_array(str(src), mode="r")
    valid = np.ones(v.shape[1:], bool)
    for k in range(v.shape[0]):
        valid &= np.asarray(v[k]) > 0
    Image.fromarray(valid.astype(np.uint8) * 255).save(rd / "valid.png")
    renders.append({"id": f"{name}/base", "dir": str(rd), "surface_layer": K, "out": str(rd / "maps")})
models = [{"id": "A", "path": "/workspace/fl/2_models/A_ink9um_all1-w256/A_ckpt_035000.pth"},
          {"id": "C", "path": "/workspace/fl/2_models/C_ink9um_all1-w256-pt1/C_pt1_avg_20k-30k.pth"},
          {"id": "D", "path": "/workspace/fl/2_models/D_ink9um_all1-r3d50/D_greedy_5k-20k-25k.pth", "arch": "r3d50"}]
models = [{**m, "views": ["base"], "directions": ["f"]} for m in models]
(out / "job.json").write_text(json.dumps({"models": models, "renders": renders, "batch_size": 64}, indent=1))
print("ok")
