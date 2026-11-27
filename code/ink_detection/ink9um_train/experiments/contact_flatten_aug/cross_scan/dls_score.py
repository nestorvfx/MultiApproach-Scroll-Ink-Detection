import sys
sys.path.insert(0, "/workspace/geom/repo/experiments/contact_flatten_aug")
import numpy as np
from pathlib import Path
from PIL import Image
from verify_items import auc
Image.MAX_IMAGE_PIXELS = None
root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace/geom/dls")
for item in sorted(p for p in root.iterdir() if p.is_dir()):
    base = item.name.split("__")[0]
    d = Path(f"/workspace/an/ft/data/{base}")
    ink = np.asarray(Image.open(d / "ink.png")) > 0
    sup = np.asarray(Image.open(d / "supervision.png")) > 0
    for vd in sorted(p for p in item.iterdir() if (p / "maps").exists()):
        valid = np.asarray(Image.open(vd / "valid.png")) > 0
        s = sup & valid
        line = f"{item.name:22s} {vd.name:10s}"
        for m in ("A", "C", "D"):
            f = vd / "maps" / f"{m}.npz"
            if f.exists():
                with np.load(f) as z:
                    p = z["base"].astype(np.float32)
                pos, neg = p[s & ink], p[s & ~ink]
                thr = np.quantile(neg, 0.995)
                line += f" | {m} AUC {auc(pos, neg):.3f} found {(pos > thr).mean():.3f}"
        print(line)
