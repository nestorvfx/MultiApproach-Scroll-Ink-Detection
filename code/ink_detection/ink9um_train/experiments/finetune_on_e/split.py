"""finetune_on_e, step 1 (ink9um_train environment): the evaluation item split into the held-out labelled region and the
surface the fine-tune may learn from (README.md here).

held out  the item's scored pixels (its labels: never used in training); with --held-rows a:b only those in rows a:b
          (Fragment 6: all of it is labelled, so a band of it is held out and the rest is the training area)
gap       every pixel within GAP_PX of them (more than a 256-px window's half): neither labelled nor read in training
train     the rest of the item's surface: where E's automatic labels may be taken
The training input blanks held-out + gap (blank.png, as the pipeline's guard zone).

    python split.py <item id> <out dir> [--held-rows a:b]     e.g. test_frag6 /workspace/de/finetune_e --held-rows 0:1500
"""
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage

from ink9um_train import depth_search as DS

GAP_PX = 300                    # 2.9 mm at 9.6 um: a 256-px window centred in the training area never reaches a held-out pixel


def main(item_id: str, out: str, rows: str | None = None) -> None:
    it = next(i for i in DS.sentinel_items() if i["id"] == item_id)
    rd = Path(it["dir"])
    valid = tifffile.imread(rd / "valid.tif") > 0
    held = it["scored"] & valid
    if rows:
        a, b = (int(v) for v in rows.split(":"))
        band = np.zeros(held.shape, bool)
        band[a:b] = True
        held &= band
    gap = (ndimage.distance_transform_edt(~held) <= GAP_PX) & valid & ~held
    train = valid & ~held & ~gap
    o = Path(out) / item_id
    o.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(o / "split.npz", held=held, gap=gap, train=train, ink=it["ink"], scored=it["scored"], valid=valid)
    Image.fromarray(((held | gap) & valid).astype(np.uint8) * 255).save(o / "blank.png")
    px = (it["pitch_um"] / 1000) ** 2
    rec = {"item": item_id, "render": str(rd), "pitch_um": it["pitch_um"], "gap_px": GAP_PX, "held_rows": rows,
           "surface_mm2": round(float(valid.sum()) * px, 1), "held_out_mm2": round(float(held.sum()) * px, 1),
           "held_out_ink_mm2": round(float((it["ink"] & held).sum()) * px, 2),
           "train_ink_mm2_not_used": round(float((it["ink"] & train).sum()) * px, 2),
           "gap_mm2": round(float(gap.sum()) * px, 1), "train_mm2": round(float(train.sum()) * px, 1),
           "surface_layer": json.loads((rd / "render.json").read_text())["surface_layer"]}
    (o / "split.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[4] if len(sys.argv) > 4 and sys.argv[3] == "--held-rows" else None)
