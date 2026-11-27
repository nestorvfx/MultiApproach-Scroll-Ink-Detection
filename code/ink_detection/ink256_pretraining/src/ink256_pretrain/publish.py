"""`ink256pt hf-push`: the extracted patches -> a Hugging Face dataset, one tar per volume.

Each volume folder ($PT_DATA/<volume>/: patches/, index.jsonl, state.json, previews/) is packed into an uncompressed
tar (the zarr chunks are compressed already), uploaded as `volumes/<volume>.tar`, checked by size on the Hub, and the
local tar is deleted; `$PT_DATA/hf_pushed.json` records what is up. With --loop it follows an extraction log
(`finished <volume>: exit 0` lines of `ink256pt extract ... --jobs N`) and pushes every volume as soon as it is
complete, until the extraction has ended and everything is pushed. Restore: download the tars and `tar xf` each into
$PT_DATA.

The repository is created public (2026-10-05: the patches are renders of the open-data CT, CC BY-NC
4.0) with a card stating the source, licence, format and the held-out papyrus.
"""
from __future__ import annotations

import json
import os
import re
import tarfile
import time
from pathlib import Path

CARD = """---
license: cc-by-nc-4.0
pretty_name: Vesuvius scroll sheets for ink-model pretraining (ink256)
tags: [vesuvius-challenge, herculaneum, ct, self-supervised, papyrus]
---

# Flattened scroll sheets for self-supervised pretraining

Small flattened papyrus sheets rendered from the Vesuvius Challenge open-data CT scans
(`s3://vesuvius-challenge-open-data`, CC BY-NC 4.0, https://scrollprize.org/data), made to pretrain a 9 um ink-detection
network (official `vesuvius_unet_3d_stem_2d`) by masked reconstruction. No labels.

- **Scans:** every volume with an official surface prediction (m7): 27 survey scans at level 0 (8.64 / 9.36 um) and
  14 scans of 2.2-2.4 um at pyramid level 2 (8.9-9.6 um).
- **How:** per site, the official m7 is fitted locally with smooth height fields (one per sheet), each sheet is
  unwrapped (rows / columns one voxel apart) and 21 layers are sampled along its normal, one voxel apart, the normal
  pointing toward the scroll axis (the papyrus body at low indices, the m7 surface at layer 10).
- **Held out:** the papyrus of four evaluation segments (PHerc0139 w016, PHerc0814 46527, PHerc1667 w029, PHerc Paris 4
  w02), as whole-segment bounding boxes + 2 mm, is in no file.
- **Caveats:** sheets may drift onto a neighbouring winding inside a site; they are for pretraining, not for reading.

## Format

`volumes/<volume>.tar` unpacks to `<volume>/`:
- `patches/<site>_w<sheet>.zarr/`: zarr v2 group, `image` uint8 (21, H, W) (blosc zstd), `valid` uint8 (H, W),
  `origins` int32 (n, 2) (top-left corners of 256 x 256 crops with >= 85 % valid pixels), `.zattrs` metadata;
- `index.jsonl` (one line per patch), `state.json` (sites and their statistics), `previews/`.
"""


def _api(token: str | None = None):
    from huggingface_hub import HfApi

    return HfApi(token=token or os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN"))


def ensure_repo(repo_id: str, public: bool = True, token: str | None = None) -> None:
    api = _api(token)
    api.create_repo(repo_id, repo_type="dataset", private=not public, exist_ok=True)
    api.upload_file(path_or_fileobj=CARD.encode(), path_in_repo="README.md", repo_id=repo_id, repo_type="dataset",
                    commit_message="dataset card")


def _pushed(data: Path) -> dict:
    p = data / "hf_pushed.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def push_volume(data: Path, volume: str, repo_id: str, tmp: Path, token: str | None = None, log=print) -> dict:
    api = _api(token)
    src = data / volume
    tmp.mkdir(parents=True, exist_ok=True)
    tar_path = tmp / f"{volume}.tar"
    t0 = time.time()
    with tarfile.open(tar_path, "w") as tf:
        tf.add(src, arcname=volume)
    size = tar_path.stat().st_size
    t1 = time.time()
    api.upload_file(path_or_fileobj=str(tar_path), path_in_repo=f"volumes/{volume}.tar", repo_id=repo_id,
                    repo_type="dataset", commit_message=f"{volume}")
    info = api.get_paths_info(repo_id, [f"volumes/{volume}.tar"], repo_type="dataset")
    remote_size = info[0].size if info else None
    if remote_size != size:
        raise RuntimeError(f"{volume}: uploaded size {remote_size} != local {size}")
    tar_path.unlink()
    rec = {"bytes": size, "tar_s": round(t1 - t0, 1), "upload_s": round(time.time() - t1, 1),
           "mb_per_s": round(size / 1e6 / max(time.time() - t1, 1e-6), 1), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    done = _pushed(data)
    done[volume] = rec
    (data / "hf_pushed.json").write_text(json.dumps(done, indent=1), encoding="utf-8")
    log(f"pushed {volume}: {size / 1e9:.2f} GB, upload {rec['upload_s']} s ({rec['mb_per_s']} MB/s)")
    return rec


def loop(data: Path, repo_id: str, extract_log: Path, tmp: Path, poll_s: int = 120, log=print) -> None:
    """Push every volume whose extraction finished (exit 0) in extract_log, until the extraction ends."""
    ensure_repo(repo_id)
    while True:
        text = extract_log.read_text(encoding="utf-8", errors="replace") if extract_log.exists() else ""
        finished = re.findall(r"^finished (\S+): exit 0", text, flags=re.M)
        started = re.findall(r"^started (\S+)", text, flags=re.M)
        pending = [v for v in finished if v not in _pushed(data)]
        for v in pending:
            try:
                push_volume(data, v, repo_id, tmp, log=log)
            except Exception as e:                                  # noqa: BLE001  retried on the next pass
                log(f"push of {v} failed ({type(e).__name__}: {e}); retrying later")
        # by volume name: an extraction restarted with other --jobs logs `started` again for the volumes it resumes
        ended = set(re.findall(r"^finished (\S+):", text, flags=re.M))
        all_done = bool(started) and set(started) <= ended and "EXTRACT_ALL_DONE" in text
        if all_done and not [v for v in finished if v not in _pushed(data)]:
            log("HF_PUSH_DONE: every finished volume is on the Hub")
            return
        time.sleep(poll_s)
