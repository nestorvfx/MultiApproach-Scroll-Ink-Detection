"""`ink9um data`: build every training and validation input on this machine (sources.py says what and why).

    $INK9UM_DATA/
      labels/aligned-scrollprizeorg-21slices/<case>/   the official labels + surface-volume.zarr (official preparer)
      labels/native9-scrollprizeorg-21slices/<case>/   the official labels + surface-volume.zarr (native render, as is)
      extra/<object>/<name>/                           official S3 labels (label policy) + the official preparer
      fragments/<frag>/                                Fragments 1-5, resampled to 9.6 um, 21 slices
      validation/frag6/                                Fragment 6: ink, supervision and validation (= supervision)
      manifest.json                                    every item: source, shape, supervised / ink area, depth
                                                       profile, integrity checks ("ready" only when all pass)
      orientation.json                                 `ink9um orient`: depth order of every added item
      patch_cache.json                                 the official trainer's patch index, shared by every run
      official_validation/<case>/                      the official online-validation masks, for scoring only
      ink_9um_README.md                                the official corpus README (its native-volume table)
      cache/                                           downloads in progress (S3 label zarrs by s5cmd, fragment
                                                       files), removed once their item is built

Every output is written only if it is missing (through a .partial folder), so an interrupted build resumes.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ink9um_train import labels, paths
from ink9um_train.sources import (ALIGNED, BUCKET, EXTRA, FRAGMENT_SCROLL, FRAGMENTS, NATIVE, OFFICIAL_LABELS,
                                  OFFICIAL_VALIDATION, OUTPUT_UM, OUTPUT_Z, PRIVATE_REPO, PROD_DATA_REPO, S3, S3_BUCKET,
                                  VALIDATION_SCROLL)


def log(msg: str) -> None:
    print(f"[data {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------ official labels
def fetch_official_labels(retries: int = 8) -> dict:
    """The published ink_9um labels at pyramid level 0 (the level the recipe reads), without the validation masks.
    Most chunk files are identical (empty chunks): each distinct content is downloaded once, then copied."""
    from huggingface_hub import HfApi

    api = HfApi()
    t0 = time.perf_counter()
    items = [f for f in api.list_bucket_tree(BUCKET, OFFICIAL_LABELS, recursive=True) if f.type == "file"]
    keep = []
    for f in items:
        level = re.search(r"\.zarr/(\d+)/", f.path)
        if "_validation_mask" in f.path or (level and level.group(1) != "0"):
            continue
        keep.append(f)
    root = paths.data("labels")
    groups: dict[str, list] = defaultdict(list)
    for f in keep:
        groups[getattr(f, "xet_hash", None) or f.path].append(f)
    size = {f.path: f.size for f in keep}
    todo = []
    for members in groups.values():
        first = members[0]
        dst = root / first.path[len(OFFICIAL_LABELS) + 1:]
        if not (dst.exists() and dst.stat().st_size == first.size):
            todo.append((first.path, str(dst)))
    log(f"official labels: {len(items)} files listed, {len(keep)} needed, {len(groups)} distinct, "
        f"{len(todo)} to download")
    for attempt in range(retries):
        if not todo:
            break
        for _, dst in todo:
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(todo), 2000):
            try:
                api.download_bucket_files(BUCKET, todo[i:i + 2000])
            except Exception as e:                                   # rate limits: retried below
                log(f"  batch {i // 2000}: {type(e).__name__}: {str(e)[:160]}")
        todo = [(r, d) for r, d in todo if not (Path(d).exists() and Path(d).stat().st_size == size[r])]
        if todo:
            wait = min(300, 30 * 2 ** attempt)
            log(f"  {len(todo)} files missing after attempt {attempt + 1}; retrying in {wait} s")
            time.sleep(wait)
    if todo:
        raise RuntimeError(f"{len(todo)} label files could not be downloaded")

    def copy(members):
        src = root / members[0].path[len(OFFICIAL_LABELS) + 1:]
        for f in members[1:]:
            dst = root / f.path[len(OFFICIAL_LABELS) + 1:]
            if not (dst.exists() and dst.stat().st_size == f.size):
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)

    with ThreadPoolExecutor(paths.cpu_budget()) as pool:
        list(pool.map(copy, groups.values()))
    readme = paths.data("ink_9um_README.md")
    if not readme.exists():
        api.download_bucket_files(BUCKET, [("ink_9um/README.md", str(readme))])
    log(f"official labels ready ({time.perf_counter() - t0:.0f} s)")
    return {"files": len(keep), "distinct": len(groups)}


def fetch_official_validation_masks() -> dict[str, Path]:
    """The official online-validation masks (level 0), for scoring only: kept apart from the training items (a
    validation mask beside a training item would make it a validation item)."""
    from huggingface_hub import HfApi

    api, out = HfApi(), {}
    for case in OFFICIAL_VALIDATION:
        dst = paths.data("official_validation", case, f"{case}_validation_mask.zarr")
        if not dst.exists():
            prefix = f"{OFFICIAL_LABELS}/{ALIGNED}/{case}/{case}_validation_mask.zarr"
            files = [f.path for f in api.list_bucket_tree(BUCKET, prefix, recursive=True) if f.type == "file"
                     and (re.search(r"\.zarr/0/", f.path) or not re.search(r"\.zarr/\d+/", f.path))]
            partial = dst.with_name(dst.name + ".partial")
            shutil.rmtree(partial, ignore_errors=True)
            todo = [(p, partial / p[len(prefix) + 1:]) for p in files]
            for _, local in todo:
                local.parent.mkdir(parents=True, exist_ok=True)
            api.download_bucket_files(BUCKET, [(p, str(local)) for p, local in todo])
            partial.rename(dst)
        out[case] = dst
    return out


def official_scrolls() -> dict[tuple[str, str], str]:
    """(set folder, case) -> sampling group, for exactly the segments of the official recipe."""
    from ink9um_train import config

    out = {}
    for d in config.official()["datasets"]:
        for s in d["segments"]:
            out[(Path(d["segments_path"]).name, s)] = d["sampling_scroll"]
    return out


def official_cases() -> list[dict]:
    """The 29 official cases of the recipe with the render each one's surface volume is built from."""
    readme = paths.data("ink_9um_README.md").read_text(encoding="utf-8")
    table = readme.split("Native 9.362", 1)[1]
    native = {c: u.split("#", 1)[1] for c, u in
              re.findall(r"\|\s*(w\d+)\s*\|[^|]*\|\s*\[[^\]]*\]\((https://[^)]+)\)", table)}
    out = []
    for (folder, case), scroll in sorted(official_scrolls().items()):
        if folder == ALIGNED:
            attrs = json.loads((paths.data("labels", ALIGNED, case, f"{case}_inklabels.zarr") / ".zattrs").read_text())
            out.append({"set": ALIGNED, "case": case, "scroll": scroll, "source": attrs["source_surface_volume"],
                        "level": str(attrs.get("source_surface_volume_level", 2)), "label_attrs": attrs})
        else:
            if case not in native:
                raise KeyError(f"native case {case} has no source volume in the official README")
            out.append({"set": NATIVE, "case": case, "scroll": scroll, "source": S3 + native[case].rstrip("/"),
                        "level": "0", "label_attrs": None})
    return out


# ------------------------------------------------------------------------------------------- volumes
def _prepare(source: str, dst: Path, level: str, workers: int) -> None:
    """The official 9 um preparer (level-2 XY, centred 84 planes, rounded 4-plane means) — unchanged."""
    from vesuvius.ink_detection.preprocessing.prepare_9um_isotropic_input import prepare_isotropic_input

    stale = dst.with_name(dst.name + ".partial")
    if stale.exists():
        shutil.rmtree(stale)
    prepare_isotropic_input(source, dst, level=level, workers=workers)


def _copy_level(source: str, level: str, dst: Path, workers: int) -> None:
    """A native render's level as a local official-format group (array "0"), tile by tile."""
    from vesuvius.ink_detection.volume_io import open_volume_root

    node = open_volume_root(source)
    src = node[level] if not hasattr(node, "shape") else node
    if np.dtype(src.dtype) != np.uint8:
        raise TypeError(f"{source} level {level} is {src.dtype}, not uint8")
    shape = tuple(int(v) for v in src.shape)
    partial = dst.with_name(dst.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    group, arr = labels.create_full_depth(partial, shape)
    tiles = [(y, min(shape[1], y + 512), x, min(shape[2], x + 512))
             for y in range(0, shape[1], 512) for x in range(0, shape[2], 512)]

    def one(t):
        y0, y1, x0, x1 = t
        arr[:, y0:y1, x0:x1] = np.asarray(src[:, y0:y1, x0:x1])

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, tiles))
    group.attrs.update({"format": "native-level-copy-v1", "source": source, "source_level": level,
                        "source_shape_zyx": list(shape)})
    labels._publish(partial, dst)


def local_source(url: str, level: str, name: str) -> Path:
    """An S3 render's root metadata and one pyramid level, fetched by one s5cmd batch into the cache (whole objects,
    sizes checked) — instead of the preparer reading the remote store chunk by chunk over HTTP."""
    key = url.split(".amazonaws.com/", 1)[1] if ".amazonaws.com/" in url else url.split(f"{S3_BUCKET}/", 1)[-1]
    key = key.replace("index.html#", "").rstrip("/")
    local = paths.data("cache", "sources", name, Path(key).name)
    local.mkdir(parents=True, exist_ok=True)
    base = ["s5cmd", "--no-sign-request", "--numworkers", "64"]
    for meta in (".zattrs", ".zgroup", "zarr.json"):
        subprocess.run(base + ["cp", f"s3://{S3_BUCKET}/{key}/{meta}", str(local) + "/"], capture_output=True)
    st = fetch_s3(f"{key}/{level}", local / level, workers=256)
    log(f"{name}: {key} level {level}: {st['bytes'] / 1e9:.2f} GB fetched in {st['seconds']} s")
    return local


def build_official_volumes(workers: int | None = None) -> None:
    workers = workers or paths.cpu_budget()
    for c in official_cases():
        dst = paths.data("labels", c["set"], c["case"], "surface-volume.zarr")
        if dst.exists():
            continue
        t0 = time.perf_counter()
        src = local_source(c["source"], c["level"], c["case"])
        if c["set"] == ALIGNED:
            _prepare(str(src), dst, c["level"], workers)
        else:
            _copy_level(str(src), c["level"], dst, workers)
        shutil.rmtree(src.parent, ignore_errors=True)
        log(f"{c['case']}: volume built ({time.perf_counter() - t0:.0f} s)")


# --------------------------------------------------------------------------------------- extra segments
def _open_remote(url: str):
    from vesuvius.ink_detection.volume_io import open_volume_root

    node = open_volume_root(url)
    return node["0"] if not hasattr(node, "shape") else node


def fetch_s3(prefix: str, dst: Path, workers: int = 64) -> dict:
    """Every object under an open-data S3 prefix into dst (keys relative to the prefix): one whole-object request
    each, all in one parallel s5cmd run (a sharded Zarr v3 array read over HTTP costs one range request per inner
    chunk instead: ~1,300 per label plane). Files already present at the listed size are skipped; afterwards every
    listed file must be present at its listed size."""
    if shutil.which("s5cmd") is None:
        raise FileNotFoundError("s5cmd is not on PATH (scripts/setup.sh installs it)")
    base = ["s5cmd", "--no-sign-request", "--numworkers", str(workers)]
    src = f"s3://{S3_BUCKET}/{prefix.strip('/')}/"
    r = subprocess.run(base + ["--json", "ls", src + "*"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"s5cmd ls {src}: {r.stderr.strip()[:300]}")
    listed = {o["key"][len(src):]: int(o["size"]) for o in map(json.loads, r.stdout.splitlines())
              if o.get("type") == "file"}

    def present(k: str) -> bool:
        return (dst / k).is_file() and (dst / k).stat().st_size == listed[k]

    todo = [k for k in listed if not present(k)]
    t0 = time.perf_counter()
    err = ""
    if todo:
        for k in todo:
            (dst / k).parent.mkdir(parents=True, exist_ok=True)
        cmds = dst.with_name(dst.name + ".s5cmd")
        cmds.write_text("".join(f'cp "{src}{k}" "{dst / k}"\n' for k in todo), encoding="utf-8")
        err = subprocess.run(base + ["--log", "error", "run", str(cmds)], capture_output=True, text=True).stderr
        cmds.unlink(missing_ok=True)
    bad = [k for k in listed if not present(k)]
    if not listed or bad:
        raise RuntimeError(f"{src}: {len(bad)} of {len(listed)} objects missing or short {bad[:5]} {err[-300:]}")
    return {"objects": len(listed), "fetched": len(todo), "bytes": sum(listed[k] for k in todo),
            "seconds": round(time.perf_counter() - t0, 1)}


def build_extra(workers: int | None = None) -> None:
    workers = workers or paths.cpu_budget()
    for e in EXTRA:
        d = paths.data("extra", e.obj, e.name)
        d.mkdir(parents=True, exist_ok=True)
        vol = d / "surface-volume.zarr"
        if not vol.exists():
            t0 = time.perf_counter()
            src = local_source(S3 + e.render, "2", e.name)
            _prepare(str(src), vol, "2", workers)
            shutil.rmtree(src.parent, ignore_errors=True)
            log(f"{e.name}: volume built ({time.perf_counter() - t0:.0f} s)")
        outs = {"ink": d / f"{e.name}_inklabels.zarr", "sup": d / f"{e.name}_supervision_mask.zarr"}
        if all(p.exists() for p in outs.values()):
            continue
        render0 = tuple(int(v) for v in _open_remote(S3 + e.render).shape[1:])
        cache = paths.data("cache", "s3", e.name)
        for z in ("inklabels.zarr", "supervision.zarr"):
            fetch_s3(f"{e.labels}/{z}", cache / z)
        ink0 = np.asarray(_open_local(cache / "inklabels.zarr")[...]) > 0
        sup0 = np.asarray(_open_local(cache / "supervision.zarr")[...]) > 0
        grid = tuple(_open_local(vol).shape[1:])
        if ink0.shape != render0 or sup0.shape != render0 or labels.pooled_shape(render0, 4) != grid:
            raise ValueError(f"{e.name}: labels {ink0.shape}/{sup0.shape}, render level 0 {render0}, grid {grid}")
        ink, sup, stats = labels.official_policy(labels.pool_integer(ink0.astype(np.float32) * 255, 4),
                                                 labels.pool_integer(sup0.astype(np.float32) * 255, 4))
        attrs = {"format": "ink9um-extra-level2-21slice-v1", "source_labels": S3 + e.labels,
                 "source_label_shape_yx": list(ink0.shape), "source_resolution_um": e.pitch_um,
                 "output_resolution_um_yx": round(e.pitch_um * 4, 3), "policy": stats,
                 "mapping_validity_policy": "official: relaxed >=128, additions gated to within 128 pooled px of "
                                            "strict (==255) supervision coverage, then cleaned (min_blob=16, "
                                            "max_hole_mask=512, max_hole_ink=16, min_island=1024)"}
        for key, plane in (("ink", ink), ("sup", sup)):
            if not outs[key].exists():
                labels.write_label(outs[key], plane, attrs)
        shutil.rmtree(cache, ignore_errors=True)
        log(f"{e.name}: labels: {stats}")


# ------------------------------------------------------------------------------------------ fragments
def _fragment_files(folder: str) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import RepositoryNotFoundError

    local = paths.data("cache", "private")
    try:
        from huggingface_hub import HfApi

        HfApi().dataset_info(PRIVATE_REPO)
    except RepositoryNotFoundError:
        raise FileNotFoundError(
            f"{PRIVATE_REPO} was deleted (2026-10-01): restore the built fragments from {PROD_DATA_REPO} "
            "(fragments.tar.zst, test.tar.zst) instead of rebuilding them") from None
    snapshot_download(PRIVATE_REPO, repo_type="dataset", local_dir=str(local),
                      allow_patterns=[f"{folder}/surface_volume/*", f"{folder}/*.png", f"{folder}/*.json"],
                      max_workers=16)
    return local / folder


def _label_png(folder: Path, kind: str) -> np.ndarray:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    hits = sorted(p for p in folder.glob("*.png") if re.search(rf"(?:^|(?<!supervision)_){kind}\.png$", p.name))
    if len(hits) != 1:
        raise FileNotFoundError(f"{folder}: expected one *{kind}.png, found {[p.name for p in hits]}")
    return np.asarray(Image.open(hits[0]).convert("L")) > 0


def resample_fragment(read_layer, n: int, mask: np.ndarray, pitch_um: float, workers: int = 8
                      ) -> tuple[np.ndarray, tuple[int, int], dict]:
    """(21, H', W') uint8 at ~9.6 um from n uint16 fragment layers (read_layer(i) -> layer i): the centred layers
    spanning 21 x 9.596 um, area means in y/x (each layer decoded and pooled in its own worker) and in z, then a
    linear map of the fragment's 0.1-99.9 % intensity range inside its mask to 0-255."""
    import torch
    import torch.nn.functional as F

    want = int(round(OUTPUT_Z * OUTPUT_UM / pitch_um))                 # 62 layers of 3.24 um = 200.9 um
    if n < want:
        raise ValueError(f"{n} layers of {pitch_um} um are shallower than {OUTPUT_Z} x {OUTPUT_UM} um")
    start = math.ceil((n - want) / 2)
    h, w = mask.shape
    out_hw = (int(round(h * pitch_um / OUTPUT_UM)), int(round(w * pitch_um / OUTPUT_UM)))

    def one(i):
        layer = read_layer(start + i)
        if layer.shape != (h, w):
            raise ValueError(f"layer {start + i} is {layer.shape}, the labels are {(h, w)}")
        t = torch.from_numpy(layer.astype(np.float32))[None, None]
        return F.adaptive_avg_pool2d(t, out_hw)[0, 0].numpy()

    with ThreadPoolExecutor(workers) as pool:
        stack = np.stack(list(pool.map(one, range(want))))
    z = torch.from_numpy(stack).permute(1, 2, 0).reshape(-1, 1, want)
    vol = F.adaptive_avg_pool1d(z, OUTPUT_Z).reshape(out_hw[0], out_hw[1], OUTPUT_Z).permute(2, 0, 1).numpy()
    inside = labels.pool_area(mask.astype(np.float32), out_hw) >= 0.5
    sample = vol[:, inside] if inside.any() else vol.reshape(OUTPUT_Z, -1)
    lo, hi = np.percentile(sample[:, :: max(1, sample.shape[1] // 2_000_000)], [0.1, 99.9])
    u8 = np.clip(np.rint((vol - lo) / max(hi - lo, 1e-6) * 255.0), 0, 255).astype(np.uint8)
    info = {"source_layers": [start, start + want], "source_layer_count": n, "source_shape_yx": [h, w],
            "output_shape_yx": list(out_hw), "output_resolution_um_zyx": [want * pitch_um / OUTPUT_Z,
                                                                          h * pitch_um / out_hw[0],
                                                                          w * pitch_um / out_hw[1]],
            "intensity_window_uint16": [float(lo), float(hi)]}
    return u8, out_hw, info


def build_fragments(workers: int | None = None) -> None:
    import imagecodecs

    workers = workers or paths.cpu_budget()
    for fr in FRAGMENTS:
        val = fr.role == "validation"
        d = paths.data("validation" if val else "fragments", fr.key)
        outs = {"vol": d / "surface-volume.zarr", "ink": d / f"{fr.key}_inklabels.zarr",
                "sup": d / f"{fr.key}_supervision_mask.zarr"}
        if val:
            outs["val"] = d / f"{fr.key}_validation_mask.zarr"
        if all(p.exists() for p in outs.values()):
            continue
        t0 = time.perf_counter()
        folder = _fragment_files(fr.folder)
        files = sorted((folder / "surface_volume").glob("*.jxl"), key=lambda p: int(p.stem))
        ink0, mask0 = _label_png(folder, "inklabels"), _label_png(folder, "mask")
        if ink0.shape != mask0.shape:
            raise ValueError(f"{fr.key}: inklabels {ink0.shape} vs mask {mask0.shape}")
        vol, out_hw, info = resample_fragment(
            lambda i: imagecodecs.jpegxl_decode(files[i].read_bytes(), numthreads=1), len(files), mask0,
            fr.pitch_um, workers=min(workers, 16))
        d.mkdir(parents=True, exist_ok=True)
        src = f"hf://datasets/{PRIVATE_REPO}/{fr.folder}"
        if not outs["vol"].exists():
            labels.write_volume(outs["vol"], vol, {"format": "ink9um-fragment-resampled-21slice-v1", "source": src,
                                                   **info})
        ink, sup, stats = labels.official_policy(labels.pool_area(ink0.astype(np.float32) * 255, out_hw),
                                                 labels.pool_area(mask0.astype(np.float32) * 255, out_hw))
        attrs = {"format": "ink9um-fragment-resampled-21slice-v1", "labels": "infrared-traced (official)",
                 "source": src, "policy": stats, **info}
        for key, plane in (("ink", ink), ("sup", sup), ("val", sup)):
            if key in outs and not outs[key].exists():
                labels.write_label(outs[key], plane, attrs)
        shutil.rmtree(folder, ignore_errors=True)
        log(f"{fr.key}: {tuple(vol.shape)} ({time.perf_counter() - t0:.0f} s); labels {stats}")


# ------------------------------------------------------------------------------------------- manifest
def _open_local(path: Path):
    import zarr

    return zarr.open_group(str(path), mode="r")["0"]


def items() -> list[dict]:
    """Every item: its folder, kind, sampling group and representation (the production layout: production.items)."""
    if paths.layout() in ("prod1", "all1"):
        from ink9um_train import production

        return production.items()
    out = []
    for c in official_cases():
        out.append({"kind": "official_" + ("aligned" if c["set"] == ALIGNED else "native"), "name": c["case"],
                    "scroll": c["scroll"], "dir": str(paths.data("labels", c["set"], c["case"])),
                    "source": c["source"], "label_attrs": c["label_attrs"]})
    for e in EXTRA:
        out.append({"kind": "extra", "name": e.name, "object": e.obj, "scroll": e.scroll,
                    "representation": e.representation, "dir": str(paths.data("extra", e.obj, e.name)),
                    "source": S3 + e.render})
    for fr in FRAGMENTS:
        val = fr.role == "validation"
        out.append({"kind": "validation" if val else "fragment", "name": fr.key, "object": fr.obj,
                    "scroll": VALIDATION_SCROLL if val else FRAGMENT_SCROLL,
                    "representation": fr.representation,
                    "dir": str(paths.data("validation" if val else "fragments", fr.key)),
                    "source": f"hf://datasets/{PRIVATE_REPO}/{fr.folder}"})
    return out


def _stats(item: dict) -> dict:
    """Shapes, areas and the depth profile of a built item, and the integrity checks it must pass."""
    import zarr

    d, name = Path(item["dir"]), item["name"]
    vg = zarr.open_group(str(d / "surface-volume.zarr"), mode="r")
    vol = vg["0"]
    sup_a, ink_a = _open_local(d / f"{name}_supervision_mask.zarr"), _open_local(d / f"{name}_inklabels.zarr")
    problems = []
    if tuple(vol.shape) != tuple(sup_a.shape) or tuple(ink_a.shape) != tuple(sup_a.shape):
        problems.append(f"shapes: volume {tuple(vol.shape)}, supervision {tuple(sup_a.shape)}, ink {tuple(ink_a.shape)}")
    if np.dtype(vol.dtype) != np.uint8:
        problems.append(f"volume dtype {vol.dtype}")
    la = item.get("label_attrs")
    if la:                                       # aligned: the volume must come from the render the labels sit on
        va = dict(vg.attrs)
        for key in ("source_shape_zyx", "source_z_slice"):
            if list(va.get(key, [])) != list(la.get(key, [])):
                problems.append(f"{key}: volume {va.get(key)} vs labels {la.get(key)}")
    val = d / f"{name}_validation_mask.zarr"
    if item["kind"] != "validation" and val.exists():
        problems.append("a training item has a validation mask")
    sup = np.asarray(sup_a[sup_a.shape[0] // 2]) > 0
    ink = np.asarray(ink_a[ink_a.shape[0] // 2]) > 0
    if not sup.any():
        problems.append("no supervised pixel")
    pitch = 9.362 if item["kind"] == "official_native" else item.get("pitch_um") or (
        next((e.pitch_um * 4 for e in EXTRA if e.name == name), OUTPUT_UM))
    px_mm2 = (pitch / 1000) ** 2
    profile = []
    ys, xs = np.nonzero(sup)
    if ys.size and not problems:
        sel = (slice(None), slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        try:                                     # chunks decoded in parallel (zarr decodes in one I/O thread)
            block = labels.read_box(d / "surface-volume.zarr" / "0", ((0, int(vol.shape[0])),
                                    (int(ys.min()), int(ys.max()) + 1), (int(xs.min()), int(xs.max()) + 1)))
        except (ValueError, FileNotFoundError):
            block = np.asarray(vol[sel])
        m = sup[sel[1], sel[2]]
        profile = [round(float(block[z][m].mean()), 2) for z in range(block.shape[0])]
    if paths.layout() == "prod1":
        from ink9um_train import production

        problems += production.problems(item)
    return {"shape": list(vol.shape), "pitch_um": pitch, "supervised_mm2": round(float(sup.sum()) * px_mm2, 2),
            "ink_mm2": round(float(ink.sum()) * px_mm2, 2), "depth_profile": profile, "problems": problems}


def write_manifest() -> Path:
    rows = []
    for it in items():
        public = {k: v for k, v in it.items() if k != "label_attrs"}
        try:
            s = _stats(it)
            rows.append({**public, **s, "ready": not s["problems"]})
        except Exception as e:                                               # not built yet
            rows.append({**public, "ready": False, "problems": [f"{type(e).__name__}: {str(e)[:200]}"]})
    p = paths.data("manifest.json")
    p.write_text(json.dumps({"written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "items": rows},
                            indent=1), encoding="utf-8")
    return p


def check_ready() -> list[dict]:
    """The manifest's items, or an error listing every item that is not ready."""
    p = paths.data("manifest.json")
    if not p.exists():
        raise RuntimeError(f"no {p}: run `ink9um data`")
    rows = json.loads(p.read_text())["items"]
    bad = [f"{r['name']}: {'; '.join(r.get('problems') or ['not built'])}" for r in rows if not r.get("ready")]
    if bad:
        raise RuntimeError("data not ready:\n  " + "\n  ".join(bad))
    return rows


def build(parts: list[str], workers: int | None = None) -> Path:
    paths.data().mkdir(parents=True, exist_ok=True)
    steps = {"official-labels": fetch_official_labels, "official-volumes": build_official_volumes,
             "extra": build_extra, "fragments": build_fragments}
    for part in parts:
        t0 = time.perf_counter()
        log(f"== {part}")
        fn = steps[part]
        fn() if part == "official-labels" else fn(workers)
        log(f"== {part} done ({time.perf_counter() - t0:.0f} s)")
    shutil.rmtree(paths.data("cache"), ignore_errors=True)          # the parts ran to the end: no download to resume
    p = write_manifest()
    log(f"manifest: {p}")
    return p


def disk_usage() -> str:
    total = sum(f.stat().st_size for f in paths.data().rglob("*") if f.is_file())
    return f"{total / 1e9:.1f} GB in {paths.data()}"
