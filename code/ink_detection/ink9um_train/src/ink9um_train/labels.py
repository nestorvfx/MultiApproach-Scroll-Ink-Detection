"""Labels and volumes in the official ink_9um format.

Label transfer to the 9.6 um grid follows the official one, as its label attributes state it: "relaxed >=128,
additions gated to within 128 pooled px of strict (==255) supervision coverage, then cleaned (min_blob=16,
max_hole_mask=512, max_hole_ink=16, min_island=1024)". Pooled values are area means of the 0/255 source labels, so
"strict" is a fully supervised output pixel and "relaxed" one at least half supervised. Cleaning uses the official
`clean_labels` helpers.

Arrays are written like the official ones: a Zarr v2 group holding one uint8 array "0" of shape (21, H, W), chunks
(21, 128, 128), blosc-zstd; a label occupies the centre channel (10), the other channels are 0.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ink9um_train.sources import LABEL_POLICY, OUTPUT_Z


def pooled_shape(shape: tuple[int, int], factor: int) -> tuple[int, int]:
    """The official pyramid's level shape for an integer factor (ceil, as the S3 renders' level 2)."""
    return -(-shape[0] // factor), -(-shape[1] // factor)


def pool_integer(a: np.ndarray, factor: int) -> np.ndarray:
    """Area mean over factor x factor blocks (zero-padded to whole blocks), float32 in the input's units."""
    h, w = pooled_shape(a.shape, factor)
    padded = np.zeros((h * factor, w * factor), np.float32)
    padded[: a.shape[0], : a.shape[1]] = a
    return padded.reshape(h, factor, w, factor).mean(axis=(1, 3))


def pool_area(a: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    """Area mean onto an arbitrary smaller grid (a non-integer factor), float32 in the input's units."""
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]
    return F.adaptive_avg_pool2d(t, out_shape)[0, 0].numpy()


def official_policy(ink_mean: np.ndarray, sup_mean: np.ndarray, policy: dict = LABEL_POLICY
                    ) -> tuple[np.ndarray, np.ndarray, dict]:
    """(ink, supervision) booleans on the pooled grid from pooled 0-255 means, and counts of what each step did."""
    from scipy import ndimage

    from vesuvius.ink_detection.preprocessing.clean_labels import fill_small_holes, remove_small_components

    strict = sup_mean >= 255.0 - 1e-3
    relaxed = sup_mean >= policy["relaxed"]
    if strict.any():
        gate = ndimage.distance_transform_edt(~strict) <= policy["gate_px"]
    else:
        gate = np.zeros_like(strict)
    sup = strict | (relaxed & gate)
    ink = (ink_mean >= policy["relaxed"]) & sup
    stats = {"strict_px": int(strict.sum()), "relaxed_px": int(relaxed.sum()), "gated_sup_px": int(sup.sum()),
             "ink_px_before_clean": int(ink.sum())}
    u8 = lambda m: m.astype(np.uint8) * 255                                  # noqa: E731
    ink = remove_small_components(u8(ink), policy["min_blob"]) > 0
    ink = fill_small_holes(u8(ink), policy["max_hole_ink"]) > 0
    sup = fill_small_holes(u8(sup), policy["max_hole_mask"]) > 0
    sup = remove_small_components(u8(sup), policy["min_island"]) > 0
    ink &= sup
    stats.update(sup_px=int(sup.sum()), ink_px=int(ink.sum()))
    return ink, sup, stats


def _create(path: Path, shape_zyx: tuple[int, int, int]):
    """A new official-format group + array at path (the preparer's own writer)."""
    from vesuvius.ink_detection.preprocessing.prepare_9um_isotropic_input import _create_target_array

    return _create_target_array(Path(path), shape_zyx=shape_zyx)


def create_full_depth(path: Path, shape_zyx: tuple[int, int, int]):
    """Like `_create`, with one chunk through the whole depth (the native renders are 28 deep)."""
    from numcodecs import Blosc

    from vesuvius.ink_detection.volume_io import ZARR_V3
    from vesuvius.label_zarr import open_v2_group

    group = open_v2_group(Path(path))
    kwargs = {"shape": shape_zyx, "chunks": (shape_zyx[0], min(128, shape_zyx[1]), min(128, shape_zyx[2])),
              "dtype": np.uint8, "compressor": Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE),
              "fill_value": 0}
    return group, (group.create_array("0", **kwargs) if ZARR_V3 else group.create_dataset("0", **kwargs))


def write_parallel(arr, data: np.ndarray, workers: int = 32) -> None:
    """arr[:] = data in chunk-aligned row bands, in parallel (the codec releases the GIL; the bands share no chunk)."""
    from concurrent.futures import ThreadPoolExecutor

    step = int(arr.chunks[1])

    def band(y0: int) -> None:
        arr[:, y0:y0 + step] = data[:, y0:y0 + step]

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(band, range(0, data.shape[1], step)))


def _zarray(array_dir: Path) -> dict:
    import json

    meta = json.loads((Path(array_dir) / ".zarray").read_text())
    if meta.get("zarr_format") != 2 or meta.get("filters") or meta.get("order", "C") != "C":
        raise ValueError(f"{array_dir}: not a plain zarr v2 array ({meta})")
    return meta


def read_box(array_dir: Path, box, workers: int = 64) -> np.ndarray:
    """A box ((z0, z1), (y0, y1), (x0, x1)) of a local zarr v2 array, its chunks decoded in parallel (the codec
    releases the GIL; zarr itself decodes in one I/O thread); absent chunks read the fill value."""
    from concurrent.futures import ThreadPoolExecutor

    import numcodecs

    meta = _zarray(array_dir)
    cz, dt, sep = tuple(meta["chunks"]), np.dtype(meta["dtype"]), meta.get("dimension_separator", ".")
    codec = numcodecs.get_codec(meta["compressor"]) if meta.get("compressor") else None
    lo, hi = [b[0] for b in box], [b[1] for b in box]
    out = np.full(tuple(h - l for l, h in zip(lo, hi)), meta.get("fill_value") or 0, dt)
    keys = [(a, b, c) for a in range(lo[0] // cz[0], (hi[0] - 1) // cz[0] + 1)
            for b in range(lo[1] // cz[1], (hi[1] - 1) // cz[1] + 1)
            for c in range(lo[2] // cz[2], (hi[2] - 1) // cz[2] + 1)]

    def one(k):
        p = Path(array_dir) / sep.join(map(str, k))
        if not p.exists():
            return
        raw = p.read_bytes()
        a = np.frombuffer(codec.decode(raw) if codec else raw, dt).reshape(cz)
        s = [max(lo[i], k[i] * cz[i]) for i in range(3)]
        e = [min(hi[i], (k[i] + 1) * cz[i]) for i in range(3)]
        out[s[0] - lo[0]:e[0] - lo[0], s[1] - lo[1]:e[1] - lo[1], s[2] - lo[2]:e[2] - lo[2]] = \
            a[s[0] - k[0] * cz[0]:e[0] - k[0] * cz[0], s[1] - k[1] * cz[1]:e[1] - k[1] * cz[1],
              s[2] - k[2] * cz[2]:e[2] - k[2] * cz[2]]

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, keys))
    return out


def write_direct(array_dir: Path, data: np.ndarray, workers: int = 64) -> None:
    """data -> an existing, empty local zarr v2 array of the same shape: every chunk encoded in parallel and written as
    its file (all-fill chunks are left absent, which reads as the fill value)."""
    from concurrent.futures import ThreadPoolExecutor

    import numcodecs

    meta = _zarray(array_dir)
    if tuple(meta["shape"]) != tuple(data.shape) or np.dtype(meta["dtype"]) != data.dtype:
        raise ValueError(f"{array_dir}: array {meta['shape']} {meta['dtype']} vs data {data.shape} {data.dtype}")
    cz, sep, fill = tuple(meta["chunks"]), meta.get("dimension_separator", "."), meta.get("fill_value") or 0
    codec = numcodecs.get_codec(meta["compressor"]) if meta.get("compressor") else None
    grid = [range(-(-data.shape[i] // cz[i])) for i in range(3)]

    def one(k):
        sl = tuple(slice(k[i] * cz[i], min(data.shape[i], (k[i] + 1) * cz[i])) for i in range(3))
        part = data[sl]
        if not part.any() if fill == 0 else (part == fill).all():
            return
        full = np.full(cz, fill, data.dtype)
        full[tuple(slice(0, s.stop - s.start) for s in sl)] = part
        b = codec.encode(full) if codec else full.tobytes()
        (Path(array_dir) / sep.join(map(str, k))).write_bytes(bytes(b))

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, [(a, b, c) for a in grid[0] for b in grid[1] for c in grid[2]]))


def _publish(partial: Path, final: Path) -> None:
    from vesuvius.ink_detection.preprocessing.staged_write import publish_staged_output

    publish_staged_output(Path(partial), Path(final))


def _staging(path: Path) -> Path:
    """The .partial path of a new output; a stale one from an interrupted build is removed."""
    import shutil

    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to replace {path}")
    partial = path.with_name(path.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    return partial


def write_label(path: Path, plane: np.ndarray, attrs: dict, depth: int = OUTPUT_Z) -> None:
    """A binary label plane as an official label group: (depth, H, W) uint8, 255 at the centre channel."""
    path = Path(path)
    partial = _staging(path)
    group, arr = _create(partial, (depth, *plane.shape))
    block = np.zeros((depth, *plane.shape), np.uint8)
    block[depth // 2] = plane.astype(np.uint8) * 255
    try:                                          # chunks encoded in parallel (zarr writes from one I/O thread)
        write_direct(partial / "0", block)
    except ValueError:
        arr[:] = block
    group.attrs.update({**attrs, "annotation_center_channel": depth // 2, "output_channels": depth})
    _publish(partial, path)


def write_volume(path: Path, volume: np.ndarray, attrs: dict) -> None:
    """A (21, H, W) uint8 surface volume in the preparer's output format."""
    path = Path(path)
    partial = _staging(path)
    group, arr = _create(partial, tuple(int(v) for v in volume.shape))
    arr[:] = volume
    group.attrs.update(attrs)
    _publish(partial, path)
