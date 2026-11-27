"""Vendored from ../ink_detection/ink9um_train/src/ink9um_train/fast_io.py (this project's own code), unchanged; used by
ink9um_augment.py.

An exact fast path for the training dataset's crop reads.

The official reader (villa `ink_detection/volume_io.py: read_bbox_with_padding`) slices the zarr array through
zarr 3's asynchronous machinery. For our volumes, a 256-px crop is 4-9 small chunks, and that machinery costs more
than decoding them. fast_read_bbox_with_padding reads the crop's chunk files directly and decodes them with the
array's own codec, so it returns the same bytes.

Handled: zarr v2 arrays on local disk, one-byte dtype, C order, no filters, a Blosc compressor and a set fill value.
That covers every training volume here. Semantics are the official function's:
- the part of the bbox inside the array is read;
- the part outside is `fill_value`;
- a missing chunk file is the array's fill value, as zarr reads it;
- the returned destination slices are the official ones.
Any other array goes to the official reader. install() runs when ink9um_augment.py is imported, so spawned data workers,
which import ink9um_augment.py to unpickle the training dataset's RawForGpu marker, use it too."""
from __future__ import annotations

import os

import numpy as np

_OFFICIAL_READ = None
_INFO: dict[int, tuple] = {}


def _layout(volume):
    """(chunk directory, chunks, dtype, codec, fill value, separator, shape) of a directly readable array, or None.
    Kept per array object (the dataset keeps its open arrays for the life of the worker)."""
    hit = _INFO.get(id(volume))
    if hit is not None and hit[0] is volume:
        return hit[1]
    info = None
    try:
        m, store = volume.metadata, volume.store
        root = getattr(store, "root", None)
        dtype = np.dtype(volume.dtype)
        if (getattr(m, "zarr_format", None) == 2 and type(store).__name__ == "LocalStore" and root is not None
                and not m.filters and m.order == "C" and type(m.compressor).__name__ == "Blosc"
                and dtype.itemsize == 1 and m.fill_value is not None and len(m.shape) == 3):
            base = os.path.join(str(root), volume.path) if volume.path else str(root)
            info = (base, tuple(int(c) for c in m.chunks), dtype, m.compressor, m.fill_value,
                    m.dimension_separator or ".", tuple(int(s) for s in m.shape))
    except Exception:                                             # noqa: BLE001 - anything unusual: official reader
        info = None
    _INFO[id(volume)] = (volume, info)
    return info


def fast_read_bbox_with_padding(volume, bbox_zyx, *, fill_value=0):
    info = _layout(volume)
    if info is None:
        return _OFFICIAL_READ(volume, bbox_zyx, fill_value=fill_value)
    base, chunks, dtype, codec, array_fill, sep, shape = info
    z0, y0, x0, z1, y1, x1 = (int(v) for v in bbox_zyx)
    expected = (z1 - z0, y1 - y0, x1 - x0)
    if any(s <= 0 for s in expected):
        raise ValueError(f"bbox must define a positive crop, got {bbox_zyx!r}")
    starts = (max(0, z0), max(0, y0), max(0, x0))
    stops = (min(shape[0], z1), min(shape[1], y1), min(shape[2], x1))
    output = np.full(expected, fill_value, dtype=dtype)
    if any(b <= a for a, b in zip(starts, stops)):
        return output, None
    destination = tuple(slice(a - o, b - o) for a, b, o in zip(starts, stops, (z0, y0, x0)))
    region = output[destination]
    for cz in range(starts[0] // chunks[0], (stops[0] - 1) // chunks[0] + 1):
        for cy in range(starts[1] // chunks[1], (stops[1] - 1) // chunks[1] + 1):
            for cx in range(starts[2] // chunks[2], (stops[2] - 1) // chunks[2] + 1):
                origin = (cz * chunks[0], cy * chunks[1], cx * chunks[2])
                lo = [max(s, o) for s, o in zip(starts, origin)]
                hi = [min(e, o + c) for e, o, c in zip(stops, origin, chunks)]
                dst = tuple(slice(a - s, b - s) for a, b, s in zip(lo, hi, starts))
                try:
                    with open(os.path.join(base, sep.join((str(cz), str(cy), str(cx)))), "rb") as f:
                        raw = f.read()
                except FileNotFoundError:
                    region[dst] = array_fill
                    continue
                chunk = np.frombuffer(codec.decode(raw), dtype=dtype).reshape(chunks)
                region[dst] = chunk[tuple(slice(a - o, b - o) for a, b, o in zip(lo, hi, origin))]
    return output, destination


def install() -> None:
    """The dataset's crop reader -> fast_read_bbox_with_padding (same result); Blosc decodes in the calling thread
    (a data worker is one process among many: no extra decoder threads)."""
    global _OFFICIAL_READ
    try:
        import vesuvius.ink_detection.data.dataset as DS
        from numcodecs import blosc
    except Exception:                                             # noqa: BLE001 - vesuvius not installed (tests)
        return
    blosc.use_threads = False
    if DS.read_bbox_with_padding is not fast_read_bbox_with_padding:
        _OFFICIAL_READ = DS.read_bbox_with_padding
        DS.read_bbox_with_padding = fast_read_bbox_with_padding
