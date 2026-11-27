"""Arrays on disk: zarr v2, blosc-zstd — read by tensorstore (the ink model's evaluation path) and by zarr-python
(the official inference) alike."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np


def create(path: str | Path, shape: tuple[int, ...], chunks: tuple[int, ...], dtype: str = "uint8"):
    """A new, empty (fill 0) zarr v2 array; an existing one at `path` is replaced."""
    import tensorstore as ts

    path = Path(path)
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = {
        "driver": "zarr",
        "kvstore": {"driver": "file", "path": str(path)},
        "metadata": {
            "zarr_format": 2,
            "shape": [int(s) for s in shape],
            "chunks": [int(min(c, s)) for c, s in zip(chunks, shape)],
            "dtype": np.dtype(dtype).str,
            "compressor": {"id": "blosc", "cname": "zstd", "clevel": 3, "shuffle": 0, "blocksize": 0},
            "fill_value": 0,
            "order": "C",
            "filters": None,
        },
        "create": True,
    }
    return ts.open(spec).result()


def write(path: str | Path, data: np.ndarray, chunks: tuple[int, ...]) -> None:
    create(path, data.shape, chunks, data.dtype.name).write(np.ascontiguousarray(data)).result()


def open_read(path: str | Path):
    import tensorstore as ts

    return ts.open({"driver": "zarr", "kvstore": {"driver": "file", "path": str(path)}}, read=True).result()


def read(path: str | Path) -> np.ndarray:
    return open_read(path).read().result()
