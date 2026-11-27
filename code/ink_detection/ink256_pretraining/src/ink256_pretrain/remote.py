"""Read official zarr v2 arrays over HTTPS, chunk by chunk.

The open-data bucket is public. A chunk the bucket does not hold (404, or 403 on a public prefix) is an unstored chunk:
it reads as the array's fill value (0 for the CT and the m7: outside the scan mask). Every thread keeps one keep-alive
HTTPS connection per host, so thousands of small chunk requests do not pay a TLS handshake each.
"""
from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

import numpy as np

_local = threading.local()
_stats_lock = threading.Lock()
STATS = {"requests": 0, "bytes": 0, "missing": 0, "seconds": 0.0}


def _conn(netloc: str) -> http.client.HTTPSConnection:
    pool = getattr(_local, "pool", None)
    if pool is None:
        pool = _local.pool = {}
    c = pool.get(netloc)
    if c is None:
        c = pool[netloc] = http.client.HTTPSConnection(netloc, timeout=120)
    return c


def get(url: str, tries: int = 8) -> bytes | None:
    """GET with retries and backoff. None = the object does not exist (404 / 403); network errors, 5xx and 429 are
    retried; any other answer is an error."""
    u = urllib.parse.urlsplit(url)
    path = u.path + ("?" + u.query if u.query else "")
    t0 = time.time()
    for attempt in range(tries):
        try:
            c = _conn(u.netloc)
            c.request("GET", path, headers={"Connection": "keep-alive"})
            r = c.getresponse()
            body = r.read()
            if r.status == 200:
                with _stats_lock:
                    STATS["requests"] += 1
                    STATS["bytes"] += len(body)
                    STATS["seconds"] += time.time() - t0
                return body
            if r.status in (403, 404):
                with _stats_lock:
                    STATS["requests"] += 1
                    STATS["missing"] += 1
                return None
            if r.status < 500 and r.status != 429:
                raise RuntimeError(f"HTTP {r.status} for {url}")
        except (http.client.HTTPException, OSError, TimeoutError):
            getattr(_local, "pool", {}).pop(u.netloc, None)          # reconnect on the next attempt
            if attempt == tries - 1:
                raise
        time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"GET failed after {tries} attempts: {url}")


def get_json(url: str) -> dict | None:
    body = get(url)
    return None if body is None else json.loads(body)


class ZarrArray:
    """One zarr v2 array (a pyramid level), read chunk by chunk over HTTPS."""

    def __init__(self, url: str, workers: int = 32):
        self.url = url.rstrip("/")
        meta = get_json(self.url + "/.zarray")
        if meta is None:
            if get(self.url + "/zarr.json") is not None:
                raise NotImplementedError(f"{self.url} is a zarr v3 array; only v2 is supported")
            raise FileNotFoundError(f"no .zarray at {self.url}")
        if meta.get("filters"):
            raise NotImplementedError(f"{self.url}: zarr filters {meta['filters']} are not supported")
        self.meta = meta
        self.shape = tuple(int(v) for v in meta["shape"])
        self.chunks = tuple(int(v) for v in meta["chunks"])
        self.dtype = np.dtype(meta["dtype"])
        self.order = meta.get("order", "C")
        self.sep = meta.get("dimension_separator", ".")
        self.fill = 0 if meta.get("fill_value") in (None, "NaN") else meta["fill_value"]
        comp = meta.get("compressor")
        if comp:
            import numcodecs
            self.codec = numcodecs.get_codec(comp)
        else:
            self.codec = None
        self.workers = int(workers)

    # ------------------------------------------------------------------------------------------- chunks
    def chunk_url(self, idx: tuple[int, ...]) -> str:
        return f"{self.url}/{self.sep.join(str(int(i)) for i in idx)}"

    def decode(self, raw: bytes | None) -> np.ndarray | None:
        if raw is None or len(raw) == 0:
            return None
        buf = self.codec.decode(raw) if self.codec is not None else raw
        a = np.frombuffer(buf, dtype=self.dtype)
        if a.size != int(np.prod(self.chunks)):
            raise ValueError(f"{self.url}: chunk of {a.size} values, expected {int(np.prod(self.chunks))}")
        return a.reshape(self.chunks, order=self.order)

    def fetch(self, keys: Iterable[tuple[int, ...]], workers: int | None = None) -> dict:
        """{chunk index: decoded chunk or None (unstored)} for every key, fetched in parallel."""
        keys = [tuple(int(v) for v in k) for k in keys]
        if not keys:
            return {}

        def one(k):
            return k, self.decode(get(self.chunk_url(k)))

        with ThreadPoolExecutor(max_workers=min(workers or self.workers, len(keys))) as ex:
            return dict(ex.map(one, keys))

    def keys_for_box(self, lo, hi) -> list[tuple[int, ...]]:
        """Chunk indices touching the half-open box [lo, hi) (clipped to the array)."""
        lo = [max(0, int(np.floor(v))) for v in lo]
        hi = [min(s, int(np.ceil(v))) for v, s in zip(hi, self.shape)]
        if any(h <= l for l, h in zip(lo, hi)):
            return []
        rng = [range(l // c, (h - 1) // c + 1) for l, h, c in zip(lo, hi, self.chunks)]
        return [tuple(k) for k in np.stack(np.meshgrid(*[np.array(r) for r in rng], indexing="ij"), -1).reshape(-1, 3)]

    def assemble(self, chunks: dict, lo, hi) -> np.ndarray:
        """The box [lo, hi) from decoded chunks (missing or unstored chunks read as the fill value)."""
        lo = [int(v) for v in lo]
        hi = [int(v) for v in hi]
        out = np.full([h - l for l, h in zip(lo, hi)], self.fill, dtype=self.dtype)
        c = self.chunks
        for k in self.keys_for_box(lo, hi):
            a = chunks.get(k)
            if a is None:
                continue
            s0 = [ki * ci for ki, ci in zip(k, c)]
            g_lo = [max(l, s) for l, s in zip(lo, s0)]
            g_hi = [min(h, s + ci, sh) for h, s, ci, sh in zip(hi, s0, c, self.shape)]
            if any(b <= a_ for a_, b in zip(g_lo, g_hi)):
                continue
            out[tuple(slice(a_ - l, b - l) for a_, b, l in zip(g_lo, g_hi, lo))] = \
                a[tuple(slice(a_ - s, b - s) for a_, b, s in zip(g_lo, g_hi, s0))]
        return out

    def read(self, lo, hi, workers: int | None = None) -> np.ndarray:
        return self.assemble(self.fetch(self.keys_for_box(lo, hi), workers), lo, hi)


def group_url(array_url: str) -> str:
    """The multiscale group of a level url (`.../volume.zarr/0` -> `.../volume.zarr`)."""
    return array_url.rstrip("/").rsplit("/", 1)[0]


def level_url(array_url: str, level: int) -> str:
    return f"{group_url(array_url)}/{int(level)}"


def stats_line() -> str:
    s = STATS
    mb = s["bytes"] / 1e6
    return f"{s['requests']} requests ({s['missing']} absent), {mb:.0f} MB"
