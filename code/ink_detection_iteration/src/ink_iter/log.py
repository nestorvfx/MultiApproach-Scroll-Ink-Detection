"""Timestamped progress lines (flushed, so a long run is visibly alive in its log)."""
from __future__ import annotations

import time


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
