"""Where things live. Every location can be moved with an environment variable (scripts/setup.sh writes them to
$WORKSPACE/.env)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def workspace() -> Path:
    return Path(os.environ.get("WORKSPACE", "/workspace"))


def _base(var: str, default: Path) -> Path:
    return Path(os.environ.get(var, str(default)))


def data(*parts: str) -> Path:
    """The training data: the 21-slice volumes and their labels (see data.py)."""
    return _base("INK9UM_DATA", workspace() / "ink9um" / "data").joinpath(*parts)


def runs(*parts: str) -> Path:
    return _base("INK9UM_RUNS", workspace() / "ink9um" / "runs").joinpath(*parts)


def models(*parts: str) -> Path:
    return _base("INK9UM_MODELS", workspace() / "ink9um" / "models").joinpath(*parts)


def logs(*parts: str) -> Path:
    return _base("INK9UM_LOGS", workspace() / "logs").joinpath(*parts)


def villa() -> Path:
    """The pinned ScrollPrize/villa checkout (scripts/setup.sh)."""
    return _base("INK9UM_VILLA", ROOT / "third_party" / "villa")


def official_recipe() -> Path:
    return villa() / "vesuvius" / "src" / "vesuvius" / "ink_detection" / "configs" / "aligned21_hybrid_3d2d.json"


def recipe() -> Path:
    return ROOT / "configs" / "recipe.json"


def layout() -> str:
    """The data layout: "r1" (the r1 run) or "prod1" (production.py); $INK9UM_LAYOUT, default r1."""
    return os.environ.get("INK9UM_LAYOUT", "r1")


def cpu_budget() -> int:
    return max(1, int(os.environ.get("INK9UM_CPU_BUDGET", os.cpu_count() or 8)))
