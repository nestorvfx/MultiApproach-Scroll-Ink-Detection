"""The volumes pretraining reads (configs/volumes.json).

A volume is processed at one pyramid level whose voxel lies in the prize scans' range (7.9-9.6 um): level 0 of a survey
scan (8.64 / 9.362 um) or a Diamond scan (7.91 um), level 2 of a 2.2-2.4 um scan (4x: 8.9-9.6 um). Its CT and its
surface prediction (the official m7) are read at that level; every coordinate in this package is a voxel index at
that level unless it says level 0.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]            # the ink256_pretraining folder
CONFIGS = ROOT / "configs"


@dataclass
class Volume:
    key: str                  # unique name, e.g. "PHerc0125_20250821151825"
    sample: str               # official sample, e.g. "PHerc0125"
    volume_id: str
    scan: str                 # "survey" | "fine" | "diamond"
    level: int                # pyramid level processed
    level0_um: float          # voxel of the scan itself
    ct_url: str               # the CT array at `level` (https, .../<level>)
    m7_url: str | None        # the m7 surface prediction at the same voxel grid (https, an array), or None
    weight: float = 1.0       # share of the per-volume area budget
    enabled: bool = True
    notes: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def pitch_um(self) -> float:
        return self.level0_um * 2 ** self.level

    @property
    def scale_to_level0(self) -> float:
        return float(2 ** self.level)


def load(path: str | Path | None = None, only_enabled: bool = True) -> list[Volume]:
    p = Path(path) if path else CONFIGS / "volumes.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    vols = [Volume(**v) for v in data["volumes"]]
    keys = [v.key for v in vols]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{p}: duplicate volume keys")
    for v in vols:
        if v.scan not in ("survey", "fine", "diamond"):
            raise ValueError(f"{v.key}: scan must be survey / fine / diamond, not {v.scan!r}")
    return [v for v in vols if v.enabled or not only_enabled]


def get(key: str, path: str | Path | None = None) -> Volume:
    for v in load(path, only_enabled=False):
        if v.key == key or v.sample == key or v.key.startswith(key):
            return v
    raise KeyError(f"no volume {key!r} in volumes.json")


def dump(vols: list[Volume], path: str | Path, about: str) -> None:
    Path(path).write_text(json.dumps({"_about": about, "volumes": [asdict(v) for v in vols]}, indent=1),
                          encoding="utf-8")
