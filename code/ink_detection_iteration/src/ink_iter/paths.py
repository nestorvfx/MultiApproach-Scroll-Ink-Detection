"""Where everything lives. The project folder is the root; the environment (`$WORKSPACE/.env`, written by
scripts/setup.sh) can move models and runs elsewhere.

    data/archives/<sample>.tar                the scroll's archive of extracted sheets (download)
    data/scrolls/<sample>/                    the archive, unpacked: manifest.json, site_<i>/<sheet>...
    data/ct/<sample>/                         the CT chunks fetched around the sheets (the scan's zarr layout)
    data/renders/<sample>/<sheet>/            the surface volume of each sheet (render)
    iterations/<sample>/state.json            held-out sheet, training sheets, current iteration
    iterations/Custom/<sample>/               the same for a custom sample (sheets not straight from an extraction,
                                              e.g. corrected by hand; data/scrolls/<sample>/PROVENANCE.md says how)
    iterations/<sample>/latest/               the newest iteration's images; your label drawings live here
    iterations/<sample>/history/iter_NN/      every iteration, kept: training/ and validation/ per sheet
    runs/<sample>/iter_NN/                    the fine-tuning run that produced model NN (its checkpoints)
    $INK_MODELS/<ink9um.model>/               the 9 um models (config/iteration.yaml `ink9um`, `references`)
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("INK_ITER_ROOT") or Path(__file__).resolve().parents[2])
CUSTOM = "Custom"                                # iterations/Custom/<sample>/: the custom samples


def workspace() -> Path:
    return Path(os.environ.get("WORKSPACE") or "/workspace")


def data(*parts: str) -> Path:
    return ROOT.joinpath("data", *parts)


def iterations(*parts: str) -> Path:
    """iterations/<sample>/..., or iterations/Custom/<sample>/... for a custom sample (its folder exists there), or
    iterations/Custom/<sample>/experiments/<experiment sample>/... for a sample made as another sample's experiment (a
    folder there with its own sheets.json, e.g. PHerc0211_Custom's sheets with the roles swapped)."""
    base = ROOT / "iterations"
    if parts and not (base / parts[0]).exists():
        if (base / CUSTOM / parts[0]).is_dir():
            base = base / CUSTOM
        else:
            nested = sorted((base / CUSTOM).glob(f"*/experiments/{parts[0]}/sheets.json"))
            if nested:
                base = nested[0].parent.parent
    return base.joinpath(*parts)


def runs(*parts: str) -> Path:
    return Path(os.environ.get("INK_RUNS") or ROOT / "runs").joinpath(*parts)


def models(*parts: str) -> Path:
    return Path(os.environ.get("INK_MODELS") or workspace() / "models").joinpath(*parts)


def official_python() -> Path:
    """The official ScrollPrize/villa code's environment, which runs the 9 um model; INK_OFFICIAL_PYTHON overrides it
    (a machine without .venv-official, e.g. a Windows machine's conda environment with the villa package on its path)."""
    if os.environ.get("INK_OFFICIAL_PYTHON"):
        return Path(os.environ["INK_OFFICIAL_PYTHON"])
    return ROOT / ".venv-official" / "bin" / "python"


def official_recipe() -> Path:
    """The official 9 um training recipe, in the repository's copy of ScrollPrize/villa (villa/VENDORED.md; the 9 um
    model's fine-tune starts from it)."""
    return ROOT / "villa" / "vesuvius" / "src" / "vesuvius" / "ink_detection" / "configs" / "aligned21_hybrid_3d2d.json"


def config_file() -> Path:
    return ROOT / "config" / "iteration.yaml"
