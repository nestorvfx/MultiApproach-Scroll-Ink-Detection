"""Every labelled object this package trains or validates on, and where it comes from.

Official `ink_9um` corpus (29 representations, scrollprize/datasets bucket `ink_9um/labels/`): the labels as
published, without the validation masks of pherc0139-w016, pherc0814-46527 and pherc1667-w029 (the official run's
online validation). Those regions lie outside the segments' supervision, so they are left out of training (0.66 cm2,
0.17 cm2 of it ink); `ink9um evaluate --on official-validation` scores them as scroll surfaces held out from both runs. Surface volumes are built as the corpus README says: the 24 aligned cases with the official 9 um preparer
from the 2.399 um S3 renders their label attributes name, the 5 native PHerc0139 cases copied from the native
9.362 um renders its table names.

Added here (never seen by `ink_9um`):
- PHerc0841 x3, PHerc0009B, PHerc0500P2: the official S3 renders (level 2 -> the official preparer) and the official
  S3 ink labels of 2026-09-18 (inklabels + supervision; their `validation.zarr` is not used — on 0841 and 0500P2 it
  covers most of the canvas and contains the supervision, so it is no held-out split), pooled onto the same grid
  with the official label policy (labels.py);
- Fragments 1-5: infrared-traced labels, 3.24 um scans (official dl.ash2txt data), resampled to 9.6 um and 21
  slices. They were built from an archive of that data (PRIVATE_REPO), deleted on 2026-10-01; the built
  fragments are in the prepared production dataset (PROD_DATA_REPO, fragments.tar.zst and test.tar.zst).

Validation: Fragment 6 (PHerc0051) only, never trained on — as for the dinovol model (ink_train TRAINING.md §7).

Depth order: `ink9um orient` scores the official models on each added item with its slices as stored and reversed;
all 10 added items and Fragment 6 face the official convention (stored order scores AUC 0.62-0.89, reversed ~0.5).

Not used: MAN5 (its labels sit on a canvas with an unpublished offset), P343p (ink-only labels, 65 layers at
2.215 um = 144 um < the 201.6 um the recipe reads), 500p2a (65 layers at 2.215 um, same depth problem).
"""
from __future__ import annotations

from dataclasses import dataclass

BUCKET = "scrollprize/datasets"
OFFICIAL_LABELS = "ink_9um/labels"
ALIGNED = "aligned-scrollprizeorg-21slices"
NATIVE = "native9-scrollprizeorg-21slices"
S3_BUCKET = "vesuvius-challenge-open-data"
S3 = f"https://{S3_BUCKET}.s3.amazonaws.com/"
PRIVATE_REPO = __import__("os").environ.get("INK9UM_FRAGMENT_REPO", "")   # the raw fragment archive (deleted 2026-10-01)
PROD_DATA_REPO = __import__("os").environ.get("INK9UM_DATA_REPO", "")   # the prepared prod1 dataset, built fragments included

OUTPUT_Z = 21            # slices of the recipe's input (17-of-21 window, jittered +-2)
OUTPUT_UM = 9.596        # the aligned corpus' pitch (2.399 um x 4)


@dataclass(frozen=True)
class Extra:
    """An official S3 segment with official ink labels that `ink_9um` did not use."""
    obj: str             # object (sample) name
    name: str            # segment folder name here
    scroll: str          # sampling group (batch quota key)
    render: str          # S3 prefix of the official surface volume (OME-Zarr, level 2 = 4x in y and x)
    labels: str          # S3 prefix of the label version folder (inklabels.zarr, supervision.zarr: Zarr v3)
    pitch_um: float

    @property
    def representation(self) -> str:
        return f"public_{str(self.pitch_um).replace('.', 'p')}_level2_zmean4:{self.name}"


EXTRA = (
    Extra("PHerc0841", "pherc0841-w00", "0841",
          "PHerc0841/segments/20260220213127-w00/surface-volumes/2.403um-0.22m-77keV-volume-20260319124803.zarr",
          "PHerc0841/segments/20260220213127-w00/ink-labels/2.403um-volume-20260319124803/20260918", 2.403),
    Extra("PHerc0841", "pherc0841-ag0144552896", "0841",
          "PHerc0841/segments/20260220214732-auto_grown_20260220144552896/surface-volumes/"
          "2.403um-0.22m-77keV-volume-20260319124803.zarr",
          "PHerc0841/segments/20260220214732-auto_grown_20260220144552896/ink-labels/2.403um-volume-20260319124803/"
          "20260918", 2.403),
    Extra("PHerc0841", "pherc0841-ag0174252405", "0841",
          "PHerc0841/segments/20260221022814-auto_grown_20260220174252405/surface-volumes/"
          "2.403um-0.22m-77keV-volume-20260319124803.zarr",
          "PHerc0841/segments/20260221022814-auto_grown_20260220174252405/ink-labels/2.403um-volume-20260319124803/"
          "20260918", 2.403),
    Extra("PHerc0009B", "pherc0009b-ag0055754487", "0009B",
          "PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/surface-volumes/"
          "2.401um-0.35m-77keV-volume-20250820154339.zarr",
          "PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/ink-labels/"
          "2.401um-volume-20250820154339/20260918", 2.401),
    Extra("PHerc0500P2", "pherc0500p2-1", "0500P2",
          "PHerc0500P2/segments/20250825181859--1/surface-volumes/2.215um-0.4m-111keV-volume-20250526151718.zarr",
          "PHerc0500P2/segments/20250825181859--1/ink-labels/2.215um-volume-20250526151718/20260918", 2.215),
)


@dataclass(frozen=True)
class Fragment:
    """A fragment with infrared-traced labels (official 3.24 um data; JPEG-XL layers + the official label PNGs)."""
    key: str             # folder name here
    folder: str          # path in the (deleted) private archive
    obj: str             # official object group
    role: str            # "train" or "validation"
    pitch_um: float = 3.24

    @property
    def representation(self) -> str:
        return f"fragment_3p24_resampled_9p6:{self.key}"


FRAGMENTS = (
    Fragment("frag1", "Frag1/PHercParis2Fr47/3.240um", "PHercParis2", "train"),
    Fragment("frag2", "Frag2/PHercParis2Fr143/3.240um", "PHercParis2", "train"),
    Fragment("frag3", "Frag3/PHercParis1Fr34/3.240um", "PHercParis1", "train"),
    Fragment("frag4", "Frag4/PHercParis1Fr39/3.240um", "PHercParis1", "train"),
    Fragment("frag5", "Frag5/PHerc1667Cr1Fr3/3.240um", "PHerc1667", "train"),
    Fragment("frag6", "Frag6/PHerc51Cr4Fr8/3.240um", "PHerc0051", "validation"),
)
# the official run's online-validation segments (ink_9um README): their validation-mask regions lie outside the
# segments' supervision, so neither that run nor ours trains on them — scored by `ink9um evaluate --on
# official-validation` as scroll surfaces held out from both
OFFICIAL_VALIDATION = ("pherc0139-w016", "pherc0814-46527", "pherc1667-w029")
FRAGMENT_SCROLL = "fragments"          # sampling group of the training fragments
VALIDATION_SCROLL = "PHerc0051"        # never in a training batch (no training patches)

# the official label transfer, from the ink_9um label attributes ("mapping_validity_policy")
LABEL_POLICY = {"relaxed": 128, "gate_px": 128, "min_blob": 16, "max_hole_mask": 512, "max_hole_ink": 16,
                "min_island": 1024}
