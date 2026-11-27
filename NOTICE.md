# NOTICE

Multi-approach ink detection for 9 µm scans of the Herculaneum scrolls (approaches A, B, C, D, D1). Copyright (c) 2026 Mihajlo Nestorović. Which licence covers which
part: [`LICENSE`](LICENSE). This file gives the attributions, the citations and the conditions that apply on top of
those licences.

## 1. Source data of the meshes, labels, renders and maps

The PHerc0211 meshes, labels, renders, ink maps and figures in this repository are adapted from the open data of
Vesuvius Challenge. The CT volume itself is not included.

- **Dataset:** Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul
  Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader,
  C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum Papyri*. Vesuvius Challenge.
- **Used:** PHerc0211, volume `20250821151803` (9.362 µm),
  `s3://vesuvius-challenge-open-data/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr`
- **Licence:** CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/ (https://scrollprize.org/data, "Licenses").
- **Changes:** two sheets of the volume traced and flattened, rendered, ink labels drawn on one of them and ink predicted
  on both. These results are licensed under CC BY-NC 4.0 (`LICENSE`).

## 2. Training data of the models

The models (A, B, C, D, D1, C's pretraining and the PHerc0211 fine-tunes) were trained on the data listed below. None of
it is included or redistributed here; `training/README.md` names each item and where to get it.

| Data | Terms |
|---|---|
| The official ink labels (`ink_9um` in the Hugging Face bucket `scrollprize/datasets`; the ink-labels dataset) | Vesuvius Challenge data agreement, https://dl.ash2txt.org/LICENSE.txt |
| Fragments 1-5 and the Diamond 7.91 µm renders (EduceLab-Scrolls Dataset, copyright EduceLab / University of Kentucky) | the same agreement, plus the citation terms in section 4 |
| Official surface volumes, renders and ink labels from `s3://vesuvius-challenge-open-data/`, and the CT of the 41 open-data volumes used for C's label-free pretraining | CC BY-NC 4.0, https://scrollprize.org/data |
| `r3d50_KM_200ep.pth`, the encoder initialisation of D and D1 (Hara, Kataoka & Satoh), https://github.com/kenshohara/3D-ResNets-PyTorch | MIT, Copyright (c) 2017 Kensho Hara; the notice is in `models/D_ink9um_all1-r3d50/LICENSE` |

Under the data agreement, Vesuvius Challenge "reserves the right to use in any way" all submissions and results
produced from its data. The licences of this repository do not limit that right.

## 3. Software and services used but not included

The PHerc0211 meshes were flattened with Volume Cartographer (VC3D) release tools from ScrollPrize/villa (GPL-3.0,
Copyright (C) 2023 EduceLab; https://github.com/ScrollPrize/villa/tree/main/volume-cartographer), run as separate
programs. The Kinetics encoder of D and D1 (`r3d50_KM_200ep.pth`) is not included; `models/pretrained/r3d50_KM_200ep/`
gives its source and checksum. Third-party code included in `code/` is listed in
[`code/THIRD_PARTY_NOTICES.md`](code/THIRD_PARTY_NOTICES.md).

## 4. Citing

Work that publishes or presents results based on this repository cites:

- the CT data: *Vesuvius Challenge - CT Scans of Herculaneum Papyri* (section 1);
- the EduceLab-Scrolls Dataset, which trained the models: "EduceLab-Scrolls" as the source of the data in the abstract;
  the reference Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). EduceLab-Scrolls:
  Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT. ArXiv [Cs.CV].
  https://doi.org/10.48550/arXiv.2304.02084; and an acknowledgement of the dataset as the data source in the methods
  section (https://dl.ash2txt.org/LICENSE.txt; https://scrollprize.org/data, "How to Cite").
