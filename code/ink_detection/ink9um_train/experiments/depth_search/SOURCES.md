# depth_search: where each evaluation item comes from, and how to render it thick

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

Scouted 2026-10-12.

**Why the items must be re-rendered.** Each item holds about ±100–130 µm of depth around its surface, which is just
enough for the models' own window:
- the aligned items: 21 slices of 9.6 µm;
- the survey items: 28 slices of 9.362 µm;
- the Diamond render: 31 layers of 7.91 µm;
- Fragment 6: 21 slices of 9.6 µm, from 65 layers of 3.24 µm.

The official S3 surface volumes they were cut from hold only a little more: 109 planes of 2.399 µm (±131 µm), or 28 of
9.362 µm. The test reads up to ±118 µm away from the surface plus the window (±100 µm), so it needs about ±230 µm.
Every item is therefore rendered again from its scan and its mesh, with more planes. Its central planes must equal the
official render, which is the check (below).

| Item | Made from (as built for the sentinel) | Scan to render from (public) | Mesh | The check |
|---|---|---|---|---|
| PHerc0139 w016 region | `labels/aligned-scrollprizeorg-21slices/pherc0139-w016`: the official 9 µm preparer (S3 render level 2 in y, x = 4x; the centred 84 planes; 4-plane means → 21 slices) of `PHerc0139/segments/20250108000004-w029_2025010827/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr` (109 planes) | `s3://vesuvius-challenge-open-data/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr` | `…/mesh/20250108000004-on-20260102150214-2.399um.tifxyz` | the central 109 planes = the S3 render; the pooled central 21 = the item |
| PHerc0814 46527 region | aligned `pherc0814-46527`, from `PHerc0814/segments/20260226000000-46527_2um_try2/surface-volumes/2.399um-0.22m-78keV-volume-20260309142202.zarr` | `PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr` | `…/mesh/*-on-20260309142202-2.399um.tifxyz` | as above |
| PHerc1667 w029 region | aligned `pherc1667-w029`, from `PHerc1667/segments/20251212185248-w029_20251212185248662_flatboi/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr` | `PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr` | `…/mesh/*-on-20251217075048-2.399um.tifxyz` | as above |
| Paris 4 w02 fine | aligned `phercparis4-w02`, from `PHercParis4/segments/20231031143852/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr` | `PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr` | `…/mesh/*-on-20260411134726-2.4*um.tifxyz` | as above |
| PHerc0139 w016 survey | `coarse/PHerc0139/pherc0139-w016-c936`: the official S3 render `…/20250108000004-w029_2025010827/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr`, level 0, cropped `crop_yx [4739, 5912, 1741, 4201]`, 28 planes as they are; its labels registered onto it (`coarse.json`) | `PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr` | `…/mesh/20250108000004-on-20250728140407-9.362um.tifxyz` | the central 28 planes = the item |
| PHerc0814 46527 survey | `coarse/PHerc0814/pherc0814-46527-c936`: `…/20260226000000-46527_2um_try2/surface-volumes/9.362um-1.2m-113keV-volume-20250804134230.zarr`, crop `[831, 2180, 0, 1814]` | `PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr` | `…/mesh/*-on-20250804134230-9.362um.tifxyz` | as above |
| Paris 4 w02 Diamond | `gated/dls/phercparis4-w02-dls791`: our render (`ink9um-dls-render-v1`, `production_dls.py`), 31 layers 1 voxel apart, of the 7.91 µm scan along the S3 mesh | `https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/volumes_zarr_standardized/54keV_7.91um_Scroll1A.zarr` (public, HTTP 200) | `s3://…/PHercParis4/segments/20231031143852/mesh/20231031143852-on-20230205180739-7.91um.tifxyz` | the same code with more layers: the central 31 = the item |
| Fragment 6 (PHerc51Cr4Fr8) | `test/frag6`: resampled to 9.6 µm and 21 slices (`ink9um-fragment-resampled-21slice-v1`, source layers 2–64 of 65) from the 3.24 µm surface volume of the Vesuvius Challenge data server's fragment data | `https://dl.ash2txt.org/fragments/Frag6/PHerc51Cr4Fr8.volpkg/volumes_zarr/53keV_3.24um_.zarr` | the official surface processing `working/PHerc0051Cr04Fr08_53keV_3.24um/surface_processing/`: `result.ppm` (each pixel's 3-D point and normal), `result.obj`, the 65-layer `surface_volume/`, `inklabels.png`, `mask.png` | the central 65 layers = the official `surface_volume`; the resampled central 21 = the item |

**Checks (records in `results/records/` and `results/thick_checks/`):**
- **The official renderer's conventions, probed on one 128-px tile per scan** (`probe`): the official renders truncate
  (floor) and lay plane k at −(k − centre) along the mesh normal: centre 54 of 109 for the aligned renders, 13.5 of 28
  for the survey renders. All four aligned scans agree on sign and centre.

  | Scan | Identical values | Mean difference (grey levels) |
  |---|---|---|
  | PHerc0139 | 72 % | 0.44 |
  | PHerc0814 | 47 % | 1.26 |
  | PHerc1667 | 41 % | 1.56 |
  | Paris 4 | 41 % | 1.53 |
  | PHerc0139 survey | 52.5 % | – |

  The differences grow toward the outer planes (rounding in the C++ renderer) and with the scan's contrast.
- **The aligned items are rendered from the scans' level 1** (4.8 µm: 2 × 2 × 2 means). Level 0 would need 8.3 GB of
  chunks for one band of the smallest region. The preparer's 21 slices against the item:

  | Item | Correlation | Mean absolute difference (grey levels) |
  |---|---|---|
  | PHerc0139 region | 0.9991 | 1.29 |
  | PHerc0814 region | 0.975 | 2.50 (ours 1.1 darker; masked-scan pixels, see below) |
  | PHerc1667 region | 0.9989 | 1.71 |
  | Paris 4 w02 fine, part 0 | 0.9991 | 1.32 |
  | Paris 4 w02 fine, part 1 | – | 1.50 |

- **Diamond parts:** the same renderer as the item, so the item's layers come out identical (99.99 % of values) on all
  six parts.
- **Fragment 6:** correlation 0.994, mean |difference| 3.2 grey levels, no bias (level-1 scan, 6.48 µm).
- **PHerc0139 survey item, level 0:** the central planes 87 % identical, correlation 1.0; mean |difference| 1.55 over
  all 28 planes.
- **Fragment 6** (`probe_frag`, a 512 × 512 box at the canvas centre, level 1 = 6.48 µm): official layer l lies at
  +(l − 32) voxels along the per-pixel map's normal. Correlation with the official layers 0 / 16 / 32 / 48 / 64: 0.97 /
  0.97 / 0.97 / 0.84 / 0.83; with the sign reversed, only layer 32 (the surface) correlates.
- **The masked scans' zeros:**
  - On the PHerc0814 survey item, 3.4 % of the papyrus has zeros in our render (outside the scan's mask) where the
    official render has values. On the rest, the match is correlation 0.9999 and mean |difference| 2.1 grey levels,
    with no bias.
  - Such pixels are left out at every depth (`depth_search.depth_valid`). Share of the papyrus with a zero on some
    plane: PHerc0139 region 0.02 %, PHerc0814 region 1.2 %, PHerc1667 region 2.1 %, PHerc0139 survey 0.2 %, PHerc0814
    survey 3.7 %.
- **Consequence:** every depth, 0 included, is read from our render, so all readings share one renderer. Each item's
  difference to its official render is recorded, and the approaches also read the official render as it is.

**Notes:**
- **Renderer conventions.** Every S3 segment keeps its mesh mapped onto each scan (`<id>-on-<volume>-<pitch>.tifxyz`),
  so no transform between scans is needed. The official renderer's conventions are those of villa's
  `vesuvius.tifxyz_label_transfer.self_render_tifxyz`: XYZ and normals as `vc_render_tifxyz`, trilinear in ZYX, canvas
  pixel row r at grid row (r + 0.5) · stored_h / out_h. The S3 renders' pyramid levels keep z (level 2: y, x / 4).
- **Masked scans.** The scans on S3 are the `-masked` versions, zero outside the scroll. On the papyrus they equal the
  scans the renders came from; the check shows it.
- **Labels.** The aligned items' labels come from the production archive (`labels.tar.zst`, the four cases streamed
  out); the survey items' from `coarse/*/…_inklabels.zarr` and `test/blocks/*/labels.npz`; Fragment 6's from
  `test/frag6`; the Diamond render's from `gated/dls/…`.
