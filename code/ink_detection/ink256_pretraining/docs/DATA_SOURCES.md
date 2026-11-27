# Data sources for ink256 pretraining

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

_Inventory of every CT volume in the official open-data bucket and of the official surface information for each
volume. Measured 2026-10-05 from metadata and listings only. Tags: VERIFIED (read from the source or measured),
ESTIMATED (computed, method stated), UNVERIFIED (not checked)._

Sources used, all official:

- The bucket `s3://vesuvius-challenge-open-data/` (HTTPS mirror
  `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/`).
  - Its catalogue `metadata.json` (Last-Modified 2026-09-29 14:44 UTC, served gzip-encoded): 45 samples, 73 volumes,
    323 segments, 13 models.
  - Every volume's `.zattrs`, `.zgroup`, `metadata.json` / `transform.json` and the `.zarray` of all six levels.
- `https://data.aws.ash2txt.org/samples/…`: an access root that the catalogue names for 7 EduceLab-licensed Diamond
  volumes. Only their `.zarray` / `.zattrs` and HTML directory listings were read.
- The Hugging Face org `scrollprize`:
  - the model `scrollprize/surface_m7_nnunet` (card, file list);
  - the bucket `scrollprize/datasets`, `ink_9um/labels/…/.zattrs`.
- `github.com/ScrollPrize/villa` @ main, read 2026-10-05 for the normal-grid format: `GridStore.cpp`,
  `LineSegList.hpp`, `NormalGridVolume.cpp` and `vc_gen_normalgrids.cpp` under `volume-cartographer/`.
- Earlier listings of the same bucket (2026-09-22 … 27): a full level-0 listing of the 36 survey-tier volumes, every
  7.9–9.4 µm render plus the 28 labelled fine renders, and `s5cmd du` of the 22 prize m7 arrays and CT level 0.

Download budget: about 150 MB in all. Almost all of it is listings and metadata. Two data objects were fetched, only
to describe their encoding: one normal-grid file (1.07 MB) and one m7 chunk (67.8 KB). No CT chunk was read.

---

## 1. Summary

| scan type | volumes | samples | nominal TB (uint8 bbox) | stored L0 TB (exact + est.) | stored L0–L5 TB | stored L2 TB | with m7 | with normal grids | with `-on-` meshes |
|---|---|---|---|---|---|---|---|---|---|
| survey ESRF 8.64 / 9.36 µm | 32 | 30 | 34.76 | 9.12 (8.57 + 0.55) | 10.65 | 0.20 | 27 | 27 | 8 |
| Diamond 7.91 µm | 6 | 4 | 4.39 | 1.98 (1.98 + 0.00) | 2.28 | 0.02 | 0 | 0 | 4 |
| fine ESRF 2.2–2.4 µm | 23 | 17 | 573.47 | 143.53 (0.00 + 143.53) | 165.21 | 2.52 | 14 | 14 | 12 |
| super-res ESRF 1.129 µm | 5 | 5 | 147.88 | 81.18 (0.00 + 81.18) | 93.10 | 1.34 | 0 | 0 | 4 |
| Diamond 3.24 µm | 3 | 2 | 5.75 | 2.64 (0.00 + 2.64) | 3.05 | 0.05 | 0 | 0 | 1 |
| other | 4 | 2 | 1.97 | 0.60 (0.01 + 0.59) | 0.70 | 0.01 | 0 | 0 | 3 |
| **all** | **73** | 39 | 768.22 | **239.05** (10.56 + 228.49) | **274.99** | 4.15 | 41 | 41 | 32 |

- **73 CT volumes on 39 samples, 67 distinct scans** (VERIFIED, catalogue).
  - Six volumes are second exports of a scan that is already listed: four re-masked exports, two Paganin variants.
  - The 6 other samples are Fragments 1–6. They hold only photos; no CT is in the bucket (§3.5).
  - Every volume is masked, `uint8`, OME-Zarr v2 with levels 0–5, chunks 128³, unsharded.
  - All are uncompressed except one: PHerc0172 `20241024131838` uses blosc-zstd.
- **Stored size:** 239 TB at level 0 and about 275 TB over all levels.
  - Exact for 38 volumes: 10.56 TB at level 0. The fine and super-resolution volumes are estimated.
  - The ≈ 9.6 µm data this project reads is small:
    - survey level 0: 9.12 TB;
    - Diamond 7.91 µm level 0: 1.98 TB;
    - the 2.2–2.4 µm scans at level 2 (9.6 µm): 2.52 TB;
    - the 1.129 µm scans at level 3 (9.03 µm): ≈ 0.18 TB (0.09 TB listed exactly for four volumes; Paris 4
      ESTIMATED).
- **Official surface information:**
  - **m7** (`surface-m7`, model `20260413222639`, threshold 0.2) exists for 41 volumes:
    - at level 0 of 27 survey volumes;
    - at level 2 of 14 fine volumes.
  - **Two other surface predictions** exist: `surface-recto-090` on PHerc0139 9.362 µm, and
    `surface-recto-2um-ps256` (threshold 0.45, level 0) on PHerc Paris 4 2.4 µm.
  - **Normal grids** exist for 41 volumes: 40 derived from m7, 1 from the Paris 4 recto prediction.
  - **Lasagna fields:** 22 (14 at survey level 0, 8 at fine level 2), plus 10 `fibers` fields on 5 fine volumes.
  - **Umbilicus files** (control points of the scroll axis): 6.
  - **Meshes:** 903 official `-on-<volume>` tifxyz meshes (68.4 GB) on 32 volumes.
  - **Surface renders:** 693 `layers-zarr` and 4 `layers-tif`.
- **Total m7:** 574 GB.
  - Exact for 24 arrays: 445.8 GB.
  - ESTIMATED for 17 arrays: 128.7 GB.
- **Normal grids:** ≈ 0.78 TB (ESTIMATED from sampled file sizes). 0.39 TB of it is the Paris 4 recto store.
- **Nine volumes have no official surface information at all** (§3.3).

---

## 2. Every CT volume in the bucket

### 2.1 Properties common to all 73 volumes

All VERIFIED from the `.zarray` of each level and the catalogue.

- **Layout:**
  - `<sample>/volumes/<volume id>-<pitch>um[-<distance>m]-<keV>keV[-pagN]-masked.zarr/`;
  - an OME-NGFF 0.4 `multiscales` group: `.zattrs` with axes z, y, x without units, and scale `2^k` per level;
  - `metadata.json` with the scanner and processing record, plus `transform.json` on registered fine scans.
- **Levels:** 0–5 on every volume. Level k has shape `ceil(L0 / 2^k)` (checked on all 73 × 5 levels) and voxel size
  `2^k ×` the level-0 pitch.
- **Arrays:**
  - zarr v2, `dtype |u1`, order C, `fill_value 0`, `dimension_separator "/"`, no filters, no sharding;
  - chunks `[128, 128, 128]`, one object per chunk at key `<level>/<cz>/<cy>/<cx>`;
  - **uncompressed**: every stored chunk is exactly 2,097,152 bytes;
  - **one exception:** PHerc0172 `20241024131838` uses blosc zstd clevel 3 with shuffle 1.
- **Masking:**
  - Every volume is `…-masked.zarr`, made by the catalogue process `mask_layers_zarr_export`. The
    `mask-layers-sam2long` workflows apply SAM2 masks: `mask_scale 16`, dilation 1 (from the m7 `metadata.json`
    record of PHerc0125).
  - Voxels outside the mask are 0. Chunks entirely outside it are **not stored**: a GET returns 404 (VERIFIED) and the
    chunk reads as `fill_value` 0.
  - Stored fraction at level 0 is 9.5–56 % of the chunk grid (census).
- **Intensity:** float32 is windowed to uint16, then to uint8. The catalogue records this per volume as
  `target_window_f32_min/max` and `window_u16_min/max` under `creation.metadata`. The survey scans use
  [−0.03, 0.145].
- **Facility and recipe:** from the catalogue `scans[…].creation.metadata` and the volume names.
  - ESRF BM18 for every ESRF scan except the 0.55 µm nano-CT, which is ID11.
  - The ESRF survey scans are helical, 4.681 µm, binned 2× (`scanRadix …4.681um_113keV_1.2m_binmean_2…` in
    `metadata.json`). No unbinned 4.68 µm volume is in the bucket.
  - Diamond (DLS) scans do not state a propagation distance.

### 2.2 How the sizes were measured

| code | meaning |
|---|---|
| C | exact: full level-0 `ListObjectsV2` listing, census 2026-09-22 (only objects of chunk size counted) |
| L | exact: listed 2026-10-05 |
| E23 / E34 / E45 / E12 | ESTIMATED from the exact chunk counts N of two listed levels k and k+1 (see below) |
| Es | ESTIMATED: the same scan's exact census count × the ratio of the two volumes' exact level-2 counts (PHerc0139 Paganin variants) |
| ‡ | the next-coarser level pair predicts a value more than 25 % different: treat as ±40 % |
| * | levels 1–5 not listed (EduceLab host): total = level 0 × 1.169, the median of the S3 survey volumes |

**The estimator.** Write V_k = N_k · 8^k: the stored level-k chunks in level-0 chunk units.

- At chunk edge c = 2^k, V is linear in c while c is small against the object. Mask-boundary chunks add a shell
  proportional to c.
- V_0 is extrapolated from the two finest listed levels; levels below are extrapolated the same way.

How it was validated:

- On the 10 survey volumes where levels 2–3 were listed and level 0 is exact, E23 errs by:
  - −0.3 % on average (SD 9.4 %), range −16 … +22 %;
  - the worst cases are the small fragments 0343P and 0500P2.
- On two fine scans (0846A 2.403 µm, 1667 2.399 µm), one full z-slab was listed at every level 0–4. E34 per slab errs
  by −2.9 % and +0.9 %.
- E45 is used where level 3 was too large to list (9 big volumes). It is multiplied by 0.961: the median ratio
  E34 / E45 on the 2.2–2.4 µm scrolls that have both.
- Levels 1–2 of the survey volumes are interpolated between exact level 0 and exact level 3. This was checked against
  10 exact level-2 counts: −5.5 … +4.1 %.

**Expect about ±15 % on any E value, about ±40 % where marked ‡.**

### 2.3 The volumes

Types:

- A: ESRF survey (8.64 µm / 116 keV / 1.2 m and 9.362–9.366 µm / 113 keV / 1.2 m);
- B: Diamond (DLS) 7.91 µm, 53–54 keV;
- C: ESRF 2.2–2.4 µm (0.22–0.40 m);
- D: ESRF 1.129 µm;
- E: Diamond 3.24 µm;
- F: other.

GB are 10⁹ bytes. The "notes" column flags:

- the prize-eligible volumes (FL / FL+GP);
- re-exports of one scan;
- licences other than CC BY-NC 4.0.

Paths are relative to `s3://vesuvius-challenge-open-data/` unless marked as being on `data.aws.ash2txt.org`.

| # | sample | type | volume id | µm | keV | det. dist. | facility | shape z × y × x (L0) | L0 stored GB | L0 how | L2 stored GB | L0–L5 stored GB | notes | level-0 path (bucket-relative) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | PHerc0009B | A | `20250521125136` | 8.64 | 116 | 1.20 m | ESRF BM18 | 9598 × 7837 × 7837 | 64.0 | C | 2.2 | 78.0 | – | `PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr/0/` |
| 2 | PHerc0125 | A | `20250821151825` | 9.362 | 113 | 1.20 m | ESRF BM18 | 20840 × 8387 × 8387 | 332.4 | C | 6.9 | 387.4 | prize FL+GP | `PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/0/` |
| 3 | PHerc0139 | A | `20250728140407` | 9.362 | 113 | 1.20 m | ESRF BM18 | 20974 × 6621 × 6621 | 264.6 | C | 5.7 | 308.8 | – | `PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0/` |
| 4 | PHerc0139 | A | `20251107132835` | 9.362 | 113 | 1.20 m | ESRF BM18 | 20961 × 6621 × 6621 | 273.3 | Es | 5.8 | 319.3 | Paganin 0 recon of the scan of 20250728140407 | `PHerc0139/volumes/20251107132835-9.362um-1.2m-113keV-pag0-masked.zarr/0/` |
| 5 | PHerc0139 | A | `20251107135911` | 9.362 | 113 | 1.20 m | ESRF BM18 | 20961 × 6621 × 6621 | 273.3 | Es | 5.8 | 319.3 | Paganin 50 recon of the scan of 20250728140407 | `PHerc0139/volumes/20251107135911-9.362um-1.2m-113keV-pag50-masked.zarr/0/` |
| 6 | PHerc0175A | A | `20250521115057` | 8.64 | 116 | 1.20 m | ESRF BM18 | 12748 × 9363 × 9363 | 298.7 | C | 6.6 | 349.2 | prize FL | `PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr/0/` |
| 7 | PHerc0175B | A | `20250521125822` | 8.64 | 116 | 1.20 m | ESRF BM18 | 15897 × 9613 × 9613 | 511.7 | C | 10.4 | 594.4 | prize FL | `PHerc0175B/volumes/20250521125822-8.640um-1.2m-116keV-masked.zarr/0/` |
| 8 | PHerc0191 | A | `20250821151635` | 9.362 | 113 | 1.20 m | ESRF BM18 | 18977 × 8387 × 8387 | 378.3 | C | 8.1 | 441.2 | prize FL+GP | `PHerc0191/volumes/20250821151635-9.362um-1.2m-113keV-masked.zarr/0/` |
| 9 | PHerc0211 | A | `20250821151803` | 9.362 | 113 | 1.20 m | ESRF BM18 | 19416 × 7948 × 7948 | 269.7 | C | 6.0 | 315.4 | prize FL+GP | `PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0/` |
| 10 | PHerc0257 | A | `20250821151750` | 9.362 | 113 | 1.20 m | ESRF BM18 | 18872 × 8388 × 8388 | 264.5 | C | 5.8 | 309.0 | prize FL+GP | `PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr/0/` |
| 11 | PHerc0268 | A | `20251110183117` | 8.64 | 116 | 1.20 m | ESRF BM18 | 14833 × 12145 × 12145 | 736.2 | C | 14.3 | 853.6 | prize FL+GP | `PHerc0268/volumes/20251110183117-8.640um-1.2m-116keV-masked.zarr/0/` |
| 12 | PHerc0306B | A | `20250521133212` | 8.64 | 116 | 1.20 m | ESRF BM18 | 15898 × 8849 × 8849 | 340.6 | C | 7.4 | 397.5 | prize FL | `PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr/0/` |
| 13 | PHerc0343 | A | `20250521140437` | 8.64 | 116 | 1.20 m | ESRF BM18 | 17998 × 8595 × 8595 | 371.3 | C | 8.2 | 434.3 | prize FL | `PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked.zarr/0/` |
| 14 | PHerc0343P | A | `20250521134555` | 8.64 | 116 | 1.20 m | ESRF BM18 | 5398 × 5057 × 5057 | 16.8 | C | 0.6 | 20.6 | 555 stale non-chunk-size objects at L0 (15.9 GB) | `PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr/0/` |
| 15 | PHerc0358 | A | `20250821151737` | 9.362 | 113 | 1.20 m | ESRF BM18 | 14744 × 7783 × 7783 | 243.5 | C | 5.3 | 284.4 | prize FL+GP | `PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr/0/` |
| 16 | PHerc0483A | A | `20250521140913` | 8.64 | 116 | 1.20 m | ESRF BM18 | 15898 × 8849 × 8849 | 300.3 | C | 6.6 | 351.1 | prize FL | `PHerc0483A/volumes/20250521140913-8.640um-1.2m-116keV-masked.zarr/0/` |
| 17 | PHerc0483B | A | `20251124083638` | 8.64 | 116 | 1.20 m | ESRF BM18 | 11880 × 8343 × 8343 | 253.3 | C | 5.4 | 295.5 | prize FL | `PHerc0483B/volumes/20251124083638-8.640um-1.2m-116keV-masked.zarr/0/` |
| 18 | PHerc0490A | A | `20250521151210` | 8.64 | 116 | 1.20 m | ESRF BM18 | 11698 × 9101 × 9101 | 317.1 | C | 7.2 | 371.3 | prize FL | `PHerc0490A/volumes/20250521151210-8.640um-1.2m-116keV-masked.zarr/0/` |
| 19 | PHerc0490B | A | `20250521151215` | 8.64 | 116 | 1.20 m | ESRF BM18 | 10648 × 8343 × 8343 | 212.3 | C | 5.0 | 249.6 | prize FL | `PHerc0490B/volumes/20250521151215-8.640um-1.2m-116keV-masked.zarr/0/` |
| 20 | PHerc0500P2 | A | `20250820143440` | 9.362 | 113 | 1.20 m | ESRF BM18 | 7057 × 4196 × 4196 | 12.1 | C | 0.4 | 14.8 | – | `PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr/0/` |
| 21 | PHerc0800 | A | `20250521135224` | 8.64 | 116 | 1.20 m | ESRF BM18 | 24298 × 9867 × 9867 | 680.1 | C | 14.3 | 792.4 | prize FL+GP | `PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr/0/` |
| 22 | PHerc0813 | A | `20250821151723` | 9.362 | 113 | 1.20 m | ESRF BM18 | 16993 × 7947 × 7947 | 280.0 | C | 5.8 | 325.8 | prize FL+GP | `PHerc0813/volumes/20250821151723-9.362um-1.2m-113keV-masked.zarr/0/` |
| 23 | PHerc0814 | A | `20250804134230` | 9.362 | 113 | 1.20 m | ESRF BM18 | 19390 × 5784 × 5784 | 189.9 | C | 4.2 | 222.1 | – | `PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr/0/` |
| 24 | PHerc0826 | A | `20250821151701` | 9.362 | 113 | 1.20 m | ESRF BM18 | 16920 × 8169 × 8169 | 217.2 | C | 5.1 | 254.9 | prize FL+GP | `PHerc0826/volumes/20250821151701-9.362um-1.2m-113keV-masked.zarr/0/` |
| 25 | PHerc0841 | A | `20250821151531` | 9.366 | 113 | 1.20 m | ESRF BM18 | 19400 × 7703 × 7703 | 275.9 | C | 6.1 | 322.5 | – | `PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0/` |
| 26 | PHerc0846A | A | `20250728152254` | 9.362 | 113 | 1.20 m | ESRF BM18 | 14019 × 7726 × 7726 | 204.9 | C | 4.5 | 239.3 | prize FL | `PHerc0846A/volumes/20250728152254-9.362um-1.2m-113keV-masked.zarr/0/` |
| 27 | PHerc0846B | A | `20250804142305` | 9.362 | 113 | 1.20 m | ESRF BM18 | 13926 × 7859 × 7859 | 219.2 | C | 5.0 | 257.1 | prize FL | `PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr/0/` |
| 28 | PHerc1203 | A | `20250820131727` | 9.362 | 113 | 1.20 m | ESRF BM18 | 18977 × 6844 × 6844 | 266.3 | C | 5.6 | 310.3 | prize FL+GP | `PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/0/` |
| 29 | PHerc1218 | A | `20250521120456` | 8.64 | 116 | 1.20 m | ESRF BM18 | 23247 × 7593 × 7593 | 274.1 | C | 6.5 | 322.2 | prize FL+GP | `PHerc1218/volumes/20250521120456-8.640um-1.2m-116keV-masked.zarr/0/` |
| 30 | PHerc1447 | A | `20250521151220` | 8.64 | 116 | 1.20 m | ESRF BM18 | 24297 × 8343 × 8343 | 387.3 | C | 8.7 | 453.3 | – | `PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0/` |
| 31 | PHerc1451 | A | `20250521151225` | 8.64 | 116 | 1.20 m | ESRF BM18 | 17998 × 5815 × 5815 | 147.0 | C | 3.7 | 173.4 | – | `PHerc1451/volumes/20250521151225-8.640um-1.2m-116keV-masked.zarr/0/` |
| 32 | PHerc1545 | A | `20250821151648` | 9.362 | 113 | 1.20 m | ESRF BM18 | 20961 × 7506 × 7506 | 243.7 | C | 5.3 | 284.7 | prize FL+GP | `PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/0/` |
| 33 | PHerc0172 | B | `20241024131838` | 7.91 | 53 | – | DLS | 21000 × 6700 × 9100 | 540.3 (blosc-zstd) | C | 8.1 | 606.5 | older export, blosc-zstd chunks | `PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr/0/` |
| 34 | PHerc0172 | B | `20241024131839` | 7.91 | 53 | – | DLS | 20820 × 6700 × 9100 | 621.6 | C | 11.8 | 718.8 | re-export (raw) of 20241024131838 | `PHerc0172/volumes/20241024131839-7.910um-53keV-masked.zarr/0/` |
| 35 | PHerc0332 | B | `20231117143551` | 7.91 | 53 | – | DLS | 9777 × 3550 × 3400 | 63.0 | C | – | 73.6* | EduceLab licence | **data.aws.ash2txt.org:** `samples/PHerc0332/volumes/20231117143551-7.910um-53keV-masked.zarr/0/` |
| 36 | PHerc1667 | B | `20231117161658` | 7.91 | 53 | – | DLS | 11173 × 3340 × 3440 | 55.8 | C | – | 65.1* | EduceLab licence | **data.aws.ash2txt.org:** `samples/PHerc1667/volumes/20231117161658-7.910um-53keV-masked.zarr/0/` |
| 37 | PHercParis4 | B | `20230205180739` | 7.91 | 54 | – | DLS | 14258 × 7888 × 8096 | 385.4 | C | – | 450.4* | EduceLab licence | **data.aws.ash2txt.org:** `samples/PHercParis4/volumes/20230205180739-7.910um-54keV-masked.zarr/0/` |
| 38 | PHercParis4 | B | `20230206171837` | 7.91 | 54 | – | DLS | 10529 × 7812 × 8316 | 314.2 | C | – | 367.2* | EduceLab licence | **data.aws.ash2txt.org:** `samples/PHercParis4/volumes/20230206171837-7.910um-54keV-masked.zarr/0/` |
| 39 | PHerc0009B | C | `20250820154339` | 2.401 | 77 | 0.35 m | ESRF BM18 | 29112 × 28259 × 28259 | 1,548.2 | E23 | 32.1 | 1,801.6 | older mask of the scan of 20260319104112 | `PHerc0009B/volumes/20250820154339-2.401um-0.3m-77keV-masked.zarr/0/` |
| 40 | PHerc0009B | C | `20260319104112` | 2.401 | 77 | 0.35 m | ESRF BM18 | 29112 × 28259 × 28259 | 1,463.9 | E23 | 28.1 | 1,694.1 | newer mask of the scan of 20250820154339 | `PHerc0009B/volumes/20260319104112-2.401um-0.3m-77keV-masked.zarr/0/` |
| 41 | PHerc0139 | C | `20250820105138` | 2.403 | 77 | 0.22 m | ESRF BM18 | 19393 × 26105 × 26105 | 3,315.0 | E34 | 58.9 | 3,817.5 | re-export pair with 20260319133554 | `PHerc0139/volumes/20250820105138-2.403um-0.2m-77keV-masked.zarr/0/` |
| 42 | PHerc0139 | C | `20250822062710` | 2.403 | 77 | 0.22 m | ESRF BM18 | 15137 × 26061 × 26061 | 3,507.6 | E34 | 61.2 | 4,034.6 | re-export pair with 20260319133050 | `PHerc0139/volumes/20250822062710-2.403um-0.2m-77keV-masked.zarr/0/` |
| 43 | PHerc0139 | C | `20260102150214` | 2.399 | 78 | 0.22 m | ESRF BM18 | 76953 × 26511 × 26511 | 12.94 TB | E45 | 233.9 | 14.92 TB | – | `PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/0/` |
| 44 | PHerc0139 | C | `20260319133050` | 2.403 | 77 | 0.22 m | ESRF BM18 | 15137 × 26061 × 26061 | 3,569.1 | E34 | 62.0 | 4,104.3 | re-export of scan 20250720235903 (= 20250822062710) | `PHerc0139/volumes/20260319133050-2.403um-0.2m-77keV-masked.zarr/0/` |
| 45 | PHerc0139 | C | `20260319133554` | 2.403 | 77 | 0.22 m | ESRF BM18 | 19368 × 26105 × 26105 | 3,363.1 | E34 | 58.9 | 3,869.3 | re-export of scan 20250722040659 (= 20250820105138) | `PHerc0139/volumes/20260319133554-2.403um-0.2m-77keV-masked.zarr/0/` |
| 46 | PHerc0332 | C | `20251211183505` | 2.399 | 78 | 0.22 m | ESRF BM18 | 33592 × 15761 × 15761 | 1,983.1 | E34‡ | 35.7 | 2,285.3 | – | `PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/0/` |
| 47 | PHerc0343P | C | `20260304131111` | 2.215 | 111 | 0.40 m | ESRF BM18 | 20714 × 13155 × 13155 | 564.3 | E23 | 12.6 | 660.3 | – | `PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr/0/` |
| 48 | PHerc0500P2 | C | `20250526151718` | 2.215 | 111 | 0.40 m | ESRF BM18 | 28096 × 18209 × 18209 | 452.6 | E23 | 11.0 | 533.2 | – | `PHerc0500P2/volumes/20250526151718-2.215um-0.4m-111keV-masked.zarr/0/` |
| 49 | PHerc0814 | C | `20260309142202` | 2.399 | 78 | 0.22 m | ESRF BM18 | 74568 × 23891 × 23891 | 9,020.9 | E45 | 164.7 | 10.41 TB | – | `PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr/0/` |
| 50 | PHerc0841 | C | `20260319124803` | 2.403 | 77 | 0.22 m | ESRF BM18 | 15121 × 30469 × 30469 | 2,768.4 | E34 | 48.8 | 3,186.3 | – | `PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr/0/` |
| 51 | PHerc0846A | C | `20260319102732` | 2.403 | 77 | 0.22 m | ESRF BM18 | 15137 × 29587 × 29587 | 3,643.6 | E34 | 64.1 | 4,193.4 | – | `PHerc0846A/volumes/20260319102732-2.403um-0.2m-77keV-masked.zarr/0/` |
| 52 | PHerc1203 | C | `20260319130212` | 2.403 | 77 | 0.22 m | ESRF BM18 | 15137 × 26493 × 26493 | 2,569.3 | E34 | 44.5 | 2,954.1 | – | `PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked.zarr/0/` |
| 53 | PHerc1299 | C | `20260309130042` | 2.399 | 78 | 0.22 m | ESRF BM18 | 49233 × 20579 × 20579 | 2,532.0 | E34 | 48.8 | 2,931.3 | – | `PHerc1299/volumes/20260309130042-2.399um-0.2m-78keV-masked.zarr/0/` |
| 54 | PHerc1451 | C | `20260319101107` | 2.399 | 78 | 0.22 m | ESRF BM18 | 59944 × 20811 × 20811 | 4,414.5 | E45 | 84.2 | 5,108.0 | – | `PHerc1451/volumes/20260319101107-2.399um-0.2m-78keV-masked.zarr/0/` |
| 55 | PHerc1667 | C | `20251217075048` | 2.399 | 78 | 0.22 m | ESRF BM18 | 37076 × 15229 × 15229 | 1,985.2 | E34 | 37.0 | 2,293.1 | – | `PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/0/` |
| 56 | PHercMAN5 | C | `20260311104824` | 2.399 | 78 | 0.22 m | ESRF BM18 | 31640 × 17495 × 17495 | 1,455.2 | E34‡ | 27.5 | 1,682.5 | – | `PHercMAN5/volumes/20260311104824-2.399um-0.2m-78keV-masked.zarr/0/` |
| 57 | PHercMANB | C | `20260323091048` | 2.399 | 78 | 0.22 m | ESRF BM18 | 72681 × 26723 × 26723 | 22.45 TB | E45 | 391.7 | 25.83 TB | – | `PHercMANB/volumes/20260323091048-2.399um-0.2m-78keV-masked.zarr/0/` |
| 58 | PHercMANBp | C | `20251216152116` | 2.399 | 78 | 0.22 m | ESRF BM18 | 17148 × 12577 × 12577 | 83.9 | E12 | 2.5 | 100.7 | – | `PHercMANBp/volumes/20251216152116-2.399um-0.2m-78keV-masked.zarr/0/` |
| 59 | PHercParis3 | C | `20260427095331` | 2.4 | 78 | 0.22 m | ESRF BM18 | 68417 × 42403 × 42403 | 40.67 TB | E45 | 680.0 | 46.68 TB | – | `PHercParis3/volumes/20260427095331-2.400um-0.2m-78keV-masked.zarr/0/` |
| 60 | PHercParis4 | C | `20260323153942` | 2.4 | 137 | 0.22 m | ESRF BM18 | 6625 × 8431 × 8431 | 371.1 | E34 | 6.8 | 428.1 | partial-height scan | `PHercParis4/volumes/20260323153942-2.400um-0.2m-137keV-masked.zarr/0/` |
| 61 | PHercParis4 | C | `20260411134726` | 2.4 | 78 | 0.22 m | ESRF BM18 | 75784 × 32693 × 32693 | 18.86 TB | E45 | 328.2 | 21.70 TB | – | `PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/0/` |
| 62 | PHerc0139 | D | `20260413113053` | 1.129 | 59 | 0.22 m | ESRF BM18 | 19297 × 35971 × 32318 | 12.74 TB | E34 | 212.0 | 14.62 TB | – | `PHerc0139/volumes/20260413113053-1.129um-0.2m-59keV-masked.zarr/0/` |
| 63 | PHerc0814 | D | `20260521123630` | 1.129 | 59 | 0.22 m | ESRF BM18 | 46721 × 22078 × 20284 | 14.39 TB | E34 | 234.3 | 16.48 TB | – | `PHerc0814/volumes/20260521123630-1.129um-0.2m-59keV-masked.zarr/0/` |
| 64 | PHerc1667 | D | `20260323082859` | 1.129 | 59 | 0.22 m | ESRF BM18 | 42209 × 22122 × 20276 | 11.37 TB | E34 | 188.0 | 13.04 TB | – | `PHerc1667/volumes/20260323082859-1.129um-0.2m-59keV-masked.zarr/0/` |
| 65 | PHercMANBp | D | `20260427100434` | 1.129 | 59 | 0.22 m | ESRF BM18 | 35024 × 22137 × 20286 | 707.6 | E23 | 15.6 | 827.0 | – | `PHercMANBp/volumes/20260427100434-1.129um-0.2m-59keV-masked.zarr/0/` |
| 66 | PHercParis4 | D | `20260608103018` | 1.129 | 78 | 0.23 m | ESRF BM18 | 59969 × 36006 × 32354 | 41.97 TB | E45 | 694.6 | 48.13 TB | – | `PHercParis4/volumes/20260608103018-1.129um-0.2m-78keV-masked.zarr/0/` |
| 67 | PHerc0332 | E | `20231027191953` | 3.24 | 53 | – | DLS | 22929 × 9414 × 9414 | 768.5 | E34‡ | 15.2 | 891.3 | EduceLab licence | **data.aws.ash2txt.org:** `samples/PHerc0332/volumes/20231027191953-3.240um-53keV-masked.zarr/0/` |
| 68 | PHerc0332 | E | `20231201141544` | 3.24 | 70 | – | DLS | 22929 × 9414 × 9414 | 768.8 | E34‡ | 15.0 | 890.9 | EduceLab licence | **data.aws.ash2txt.org:** `samples/PHerc0332/volumes/20231201141544-3.240um-70keV-masked.zarr/0/` |
| 69 | PHerc1667 | E | `20231107190228` | 3.24 | 88 | – | DLS | 26132 × 7960 × 8120 | 1,099.9 | E34‡ | 19.1 | 1,264.9 | EduceLab licence | **data.aws.ash2txt.org:** `samples/PHerc1667/volumes/20231107190228-3.240um-88keV-masked.zarr/0/` |
| 70 | PHerc0500P2 | F | `20250528085330` | 4.317 | 111 | 1.20 m | ESRF BM18 | 15838 × 9423 × 9423 | 70.7 | E23 | 2.9 | 88.1 | – | `PHerc0500P2/volumes/20250528085330-4.317um-1.2m-111keV-masked.zarr/0/` |
| 71 | PHerc0500P2 | F | `20250821110041` | 0.55 | 65.35 | 0.07 m | ESRF ID11 | 12320 × 10813 × 3891 | 520.2 | E34 | 8.8 | 597.1 | nano-CT ROI (ID11) | `PHerc0500P2/volumes/20250821110041-0.550um-0.1m-65keV-masked.zarr/0/` |
| 72 | PHercParis4 | F | `20260310170716` | 45.532 | 74 | 11.00 m | ESRF BM18 | 4071 × 2264 × 2264 | 4.5 | L | 0.2 | 5.4 | – | `PHercParis4/volumes/20260310170716-45.532um-11.0m-74keV-masked.zarr/0/` |
| 73 | PHercParis4 | F | `20260310173927` | 45.532 | 110 | 11.00 m | ESRF BM18 | 4066 × 2264 × 2264 | 4.5 | L | 0.2 | 5.5 | – | `PHercParis4/volumes/20260310173927-45.532um-11.0m-110keV-masked.zarr/0/` |

Notes on the table (all VERIFIED unless tagged):

- **Shapes are from the `.zarray`.**
  - The catalogue has no shape for PHerc0343P 8.64 µm or for the three PHerc0500P2 volumes.
  - The catalogue says `[14369, 7888, 8096]` for PHercParis4 `20230205180739`. The `.zarray` on the EduceLab host says
    `[14258, 7888, 8096]`, so read the `.zarray`.
- **PHerc0343P `20250521134555`:** besides its 7,988 chunks, level 0 holds 555 stale objects at chunk keys (15.9 GB).
  They do not have the 2 MiB chunk size and come from an earlier chunking (census). A reader must reject any object
  whose size is not 2,097,152 bytes. Levels 2–5 are clean (listed 2026-10-05).
- **Re-exports of one scan** (the catalogue's `scan_id`):
  - PHerc0139 `20250820105138` / `20260319133554` and `20250822062710` / `20260319133050`: two 2.403 µm scans, each
    exported twice;
  - PHerc0009B `20250820154339` / `20260319104112`: re-masked;
  - PHerc0172 `20241024131838` (blosc) / `20241024131839` (raw);
  - PHerc0139 `20250728140407` and its Paganin 0 / Paganin 50 reconstructions `20251107132835` / `20251107135911`.
    The catalogue gives an identity affine between them. The z length differs by 13 slices (20,974 vs 20,961), so z
    alignment at the top is UNVERIFIED.
  - **Read only one volume per scan**, or the same papyrus enters pretraining twice.
- **The two PHerc0139 2.403 µm scans are pieces of the scroll.** By the catalogue affines:
  - scan `20250722040659` spans z ≈ 3,100–8,070 of the 9.362 µm volume;
  - scan `20250720235903` spans z ≈ 8,930–12,820 (ESTIMATED from the affine offsets and scales).
- **The 1.129 µm volumes** are fields of view inside the scroll: 23–41 mm wide and 22–68 mm high. They are only
  useful here at level 3 (9.03 µm).
- **The 0.55 µm PHerc0500P2 volume** is an ID11 nano-CT region: 100 % of its coarse chunks are stored.
- **Seven volumes are EduceLab-licensed and not in the S3 bucket:**
  - the four 7.91 µm Diamond volumes of PHerc0332, PHerc1667 and PHercParis4 ×2;
  - the three 3.24 µm volumes.

  They are served from `https://data.aws.ash2txt.org/samples/…`, which the catalogue lists as their only access root.
  The 45.5 µm and 137 keV Paris 4 volumes are on both hosts.
- **Transforms between volumes of one sample:** the catalogue holds 3 × 4 affines in
  `samples[s].sample.properties.volume_transforms`, and per volume in `volumes[v].properties.transforms`.
  - They map **(x, y, z) level-0 voxels to (x, y, z) level-0 voxels**; landmark and bbox ranges match x, y, z order.
  - They are given for every volume of PHerc0139, 0172, 0332, 0343P, 0500P2, 0814, 0841, 1667 and MANBp.
  - PHerc0009B has them for all but `20260319104112`, a re-mask of the same scan as `20250820154339` with the same
    shape.
  - Paris 4 has them for all but `20230206171837` and `20260310173927`.
  - **None exist for PHerc0846A, PHerc1203 or PHerc1451:** their 2.4 µm scans are not registered to their survey
    scans.

---

## 3. Official surface information per volume

### 3.1 Formats

**m7 (official recto surface prediction).** VERIFIED: the `.zarray` of all 41, `metadata.json` of PHerc0125, one
decoded chunk.

- Path:
  `<sample>/representations/predictions/surfaces/<volume id>-surface-20260413222639-surface-m7-L<lvl>-th0.2.zarr/`.
- `L<lvl>` is the CT level the model ran on: 0 for the survey scans, 2 for the 2.2–2.4 µm scans. The m7 level 0 has
  exactly the shape of that CT level.
  - Example: the m7 L2 of Paris 4 is `[18946, 8174, 8174]` = CT level 2.
  - So m7 L2 voxel (z, y, x) covers CT level-0 voxels 4z … 4z+3, and likewise in y and x.
- Six OME levels (nearest-neighbour downsampling); zarr v2; chunks **192³**; `|u1`; **blosc zstd clevel 1 shuffle 1**;
  `fill_value 0`; separator `/`.
- Values are **0 / 255**. A decoded chunk `0/50/13/10` of PHerc0125 held 6,731,469 zeros and 346,419 values of 255.
  Only non-empty chunks are stored.
- The m7 L0 `metadata.json` records:
  - the model path `s3://scrollprize-reconstruction/models/m7_nnunet/`;
  - `disable_tta: true` (catalogue `tta: none`; the Paris 4 m7 L2 says `tta: mirroring`);
  - `threshold_value 0.2`;
  - the source CT path.
- The catalogue's `creation_info` says `zarr_compressor: lz4, level 7`, which disagrees with the `.zarray`. Trust the
  `.zarray`.
- Catalogue model `20260413222639-surface-m7`: nnU-Net ResEnc-L (`nnUNetResEncUNetLPlans`), 3d_fullres 192³,
  786 training volumes.
- The same network is public as **`scrollprize/surface_m7_nnunet`** on Hugging Face: Apache-2.0, not gated,
  `fold_0/checkpoint_best.pth` 820,473,701 B, plus `plans.json`, `dataset.json`, `dataset_fingerprint.json`.

**Other surface predictions.**

- PHerc0139 `20250728140407-surface-20250701154204-surface-recto-090.zarr`:
  - model `surface-recto-090`, nnU-Net `Dataset090_CEDCrops`;
  - 128³ blosc-zstd chunks, same shape as CT level 0;
  - `meta.json` instead of `metadata.json`; no threshold in the name.
- PHercParis4 `20260411134726-surface-20260413141734-surface-recto-2um-ps256-L0-th0.45.zarr`:
  - villa `NetworkFromConfig`, MedialSurfaceRecall loss;
  - CT level 0 of the 2.4 µm scan, 256³ chunks, threshold 0.45, `tta mirroring`.

**Normal grids** (`<same stem>.normal-grids/`). VERIFIED: one file parsed, villa source read.

- Contents:
  - `metadata.json`: `grid-step 64`, `spiral-step 20`, `prune-min-length-px 20`, `sparse-volume 1`, `input-level 0`;
  - three directories `xy/`, `xz/`, `yz/` with one file **`%06d.grid` per slice** of the m7's level 0:
    - `xy/` is indexed by z, `xz/` by y, `yz/` by x;
    - empty slices are 0-byte files;
  - `*_img/` JPEG previews.
- Each `.grid` is a villa `GridStore` (`volume-cartographer/core/src/GridStore.cpp`), **big-endian**:
  - **Header:** 13 × uint32 — magic `0x56434753` ("VCGS"), version 3, bounds x, y, w, h, cell size (64), number of
    buckets, number of paths, buckets offset, paths offset, JSON-meta offset, JSON-meta size.
  - **Buckets:** a 64-px spatial index of path ids.
  - **Paths:** each is uint32 start x, uint32 start y, uint32 n, then n **int8** bytes of (dx, dy) steps
    (`LineSegList`).
- **What the paths are:** the m7 surface traced in that slice — the binary slice is thinned to a skeleton, polylines
  shorter than 20 px are pruned, and the rest are resampled every 20 px.
  - The generator (`vc_gen_normalgrids`) describes the output as "traced skeleton paths with normal information".
  - **The normal is not stored as a number:** it is the in-plane perpendicular of the polyline. The sign
    (recto / verso side) is not encoded (UNVERIFIED beyond the source read).
- **Coordinates** are integer pixels of the m7 level 0, i.e. of CT level `L<lvl>`. Multiply by 4 for an L2 product
  to get CT level 0.
- **Example** (VERIFIED by parsing): `xz/004000.grid` of PHerc0125:
  - 1,067,848 B; bounds (0, 0, 8387, 20840), i.e. x by z;
  - 25,301 paths, 167,049 points, steps of 20 px.
- **Size:** the sampled means are 0.15–0.9 MB per slice file, i.e. 8–29 GB per survey volume (ESTIMATED: 120
  sampled files per store).

**Lasagna fields** (`representations/predictions/lasagna/<volume id>-lasagna-20260419180421[-L2]/`). VERIFIED:
listings and the JSON.

- `<name>.lasagna.json` (`version 2`, `base_shape_zyx` = CT level 0) and four OME-Zarr groups:
  - `cos` at `scaledown` 1 (L0 products) or 3 (L2 products);
  - `grad_mag`, `nx`, `ny` at `scaledown` 2 / 4;
  - `grad_mag_encode_scale 1000`, `grad_mag_factor` 1.0 (L0) or 0.25 (L2);
  - `scaledown s` means 2^s × CT level 0 (`base_shape_zyx`), e.g. `cos` of an L2 product is at 8× = 19.2 µm on a
    2.4 µm scan.
- Model `20260419180421-lasagna` = `scrollprize/lasagna` on Hugging Face (MIT).
- Sizes were not measured.

**Fibers** (`representations/predictions/fibers/<volume id>-fibers-<model>-L1/`):

- `presence`, `nx`, `ny` OME-Zarr groups at scaledown 3–4; chunks 64³; blosc zstd 3; `|u1` (read for PHerc0139,
  model `20260915212757`);
- an `inference.json` with sha256 per level;
- models `20260801084232` and `20260915212757` (`scrollprize/lasagna-fiber`);
- present on 5 volumes: PHerc0139 2.399, 0332 2.399, 1299, 1451 2.399, Paris 4 2.4.

**Umbilicus** (`representations/umbilicus/<volume id>-umbilicus-<revision>.json`, 4–28 kB):

- `{"control_points": [{"x","y","z","score"}, …], "metadata"}`: the scroll axis traced in WebKnossos, in level-0 voxels;
- present on PHerc0125, 0211, 0826 (survey), 0139 2.399, 0332 2.399, Paris 4 2.4.

**Segments and meshes** (`<sample>/segments/<seg id>-<name>/`). VERIFIED: the catalogue, listings, one mesh read.

- `mesh/<seg id>-on-<volume id>-<pitch>um.tifxyz/` holds **the segment registered into that volume's frame**: x.tif,
  y.tif, z.tif and meta.json.
  - Each tif is **float32, uncompressed, invalid node = −1**. Values are **(x, y, z) level-0 voxels of that volume**,
    with `meta.json` `bbox` `[[xmin, ymin, zmin], [xmax, ymax, zmax]]`.
  - `scale [0.05, 0.05]`: one grid node per 20 voxels.
  - Checked: the PHerc0814 46527 mesh on `20250804134230` spans x 1555–3289, y 2040–3977, z 2425–4375, inside
    `[19390, 5784, 5784]`.
  - The catalogue type is `tifxyz-transformed`: 903 meshes, 68.37 GB (listed).
- `mesh/intermediate/` holds the segment as traced: `tifxyz_original` / `tifxyz_normalized` / `tifxyz_flattened` and
  the `_original` / `_normalized` / `_flattened.obj`.
  - "Traced on" in the tables is the catalogue's `original_volume_id`.
  - Some originals are on a downsampled grid: `properties.original_volume_downscale`, e.g. 4 for the PHerc0139
    2.399 µm segments.
- **The catalogue also gives `properties.volume_coverage`** per segment and per volume of the sample: the segment's
  bbox mapped through the affine (`bbox_transformed`, (x, y, z) level-0 voxels) and an `overlap_ratio`. This covers
  volumes that have no `-on-` mesh.
- `surface-volumes/<pitch>um-…-volume-<volume id>.zarr`: official renders (`layers-zarr`), uint8, mostly uncompressed:
  - 28–31 layers on 7.9–9.4 µm volumes;
  - 109–118 layers on 2.2–2.4 µm volumes;
  - `-L1` renders at level 1 of the 1.129 µm volumes;
  - 6 layers at 45 µm.

  Totals by render pitch (every `.zarray` read on 2026-09-22, nominal bytes):

  | render pitch | renders | stored size |
  |---|---|---|
  | 1.129 µm | 129 | 57.35 TB nominal |
  | 2.2–2.4 µm | 231 | 84.11 TB nominal; the 28 labelled ones are 4.09 TB stored (measured) |
  | 4.3 µm | 46 | 0.16 TB nominal |
  | 7.9–9.4 µm | 206 | **482.5 GB stored** (measured, 2026-09-22) |
  | 45 µm | 81 | 0.01 TB nominal |

- Labels are not needed here; `ink-labels/<pitch>um-volume-<id>/<set>/` holds `inklabels`, `supervision` and
  `validation` zarrs (v3).

### 3.2 Per volume

Column notes:

- m7 sizes:
  - **du**: `s5cmd du`, 2026-09-27;
  - **L**: full listing, 2026-10-05;
  - **E**: ESTIMATED as 5.93 % of the CT stored bytes at the m7's level. That is the median m7 / CT ratio of the 22 du
    pairs (range 4.43–6.55 %). The two listed cases give 6.17 % (0814) and 5.8 % (0846A L2).
- Normal grids: ESTIMATED as slice count × the mean size of 120 sampled files per store.
- "Segments traced on it" counts catalogue segments whose `original_volume_id` is this volume.

| volume | surface predictions (level of the CT, threshold, model) | m7 stored GB (its level 0) | normal grids (est. GB) | lasagna / fibers | umbilicus | segments traced on it | official `-on-` meshes in its frame (count, size) | S3 surface renders on it |
|---|---|---|---|---|---|---|---|---|
| PHerc0009B `20250521125136` (8.64 µm) | **none** | – | – | – | – | 18 | 18, 19 MB | 18 zarr (15.0 GB stored) |
| PHerc0125 `20250821151825` (9.362 µm) | m7 L0 th0.2 | 18.3 (du) | L0 ~14.4 | lasagna L0 | yes | – | – | – |
| PHerc0139 `20250728140407` (9.362 µm) | recto-090 (model 20250701154204; level/threshold not in name); m7 L0 th0.2 | ~15.7 (E) | L0 ~9.6 | – | – | – | 38, 62 MB | 38 zarr (50.9 GB stored) |
| PHerc0139 `20251107132835` (9.362 µm) | **none** | – | – | – | – | – | – | – |
| PHerc0139 `20251107135911` (9.362 µm) | **none** | – | – | – | – | – | – | – |
| PHerc0175A `20250521115057` (8.64 µm) | m7 L0 th0.2 | 16.0 (du) | L0 ~12.1 | – | – | – | – | – |
| PHerc0175B `20250521125822` (8.64 µm) | m7 L0 th0.2 | 32.0 (du) | L0 ~20.9 | – | – | – | – | – |
| PHerc0191 `20250821151635` (9.362 µm) | m7 L0 th0.2 | 24.0 (du) | L0 ~16.6 | lasagna L0 | – | – | – | – |
| PHerc0211 `20250821151803` (9.362 µm) | m7 L0 th0.2 | 15.4 (du) | L0 ~11.6 | lasagna L0 | yes | – | – | – |
| PHerc0257 `20250821151750` (9.362 µm) | m7 L0 th0.2 | 17.3 (du) | L0 ~13.0 | lasagna L0 | – | – | – | – |
| PHerc0268 `20251110183117` (8.64 µm) | m7 L0 th0.2 | 46.8 (du) | L0 ~28.5 | lasagna L0 | – | – | – | – |
| PHerc0306B `20250521133212` (8.64 µm) | m7 L0 th0.2 | 19.8 (du) | L0 ~13.1 | – | – | – | – | – |
| PHerc0343 `20250521140437` (8.64 µm) | m7 L0 th0.2 | 22.1 (du) | L0 ~15.9 | lasagna L0 | – | – | – | – |
| PHerc0343P `20250521134555` (8.64 µm) | **none** | – | – | – | – | 8 | 8, 2 MB | 8 zarr (1.5 GB stored) |
| PHerc0358 `20250821151737` (9.362 µm) | m7 L0 th0.2 | 15.2 (du) | L0 ~10.7 | lasagna L0 | – | – | – | – |
| PHerc0483A `20250521140913` (8.64 µm) | m7 L0 th0.2 | 17.4 (du) | L0 ~13.0 | – | – | – | – | – |
| PHerc0483B `20251124083638` (8.64 µm) | m7 L0 th0.2 | 16.1 (du) | L0 ~10.6 | – | – | – | – | – |
| PHerc0490A `20250521151210` (8.64 µm) | m7 L0 th0.2 | 19.8 (du) | L0 ~14.1 | – | – | – | – | – |
| PHerc0490B `20250521151215` (8.64 µm) | m7 L0 th0.2 | 12.8 (du) | L0 ~8.8 | – | – | – | – | – |
| PHerc0500P2 `20250820143440` (9.362 µm) | m7 L0 th0.2 | ~0.7 (E) | L0 ~0.5 | – | – | – | 46, 16 MB | 46 zarr (8.9 GB stored) |
| PHerc0800 `20250521135224` (8.64 µm) | m7 L0 th0.2 | 42.1 (du) | L0 ~28.1 | lasagna L0 | – | 6 | 6, 1 MB | 6 zarr (0.5 GB stored) |
| PHerc0813 `20250821151723` (9.362 µm) | m7 L0 th0.2 | 17.4 (du) | L0 ~12.5 | lasagna L0 | – | – | – | – |
| PHerc0814 `20250804134230` (9.362 µm) | m7 L0 th0.2 | 11.7 (L) | L0 ~8.1 | – | – | 12 | 19, 45 MB | 19 zarr (18.7 GB stored) |
| PHerc0826 `20250821151701` (9.362 µm) | m7 L0 th0.2 | 9.6 (du) | L0 ~9.3 | lasagna L0 | yes | – | – | – |
| PHerc0841 `20250821151531` (9.366 µm) | m7 L0 th0.2 | ~16.4 (E) | L0 ~12.0 | – | – | 3 | 3, 2 MB | 3 zarr (1.3 GB stored) |
| PHerc0846A `20250728152254` (9.362 µm) | m7 L0 th0.2 | 10.8 (du) | L0 ~7.9 | – | – | – | – | – |
| PHerc0846B `20250804142305` (9.362 µm) | m7 L0 th0.2 | 12.7 (du) | L0 ~9.5 | – | – | – | – | – |
| PHerc1203 `20250820131727` (9.362 µm) | m7 L0 th0.2 | 15.2 (du) | L0 ~11.8 | lasagna L0 | – | – | – | – |
| PHerc1218 `20250521120456` (8.64 µm) | m7 L0 th0.2 | 15.1 (du) | L0 ~12.8 | lasagna L0 | – | – | – | – |
| PHerc1447 `20250521151220` (8.64 µm) | m7 L0 th0.2 | ~23.0 (E) | L0 ~16.5 | lasagna L0 | – | 15 | 15, 4 MB | 15 zarr + 4 tif (2.3 GB stored) |
| PHerc1451 `20250521151225` (8.64 µm) | **none** | – | – | – | – | – | – | – |
| PHerc1545 `20250821151648` (9.362 µm) | m7 L0 th0.2 | 14.4 (du) | L0 ~11.6 | lasagna L0 | – | – | – | – |
| PHerc0172 `20241024131838` (7.91 µm) | **none** | – | – | – | – | 53 | 53, 240 MB | 53 zarr (383.5 GB stored) |
| PHerc0172 `20241024131839` (7.91 µm) | **none** | – | – | – | – | – | 53, 409 MB | – |
| PHerc0332 `20231117143551` (7.91 µm) | **none** | – | – | – | – | 2 | – | – |
| PHerc1667 `20231117161658` (7.91 µm) | **none** | – | – | – | – | 20 | 20, 92 MB | – |
| PHercParis4 `20230205180739` (7.91 µm) | **none** | – | – | – | – | 11 | 55, 940 MB | – |
| PHercParis4 `20230206171837` (7.91 µm) | **none** | – | – | – | – | – | – | – |
| PHerc0009B `20250820154339` (2.401 µm) | **none** | – | – | – | – | 1 | 18, 242 MB | 18 zarr |
| PHerc0009B `20260319104112` (2.401 µm) | m7 L2 th0.2 | ~1.7 (E) | L2 ~1.7 | – | – | – | – | – |
| PHerc0139 `20250820105138` (2.403 µm) | **none** | – | – | – | – | – | 37, 938 MB | – |
| PHerc0139 `20250822062710` (2.403 µm) | **none** | – | – | – | – | – | 1, 4 MB | – |
| PHerc0139 `20260102150214` (2.399 µm) | **none** | – | – | lasagna L2, fibers L1, fibers L1 | yes | 39 | 38, 936 MB | 38 zarr |
| PHerc0139 `20260319133050` (2.403 µm) | **none** | – | – | – | – | – | 1, 4 MB | – |
| PHerc0139 `20260319133554` (2.403 µm) | **none** | – | – | – | – | – | 37, 938 MB | – |
| PHerc0332 `20251211183505` (2.399 µm) | m7 L2 th0.2 | ~2.1 (E) | L2 ~1.3 | lasagna L2, fibers L1, fibers L1 | yes | – | – | – |
| PHerc0343P `20260304131111` (2.215 µm) | m7 L2 th0.2 | ~0.7 (E) | L2 ~0.4 | – | – | – | 8, 29 MB | 8 zarr |
| PHerc0500P2 `20250526151718` (2.215 µm) | m7 L2 th0.2 | ~0.7 (E) | L2 ~0.6 | – | – | – | 46, 291 MB | 46 zarr |
| PHerc0814 `20260309142202` (2.399 µm) | m7 L2 th0.2 | ~9.8 (E) | L2 ~7.8 | lasagna L2 | – | 7 | 19, 674 MB | 19 zarr |
| PHerc0841 `20260319124803` (2.403 µm) | m7 L2 th0.2 | ~2.9 (E) | L2 ~2.1 | – | – | – | 3, 28 MB | 3 zarr |
| PHerc0846A `20260319102732` (2.403 µm) | m7 L2 th0.2 | 3.7 (L) | L2 ~2.3 | – | – | – | – | – |
| PHerc1203 `20260319130212` (2.403 µm) | m7 L2 th0.2 | ~2.6 (E) | L2 ~1.6 | – | – | – | – | – |
| PHerc1299 `20260309130042` (2.399 µm) | m7 L2 th0.2 | ~2.9 (E) | L2 ~2.3 | lasagna L2, fibers L1, fibers L1 | – | – | – | – |
| PHerc1451 `20260319101107` (2.399 µm) | m7 L2 th0.2 | ~5.0 (E) | L2 ~3.8 | lasagna L2, fibers L1, fibers L1 | – | – | – | – |
| PHerc1667 `20251217075048` (2.399 µm) | **none** | – | – | lasagna L2 | – | – | 20, 1.62 GB | 19 zarr |
| PHercMAN5 `20260311104824` (2.399 µm) | m7 L2 th0.2 | ~1.6 (E) | L2 ~1.0 | – | – | 1 | – | – |
| PHercMANB `20260323091048` (2.399 µm) | m7 L2 th0.2 | ~23.2 (E) | L2 ~7.1 | – | – | – | – | – |
| PHercMANBp `20251216152116` (2.399 µm) | m7 L2 th0.2 | ~0.1 (E) | L2 ~0.2 | – | – | 11 | – | – |
| PHercParis3 `20260427095331` (2.4 µm) | **none** | – | – | lasagna L2 | – | – | – | – |
| PHercParis4 `20260323153942` (2.4 µm) | **none** | – | – | – | – | – | – | – |
| PHercParis4 `20260411134726` (2.4 µm) | m7 L2 th0.2; recto-2um-ps256 L0 th0.45 | ~19.5 (E) | L0 ~394.6 | fibers L1, lasagna L2, fibers L1 | yes | 70 | 81, 20.19 GB | 80 zarr |
| PHerc0139 `20260413113053` (1.129 µm) | **none** | – | – | – | – | – | 37, 4.21 GB | 38 zarr |
| PHerc0814 `20260521123630` (1.129 µm) | **none** | – | – | – | – | – | 19, 3.05 GB | 27 zarr |
| PHerc1667 `20260323082859` (1.129 µm) | **none** | – | – | – | – | – | 19, 3.97 GB | 27 zarr |
| PHercMANBp `20260427100434` (1.129 µm) | **none** | – | – | – | – | – | – | – |
| PHercParis4 `20260608103018` (1.129 µm) | **none** | – | – | – | – | – | 37, 28.39 GB | 37 zarr |
| PHerc0332 `20231027191953` (3.24 µm) | **none** | – | – | – | – | – | – | – |
| PHerc0332 `20231201141544` (3.24 µm) | **none** | – | – | – | – | – | – | – |
| PHerc1667 `20231107190228` (3.24 µm) | **none** | – | – | – | – | – | 20, 878 MB | – |
| PHerc0500P2 `20250528085330` (4.317 µm) | **none** | – | – | – | – | 46 | 46, 77 MB | 46 zarr |
| PHerc0500P2 `20250821110041` (0.55 µm) | **none** | – | – | – | – | – | 1, 2 MB | – |
| PHercParis4 `20260310170716` (45.532 µm) | **none** | – | – | – | – | – | 81, 57 MB | 81 zarr |
| PHercParis4 `20260310173927` (45.532 µm) | **none** | – | – | – | – | – | – | – |

### 3.3 Volumes with none of these

These have no surface prediction, no normal grid, no lasagna or fibers, no umbilicus, no traced segment and no
`-on-` mesh (VERIFIED, catalogue + listings):

- PHerc0139 `20251107132835` and `20251107135911`: Paganin variants. Identity affine to `20250728140407`, so that
  volume's m7 and meshes apply if z alignment holds.
- PHerc0332 `20231027191953` and `20231201141544` (3.24 µm, EduceLab).
- PHerc1451 `20250521151225`: the 8.64 µm survey scan. Its 2.399 µm scan has an m7 L2, but no affine links the two.
- PHercMANBp `20260427100434` (1.129 µm).
- PHercParis4:
  - `20230206171837` (7.91 µm, EduceLab): no affine either;
  - `20260310173927` (45.5 µm, 110 keV): no affine;
  - `20260323153942` (2.4 µm, 137 keV, partial height): an affine exists.

**Survey volumes without m7:**

- PHerc0009B 8.64 (fragment, 64 GB);
- PHerc0343P 8.64 (fragment, 16.8 GB);
- PHerc1451 8.64 (147 GB);
- the two PHerc0139 Paganin variants.

**No Diamond volume has an m7, and no 1.129 µm volume has one.**

### 3.4 In the bucket but not in the catalogue

`<sample>/segments/raw/` (VERIFIED by listing; meta.json read for one each):

- **PHerc1203:** 22 `auto_grown_*` tifxyz (`vc_grow_seg_from_seed`). The bbox fits the 9.362 µm survey volume's
  level 0 (z 5,930–7,966), and the uuids date from 2025-09, before the 2.4 µm volume was exported (2026-03-19). So the
  survey volume is probably their frame (UNVERIFIED).
- **PHerc1447:** 37 tifxyz (14 `auto_grown_*`, 23 `z_dbg_gen_*`). The bbox z reaches 24,671, so the 8.64 µm survey
  level 0 is probably the frame (UNVERIFIED).
- **PHerc1451:** 17 `z_dbg_gen_*` tifxyz. The frame is UNVERIFIED: bbox z ≤ 1,560, x and y ≤ 3,356.
- **PHerc0009B:** 6 PNG images, no meshes.

They carry no volume id, so the frame is inferred, not stated.

### 3.5 Not officially available here

- **Fragments 1–6** (PHercParis2Fr47, PHercParis2Fr143, PHercParis1Fr34, PHercParis1Fr39, PHerc1667Cr1Fr3,
  PHerc51Cr4Fr8). The bucket and catalogue hold only a photo per fragment, with no scan or volume. The catalogue's
  `legacy_data_url` points to `https://dl.ash2txt.org/fragments/Frag<n>/<name>.volpkg/`, a host outside the sources
  used here.
- **Spiral tracks.** An earlier note mentions "spiral_datasets" on dl.ash2txt.org. Nothing of that
  name is in the bucket or the catalogue. Treat as not officially available (UNVERIFIED).
- **Volume transforms between the 2.4 µm and survey scans of PHerc0846A, PHerc1203 and PHerc1451.** None is
  published.

---

## 4. Sentinel items: exclude from pretraining

Definitions are taken from `ink9um_train/src/ink9um_train/production_all.py`, `sentinel.py`, `production.py` and
`sources.py`:

- the three official online-validation regions: PHerc0139 w016, PHerc0814 46527, PHerc1667 w029;
- PHerc Paris 4 w02, the whole surface, every scan of it (`SENTINEL_CASE = "phercparis4-w02"`, `SENTINEL_DLS`);
- Fragment 6 (`FRAGMENT_TEST = "frag6"`).

The official case → S3 segment mapping is the `source_surface_volume` attribute of the official labels
(`scrollprize/datasets` bucket `ink_9um/labels/aligned-scrollprizeorg-21slices/<case>/<case>_*.zarr/.zattrs`, read
2026-10-05). Note that **the official case names differ from the S3 segment names**: case `pherc0139-w016` is S3
segment `…-w029_2025010827`.

| item | official case | S3 segment (render the labels sit on) | official validation mask (held-out region) | S3 label set |
|---|---|---|---|---|
| PHerc0139 w016 | `pherc0139-w016` | `PHerc0139/segments/20250108000004-w029_2025010827/` (render `surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr`, level 2) | HF `scrollprize/datasets`: `ink_9um/labels/aligned-scrollprizeorg-21slices/pherc0139-w016/pherc0139-w016_validation_mask.zarr` (`online_validation: true`; source shape [109, 7020, 7220] at 2.399 / 9.596 / 9.596 µm, output 21 × 9.596 µm) | none in S3 |
| PHerc0814 46527 | `pherc0814-46527` | `PHerc0814/segments/20260226000000-46527_2um_try2/` (render `…2.399um-0.22m-78keV-volume-20260309142202.zarr`, level 2) | HF: `…/pherc0814-46527/pherc0814-46527_validation_mask.zarr` (source [109, 2130, 3455]) | `ink-labels/2.399um-volume-20260309142202/20260918/{inklabels,supervision,validation}.zarr` |
| PHerc1667 w029 | `pherc1667-w029` | `PHerc1667/segments/20251212185248-w029_20251212185248662_flatboi/` (render `…2.399um-0.22m-78keV-volume-20251217075048.zarr`, level 2) | HF: `…/pherc1667-w029/pherc1667-w029_validation_mask.zarr` (source [109, 9500, 7830]) | `ink-labels/2.399um-volume-20251217075048/20260918/{inklabels,supervision,validation}.zarr` |
| PHerc Paris 4 w02 | `phercparis4-w02` | `PHercParis4/segments/20231031143852/` (render `…2.4um-0.22m-78keV-volume-20260411134726.zarr`, level 2) | none: `online_validation: false`. **The whole surface is held out** by our own rule (all1: validation mask = its supervision). | `ink-labels/2.4um-volume-20260411134726/20260918/{inklabels,supervision}.zarr` |
| Fragment 6 | `frag6` (PHerc0051, catalogue sample `PHerc51Cr4Fr8`) | — | — | — |

On the label sets:

- The S3 `validation.zarr` arrays belong to the S3 label set of 2026-09-18. They are not the official `ink_9um`
  regions: on 0841 / 0500P2 they cover most of the canvas (`sources.py`). Their relation to the HF regions on
  0814 / 1667 is UNVERIFIED.
- The HF validation masks live on the official 21-slice 9.6 µm grid of the level-2 render, not in volume
  coordinates. To exclude by volume, use the segment meshes below.
- Conservatively, exclude the **whole segment's** bbox, as `ink256_pretrain/exclusions.py` does.

**Meshes and coverage in every volume of each sample.** Mesh paths are relative to the segment folder; sizes are
x + y + z + meta (listed 2026-10-05). The bbox is the catalogue's `volume_coverage` (loose: the transformed corners of
the traced bbox).

- "Overlap ratio" is the share of the segment that falls inside that volume. 0 means the papyrus is not in that scan.
- Where a `-on-` mesh exists, its `x/y/z.tif` give the exact footprint. That is what
  `ink256_pretrain/exclusions.py` reads.

**PHerc0139 w016** — segment folder `PHerc0139/segments/20250108000004-w029_2025010827/` (catalogue segment `20250108000004-w029_2025010827`, traced on `20260102150214`)

| volume (µm) | official mesh in this volume's frame (folder under the segment) | mesh size | catalogue `volume_coverage` bbox, level-0 voxels (x, y, z): min → max | overlap ratio | volume has an affine in the catalogue |
|---|---|---|---|---|---|
| `20260413113053` (1.129) | `mesh/20250108000004-on-20260413113053-1.129um.tifxyz/` | 110.1 MB | (7089, 8538, -15954) → (27136, 28062, 40469) | 0.342 | yes |
| `20260102150214` (2.399) | `mesh/20250108000004-on-20260102150214-2.399um.tifxyz/` | 24.3 MB | (9077, 8699, 3917) → (18479, 17823, 30421) | 1.000 | yes |
| `20260319133050` (2.403) | — | — | (7331, 8767, -28416) → (17310, 18437, -1693) | 0.000 | yes |
| `20250822062710` (2.403) | — | — | (7331, 8767, -28416) → (17310, 18437, -1693) | 0.000 | yes |
| `20250820105138` (2.403) | `mesh/20250108000004-on-20250820105138-2.403um.tifxyz/` | 24.5 MB | (7447, 8917, -5647) → (17437, 18602, 21110) | 0.725 | yes |
| `20260319133554` (2.403) | `mesh/20250108000004-on-20260319133554-2.403um.tifxyz/` | 24.5 MB | (7447, 8917, -5647) → (17437, 18602, 21110) | 0.724 | yes |
| `20251107135911` (9.362) | — | — | (1768, 2158, 1631) → (4346, 4632, 8487) | 1.000 | yes |
| `20251107132835` (9.362) | — | — | (1768, 2158, 1631) → (4346, 4632, 8487) | 1.000 | yes |
| `20250728140407` (9.362) | `mesh/20250108000004-on-20250728140407-9.362um.tifxyz/` | 1.6 MB | (1768, 2158, 1631) → (4346, 4632, 8487) | 1.000 | yes |

**PHerc0814 46527** — segment folder `PHerc0814/segments/20260226000000-46527_2um_try2/` (catalogue segment `20260226000000-46527_2um_try2`, traced on `20260309142202`)

| volume (µm) | official mesh in this volume's frame (folder under the segment) | mesh size | catalogue `volume_coverage` bbox, level-0 voxels (x, y, z): min → max | overlap ratio | volume has an affine in the catalogue |
|---|---|---|---|---|---|
| `20260521123630` (1.129) | `mesh/20260226000000-on-20260521123630-1.129um.tifxyz/` | 16.0 MB | (6658, 5278, 9820) → (21799, 21280, 26124) | 0.900 | yes |
| `20260309142202` (2.399) | `mesh/20260226000000-on-20260309142202-2.399um.tifxyz/` | 3.5 MB | (10356, 9324, 8534) → (17441, 16808, 16184) | 1.000 | yes |
| `20250804134230` (9.362) | `mesh/20260226000000-on-20250804134230-9.362um.tifxyz/` | 0.2 MB | (1463, 1994, 2387) → (3435, 4056, 4397) | 1.000 | yes |

**PHerc1667 w029** — segment folder `PHerc1667/segments/20251212185248-w029_20251212185248662_flatboi/` (catalogue segment `20251212185248-w029_20251212185248662_flatboi`, traced on `20231117161658`)

| volume (µm) | official mesh in this volume's frame (folder under the segment) | mesh size | catalogue `volume_coverage` bbox, level-0 voxels (x, y, z): min → max | overlap ratio | volume has an affine in the catalogue |
|---|---|---|---|---|---|
| `20260323082859` (1.129) | `mesh/20251212185248-on-20260323082859-1.129um.tifxyz/` | 161.1 MB | (-1849, -4451, -20625) → (21643, 24326, 53986) | 0.375 | yes |
| `20251217075048` (2.399) | `mesh/20251212185248-on-20251217075048-2.399um.tifxyz/` | 35.7 MB | (2008, 355, 3046) → (13115, 13839, 37679) | 0.983 | yes |
| `20231107190228` (3.24) | `mesh/20251212185248-on-20231107190228-3.24um.tifxyz/` | 19.3 MB | (390, 370, -61) → (7650, 7585, 25003) | 0.998 | yes |
| `20231117161658` (7.91) | `mesh/20251212185248-on-20231117161658-7.91um.tifxyz/` | 2.2 MB | (255, 173, 49) → (3228, 3111, 10394) | 1.000 | yes |

**PHerc Paris 4 w02** — segment folder `PHercParis4/segments/20231031143852/` (catalogue segment `20231031143852`, traced on `20230205180739`)

| volume (µm) | official mesh in this volume's frame (folder under the segment) | mesh size | catalogue `volume_coverage` bbox, level-0 voxels (x, y, z): min → max | overlap ratio | volume has an affine in the catalogue |
|---|---|---|---|---|---|
| `20260608103018` (1.129) | `mesh/20231031143852-on-20260608103018-1.129um.tifxyz/` | 203.5 MB | (13573, 10645, 2508) → (36102, 34328, 66558) | 0.748 | yes |
| `20260411134726` (2.4) | `mesh/20231031143852-on-20260411134726-2.4um.tifxyz/` | 45.1 MB | (12360, 10352, 29302) → (22923, 21434, 59426) | 1.000 | yes |
| `20260323153942` (2.4) | — | — | (2997, 785, -12844) → (13568, 11888, 17295) | 0.078 | yes |
| `20230206171837` (7.91) | — | — | – | – | **no** |
| `20230205180739` (7.91) | `mesh/20231031143852-on-20230205180739-7.91um.tifxyz/` | 2.6 MB | (2772, 1815, 7) → (4899, 4304, 9196) | 1.000 | yes |
| `20260310170716` (45.532) | `mesh/20231031143852-on-20260310170716-45.532um.tifxyz/` | 0.1 MB | (921, 816, 1614) → (1479, 1399, 3200) | 1.000 | yes |
| `20260310173927` (45.532) | — | — | – | – | **no** |

What this means for exclusion zones:

- **PHerc0139 w016.**
  - Meshes exist on 5 of 9 volumes.
  - The two Paganin variants take the 9.362 µm mesh unchanged (identity affine, overlap 1.0).
  - The second 2.403 µm scan (`20250822062710` / `20260319133050`) does not contain it (overlap 0).
  - Also exclude the 9.362 µm coarse render `surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr`, and the
    1.129 µm L1 render, if renders are ever used.
- **PHerc0814 46527 and PHerc1667 w029.** Every volume of the sample has a mesh.
  - The 1667 w029 segment is also on the **Diamond 7.91 µm** (`20231117161658`) and **3.24 µm** (`20231107190228`)
    volumes. Both are EduceLab-hosted.
  - Its 1.129 µm bbox is very loose: (−1849, −4451, −20625) → (21643, 24326, 53986). Use the mesh.
- **PHerc Paris 4 w02.**
  - The meshes cover the 2.4 µm, 1.129 µm, Diamond 7.91 µm `20230205180739` and 45.5 µm 74 keV volumes.
  - The 137 keV partial scan holds 7.8 % of the segment. It has no mesh; use the catalogue bbox through the affine.
  - **`20230206171837` (the second Diamond 7.91 µm scan) and `20260310173927` (45.5 µm, 110 keV) have no affine and no
    mesh.** The sentinel cannot be located in them, so **leave those two volumes out of pretraining** unless they are
    registered first.
  - The all1 guard found no other Paris 4 segment tracing w02's papyrus (`NEXT_9UM_TRAINING.md` §8). Other segments on
    the same papyrus are covered anyway, because the zone is spatial.
- **Fragment 6.** Its CT is not in the bucket or the catalogue's volumes (§3.5), so pretraining on bucket data cannot
  include it. PHerc0051 has no other volume in the bucket.


---

## 5. How to fetch

Nothing below needs credentials (`--no-sign-request` / plain HTTPS). The `aws` and Python commands were run on
2026-10-05. The `s5cmd` lines follow `ink9um_train`'s usage; `s5cmd` is not installed on this local machine, so they are UNVERIFIED here.

```bash
B=s3://vesuvius-challenge-open-data
H=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com
V=PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr
M=PHerc0125/representations/predictions/surfaces/20250821151825-surface-20260413222639-surface-m7-L0-th0.2

# (a) listing
aws s3 ls --no-sign-request $B/                               # samples
aws s3 ls --no-sign-request $B/$V/                            # 0/ … 5/, .zattrs, .zgroup, metadata.json
aws s3 ls --no-sign-request $B/$V/2/40/                       # y-chunk dirs of level 2, z-chunk 40
curl -s "$H/?list-type=2&prefix=$V/3/&max-keys=1000"          # ListObjectsV2 XML: Key + Size per chunk
s5cmd --no-sign-request ls "$B/$V/0/80/*"                     # all chunks of one level-0 z-slab
s5cmd --no-sign-request du "$B/$V/0/*"                        # stored bytes of a level
aws s3 cp --no-sign-request $B/metadata.json - | gunzip > metadata.json     # the catalogue (gzip body)
curl -s --compressed $H/metadata.json -o metadata.json                       # same over HTTPS

# (b) one CT chunk: level k, voxel (z, y, x) of that level -> key k/(z//128)/(y//128)/(x//128)
aws s3 cp --no-sign-request $B/$V/0/80/32/32 ct.raw           # 2,097,152 bytes; HTTP 404 = all zeros
python -c "import numpy as np; a=np.fromfile('ct.raw',np.uint8).reshape(128,128,128)"   # (z, y, x), C order
#   PHerc0172/volumes/20241024131838-…: blosc -> numcodecs.Blosc().decode(bytes)

# (c) one m7 chunk: 192^3, blosc-zstd, values 0/255
aws s3 cp --no-sign-request $B/$M.zarr/0/50/13/10 m7.blosc
python -c "import numcodecs,numpy as np; a=np.frombuffer(numcodecs.Blosc().decode(open('m7.blosc','rb').read()),np.uint8).reshape(192,192,192)"

# (d) one normal-grid file (slice y=4000 of the xz plane), parse with struct '>13I' header (§3.1)
aws s3 cp --no-sign-request $B/$M.normal-grids/xz/004000.grid .
aws s3 cp --no-sign-request $B/$M.normal-grids/metadata.json .

# (e) one segment mesh in a volume's frame
aws s3 cp --no-sign-request --recursive \
  $B/PHerc0814/segments/20260226000000-46527_2um_try2/mesh/20260226000000-on-20250804134230-9.362um.tifxyz/ mesh/
#   x.tif y.tif z.tif float32, -1 = invalid; (x, y, z) level-0 voxels of volume 20250804134230

# Batch download of exact keys (recommended for many chunks): write one "cp" line per key, then
s5cmd --no-sign-request run cmds.txt

# EduceLab volumes (not in the bucket): plain HTTPS, same zarr layout, HTML directory listings
curl -s https://data.aws.ash2txt.org/samples/PHercParis4/volumes/20230205180739-7.910um-54keV-masked.zarr/0/.zarray

# Official m7 network (to generate an m7 where none is released)
python -c "from huggingface_hub import snapshot_download; snapshot_download('scrollprize/surface_m7_nnunet')"
# Official label attributes (HF bucket, public)
python -c "from huggingface_hub import HfApi; HfApi(token=False).download_bucket_files('scrollprize/datasets', [('ink_9um/labels/aligned-scrollprizeorg-21slices/pherc0139-w016/pherc0139-w016_validation_mask.zarr/.zattrs', 'w016_val.zattrs')])"
```

Conventions:

- Separator `/` for CT, m7, lasagna and fibers.
- No sharding anywhere: zarr v2, one object per chunk.
- `fill_value 0`; absent chunk = 404 = zeros.
- CT axes (z, y, x) with z the scan axis.
- Meshes, affines, bboxes, umbilicus and normal-grid points are **(x, y, z)**.
- The HTTPS host also answers as `vesuvius-challenge-open-data.s3.amazonaws.com`, the form the label attributes use.
- For many chunks:
  1. list each needed z-slab once;
  2. intersect the listing with the wanted keys;
  3. batch-copy with `s5cmd run` and check sizes (2,097,152 for raw CT).

  Never read chunk by chunk through a zarr HTTP store.

---

## 6. Gaps and recommendations

**Volumes worth adding that lack an m7.** Generating one uses the official network `scrollprize/surface_m7_nnunet`
(nnU-Net v2 ResEnc-L 3d_fullres, fold 0, `checkpoint_best.pth`, Apache-2.0).

- Run it with the released settings: threshold 0.2, no TTA, at the CT level nearest 8–10 µm. Store the output as
  192³ blosc-zstd 0/255 so readers treat it like a released one.
- Normal grids can then be built with villa's `vc_gen_normalgrids generate -i <m7>/0 --grid-step 64 --spiral-step 20
  --prune-min-length-px 20 --sparse-volume 1`, the released settings.

| volume | level to run | input stored (≈) | why |
|---|---|---|---|
| PHerc1451 `20250521151225` 8.64 µm | 0 | 147 GB | survey recipe of 1447 / 1218; the only survey scroll without m7, apart from the 0139 Paganin variants |
| PHerc0172 `20241024131839` 7.91 µm (Scroll 5) | 0 | 622 GB | a whole scroll, Diamond; 53 official meshes already in its frame. Same scan as `20241024131838` (blosc, holds the traced segments and renders): use one of the two |
| PHercParis3 `20260427095331` 2.4 µm | 2 | 680 GB (E45) | the largest new scroll; lasagna L2 exists, no m7 |
| PHerc0139 `20260102150214` 2.399 µm | 2 | 234 GB (E45) | whole PHerc0139 at 2.4 µm; lasagna and fibers exist (holds sentinel w016) |
| PHerc1667 `20251217075048` 2.399 µm | 2 | 37 GB | lasagna L2 exists (holds sentinel w029) |
| PHerc0332 `20231117143551` 7.91 µm, PHerc1667 `20231117161658` 7.91 µm | 0 | 63 + 56 GB | Diamond; EduceLab host; 1667 holds w029 |
| 1.129 µm volumes | 3 (9.03 µm) | 0.18 TB together (part E) | only if super-resolution PSF is wanted; mostly duplicates the 2.4 µm papyrus |

The PHerc0009B and PHerc0343P 8.64 µm fragments (64 GB and 17 GB) can also be added once an m7 is generated. 0009B
already has 18 official meshes in its 8.64 µm frame.

**Surprises:**

1. **The catalogue's m7 compressor (`lz4`) is wrong.** The `.zarray` says blosc-zstd clevel 1.
2. **One catalogue shape is wrong:** PHercParis4 `20230205180739`, 14369 vs 14258 in z.
3. **Stale non-chunk objects** sit at PHerc0343P 8.64 µm level 0 (555 objects, 15.9 GB).
4. **Six volumes are second exports of an already-listed scan**, so the same papyrus can enter twice (§2.3).
5. **The Paris 4 m7 has no normal grids.** Paris 4's normal grids come from a different model (`recto-2um-ps256`,
   threshold 0.45, level 0): 395 GB (E), half of all normal-grid bytes.
6. **Seven Diamond volumes are not in the S3 bucket** but on `data.aws.ash2txt.org`, under the EduceLab licence.
   The rest is CC BY-NC 4.0.
7. **No affine registers the 2.4 µm scans of PHerc0846A, PHerc1203 and PHerc1451 to their survey scans.** No affine
   exists for two Paris 4 volumes or for PHerc0009B `20260319104112` either.
8. **The catalogue's `volume_coverage` gives every segment's bbox in every registered volume.** It is the easiest
   official source for exclusion zones on volumes without a `-on-` mesh.
9. **Fragment CT (1–6) is absent** from the bucket and its catalogue.
10. **The prize rule may count pretraining as training data.** The prize rules require that "ink model outputs
    of this region should not overlap with any training data used" (`scrollprize.org/prizes`).
    - Self-supervised pretraining on the CT of the 22 prize volumes may count as training data for that rule. This
      is UNVERIFIED: the rules do not say.
    - Either ask the organisers, or keep the regions that will be submitted out of the pretraining crops.
