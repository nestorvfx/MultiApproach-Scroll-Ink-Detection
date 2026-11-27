# Cross-scan check: Paris 4 w02, ESRF fine scan vs Diamond 7.91 um scan (2026-11-12)

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

The same papyrus and the same (registered) labels, two scans. Run on the analysis box (paths under /workspace), in
this order; results in ../results/cross_scan.txt.

| Script | What |
|---|---|
| `dls_vs_fine.py` | ink contrast per layer and a trivial per-voxel classifier's AUC, both scans |
| `sig.py` | the sheet's mean depth profile and the ink profile in noise units, both scans and filtered fine renders |
| `dls_cov.py` | face offset, its local spread, gap openness, both scans |
| `dls_job.py`, `dls_score.py` | the stored models on both scans (and on the variants below) |
| `regcheck.py` | label misregistration: cost of shifting the labels on the fine scan; best shift on the Diamond scan |
| `w02_pag.py` | the fine scan under phase-transfer filters H = (1 + a k^2) / (1 + b k^2) |
| `w02_ink.py`, `w02_inkneg.py` | the fine scan with the ink's stroke-scale contrast scaled by g (0.5, 0.3; -0.5, -1), plain and with b 8 |
| `inksign.py` | the ink's contrast sign at the face on every labelled part |
