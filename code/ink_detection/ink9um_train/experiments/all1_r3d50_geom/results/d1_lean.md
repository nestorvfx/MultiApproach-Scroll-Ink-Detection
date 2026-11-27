# D1 lean evaluation (2026-11-12T17:58:44Z)

Sentinel, 8 items, 4-pass; ink found at FPR 0.5 % (mean ± block-bootstrap SE) beside D's recorded score at the same step; automatic labels pooled over the items (found / wrong).

| Checkpoint | Ink found | D, same step | AUC / AP | False ink by strokes | Green @0.75: found / wrong (real) | Red @0.28 (A): found / wrong | Red @0.26 (D): found / wrong |
|---|---|---|---|---|---|---|---|
| 15k | 0.301 ± 0.029 | 0.271 | 0.886 / 0.764 | 0.21 % | 34.6 % / 1.70 % (0.65 %) | 25.2 % / 0.68 % | 14.4 % / 0.35 % |
| 25k | 0.333 ± 0.027 | 0.302 | 0.879 / 0.764 | 0.11 % | 36.8 % / 1.52 % (0.25 %) | 44.7 % / 0.80 % | 35.1 % / 0.39 % |

TTA (ink found at FPR 0.5 %, point estimate): each single view against the 4-pass.

| Checkpoint | base | xy0.7 | rs1.25_0.8 | rot180 | 4-pass |
|---|---|---|---|---|---|
| 15k | 0.263 | 0.256 | 0.226 | 0.291 | 0.301 |
| 25k | 0.288 | 0.271 | 0.292 | 0.294 | 0.333 |

Per item, ink found at FPR 0.5 %:

| Checkpoint | test_frag6 | test_region_pherc0139-w016 | test_region_pherc0814-46527 | test_region_pherc1667-w029 | test_block_pherc0139-w016-c936 | test_block_pherc0814-46527-c936 | sent_w02_fine | sent_w02_dls |
|---|---|---|---|---|---|---|---|---|
| 15k | 0.303 | 0.147 | 0.380 | 0.200 | 0.011 | 0.276 | 0.601 | 0.492 |
| 25k | 0.246 | 0.273 | 0.376 | 0.197 | 0.115 | 0.354 | 0.613 | 0.492 |
