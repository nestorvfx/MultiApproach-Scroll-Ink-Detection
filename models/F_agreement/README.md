# F: where the approaches agree

F is a panel of the pipeline's grid, not a reading and never a label. Per pixel it adds up the green (almost certainly
ink) and the red (almost certainly no ink) of A–E, each at its own thresholds, on the CT surface: light to dark green
or red for one to all five approaches, magenta where some call a pixel green and others red. Its numbers (the area green
by exactly 1 … 5 approaches, the union, the conflict area) are in each sheet's `<short>__approaches.json` and the
iteration's `report.md` (config `compare.tier_sum_panel`; `src/ink_iter/approaches.py`).

On the held-out items, agreement rules are pure but sparse: green where at least 3 of the 5 agree carries 0.11 % real
errors and finds 29.9 % of the ink; at least 2 of 5 finds 36.5 % at 0.29 % ([`../../SUPPLEMENTARY.md`](../../SUPPLEMENTARY.md) §5).
