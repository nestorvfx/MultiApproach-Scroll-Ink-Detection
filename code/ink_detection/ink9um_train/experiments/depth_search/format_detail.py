"""label_detail.py's JSON as a report: all items pooled, then item by item; one row per reading.

    python format_detail.py results/label_detail_A.json results/A_auto_depth_detail.md
"""
import json
import sys

rec = json.load(open(sys.argv[1], encoding="utf-8"))
a, thr, items = rec["approach"], rec["thresholds"], rec["items"]
names = list(rec["readings"])
short = {i: i.replace("test_region_", "").replace("test_block_", "").replace("test_", "").replace("sent_", "")
         for i in items}
fmt = lambda v: "–" if v is None else f"{100 * v:.1f} %"  # noqa: E731


def row(name, r, ink, noink):
    """One reading: detection, then green / orange / red with their wrong marks by distance."""
    lab = r["labels"]
    cells = [name, f"{r['ink_found_fpr0.5']:.3f}", fmt(r["decoy_cut_1pct"]["true_fdr"])]
    for tier in ("green", "orange"):
        x = lab[tier]
        d = x["wrong_mm2_by_distance"]
        cells += [f"{fmt(x['found'])} ({x['found_mm2']:.1f})",
                  f"{x['wrong_mm2']:.2f} ({fmt(x['wrong_share'])})",
                  f"{d['<=0.1']:.2f} / {d['0.1-0.25']:.2f} / {d['0.25-0.5']:.2f} / {d['>0.5']:.2f}"]
    x = lab["red"]
    cells += [f"{fmt(x['found'])} ({x['found_mm2']:.1f})",
              f"{x['wrong_mm2']:.2f} ({fmt(x['wrong_share'])}): {x['wrong_mm2_stroke_edge']:.2f} / "
              f"{x['wrong_mm2_stroke_inside']:.2f}"]
    return "| " + " | ".join(cells) + " |"


HEAD = ("| reading | ink found at FPR 0.5 % | decoy cut: true FDR @1 % | green: ink found (mm²) | green: wrong mm² (share "
        "of marks) | green wrong by distance to ink, mm²: ≤0.1 / 0.1–0.25 / 0.25–0.5 / >0.5 mm | orange: ink found (mm²) "
        "| orange: wrong mm² (share) | orange wrong by distance, mm² | red: no-ink found (mm²) | red: wrong mm² (share): "
        "stroke edge / inside |\n|" + "---|" * 11)


def pooled(n):
    """All items: detection as the mean of the items; labels summed in mm² (found = of all labelled ink / no-ink)."""
    det = sum(items[i]["readings"][n]["ink_found_fpr0.5"] for i in items) / len(items)
    fdr = [items[i]["readings"][n]["decoy_cut_1pct"]["true_fdr"] for i in items]
    fdr = [f for f in fdr if f is not None]
    ink = sum(items[i]["ink_mm2"] for i in items)
    noink = sum(items[i]["noink_mm2"] for i in items)
    lab = {}
    for tier in ("green", "orange"):
        xs = [items[i]["readings"][n]["labels"][tier] for i in items]
        f, w = sum(x["found_mm2"] for x in xs), sum(x["wrong_mm2"] for x in xs)
        lab[tier] = {"found": f / ink, "found_mm2": f, "wrong_mm2": w, "wrong_share": w / (f + w) if f + w else None,
                     "wrong_mm2_by_distance": {b: sum(x["wrong_mm2_by_distance"][b] for x in xs)
                                               for b in ("<=0.1", "0.1-0.25", "0.25-0.5", ">0.5")}}
    xs = [items[i]["readings"][n]["labels"]["red"] for i in items]
    f, w = sum(x["found_mm2"] for x in xs), sum(x["wrong_mm2"] for x in xs)
    lab["red"] = {"found": f / noink, "found_mm2": f, "wrong_mm2": w, "wrong_share": w / (f + w) if f + w else None,
                  "wrong_mm2_stroke_edge": sum(x["wrong_mm2_stroke_edge"] for x in xs),
                  "wrong_mm2_stroke_inside": sum(x["wrong_mm2_stroke_inside"] for x in xs)}
    return {"ink_found_fpr0.5": det, "decoy_cut_1pct": {"true_fdr": sum(fdr) / len(fdr) if fdr else None},
            "labels": lab}, ink, noink


L = [f"# Approach {a}: depth 0 against the viewer's auto depth, item by item", "",
     f"Thresholds: green ≥ {thr['green']}, orange ≥ {thr['orange']} (the approach's probability smoothed 0.05 mm); red: "
     f"the maximum within ±0.27 mm ≤ {thr['red']}. Auto depth at the orange threshold; ±N presses = ±N × 7.4 µm. "
     "Everything on the sentinel's scored pixels (made by `label_detail.py`; the readings and metrics: README.md).", "",
     "How to read a row:",
     "- **ink found at FPR 0.5 %**: the share of the labelled ink above the threshold that marks 0.5 % of the labelled "
     "no-ink (higher = better); for all items, the mean of the items;",
     "- **decoy cut**: the label-free threshold (the reading must beat its depth-reversed self); the share of its marks "
     "that are labelled no-ink (at 1 % nominal; higher = the cut is fooled);",
     "- **green / orange**: the automatic ink labels; *ink found* = share (and mm²) of the labelled ink marked; *wrong* = "
     "labelled no-ink marked as ink, split by distance to the nearest labelled ink: ≤ 0.1 mm is the stroke's fringe "
     "(partly the hand-traced label's own edge), > 0.5 mm is ink where no stroke is near;",
     "- **red**: the automatic no-ink labels; *found* = share (and mm²) of the labelled no-ink papyrus marked; *wrong* = "
     "labelled ink marked as no-ink, at a stroke's edge (≤ 0.1 mm from no-ink) or inside a stroke.", ""]
B = ("<=0.1", "0.1-0.25", "0.25-0.5", ">0.5")


def shares(ids, n):
    """Green (>= green), the orange band (orange <= p < green: what the grid shows orange) and red: of each tier's
    marks the share correct and wrong (= 100 %), the wrong split into the stroke's fringe (<= 0.1 mm) and beyond
    (> 0.5 mm in brackets), and the share of all labelled ink (red: no-ink) the tier covers."""
    ink = sum(items[i]["ink_mm2"] for i in ids)
    noink = sum(items[i]["noink_mm2"] for i in ids)
    s = lambda t, k: sum(items[i]["readings"][n]["labels"][t][k] for i in ids)  # noqa: E731
    sb = lambda t: [sum(items[i]["readings"][n]["labels"][t]["wrong_mm2_by_distance"][b] for i in ids)  # noqa: E731
                    for b in B]
    g = (s("green", "found_mm2"), s("green", "wrong_mm2"), sb("green"))
    o = (s("orange", "found_mm2") - g[0], s("orange", "wrong_mm2") - g[1], [x - y for x, y in zip(sb("orange"), g[2])])
    cells = []
    for c, w, b in (g, o):
        m = c + w
        cells += ["–" if not m else f"{100 * c / m:.1f} / {100 * w / m:.1f}",
                  "–" if not m else f"{100 * b[0] / m:.1f} / {100 * (w - b[0]) / m:.1f} ({100 * b[3] / m:.1f})",
                  f"{100 * c / ink:.1f}"]
    c, w, edge = s("red", "found_mm2"), s("red", "wrong_mm2"), s("red", "wrong_mm2_stroke_edge")
    m = c + w
    cells += ["–" if not m else f"{100 * c / m:.2f} / {100 * w / m:.2f}",
              "–" if not m else f"{100 * edge / m:.2f} / {100 * (w - edge) / m:.2f}", f"{100 * c / noink:.1f}"]
    return cells


SHEAD = ("| reading | green: correct / wrong % | green wrong: fringe ≤0.1 mm / beyond (>0.5 mm) % | green covers % of the "
         "ink | orange band: correct / wrong % | orange wrong: fringe / beyond (>0.5 mm) % | orange covers % of the ink | "
         "red: correct / wrong % | red wrong: stroke edge / inside % | red covers % of the no-ink |\n|" + "---|" * 10)
ink_all = sum(items[i]["ink_mm2"] for i in items)
noink_all = sum(items[i]["noink_mm2"] for i in items)
L += ["## Correct and wrong shares of each label",
      "",
      "Green = smoothed probability ≥ green; orange band = between orange and green (what the grid shows orange); red as "
      "above. *Correct / wrong* = of the pixels the label marks, the share that is right and wrong (they sum to 100 %). "
      "*Covers* = the share of all labelled ink (red: of all labelled no-ink) the label marks correctly.", "",
      f"### All {len(items)} items ({ink_all:.1f} mm² labelled ink, {noink_all:.1f} mm² labelled no-ink)", "", SHEAD]
for n in names:
    L.append("| " + " | ".join([n] + shares(list(items), n)) + " |")
for i, it in items.items():
    L += ["", f"### {short[i]} ({it['ink_mm2']:.1f} mm² ink, {it['noink_mm2']:.1f} mm² no-ink)", "", SHEAD]
    for n in names:
        L.append("| " + " | ".join([n] + shares([i], n)) + " |")
L += ["", "## Detection and areas (green and orange here count every pixel at or above the threshold)", ""]
L += [f"### All {len(items)} items ({ink_all:.1f} mm² labelled ink, {noink_all:.1f} mm² labelled no-ink)", "", HEAD]
for n in names:
    r, ink, noink = pooled(n)
    L.append(row(n, r, ink, noink))
for i, it in items.items():
    L += ["", f"## {short[i]} ({it['scroll']}; {it['ink_mm2']:.1f} mm² ink, {it['noink_mm2']:.1f} mm² no-ink, "
          f"{it['pitch_um']} µm)", "", HEAD]
    for n in names:
        r = it["readings"][n]
        name = n + (f" ({r['key']})" if n.startswith("auto, chosen") else "")
        L.append(row(name, r, it["ink_mm2"], it["noink_mm2"]))
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(L) + "\n")
print("wrote", sys.argv[2])
