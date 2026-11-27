"""ensemble_fit.py's JSON as a report (the same terms as depth_search's A_auto_depth_detail.md).

    python format_ensemble.py results/ensemble.json results/ensemble.md
"""
import json
import sys

rec = json.load(open(sys.argv[1], encoding="utf-8"))
K = {"A": "A alone (production rules)",
     "mean+raw": "mean of A–D, raw tiers", "mean+rules": "mean of A–D, A's rule structure",
     "linear+raw": "learned linear, raw tiers", "linear+rules": "learned linear, A's rule structure",
     "conv+raw": "learned conv net, raw tiers", "conv+rules": "learned conv net, A's rule structure"}
p = lambda v, d=1: "–" if v is None else f"{100 * v:.{d}f}"  # noqa: E731


def shares_of(c):
    sh = {}
    for t in ("green", "orange"):
        right, wrong, *b = c[t]
        m = right + wrong
        sh[t] = {"correct": right / m if m else None, "wrong": wrong / m if m else None,
                 "wrong_fringe_le0.1mm": b[0] / m if m else None, "wrong_beyond_0.1mm": (wrong - b[0]) / m if m else None,
                 "wrong_beyond_0.5mm": b[3] / m if m else None, "covers_ink": right / max(c["ink_px"], 1)}
    right, wrong, *_ = c["red"]
    m = right + wrong
    sh["red"] = {"correct": right / m if m else None, "wrong": wrong / m if m else None,
                 "covers_noink": right / max(c["noink_px"], 1)}
    return sh


def cells(s):
    g, o, r = s["green"], s["orange"], s["red"]
    return [f"{p(g['correct'])} / {p(g['wrong'])}",
            f"{p(g['wrong_fringe_le0.1mm'])} / {p(g['wrong_beyond_0.1mm'])} ({p(g['wrong_beyond_0.5mm'])})",
            p(g["covers_ink"]), f"{p(o['correct'])} / {p(o['wrong'])}",
            f"{p(o['wrong_fringe_le0.1mm'])} / {p(o['wrong_beyond_0.1mm'])} ({p(o['wrong_beyond_0.5mm'])})",
            p(o["covers_ink"]), f"{p(r['correct'], 2)} / {p(r['wrong'], 2)}", p(r["covers_noink"])]


HEAD = ("| combiner | green: correct / wrong % | green wrong: fringe ≤0.1 mm / beyond (>0.5 mm) % | green covers % of "
        "the ink | orange band: correct / wrong % | orange wrong: fringe / beyond (>0.5 mm) % | orange covers % of the "
        "ink | red: correct / wrong % | red covers % of the no-ink |")
L = ["# Ensembles of A, B, C and D for the automatic labels (depth 0, leave one scroll out)", "",
     "Every item is scored by the combiner and thresholds of the fold that left its scroll out. *Correct / wrong* = of "
     "the pixels a label marks, the share right and wrong (100 %); *fringe* = wrong marks within 0.1 mm of labelled "
     "ink; *covers* = the share of all labelled ink (red: no-ink) the label marks correctly. Thresholds: the loosest "
     "at which each label is at least as pure as A's on the fold's training scrolls (no threshold = the label marks "
     "nothing).", "",
     "## All 8 items", "", HEAD + " ink found at FPR 0.5 % (− A ± paired SE) | green mm² / the decoy's green mm² |",
     "|" + "---|" * 11]
for k, name in K.items():
    x = rec["pooled"][k]
    d = "" if k == "A" else f" ({x['minus_A']:+.3f} ± {x['paired_se_vs_A']:.3f})"
    L.append("| " + " | ".join([name] + cells(x["shares"]) + [f"{x['ink_found_fpr0.5']:.3f}{d}",
                                                             f"{x['green_mm2']:.1f} / {x['decoy_green_mm2']:.2f}"]) + " |")
by_scroll: dict = {}
for i, it in rec["items"].items():
    by_scroll.setdefault(it["scroll"], []).append(i)
for s, ids in by_scroll.items():
    L += ["", f"## {s} ({', '.join(ids)})", "", HEAD + " ink found at FPR 0.5 % (item mean) |", "|" + "---|" * 10]
    for k, name in K.items():
        c = None
        for i in ids:
            ci = rec["items"][i][k]["counts"]
            c = ci if c is None else {kk: ([a + b for a, b in zip(c[kk], ci[kk])] if isinstance(ci[kk], list)
                                          else c[kk] + ci[kk]) for kk in c}
        det = sum(rec["items"][i][k]["ink_found_fpr0.5"] for i in ids) / len(ids)
        L.append("| " + " | ".join([name] + cells(shares_of(c)) + [f"{det:.3f}"]) + " |")
L += ["", "## Thresholds per fold (green / orange / red; −1 = no red threshold reached the target)", "",
      "| held out | A's purity targets: green / orange band / red | " + " | ".join(list(K)[1:]) + " |",
      "|---|---|" + "---|" * (len(K) - 1)]
for s, f in rec["folds"].items():
    tg = f["targets_A_purity_on_training_scrolls"]
    cells_ = [" / ".join(f"{rec['thresholds'][k][s][x]:.3f}" for x in ("green", "orange", "red")) for k in list(K)[1:]]
    L.append(f"| {s} | {100 * tg['green']:.2f} / {100 * tg['orange']:.2f} / {100 * tg['red']:.3f} % | "
             + " | ".join(cells_) + " |")
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(L) + "\n")
print("wrote", sys.argv[2])
