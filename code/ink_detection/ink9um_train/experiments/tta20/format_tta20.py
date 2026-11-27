"""results/<X>_scores.json (tta20.py score) -> results/tta20.md: per approach, detection of every reading and the
automatic labels of the production reading, the mean of the 20 and F of the 20.
usage: python format_tta20.py results"""
import json
import sys
from pathlib import Path

TITLE = {"base": "as rendered", "rot90": "rot 90", "rot180": "rot 180", "rot270": "rot 270", "flipx": "mirror x",
         "flipy": "mirror y", "transpose": "transpose", "transverse": "anti-transpose", "xy0.8": "in-plane x0.8",
         "xy0.9": "in-plane x0.9", "xy1.15": "in-plane x1.15", "xy1.3": "in-plane x1.3",
         "rs1.25_0.8": "depth x1.25, in-plane x0.8", "rs0.85_1": "depth x0.85", "rs1.15_1": "depth x1.15",
         "dz-2": "window -2 layers", "dz-1": "window -1 layer", "dz1": "window +1 layer", "dz2": "window +2 layers",
         "blur0.8": "blur 0.8 px", "production": "**production reading**", "mean20": "**mean of the 20**"}


def pct(x, n=1):
    return "–" if x is None else f"{100 * x:.{n}f} %"


def main(d: Path) -> None:
    L = []
    for f in sorted(d.glob("*_scores.json")):
        r = json.loads(f.read_text())
        a, thr = r["approach"], r["thresholds"]
        L += [f"## {a}", "", f"Production views: {', '.join(r['production_views'])}; thresholds green ≥ {thr['green']}, "
              f"orange ≥ {thr['orange']}, red ≤ {thr['red']}.", "",
              "| Reading | Ink found at FPR 0.5 % | − production (paired) | AUC | AP | False ink by strokes |",
              "|---|---|---|---|---|---|"]
        for k, v in sorted(r["detection"].items(), key=lambda kv: -kv[1]["ink_found_fpr0.5"]):
            L.append(f"| {TITLE.get(k, k)} | {v['ink_found_fpr0.5']:.3f} ± {v['se']:.3f} | "
                     f"{v['minus_production']:+.3f} ± {v['minus_production_se']:.3f} | {v['auc']:.3f} | {v['ap']:.3f} | "
                     f"{100 * v['false_ink_by_strokes']:.2f} % |")
        L += ["", "Automatic labels at the approach's own thresholds, all 8 items (areas pooled in mm²; *beyond* = wrong ink "
              "more than 0.1 mm from labelled ink; F*k* = green where at least *k* of the 20 views are green, red where at "
              "least *k* are red and none green):", "",
              "| Reading | Green found | Green wrong (beyond 0.1 mm) | Green wrong mm² by distance ≤0.1 / 0.1–0.25 / 0.25–0.5 / >0.5 | "
              "Orange found / wrong | Red found | Red wrong (edge / inside mm²) |", "|---|---|---|---|---|---|---|"]
        for k in ["production", "mean20", "F1", "F5", "F10", "F15", "F20"]:
            x = r["labels"][k]["all 8 items"]
            g, o, rd = x["green"], x["orange"], x["red"]
            dist = " / ".join(f"{v:.2f}" for v in g["wrong_mm2_by_distance"].values())
            oo = "–" if k.startswith("F") else f"{pct(o['found_share'])} / {pct(o['wrong_share'])}"
            L.append(f"| {TITLE.get(k, k)} | {pct(g['found_share'])} ({g['marked_mm2']:.1f} mm²) | {pct(g['wrong_share'], 2)} "
                     f"({pct(g['real_errors_share'], 2)}) | {dist} | {oo} | {pct(rd['found_share'])} ({rd['marked_mm2']:.1f} mm²) | "
                     f"{pct(rd['wrong_share'], 3)} ({rd['wrong_mm2_stroke_edge']:.2f} / {rd['wrong_mm2_stroke_inside']:.2f}) |")
        L += ["", "Per group, green / red found and wrong:", "", "| Reading | Group | Green found / wrong (beyond) | Red found / wrong |",
              "|---|---|---|---|"]
        for k in ["production", "mean20", "F10", "F15"]:
            for grp, x in r["labels"][k].items():
                if grp == "all 8 items":
                    continue
                g, rd = x["green"], x["red"]
                L.append(f"| {TITLE.get(k, k)} | {grp} | {pct(g['found_share'])} / {pct(g['wrong_share'], 2)} "
                         f"({pct(g['real_errors_share'], 2)}) | {pct(rd['found_share'])} / {pct(rd['wrong_share'], 3)} |")
        rc = r["mean20_recalibrated"]
        L += ["", "The mean of the 20 at its own thresholds (C's rule: green / orange real errors per group no larger a share "
              "than the production reading's at its thresholds; red at least as pure on every item); pixels pooled:", "",
              "| Chosen on | Thresholds g / o / r | Evaluated on | Mean20 green found / wrong / real | Production green | "
              "Mean20 red found / wrong | Production red |", "|---|---|---|---|---|---|---|"]
        for held, v in rc.items():
            t = v["thresholds"]
            mg, pg = v["mean20"].get("green"), v["production"]["green"]
            mr, pr = v["mean20"].get("red"), v["production"]["red"]
            fm = lambda z: "–" if not z else f"{pct(z['found'])} / {pct(z['wrong'], 2)} / {pct(z.get('real_errors'), 2)}"  # noqa: E731
            fr = lambda z: "–" if not z else f"{pct(z['found'])} / {pct(z['wrong'], 3)}"  # noqa: E731
            L.append(f"| {'all items' if held == 'none' else 'the other scrolls'} | {t['green']} / {t['orange']} / {t['red']} | "
                     f"{'all 8 items' if held == 'none' else held} | {fm(mg)} | {fm(pg)} | {fr(mr)} | {fr(pr)} |")
        L.append("")
    (d / "tta20.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(d / "tta20.md")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
