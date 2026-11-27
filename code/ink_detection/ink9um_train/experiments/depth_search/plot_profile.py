"""The depth profile figure of depth_search: each approach's ink found at FPR 0.5 % (mean of the 8 items ± block-
bootstrap SE) at each of the 17 depths, with its leave-one-scroll-out rule as a dashed line.

    python plot_profile.py results/depth_score.json results/depth_profile.png
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

rec = json.load(open(sys.argv[1], encoding="utf-8"))
shifts = rec["shifts_um"]
names = [f"depth s{s:+06.1f}" for s in shifts]
colors = {"A": "#1f77b4", "B": "#7f7f7f", "C": "#2ca02c", "D": "#d62728"}
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=130)
for a, r in rec["approaches"].items():
    s = r["summary"]
    m = [s[n]["mean"] for n in names]
    e = [s[n]["se"] for n in names]
    ax.plot(shifts, m, "-o", ms=3, color=colors.get(a), label=f"{a} (depth 0: {s[names[8]]['mean']:.3f})")
    ax.fill_between(shifts, [x - y for x, y in zip(m, e)], [x + y for x, y in zip(m, e)], color=colors.get(a),
                    alpha=0.12, lw=0)
    if "rule (LOSO)" in s:
        ax.axhline(s["rule (LOSO)"]["mean"], color=colors.get(a), ls="--", lw=0.8)
ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel("surface moved along its normal (µm; + = toward the scroll axis)")
ax.set_ylabel("ink found at FPR 0.5 % (mean of 8 items)")
ax.set_title("Depth profile (dashed: the viewer's rule, chosen leaving one scroll out)", fontsize=9)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(sys.argv[2])
print("wrote", sys.argv[2])
