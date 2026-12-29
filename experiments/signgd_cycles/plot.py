"""Render the 18-dimensional reference cohort from the saved summary."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

out = Path(__file__).resolve().parent
with (out / "summary.csv").open() as f:
    counts = {(r["family"], r["ridge"], r["metric"]): round(float(r["mean"]) * 1500)
              for r in csv.DictReader(f) if r["cohort"] == "paper" and r["d"] == "18"}

ink, muted = "#162c40", "#476277"
colors = ["#215687", "#47b6aa", "#efae51"]
fig = plt.figure(figsize=(9, 4.95))
ax = fig.add_axes([.03, .11, .94, .69], xlim=(-40, 156), ylim=(-.65, 10.15))
ax.axis("off")
fig.text(.03, .92, "Which cuts did SignGD oscillate on?", fontsize=18, weight="bold", color=ink)
fig.text(.03, .858, "Every run repeated after two steps. Each row shows 1,500 runs on 100 matrices.",
         color=muted, fontsize=11)
labels = ["Globally optimal", "Locally optimal only", "One spin can improve"]
ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)],
          loc="upper left", bbox_to_anchor=(0, 1.066), ncol=3, frameon=False, fontsize=10,
          borderaxespad=0, handlelength=1, labelcolor=ink)
for x, label in [(-40, "Family"), (-8, "Shift"), (110, "Global"), (130, "Local only"), (150, "Improvable")]:
    ax.text(x, 8.85, label, fontsize=9, color=muted, ha="left" if x == -40 else "center")
for i, family in enumerate(["Bipartite", "Triangles", "SK"]):
    ax.text(-40, 7.05 - 3.1 * i, family, weight="bold", color=ink, va="center", fontsize=10)
    for j, shift in enumerate(["0.05", "0.5", "2.0"]):
        y = 7.95 - 3.1 * i - .9 * j
        ax.text(-8, y, shift, ha="center", va="center", fontsize=10, color=ink)
        assert counts[family, shift, "cycle"] == 1500
        hit = counts[family, shift, "optimal"]
        improve = counts[family, shift, "cycle_improvable"]
        start = 0
        for k, count in enumerate([hit, 1500 - hit - improve, improve]):
            ax.barh(y, count / 15, height=.62, left=start, color=colors[k])
            start += count / 15
            ax.text(110 + 20 * k, y, f"{count:,}", ha="center", va="center", fontsize=10, color=ink)
fig.text(.03, .045, "18 spins   /   250 steps   /   step size 0.04   /   exact comparison over 131,072 assignments up to sign",
         color=muted, fontsize=9)
fig.savefig(out / "cycles.png", dpi=165)
