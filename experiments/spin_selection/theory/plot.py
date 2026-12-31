"""Compare coupled-spin estimates with the leading large-diagonal law."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(rows):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.55), sharex=True)
    fig.subplots_adjust(left=.067, bottom=.25, right=.98, top=.80, wspace=.24)
    fig.text(.021, .918, "Which predictions transfer to other starts?", fontsize=15,
             weight="bold", color="#192f42")
    for ax, metric, title in zip(axes, ["uniform_score", "uniform_deficit", "gaussian_deficit"],
                                ["Uniform · excess per spin", "Uniform · overlap loss",
                                 "Gaussian · overlap loss"]):
        ax.set_title(title, fontsize=11, loc="left", color="#192f42")
        ax.axhline(1, ls="--", lw=1, color="#192f42")
        for d, color in zip([32, 128, 512], ["#ba481d", "#527373", "#1857ae"]):
            data = [r for r in rows if int(r["d"]) == d and r["metric"] == metric]
            x, y, lo, hi, p = np.array([[float(r[k]) for k in
                                        ["lam", "mean", "low", "high", "prediction"]]
                                       for r in data]).T
            ax.fill_between(x, lo/p, hi/p, color=color, alpha=.1)
            ax.plot(x, y/p, lw=1.6, marker='o', ms=4, color=color, label=f"{d} spins")
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, [f"{v:g}" for v in x])
        ax.minorticks_off()
        ax.set_ylim((.66, 1.36) if metric.startswith("uniform") else (.0, 1.55))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel("Measured / leading term", fontsize=10)
    fig.text(.07, .048, "Total diagonal λ", fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower right", ncol=3, frameon=False)
    return fig


if __name__ == "__main__":
    root = Path(__file__).parent
    with (root / "response.csv").open() as f:
        plot(list(csv.DictReader(f))).savefig(root / "response.png", dpi=160)
