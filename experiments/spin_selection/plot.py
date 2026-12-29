"""Render the perturbation and held-out score experiments from aggregate CSVs."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def plot(scan, quality):
    ink, blue, amber, gray = "#192f42", "#1857ae", "#ba481d", "#527373"
    with plt.rc_context({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.edgecolor": ink}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.6), width_ratios=(1.65, 1))
        fig.subplots_adjust(top=.77, bottom=.22, left=.075, right=.975, wspace=.32)
        fig.text(.025, .91, "Changing the first 24 step sizes erases the overlap peaks",
                 fontsize=16, weight="bold")
        for ax in (a, b):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dfe6ec", lw=.75)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(length=0, pad=6)
        a.set_title("512 spins  /  shift 2", loc="left", weight="bold", pad=10)
        for sched, direction, color, label, marker in [
            ("fixed", "sign", blue, "Fixed · signed", "o"),
            ("fixed", "sphere", gray, "Fixed · spherical", "s"),
            ("jitter", "sign", amber, "Varied · signed", "^"),
        ]:
            rows = [r for r in scan if int(r["d"]) == 512 and float(r["ridge"]) == 2
                    and r["schedule"] == sched and r["direction"] == direction]
            x, mean, low, high = np.array([[float(r[k]) for k in ("amplitude", "mean", "low", "high")]
                                           for r in rows]).T
            a.fill_between(x, low, high, color=color, alpha=.13)
            a.plot(x, mean, color=color, lw=1.8, marker=marker, ms=4, label=label)
        a.set(ylim=(-.02, 1.03), xlim=(-.05, 4.05), ylabel="Absolute spin overlap",
              xlabel="Perturbation length / one SignGD step", xticks=np.arange(0, 4.1, .5))
        a.legend(loc="upper center", bbox_to_anchor=(.5, -.235), frameon=False, ncol=3,
                 fontsize=9, columnspacing=1.2, handlelength=1.4)
        b.set_title("18 spins  /  exact enumeration", loc="left", weight="bold", pad=10)
        for sched, color, label, dx in [("fixed", blue, "Fixed", -.18), ("jitter", amber, "Varied", .18)]:
            rows = [r for r in quality if int(r["d"]) == 18 and r["schedule"] == sched]
            mean, low, high = np.array([[float(r[k]) for k in ("mean", "low", "high")]
                                        for r in rows]).T
            pos = np.arange(2) + dx
            b.bar(pos, mean, width=.32, color=color, label=label)
            b.errorbar(pos, mean, yerr=[mean-low, high-mean], fmt="none", ecolor=ink, capsize=3)
            for x, y in zip(pos, mean):
                b.text(x, y+.04, f"{y:.1%}", ha="center", weight="bold", color=color)
        b.set(xticks=[0, 1], xticklabels=["Shift 0.05", "Shift 2"], ylim=(0, .8),
              ylabel="Fraction of optimal excess score")
        b.legend(loc="upper center", bbox_to_anchor=(.5, -.235), frameon=False, ncol=2, fontsize=9)
        return fig


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    plot(read(root / "scan.csv"), read(root / "quality.csv")).savefig(root / "selection.png", dpi=160)
