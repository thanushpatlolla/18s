"""Make the checkpoint figure using only aggregate data."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent
INK = "#192f42"
BLUE = "#174cac"
RED = "#b44115"


def series(rows, dataset, metric, method="live"):
    return np.array([[float(r[k]) for k in ("factor", "mean", "low", "high")]
                     for r in rows if r["checkpoint"] == "256" and r["method"] == method
                     and r["metric"] == metric and r["dataset"] == dataset]).T


def line(ax, vals, label, color, dashed=False):
    x, y, lo, hi = vals
    ax.fill_between(x, lo, hi, color=color, alpha=.09)
    ax.plot(x, y, "s--" if dashed else "o-", label=label, lw=2, ms=4, color=color)


def render(primary, extra):
    with plt.rc_context({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK}):
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.5))
        fig.subplots_adjust(left=.055, right=.99, bottom=.285, top=.76, wspace=.25)
        fig.text(.022, .92, "A strong checkpoint penalty reverses the response to one signed step",
                 fontsize=16, weight="bold")
        fig.text(.022, .844, "Full-batch SignGD   /   checkpoint 256   /   128 further updates   /   12 seeds per dataset",
                 color="#455f74", fontsize=11)
        for ax, title in zip(axes, ["Absolute overlap", "Signed overlap", "Prediction error · half step size"]):
            ax.set_title(title, fontsize=11, weight="bold", loc="left", pad=10)
            ax.grid(axis="y", color="#dfe6ec")
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(length=0, pad=5)
            ax.set(xticks=[0, .5, 1, 1.5, 2], xlim=(-.04, 2.04))
        axes[0].set_ylim(-.025, 1.04)
        axes[1].set_ylim(-1.06, 1.06)
        axes[1].axhline(0, color=INK, alpha=.6, lw=.8)
        axes[2].set_ylim(0, .7)
        for dataset, label, color in [("mnist", "MNIST", BLUE), ("cifar10", "CIFAR-10", RED)]:
            for metric, name, dashed in [("one", "signed step", False), ("sphere", "random direction", True)]:
                line(axes[0], series(primary, dataset, metric), f"{label} · {name}", color, dashed)
            for metric, name, dashed in [("signed_one", "one step", False), ("signed_two", "two steps", True)]:
                line(axes[1], series(primary, dataset, metric), f"{label} · {name}", color, dashed)
            for method, name, dashed in [("taylor", "full Hessian", False), ("one_mode", "one mode", True)]:
                line(axes[2], series(extra, dataset, "one_error", method), f"{label} · {name}", color, dashed)
        for ax in axes:
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), fontsize=8.3,
                      handlelength=1.9, frameon=False, ncol=2, columnspacing=1.1, handletextpad=.45)
        fig.text(.5, .045, "Added diagonal curvature / estimated Hessian norm", ha="center", fontsize=11)
        return fig


if __name__ == "__main__":
    with open(ROOT/"checkpoints.csv") as f, open(ROOT/"transfer.csv") as g:
        render(list(csv.DictReader(f)), list(csv.DictReader(g))).savefig(ROOT/"checkpoints.png", dpi=155)
