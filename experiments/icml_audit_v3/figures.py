"""Candidate figures from the exact rational witness and recorded paired runs."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np, json
from pathlib import Path
from fractions import Fraction
from summarize import get
from reentry import A

Path("figures").mkdir(exist_ok=True)
blue = "#24588b"
red = "#bb422a"
teal = "#087b73"
gray = "#5b6879"
ink = "#162639"
mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bac2cf",
        "axes.titleweight": "bold",
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": gray,
        "ytick.color": gray,
        "axes.titlelocation": "left",
        "axes.titlepad": 11,
        "axes.grid": True,
        "grid.alpha": 0.20,
        "axes.axisbelow": True,
        "lines.linewidth": 2,
        "figure.facecolor": "white",
    }
)


def save(fig, name):
    fig.savefig(
        "figures/" + name + ".png", dpi=240, bbox_inches="tight", pad_inches=0.15
    )
    plt.close(fig)


def radius(ax, grid, d=0):
    a = np.array(A, float)
    E = np.eye(3)[:, :2]
    R = np.array([(1 - b) * (1 - d) * E.T @ a for b in grid])
    j = np.concatenate(
        [
            np.concatenate(
                [2 * a - np.eye(3) - 2 * E @ R, -2 * grid[:, None, None] * E], 2
            ),
            np.concatenate([R, grid[:, None, None] * np.eye(2)], 2),
        ],
        1,
    )
    vals = abs(np.linalg.eigvals(j)).max(1)
    return np.maximum(vals, np.sqrt(grid))


fig, axs = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
for ax, low, high, y0, y1 in [
    (axs[0], 0.20, 0.452, 0.90, 1.12),
    (axs[1], 0.416, 0.422, 0.988, 1.029),
]:
    grid = np.linspace(low, high, 1200)
    ax.axhline(1, color=ink, lw=1.1, ls="--")
    ax.plot(grid, radius(ax, grid), color=blue)
    for a, c in [(0, 0.3255296097), (0.41839844075, 0.42047594896)]:
        ax.axvspan(a, c, color=teal, alpha=0.13)
    ax.set(xlim=(low, high), ylim=(y0, y1), xlabel=r"Memory $\beta_2$")
    ax.xaxis.set_major_locator(MaxNLocator(4))
axs[0].set_title("A   One fixed 2 × 2 cycle")
axs[0].set_ylabel("Joint spectral radius")
axs[0].text(0.235, 1.075, "Stable", color=teal)
axs[0].text(0.339, 0.94, "Unstable", color=red)
axs[1].set_title("B   Stability returns briefly")
axs[1].text(0.41945, 1.020, "Stable", ha="center", color=teal)
ax = axs[2]
ax.set_title("C   One 10 × 10 layer")
M = np.array([x["fourth"] for x in get("many")[0]["blocks"]])
for i, row in enumerate([*M, M.min(0)]):
    ax.scatter(
        np.arange(-5, 6),
        np.repeat(5 - i, 11),
        s=52 if i == 5 else 28,
        c=[teal if t == 1 else red for t in row],
        marker="o",
    )
ax.axhline(0.5, color=gray, lw=0.8)
ax.set(
    yticks=range(6),
    yticklabels=["Joint", "5", "4", "3", "2", "1"],
    xlabel=r"Offset from $\beta_2=0.37$  ($10^{-4}$)",
    xticks=[-5, -3, -1, 1, 3, 5],
    ylim=(-0.6, 6),
)
ax.grid(False)
ax.text(-5, 5.6, "Stable", color=teal)
ax.text(-1.6, 5.6, "Unstable", color=red)
save(fig, "reentry")
D = get("f*")
fig, axs = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
T = [0, 0.35, 0.75, 1.57]
w = lambda t: sorted(
    [r for r in D if r["seed"] >= 100 and r["theta"] == t and r["ex"] == 1.2],
    key=lambda r: r["seed"],
)
for j, col, lab in [(2, red, "Polar"), (5, teal, "Shampoo 0.70"), (0, gray, "GD")]:
    x = np.array([[r["grid"][j]["time90"] for r in w(t)] for t in T])
    axs[0].plot(T, x, color=col, alpha=0.09, lw=0.7)
    axs[0].plot(T, x.mean(1), color=col, label=lab, marker="o")
axs[0].set(xlabel="Mixing angle (rad)", ylabel="Steps to sustained recovery", xticks=T)
axs[0].legend(frameon=False, loc="upper left", fontsize=9)
axs[0].set_title("A   Recovery across 20 seeds")
ax = axs[1]
for j, (b, st) in enumerate(
    [(0, "reset"), (0.7, "reset"), (0.7, "inherit"), (0.99, "reset"), (0.99, "inherit")]
):

    def vals(r, arm):
        return np.mean(
            [
                a["time90"]
                for a in r["arms"]
                if a["b"] == b and a["state"] == st and a["arm"] == arm
            ]
        )

    d = np.array([vals(r, "low") - vals(r, "high") for r in w(1.57)])
    ax.scatter(
        d, np.linspace(4 - j - 0.14, 4 - j + 0.14, len(d)), s=10, color=blue, alpha=0.45
    )
    ax.scatter(d.mean(), 4 - j, marker="D", c=red, s=32)
ax.axvline(0, ls="--", color=gray, lw=1)
ax.set(
    yticks=range(5),
    yticklabels=[".99 inherited", ".99 reset", ".70 inherited", ".70 reset", "Polar"],
    xlabel="Low − high (steps)",
    ylim=(-0.6, 4.6),
)
ax.set_title("B   Step 8 intervention")
ax = axs[2]
for i in range(2):
    for j in range(2):
        r = [x[j] for x in get("twin%d_*" % (3 + i))]
        for h, key in enumerate(["path", "local"]):
            a, c = np.mean([x["H"][key] for x in r], 0)
            y = 3 - 2 * i - j + 0.11 - 0.22 * h
            ax.plot(
                [a, c],
                [y, y],
                lw=3,
                c=[red, teal][h],
                marker="|",
                ms=9,
                label=["Raw", "Refined"][h] if i == j == 0 else None,
            )
ax.set(
    yticks=range(4),
    yticklabels=["CNN polar", "CNN sign", "Deep polar", "Deep sign"],
    xlabel="Mean capture bracket",
    xlim=(0, 1.03),
    ylim=(-0.8, 3.6),
)
ax.legend(frameon=False, loc="upper left", fontsize=9)
ax.set_title("C   Raw and refined directions")
save(fig, "evidence")
