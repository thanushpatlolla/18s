"""Redraw the regime-boundary figure at paper width from its saved CSV files.

Usage:
    python paper_figure.py /path/to/optimizer-geometry-eos

Run it with that repository's environment (NumPy, SciPy, Matplotlib). It reads the
saved results of experiments/shampoo_regime_boundaries.py and its exact formulas
(beta_c, beta_rot, rotor_closed). No simulation is rerun; only the layout differs
from the original figure, so that it is legible at a 6.5-inch text width.
"""
import csv
import pathlib
import sys

repo = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import experiments.shampoo_regime_boundaries as regime

HERE = pathlib.Path(__file__).resolve().parent
FS = 7


def read(name):
    with (regime.OUT / name).open() as f:
        return list(csv.DictReader(f))


def main():
    plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS - 0.5,
                         "ytick.labelsize": FS - 0.5, "legend.fontsize": FS - 0.5})
    pm = read("phase-map.csv")
    rs = np.array(sorted({float(r["r"]) for r in pm}))
    betas = np.array(sorted({float(r["beta"]) for r in pm}))
    share = np.array([float(r["share_central_flow_state"]) for r in pm]).reshape(len(rs), len(betas))
    tr = read("hysteresis-trace-r2.csv")
    traces = {k: np.array([[float(r["beta"]), float(r["rho"])] for r in tr if r["direction"] == k])
              for k in ("down", "up")}
    edge = [float(v) for v in read("cascade-edges.csv")[0].values()]
    ct = read("cascade-trace-h124.csv")
    ctrace = {k: np.array([[float(r["beta"]), float(r["active_columns"])] for r in ct if r["direction"] == k])
              for k in ("up", "down")}
    mod = {}
    for row in read("modulated-rotor-edge.csv"):
        mod.setdefault(float(row["r"]), []).append(float(row["weak_column_edge_measured"]))
    mr = np.array(sorted(mod))
    mb = np.array([np.nanmean(mod[k]) for k in mr])

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.12, 1, 1]})

    ax = axes[0]
    im = ax.pcolormesh(rs, betas, share.T, cmap=regime.SEQ, vmin=0, vmax=1, shading="nearest", rasterized=True)
    rr = np.geomspace(1.1, 8, 300)
    ax.plot(rr, regime.beta_c(rr), color=regime.ORANGE, lw=1.6, label=r"$\beta_c(r)$")
    ax.plot(rr, regime.beta_rot(rr), color=regime.INK, lw=1.6, ls="--", label=r"$\beta_{\rm rot}(r)$")
    ax.plot(mr, mb, "o", ms=2.8, mfc="white", mec=regime.INK, mew=0.9, label=r"measured ($r>4.26$)")
    ax.set_xscale("log")
    ax.set_xticks([1.25, 2, 4, 8])
    ax.set_xticklabels(["1.25", "2", "4", "8"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"curvature ratio $r$")
    ax.set_ylabel(r"memory $\beta$")
    ax.set_title("(A) share ending in central-flow state", fontsize=FS, loc="left")
    cb = fig.colorbar(im, ax=ax, shrink=0.9, aspect=25, pad=0.02)
    cb.ax.tick_params(labelsize=FS - 1, colors=regime.MUTED)
    ax.legend(frameon=False, loc="lower left", handlelength=1.8, borderaxespad=0.3)
    regime.style(ax)

    ax = axes[1]
    bb = np.linspace(0.08, 0.999, 400)
    ax.plot(bb, regime.rotor_closed(bb)["rho"], color=regime.MUTED, lw=1, ls=":", label="exact rotor")
    ax.axhline(2, color=regime.MUTED, lw=1, ls="-.", label=r"Muon, $\rho=r$")
    ax.axhline(1, color=regime.MUTED, lw=1, ls="--", label=r"flow, $\rho=1$")
    for key, col, lab in (("down", regime.BLUE, "ramp down"), ("up", regime.ORANGE, "ramp up")):
        t = traces[key]
        ax.plot(t[:, 0], t[:, 1], color=col, lw=1.6, label=lab)
    for b, lab, ha in ((regime.beta_rot(2.0), r"$\beta_{\rm rot}$ ", "right"), (regime.beta_c(2.0), r" $\beta_c$", "left")):
        ax.axvline(b, color=regime.GRID, lw=0.8, zorder=0)
        ax.text(b, 3.12, lab, color=regime.INK, ha=ha, fontsize=FS)
    ax.set_ylim(0.8, 3.3)
    ax.set_xlim(0.03, 0.97)
    ax.set_xlabel(r"memory $\beta$")
    ax.set_ylabel(r"frozen edge ratio $\rho$")
    ax.set_title(r"(B) hysteresis at $r=2$", fontsize=FS, loc="left")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.07), handlelength=1.8, borderaxespad=0.2)
    regime.style(ax)

    ax = axes[2]
    for key, col, lab, off in (("up", regime.ORANGE, "ramp up", 0.05), ("down", regime.BLUE, "ramp down", -0.05)):
        t = ctrace[key]
        ax.step(t[:, 0], t[:, 1] + off, where="post", color=col, lw=1.6, label=lab)
    # edge = h1, h2, h3, pair bound, all-column edge, beta_rot(h3/h1), hybrid lower, hybrid upper, CF edge
    for b, lab, ha in ((edge[4], "all-column", "left"), (edge[6], "hybrid lower", "right"),
                       (edge[7], "hybrid upper", "left"), (edge[8], "central-flow", "right")):
        ax.axvline(b, color=regime.GRID, lw=0.8, zorder=0)
        ax.text(b + (0.008 if ha == "left" else -0.008), 4.4, lab, fontsize=FS - 1, color=regime.INK,
                rotation=90, ha=ha, va="top")
    ax.set_yticks([1, 2, 3])
    ax.set_yticklabels(["stiffest\nonly", "hybrid", "all\nthree"])
    ax.set_ylim(0.6, 4.45)
    ax.set_xlim(0.03, 0.97)
    ax.set_xlabel(r"memory $\beta$")
    ax.set_title(r"(C) $3\times3$, $h=(1,2,4)$", fontsize=FS, loc="left")
    ax.legend(frameon=False, loc="lower left", handlelength=1.8, borderaxespad=0.2)
    regime.style(ax)

    for ext, kw in (("pdf", {}), ("png", {"dpi": 220})):
        fig.savefig(HERE / f"regime-boundaries-paper.{ext}", bbox_inches="tight", **kw)


if __name__ == "__main__":
    main()
