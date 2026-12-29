"""Measure unscaled SignGD cycles, local cuts and exact optimum hits separately."""

import csv
from pathlib import Path

import numpy as np
import torch

from src.models import VectorQuadratic, make_spinglass_quadratic_H

OUT = Path(__file__).resolve().parent
RIDGES = (0.05, 0.5, 2.0)
TOL = 1e-10


def problems(d, seed):
    """Two weighted circulants share the backbone, edge count and weights."""
    yield "SK", make_spinglass_quadratic_H(d, lambda_min=0, seed=seed).numpy()
    weights = np.random.default_rng(seed).uniform(0.5, 1.5, size=(2, d)) / 4
    for family, stride in (("Bipartite", 3), ("Triangles", 2)):
        adj = np.zeros((d, d))
        i = np.arange(d)
        adj[i, (i + 1) % d] = weights[0]
        adj[i, (i + stride) % d] = weights[1]
        adj += adj.T
        yield family, np.diag(adj.sum(axis=1)) - adj


def signs(d):
    # Quotient by the global sign symmetry, fixing the final spin to +1.
    return 1.0 - 2 * ((np.arange(1 << (d - 1))[:, None] >> np.arange(d)) & 1)


def starts(d, first):
    eye = torch.eye(d, dtype=torch.float64)
    return np.stack([VectorQuadratic(eye, seed=first + i).w.detach().numpy()
                     for i in range(15)])


def census(h0, states):
    """Exact static comparisons, independent of all training trajectories."""
    fields = states * (states @ h0)
    scores = fields.sum(axis=1)
    one_local = (fields >= h0.diagonal() - TOL).all(axis=1)
    weakest = fields.min(axis=1)
    return scores.max(), one_local.mean(), weakest


def observe(h, w0, lr, steps):
    w = w0.copy()
    for _ in range(steps):
        w -= lr * np.sign(w @ h)
    s = np.sign(w @ h)
    if (s == 0).any():
        raise ValueError("Zero gradient component outside the sign cube")
    next_w = w - lr * s
    cycles = (np.sign(next_w @ h) == -s).all(axis=1)
    # Check the actual midpoint, which need not be the minimizer.
    margin = s * (s @ h)
    predicted = (lr * margin > np.abs((w + next_w) @ h)).all(axis=1)
    np.testing.assert_array_equal(predicted, cycles)
    local = (margin >= h.diagonal() - TOL).all(axis=1)
    return s, cycles, local, margin.sum(axis=1)


def measure(family, h0, static, w0, lr, steps, ridges=RIDGES):
    top, local_fraction, weakest = static
    d = len(h0)
    for ridge in ridges:
        h = h0 + ridge * np.eye(d)
        _, cycles, local, scores = observe(h, w0, lr, steps)
        exact = np.abs(scores - (top + d * ridge)) < TOL
        excess = (scores - h.trace()) / (top - h0.trace())
        assert (local | ~exact).all()
        assert np.max(excess) <= 1 + TOL
        row = dict(ridge=ridge, cycle=cycles.mean(), improvable=(~local).mean(),
                   cycle_improvable=(cycles & ~local).mean(), optimal=exact.mean(),
                   excess=excess.mean(), possible_cycle=(weakest + ridge > 0).mean(),
                   possible_local=local_fraction)
        if family != "SK":
            row["cut_fraction"] = ((scores - ridge * d) / top).mean()
        yield row


def interval(values, indices):
    lo, hi = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
    return [round(float(v), 7) for v in (values.mean(), lo, hi)]


def main():
    rows = []
    indices = np.random.default_rng(2026).integers(100, size=(5000, 100))
    for d in (10, 14, 18):
        states = signs(d)
        common = starts(d, 0)
        for seed in range(100):
            # Reproduce the paper's starts, then check disjoint starts and step sizes.
            fresh = starts(d, 1000 + seed * 15)
            for family, h0 in problems(d, seed):
                if d != 18 and family != "SK":
                    continue
                optimum, local_fraction, weakest = census(h0, states)
                if family == "Bipartite":
                    np.testing.assert_allclose(optimum, 2 * h0.trace())
                settings = [("paper", common, 0.04, 250)]
                if d == 18:
                    settings += [("fresh", fresh, lr, 1000) for lr in (0.02, 0.04, 0.08)]
                for cohort, w0, lr, steps in settings:
                    for result in measure(family, h0, (optimum, local_fraction, weakest), w0, lr, steps):
                        rows.append(dict(family=family, d=d, seed=seed, cohort=cohort,
                                         lr=lr, steps=steps, **result))
    # Graphs, not individual trajectories, are the resampling units.
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("family", "d", "cohort", "lr", "steps"))
        groups.setdefault(key, {}).setdefault(row["ridge"], []).append(row)
    with (OUT / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["family", "d", "cohort", "lr", "steps", "ridge", "metric",
                         "mean", "lower", "upper"])
        for key, block in groups.items():
            metrics = set(block[RIDGES[0]][0]) - {"family", "d", "seed", "cohort", "lr", "steps", "ridge"}
            for metric in sorted(metrics):
                values = {}
                for ridge, data in block.items():
                    assert [r["seed"] for r in data] == list(range(100))
                    values[ridge] = np.array([r[metric] for r in data])
                    writer.writerow([*key, ridge, metric, *interval(values[ridge], indices)])
                change = values[RIDGES[-1]] - values[RIDGES[0]]
                writer.writerow([*key, "high-low", metric, *interval(change, indices)])


if __name__ == "__main__":
    main()
