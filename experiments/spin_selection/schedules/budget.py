"""Paired dense-matvec budgets for swaps versus greedy restarts."""
import argparse
import csv

import numpy as np

from ..study import cube, matrices
from .swap import ROOT, TOL, choose, settle


def cycles(h, start, eta, budget=500):
    """Return one cycle per start and the number of full gradient calls used."""
    w = start.copy()
    signs = np.zeros_like(w)
    active = np.arange(len(w))
    calls = np.zeros(len(w), dtype=int)
    for t in range(1, budget+1):
        s = np.sign(w[active] @ h)
        if not np.all(np.abs(s) == 1):
            raise ValueError("Tied or nonfinite gradient")
        done = (s == -signs[active]).all(1)
        signs[active] = s
        calls[active[done]] = t
        if done.all():
            return signs, calls
        active = active[~done]
        w[active] -= eta * signs[active]
    raise RuntimeError("Unresolved restart")


def polish(off, start, budget, fee):
    """Spend d row updates on the initial field, then fee per improving flip."""
    d = len(off)
    if np.any(budget < d):
        raise ValueError("Cannot pay for the field")
    s = start.copy()
    fields = s @ off
    cost = np.full(len(s), d)
    for _ in range(10000):
        index, improve = choose(s * fields)
        rows = np.flatnonzero(improve & (cost + fee <= budget))
        if not len(rows):
            return (s * fields).sum(1), cost
        i = index[rows]
        fields[rows] -= 2 * s[rows, i, None] * off[i]
        s[rows, i] *= -1
        cost[rows] += fee
    raise RuntimeError("Polishing limit exceeded")


def restart(h, off, first, calls, cap, eta, rng, fee):
    """Use the first cycle, then try fresh starts in sequence. Never skip a costly one."""
    d = len(h)
    remaining = (cap - calls) * d
    # A no-swap first cut is already locally optimal and needs no new evaluation.
    best = np.full(len(first), -np.inf)
    count = np.zeros(len(first), dtype=int)
    active = np.flatnonzero(remaining >= d)
    signs = first[active]
    while len(active):
        score, used = polish(off, signs, remaining[active], fee)
        remaining[active] -= used
        best[active] = np.maximum(best[active], score)
        count[active] += 1
        active = active[remaining[active] >= 3*d]  # at least two gradients + field
        if not len(active):
            break
        a = rng.normal(size=(len(active), d))
        signs, expense = cycles(h, a / np.linalg.norm(a, axis=1, keepdims=True), eta)
        # Simulate offline. If no field fits after settling, discard this start
        # and end that run. No sign or score from it enters the comparison.
        fits = remaining[active] >= (expense+1)*d
        active = active[fits]
        signs = signs[fits]
        remaining[active] -= expense[fits]*d
    if np.any(remaining < 0):
        raise RuntimeError("Exceeded restart budget")
    return best, count


def trial(seed, d, n, states):
    rng = np.random.default_rng([seed, 76])
    _, h0 = next(matrices(seed, d))
    off = h0 - np.diag(h0.diagonal())
    denom = ((states @ off)*states).sum(1).max() if states is not None else d
    eta = .04 * np.sqrt(18/d)
    a = rng.normal(size=(n, d))
    start = a / np.linalg.norm(a, axis=1, keepdims=True)
    for ridge in (.05, 2.):
        h = h0 + ridge*np.eye(d)
        first, last, calls, cap, _ = settle(h, start, eta)
        # Offline grading only, including no-swap runs common to both methods.
        swap_score = ((last @ off)*last).sum(1) / denom
        for fee in (1, 4):
            restarts = np.random.default_rng([seed, 77])
            best, count = restart(h, off, first, calls, cap, eta, restarts, fee)
            assert np.array_equal(count == 0, calls == cap)
            greedy_score = np.where(count > 0, best/denom, swap_score)
            gap = swap_score - greedy_score
            metrics = dict(swap=swap_score, greedy=greedy_score, swap_minus_greedy=gap,
                           swap_win=gap > TOL, greedy_win=gap < -TOL, budget=cap,
                           starts=np.maximum(count, 1), restarted=count > 1)
            if states is not None:
                metrics.update(swap_hit=swap_score >= 1-TOL, greedy_hit=greedy_score >= 1-TOL)
            for metric, values in metrics.items():
                yield (ridge, fee, metric), values.mean()


def run(dims=(18, 128, 512), seeds=48, n=16, first=14000):
    for d in dims:
        states = cube(d) if d <= 18 else None
        groups = {}
        for seed in range(first, first+seeds):
            for key, value in trial(seed, d, n, states):
                groups.setdefault(key, []).append(value)
        idx = np.random.default_rng(845).integers(seeds, size=(5000, seeds))
        for (ridge, fee, metric), values in groups.items():
            lo, hi = np.quantile(np.array(values)[idx].mean(1), [.025, .975])
            yield dict(d=d, ridge=ridge, fee=fee, metric=metric,
                       mean=np.mean(values), low=lo, high=hi)
        print(f"Completed {d=}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", type=int, nargs="+", default=(18, 128, 512))
    parser.add_argument("--seeds", type=int, default=48)
    parser.add_argument("--first", type=int, default=14000)
    parser.add_argument("--n", type=int, default=16)
    args = vars(parser.parse_args())
    rows = list(run(**args))
    with (ROOT / "budget.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
