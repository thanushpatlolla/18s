"""Swap one coordinate between reversing endpoints, then let SignGD settle."""
import argparse
import csv
from pathlib import Path

import numpy as np

from ..study import cube, matrices

ROOT = Path(__file__).resolve().parent
TOL = 1e-10


def choose(fields):
    """Take most negative off-diagonal alignment, lowest index on a tie."""
    minimum = fields.min(1)
    return (fields <= minimum[:, None] + TOL).argmax(1), minimum < -TOL


def greedy(off, start, budget=10000):
    """Classical best improving flip, with an incremental field update."""
    s = start.copy()
    f = s @ off
    for _ in range(budget):
        i, improve = choose(f * s)
        rows = np.flatnonzero(improve)
        if not len(rows):
            return s
        k = i[rows]
        f[rows] -= 2 * s[rows, k, None] * off[k]
        s[rows, k] *= -1
    raise RuntimeError("Greedy limit exceeded")


def settle(h, initial, eta, budget=10000):
    """Batched SignGD. Observe both endpoint gradients before intervening."""
    w = initial.copy()
    g_prev = np.zeros_like(w)
    active = np.arange(len(w))
    first = np.zeros_like(w)
    last = np.zeros_like(w)
    first_calls = np.zeros(len(w), dtype=int)
    swaps = first_calls.copy()
    calls = first_calls.copy()
    for step in range(1, budget + 1):
        g = w[active] @ h
        s = np.sign(g)
        if not np.all(np.abs(s) == 1):
            raise ValueError("Tied or nonfinite gradient")
        cycle = (s == -np.sign(g_prev[active])).all(1)
        locked = active[cycle]
        if len(locked):
            # s is directed from the current endpoint to its predecessor.
            fields = s[cycle] * (g[cycle] - g_prev[locked]) / eta - h.diagonal()
            index, improve = choose(fields)
            new = swaps[locked] == 0
            first[locked[new]] = s[cycle][new]
            first_calls[locked[new]] = step
            done = locked[~improve]
            last[done] = s[cycle][~improve]
            calls[done] = step
            swap = locked[improve]
            i = index[improve]
            w[swap, i] -= eta * s[cycle][improve, i]
            g_prev[swap] = 0  # the swap was not an ordinary SignGD step
            swaps[swap] += 1
        moving = active[~cycle]
        g_prev[moving] = g[~cycle]
        w[moving] -= eta * s[~cycle]
        if not len(locked):
            continue
        active = np.concatenate((moving, swap))
        if not len(active):
            return first, last, first_calls, calls, swaps
    raise RuntimeError("Swap limit exceeded")


def trial(d, seed, n, states, gaussian=False):
    rng = np.random.default_rng([seed, 63])
    if gaussian:
        upper = np.triu(np.random.default_rng([seed, 64]).normal(size=(d, d)), 1)
        h0 = (upper + upper.T) / np.sqrt(d)
        h0 -= np.linalg.eigvalsh(h0)[0] * np.eye(d)
    else:
        _, h0 = next(matrices(seed, d))
    off = h0 - np.diag(h0.diagonal())
    denom = ((states @ off) * states).sum(1).max() if states is not None else d
    eta = .04 * np.sqrt(18 / d)
    start = rng.normal(size=(n, d))
    start /= np.linalg.norm(start, axis=1, keepdims=True)
    for ridge in (.05, 2.):
        h = h0 + ridge * np.eye(d)
        first, last, initial_calls, calls, swaps = settle(h, start, eta)
        direct = greedy(off, first)
        if (last * (last @ off)).min() < -TOL or (direct * (direct @ off)).min() < -TOL:
            raise RuntimeError("One-flip optimality failed")
        before, after, greedy_score = [
            ((s @ off) * s).sum(1) / denom for s in (first, last, direct)]
        metrics = dict(first=before, swap=after, greedy=greedy_score,
                       swap_minus_first=after-before, swap_minus_greedy=after-greedy_score,
                       worse_than_first=after < before - TOL,
                       same_greedy=np.abs((last * direct).mean(1)) == 1,
                       first_calls=initial_calls, final_calls=calls, swaps=swaps)
        if states is not None:
            metrics.update(swap_hit=after >= 1-TOL, greedy_hit=greedy_score >= 1-TOL)
        for k, values in metrics.items():
            yield (ridge, k), np.mean(values)


def run(dims=(18, 128, 512), seeds=64, n=32, first=12000, gaussian=False):
    for d in dims:
        states = cube(d) if d <= 18 else None
        groups = {}
        for seed in range(first, first+seeds):
            for key, value in trial(d, seed, n, states, gaussian):
                groups.setdefault(key, []).append(value)
        idx = np.random.default_rng(845).integers(seeds, size=(5000, seeds))
        for (ridge, metric), values in groups.items():
            lo, hi = np.quantile(np.array(values)[idx].mean(1), [.025, .975])
            yield dict(d=d, ridge=ridge, metric=metric, mean=np.mean(values), low=lo, high=hi)
        print(f"Completed {d=}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", type=int, nargs="+", default=(18, 128, 512))
    parser.add_argument("--seeds", type=int, default=64)
    parser.add_argument("--first", type=int, default=12000)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--gaussian", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "swap.csv")
    args = vars(parser.parse_args())
    out = args.pop("out")
    rows = list(run(**args))
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
