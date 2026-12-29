"""Change the phase of every coordinate, keeping perturbation lengths matched."""
import argparse
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .study import evolve, matrices, overlap
else:
    from study import evolve, matrices, overlap


def perturbations(start, rng, eta, grid):
    signs = rng.choice([-1., 1.], start.shape)
    normal = rng.normal(size=start.shape)
    sphere = normal * (np.sqrt(start.shape[1]) / np.linalg.norm(normal, axis=1, keepdims=True))
    return np.array([start + k * eta * v for v in (signs, sphere) for k in grid])


def warmup(h, initial, eta, offsets):
    """Each complementary pair has total step length 2 eta."""
    w = initial.copy()
    for offset in offsets:
        for factor in (1 + offset, 1 - offset):
            s = np.sign(w @ h)
            if not np.all(np.abs(s) == 1):
                raise ValueError("Tied or nonfinite gradient in warmup")
            w -= eta * factor * s
    return w


def scan(d, seeds, n, first, steps):
    grid = np.arange(0, 4.01, .25)
    eta = .04 * np.sqrt(18 / d)
    scores = []
    for seed in range(first, first + seeds):
        rng = np.random.default_rng([seed, 3])
        a = rng.normal(size=(n, d))
        start = a / np.linalg.norm(a, axis=1, keepdims=True)
        initial = perturbations(start, rng, eta, grid)
        _, h0 = next(matrices(seed, d))
        matched = []
        offsets = rng.uniform(-.5, .5, 12)
        for ridge in (.05, 2.):
            h = h0 + ridge * np.eye(d)
            flat = initial.reshape(-1, d)
            for w in (flat, warmup(h, flat, eta, offsets)):
                end, locked = evolve(lambda x: x @ h, w, eta, steps)
                if not locked.all():
                    raise RuntimeError(f"Unresolved cycle for seed {seed} at d={d}")
                end = end.reshape(2, len(grid), n, d)
                values = overlap(end, end[:, :1]).mean(axis=-1)
                matched.append(np.vstack((values, values[0] - values[1])))
        scores.append(matched)
    scores = np.asarray(scores)
    idx = np.random.default_rng(241).integers(seeds, size=(5000, seeds))
    for i, ridge in enumerate((.05, .05, 2., 2.)):
        lo, hi = np.quantile(scores[:, i][idx].mean(1), [.025, .975], axis=0)
        schedule = "jitter" if i % 2 else "fixed"
        for j, direction in enumerate(("sign", "sphere", "difference")):
            for k, amplitude in enumerate(grid):
                yield dict(d=d, ridge=ridge, schedule=schedule, direction=direction, amplitude=amplitude,
                           mean=scores[:, i, j, k].mean(), low=lo[j, k], high=hi[j, k])


def run(dims=(18, 128, 512), seeds=20, n=32, first=400, steps=500):
    rows = []
    for d in dims:
        rows.extend(scan(d, seeds, n, first, steps))
        print(f"Completed d={d}", flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", type=int, nargs="+", default=(18, 128, 512))
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--first", type=int, default=400)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("scan.csv"))
    args = vars(parser.parse_args())
    dest = args.pop("out")
    result = run(**args)
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, result[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
