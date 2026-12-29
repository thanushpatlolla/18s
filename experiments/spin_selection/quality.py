"""Does disrupting the fixed step improve the terminal sign score?"""
import argparse
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .study import cube, matrices, evolve
    from .scan import warmup
else:
    from study import cube, matrices, evolve
    from scan import warmup


def quality(d, seeds, n, first):
    eta = .04 * np.sqrt(18 / d)
    states = cube(d) if d <= 18 else None
    scores = []
    for seed in range(first, first + seeds):
        rng = np.random.default_rng([seed, 4])
        a = rng.normal(size=(n, d))
        start = a / np.linalg.norm(a, axis=1, keepdims=True)
        offsets = rng.uniform(-.5, .5, 12)
        _, h0 = next(matrices(seed, d))
        off = h0 - np.diag(h0.diagonal())
        denom = ((states @ off) * states).sum(1).max() if states is not None else d
        paired = []
        for ridge in (.05, 2.):
            h = h0 + ridge * np.eye(d)
            both = np.vstack([start, warmup(h, start, eta, offsets)])
            end, locked = evolve(lambda x: x @ h, both, eta, 500)
            if not locked.all():
                raise RuntimeError(f"Unresolved cycle for seed {seed} at d={d}")
            fixed, jitter = ((end @ off) * end).sum(1).reshape(2, n).mean(1) / denom
            paired.append([fixed, jitter, jitter - fixed])
        scores.append(paired)
    scores = np.asarray(scores)
    idx = np.random.default_rng(241).integers(seeds, size=(5000, seeds))
    lo, hi = np.quantile(scores[idx].mean(1), [.025, .975], axis=0)
    for i, ridge in enumerate((.05, 2.)):
        for j, schedule in enumerate(("fixed", "jitter", "change")):
            yield dict(d=d, ridge=ridge, schedule=schedule,
                       normalization="exact" if states is not None else "per_spin",
                       mean=scores[:, i, j].mean(), low=lo[i, j], high=hi[i, j])


def run(dims=(18, 128, 512), seeds=100, n=128, first=500):
    rows = []
    for d in dims:
        rows.extend(quality(d, seeds, n, first))
        print(f"Completed d={d}", flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", type=int, nargs="+", default=(18, 128, 512))
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--first", type=int, default=500)
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--out", type=Path, default=Path("quality.csv"))
    args = vars(parser.parse_args())
    dest = args.pop("out")
    result = run(**args)
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, result[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
