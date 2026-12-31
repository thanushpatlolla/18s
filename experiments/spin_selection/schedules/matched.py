"""Order and lattice experiments on paired shifted SK matrices."""
import argparse
import csv
from pathlib import Path

import numpy as np

from ..study import cube, matrices, evolve, overlap

ORDER = ("shuffled", "ascending", "descending")
RIDGES = (.05, 2.)
ROOT = Path(__file__).resolve().parent


def matched(cosine, sine):
    """Rotate the centered part of a 4-step block, preserving its norm."""
    a = np.array([-1., -1., 1., 1.])
    b = np.array([-1., 1., -1., 1.])
    return np.repeat(1.5 + .5 * (cosine * a + sine * b), 6)


def prefixes(rng):
    """A common rank permutation within a matrix pairs the shuffled arms."""
    perm = rng.permutation(24)
    yield "fixed", np.ones(24)
    for label, q in [("integer", matched(1., 0.)), ("fraction", matched(.8, .6))]:
        yield label + "_shuffled", q[perm]
        yield label + "_ascending", q
        yield label + "_descending", q[::-1]
    # Same permutation at two smaller departures, to test sensitivity.
    for angle in (.02, .1):
        yield f"angle_{angle}", matched(np.cos(angle), np.sin(angle))[perm]
    ramp = np.linspace(5, 1, 24)
    yield "ramp_down", ramp
    yield "ramp_up", ramp[::-1]


def prefix_update(h, initial, eta, multipliers):
    """Move all trajectories through 24 steps, even if they reverse early."""
    w = np.broadcast_to(initial, (len(multipliers), *initial.shape)).copy()
    for step in multipliers.T:
        s = np.sign(w @ h)
        if not np.all(abs(s) == 1):
            raise ValueError("Tied or nonfinite prefix gradient")
        w -= (eta * step[:, None, None]) * s
    return w


def trial(seed, d, n, states):
    rng = np.random.default_rng([seed, 62])
    _, h0 = next(matrices(seed, d))
    off = h0 - np.diag(h0.diagonal())
    denom = ((states @ off) * states).sum(1).max() if states is not None else d
    eigen = np.sign(np.linalg.eigh(off)[1][:, -1])
    if not np.all(abs(eigen) == 1):
        raise ValueError("Zero in eigenvector")
    labels, factors = zip(*prefixes(rng))
    eta = .04 * np.sqrt(18 / d)
    a, b = rng.normal(size=(2, n, d))
    unit = a / np.linalg.norm(a, axis=1, keepdims=True)
    sphere = b * (np.sqrt(d) / np.linalg.norm(b, axis=1, keepdims=True))
    signed = rng.choice([-1., 1.], size=(n, d))
    starts = np.vstack([unit, unit + eta * signed, unit + eta * sphere])
    for ridge in RIDGES:
        h = h0 + ridge * np.eye(d)
        w = prefix_update(h, starts, eta, np.array(factors))
        end, locked = evolve(lambda u: u @ h, w.reshape(-1, d), eta, 500)
        if not locked.all():
            raise RuntimeError(f"Unresolved endpoint {seed=} {d=} {ridge=}")
        base, signed_end, sphere_end = np.split(end.reshape(w.shape), 3, axis=1)
        # Compare the *replicas' difference* to the initial signed displacement.
        # A perfect echo means their relative residues were preserved modulo 2 eta.
        diff = (w[:, n:2*n] - w[:, :n]) / eta - signed
        echo = np.cos(np.pi * diff).mean(axis=(1, 2))
        excess = (base * (base @ off)).sum(2).mean(1) / denom
        contrast = (overlap(base, signed_end) - overlap(base, sphere_end)).mean(1)
        rows = dict(zip(labels, np.stack((excess, contrast, echo), axis=1)))
        for order in ORDER:
            rows["fraction_minus_integer_" + order] = (
                rows["fraction_" + order] - rows["integer_" + order])
        for name in ("down", "up"):
            rows["ramp_" + name + "_minus_fixed"] = rows["ramp_" + name] - rows["fixed"]
        rows["ramp_down_minus_up"] = rows["ramp_down"] - rows["ramp_up"]
        rows["rounded_eigenvector"] = [eigen @ off @ eigen / denom]
        for name, values in rows.items():
            for metric, value in zip(("score", "overlap_gap", "phase_cosine"), values):
                yield (ridge, name, metric), value


def run(dims=(18, 128, 512), seeds=64, first=11000, n=24):
    for d in dims:
        states = cube(d) if d <= 18 else None
        groups = {}
        for seed in range(first, first + seeds):
            for key, value in trial(seed, d, n, states):
                groups.setdefault(key, []).append(value)
        idx = np.random.default_rng(845).integers(seeds, size=(5000, seeds))
        for (ridge, name, metric), values in groups.items():
            if len(values) != seeds:
                raise RuntimeError(f"Incomplete group {name=} {metric=}")
            lo, hi = np.quantile(np.array(values)[idx].mean(1), [.025, .975])
            yield dict(d=d, ridge=ridge, comparison=name, metric=metric,
                       mean=np.mean(values), low=lo, high=hi)
        print(f"Completed {d=}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", type=int, nargs="+", default=(18, 128, 512))
    parser.add_argument("--seeds", type=int, default=64)
    parser.add_argument("--first", type=int, default=11000)
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--out", type=Path, default=ROOT / "matched.csv")
    args = vars(parser.parse_args())
    out = args.pop("out")
    rows = list(run(**args))
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
