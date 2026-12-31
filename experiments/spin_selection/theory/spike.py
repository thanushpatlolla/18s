"""Flat and random positive semidefinite rank-one spike with matched replicas."""
import csv
from math import exp, pi, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np

from ..study import overlap

LAM = (.05, .25, .4, .5, .6, .75, .9, 1., 1.1, 1.25, 2.)


def continuum(shape, lam):
    """Return normalized spike alignment and phase alignment at a symmetric cycle."""
    if lam >= 1:
        if shape == "flat" and lam == 1:
            return np.nan, np.nan
        return 0., 1.
    if shape == "flat":
        return 1., 0.
    z = NormalDist().inv_cdf((1 + lam)/2)
    mu = sqrt(2/pi)
    return lam/(z*mu), lam - mu*(1-exp(-z*z/2))/z


def even_sign(x, u, lam):
    """Recover the even-time orientation at reversal for every trajectory."""
    x = x.copy()
    out = np.zeros_like(x)
    active = np.arange(len(x))
    for t in range(501):
        w = x[active]
        s = np.sign(lam * w + (w @ u / len(u))[:, None] * u)
        if (s == 0).any():
            raise ValueError("Tied sign")
        moving = (out[active] != -s).any(1)
        out[active] = s
        if t % 2:
            out[active[~moving]] *= -1
        if not moving.any():
            return out
        active = active[moving]
        x[active] -= s[moving]
    raise RuntimeError("Unresolved cycle")


def sweep(seed, d, n):
    rng = np.random.default_rng([seed, 85])
    r = rng.uniform(-1, 1, (n, d))
    x = np.vstack([r, r + rng.choice([-1., 1.], r.shape)])
    for shape in ("flat", "gaussian"):
        v = np.ones(d) if shape == "flat" else rng.normal(size=d)
        u = v * (np.sqrt(d) / np.linalg.norm(v))
        for lam in LAM:
            a, b = np.split(even_sign(x, u, lam), 2)
            # The signed whole-step perturbation reverses the diagonal signs.
            align = np.abs(a @ u).mean()/np.abs(u).sum()
            phase = overlap(a, np.sign(r)).mean()
            rel = (a @ u) * (-b @ u)
            q = overlap(a, b)
            yield [q.mean(), align, phase, (rel < 0).mean(),
                   q[rel < 0].sum()/n, q[rel > 0].sum()/n, (rel > 0).mean()]


def run(seeds=24, n=64):
    keys = ("overlap", "spike", "phase", "opposite", "q_neg", "q_pos", "same")
    idx = np.random.default_rng(81).integers(seeds, size=(5000, seeds))
    for d in (128, 1024):
        samples = np.array([list(sweep(seed, d, n)) for seed in range(13000, 13000+seeds)])
        for i, shape in enumerate(("flat", "gaussian")):
            for j, lam in enumerate(LAM):
                vals = samples[:, i*len(LAM) + j]
                avg = vals.mean(axis=0)
                lo, hi = np.quantile(vals[idx].mean(1), [.025, .975], axis=0)
                spike, phase = continuum(shape, lam)
                stats = {key: avg[k] for k, key in enumerate(keys)}
                for a, b in [("q_neg", "opposite"), ("q_pos", "same")]:
                    stats[a] = stats[a]/stats[b] if stats[b] else np.nan
                yield dict(d=d, shape=shape, lam=lam, **stats, lo=lo[0], hi=hi[0],
                           predicted_spike=spike, predicted_phase=phase)
        print(f"Completed d={d}", flush=True)


if __name__ == "__main__":
    rows = list(run())
    with Path(__file__).with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
