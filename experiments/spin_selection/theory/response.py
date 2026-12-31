"""Parameter-free predictions for a large diagonal and their finite-size errors."""
import argparse
import csv
from pathlib import Path

import numpy as np

from ..study import evolve, matrices, overlap


def parity_data(x, j, lam):
    """For unit steps, return even/odd orientation, field and cross-parity mask basis."""
    k = np.rint(x)
    z = x - k
    tau = 1 - 2 * (k % 2)
    return tau, tau * (lam * z + z @ j)


def reduced(x, j, lam, cap=500):
    """Alternating best responses for starts inside (-1,1)^d, step size one."""
    if (np.abs(x) >= 1).any():
        raise ValueError("Block initialization requires a start in (-1, 1)^d")
    tau, field = parity_data(x, j, lam)
    s = np.sign(x)
    active = np.arange(len(x))
    for t in range(cap):
        update = (tau[active] == (-1) ** t)
        value = field[active] + (s[active] * ~update) @ j
        if (value[update] == 0).any():
            raise ValueError("Tied gradient")
        changed = update & (s[active] != np.sign(value))
        s[active] = np.where(update, np.sign(value), s[active])
        if t:
            # The previous block is already optimal if this block stayed still.
            active = active[changed.any(axis=1)]
            if len(active) == 0:
                return s
    raise RuntimeError("Alternating response did not settle")


def sample(seed, d, n, lams):
    _, j = next(matrices(seed, d))
    np.fill_diagonal(j, 0.)
    if min(lams) <= -np.linalg.eigvalsh(j)[0]:
        raise ValueError("H must be positive definite")
    rng = np.random.default_rng([seed, 31])
    r = rng.uniform(-1, 1, (n, d))
    u = rng.standard_normal((n, d))
    g = u / (np.linalg.norm(u, axis=1, keepdims=True) * .04 * np.sqrt(18 / d))
    step = rng.choice([-1., 1.], (n, d))
    phase = g - 2 * np.rint(g / 2)
    initial = np.vstack([r, r - np.sign(r), g, g + step, r + step, g - np.sign(phase)])
    # Both controls have zero expectation. Subtraction lowers variance at large lam.
    control = np.sign(np.vstack([r, phase]))
    baseline = ((control @ j) * control).mean(axis=1).reshape(2, n).mean(1)
    for lam in lams:
        s, locked = evolve(lambda x: lam * x + x @ j, initial, 1., 500)
        if not locked.all():
            raise RuntimeError("Unresolved cycle")
        a, b, c, e, f, h = np.split(s, 6)
        model = reduced(r, j, lam)
        raw = np.vstack([a, c])
        score = ((raw @ j) * raw).mean(axis=1).reshape(2, n).mean(1) - baseline
        yield [score[0], 1 - overlap(a, b).mean(), score[1],
               1 - overlap(c, e).mean(), (overlap(a, model) == 1).mean(),
               1 - overlap(a, f).mean(), 1 - overlap(c, h).mean()]


def run(dims=(32, 128, 512), seeds=32, first=12000, spins=32768,
        lams=(2.25, 4., 8., 16., 32., 64.)):
    keys = ("uniform_score", "uniform_deficit", "gaussian_score",
            "gaussian_deficit", "reduced_exact_cut", "uniform_random_deficit",
            "gaussian_phase_deficit")
    rows = []
    idx = np.random.default_rng(2026).integers(seeds, size=(5000, seeds))
    for d in dims:
        n = max(spins // d, 1)
        estimates = np.array([list(sample(seed, d, n, lams))
                              for seed in range(first, first + seeds)])
        lo, hi = np.quantile(estimates[idx].mean(1), [.025, .975], axis=0)
        for i, lam in enumerate(lams):
            coeff = 2 * (d - 1) / d
            pred = [coeff/lam, coeff/lam**2, coeff/lam, coeff/lam**2, 1., coeff/lam**2, coeff/lam**2]
            for k, label in enumerate(keys):
                rows.append(dict(d=d, lam=lam, metric=label, prediction=pred[k],
                                 mean=estimates[:, i, k].mean(), low=lo[i, k], high=hi[i, k]))
        print(f"Finished d={d}", flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", nargs="+", type=int, default=(32, 128, 512))
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--first", type=int, default=12000)
    parser.add_argument("--spins", type=int, default=32768)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".csv"))
    args = vars(parser.parse_args())
    dest = args.pop("out")
    result = run(**args)
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, result[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
