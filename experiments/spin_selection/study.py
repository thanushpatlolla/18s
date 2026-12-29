"""Paired SignGD interventions. NumPy only. Run directly or import in Colab."""
import argparse
import csv
from pathlib import Path

import numpy as np

D = 18
RIDGES = (0.05, 0.5, 2.0)
ARMS = ("base", "same_cell", "same_phase", "random", "spectral", "oracle")


def cube(d):
    return 1. - 2 * ((np.arange(2 ** (d - 1))[:, None] >> np.arange(d)) & 1)


def matrices(seed, d=D):
    rng = np.random.default_rng(seed)
    a = np.triu(rng.choice([-1., 1.], (d, d)), 1) / np.sqrt(d)
    h = -(a + a.T)
    yield "SK", h - np.linalg.eigvalsh(h)[0] * np.eye(d)
    rng = np.random.default_rng(seed)
    a = np.zeros((d, d))
    for jump in (1, 3):
        i = np.arange(d)
        a[i, (i + jump) % d] = rng.uniform(.125, .375, d)
    a += a.T
    yield "Bipartite", np.diag(a.sum(1)) - a


def network(seed):
    """Return the trace-normalized teacher Hessian and exact nonlinear gradient."""
    rng = np.random.default_rng([seed, 1])
    x = rng.normal(size=(64, 5))
    teacher = rng.normal(size=(3, 6)) / np.sqrt(5)
    z = np.tanh(x @ teacher[:, :5].T)
    target = z @ teacher[:, 5]
    hidden = ((1 - z**2) * teacher[:, 5])[:, :, None] * x[:, None, :]
    j = np.concatenate((hidden, z[:, :, None]), axis=2).reshape(len(x), D)
    scale = D / np.sum(j**2)

    def grad(u):
        weights = teacher + u.reshape(-1, 3, 6)
        v = np.tanh(weights[:, :, :5] @ x.T)
        error = ((v * weights[:, :, 5:]).sum(1) - target)[:, None, :]
        hidden = (error * (1 - v**2) * weights[:, :, 5:]) @ x
        readout = (error * v).sum(2, keepdims=True)
        return scale * np.concatenate((hidden, readout), axis=2).reshape(-1, D)

    return scale * (j.T @ j), grad


def evolve(grad, initial, eta, steps):
    """Stop individual trajectories only after an observed reversal."""
    w = initial.copy()
    previous = np.zeros_like(w)
    active = np.arange(len(w))
    locked = np.zeros(len(w), dtype=bool)
    for t in range(steps + 1):
        s = np.sign(grad(w[active]))
        if not np.all(np.abs(s) == 1):
            raise ValueError("Nonfinite or tied gradient outside the phase model")
        done = (s == -previous[active]).all(axis=1)
        locked[active[done]] = True
        previous[active] = s
        if t == steps or done.all():
            break
        active = active[~done]
        w[active] -= eta * previous[active]
    # All scores quotient out the global sign, including for early stops.
    return previous, locked


def intervention(a, b, eta, spectral, optimum, control):
    """A and B are independent. Share either the rounded location or remainder."""
    ca, cb = (2 * eta * np.rint(x / (2 * eta)) for x in (a, b))
    r = a - ca
    return np.stack([a, ca + (b - cb), cb + r, ca + abs(r) * control,
                     ca + abs(r) * spectral, ca + abs(r) * optimum])


def overlap(a, b):
    return np.abs((a * b).mean(axis=-1))


def experiment(seed, states, n, eta, steps):
    rng = np.random.default_rng([seed, 2])
    draws = rng.normal(size=(2, n, D))
    a, b = draws / np.linalg.norm(draws, axis=2, keepdims=True)
    control = rng.choice([-1., 1.], a.shape)
    gram, nonlinear = network(seed)
    for name, h0 in [*matrices(seed), ("Tangent", gram)]:
        off = h0 - np.diag(h0.diagonal())
        values = ((states @ off) * states).sum(1)
        top = values.max()
        optimum = states[values.argmax()]
        spectral = np.sign(np.linalg.eigh(h0)[1][:, -1])
        if not np.all(abs(spectral) == 1):
            raise ValueError("Zero in rounded eigenvector")
        initial = intervention(a, b, eta, spectral, optimum, control)
        phase = np.sign(a - 2 * eta * np.rint(a / (2 * eta)))
        for ridge in RIDGES:
            h = h0 + ridge * np.eye(D)
            frozen = None
            for model in ([name, "Tanh"] if name == "Tangent" else [name]):
                def grad(u):
                    return nonlinear(u) + ridge * u if model == "Tanh" else u @ h

                s, locked = evolve(grad, initial.reshape(-1, D), eta, steps)
                s = s.reshape(initial.shape)
                locked = locked.reshape(s.shape[:2])
                if frozen is None:
                    frozen = s
                fields = s * (s @ off)
                score = fields.sum(2) / top
                assert score.max() < 1 + 1e-10
                for i, arm in enumerate(ARMS):
                    yield dict(seed=seed, model=model, ridge=ridge, arm=arm,
                               cycle=locked[i].mean(), excess=score[i].mean(),
                               hit=(score[i] > 1-1e-10).mean(),
                               local=(fields[i].min(1) >= -1e-10).mean(),
                               agreement=overlap(s[i], s[0]).mean(),
                               identical=(overlap(s[i], s[0]) == 1).mean(),
                               phase_overlap=overlap(s[i], phase).mean(),
                               frozen_overlap=overlap(s[i], frozen[i]).mean(),
                               direct=spectral @ off @ spectral / top,
                               displacement=np.linalg.norm(initial[i] - a, axis=1).mean())


def summarize(rows):
    groups = {}
    for row in rows:
        group = groups.setdefault((row['model'], row['ridge']), {})
        group.setdefault(row["arm"], []).append(row)
    for (model, ridge), arms in groups.items():
        seeds = [r["seed"] for r in arms["base"]]
        idx = np.random.default_rng(241).integers(len(seeds), size=(5000, len(seeds)))
        def metric(arm, key):
            assert [r["seed"] for r in arms[arm]] == seeds
            return np.array([r[key] for r in arms[arm]])

        estimates = {f"{a}_{k}": metric(a, k) for a in ARMS
                     for k in ("cycle", "excess", "hit", "local", "displacement")}
        estimates.update({f"{a}_{k}": metric(a, k) for a in ("same_cell", "same_phase")
                          for k in ("agreement", "identical")})
        for key in ("phase_overlap", "frozen_overlap", "direct"):
            estimates[key] = metric("base", key)
        estimates["phase_minus_cell"] = estimates["same_phase_agreement"] - estimates["same_cell_agreement"]
        for a in ("spectral", "oracle"):
            estimates[a + "_minus_random"] = estimates[a + "_excess"] - estimates["random_excess"]
        for key, v in estimates.items():
            lo, hi = np.quantile(v[idx].mean(1), [.025, .975])
            yield dict(model=model, ridge=ridge, metric=key, mean=v.mean(), low=lo, high=hi)


def run(seeds=40, n=128, eta=.04, steps=500, first=200):
    states = cube(D)
    rows = []
    for seed in range(first, first + seeds):
        rows.extend(experiment(seed, states, n, eta, steps))
        if (seed-first+1) % 5 == 0:
            print(f"{seed-first+1}/{seeds} seeds", flush=True)
    return list(summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=40)
    parser.add_argument("--first", type=int, default=200)
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--eta", type=float, default=.04)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("summary.csv"))
    args = vars(parser.parse_args())
    dest = args.pop("out")
    result = run(**args)
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, result[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
