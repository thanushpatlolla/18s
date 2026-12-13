"""Local boundary tests and random starts have different denominators."""

import numpy as np, json


def run(H, seed):
    n = len(H)
    rng = np.random.default_rng(6100 + seed)
    S = 1.0 - 2 * ((np.arange(2 ** (n - 1))[:, None] >> np.arange(n)) & 1)
    q = ((S @ H) * S).sum(1)
    s = S[q.argmax()]
    d = s * (H @ s)
    gamma = max(np.linalg.eigvalsh(H / np.sqrt(np.outer(d, d))))
    W = rng.normal(size=(100, n))
    Z = rng.normal(size=(100, n))
    out = []
    for b in [0.2, 0.5, 0.56, 0.59, 0.61, 0.7, 0.8, 0.9, 0.99]:
        for kind in ["random", "planted"]:
            x = W.copy() if kind == "random" else s + Z * 1.0e-4
            V = np.ones_like(x) if kind == "random" else d * d + Z * 1e-4
            for t in range(1000):
                g = x @ H
                V = b * V + (1 - b) * g * g
                y = 2 * g / np.sqrt(V) - x
                if t == 998:
                    old = x
                x = y
            cut = np.where(x >= 0, 1.0, -1.0)
            qs = ((cut @ H) * cut).sum(1)
            center = np.max(abs(x - cut), 1) < 1e-5
            out.append(
                dict(
                    kind=kind,
                    b=b,
                    return2=np.mean(np.max(abs(x - old), 1) < 1e-5),
                    center=np.mean(center),
                    center_opt=np.mean(center & (qs > q.max() - 1e-7)),
                    last_sign_opt=np.mean(qs > q.max() - 1e-7),
                    excess=np.mean((qs - np.trace(H)) / (q.max() - np.trace(H))),
                )
            )
    return dict(seed=seed, betaOpt=1 / (2 * gamma - 1), rows=out)


if __name__ == "__main__":
    J = np.eye(4) - np.roll(np.eye(4), -1, axis=0)
    d = [
        run(J.T @ np.diag([2.0, 1.0, 2.0, 1.0]) @ J + np.eye(4), -1),
        run(4 * np.eye(3) - np.ones((3, 3)), -2),
    ]
    for i in range(20):
        A = -np.triu(
            np.random.default_rng(1600 + i).choice([-1.0, 1.0], (12, 12)), 1
        ) / np.sqrt(12)
        A = A + A.T
        d.append(run(A + np.eye(12) * (0.12 - min(np.linalg.eigvalsh(A))), i))
    with open("results/occupancy.json", "w") as f:
        json.dump(d, f)
    for subset in [d[:1], d[1:2], d[2:]]:
        print(np.median([x["betaOpt"] for x in subset]))
        print(
            np.round(
                np.mean(
                    [
                        [
                            [
                                r[k]
                                for k in [
                                    "b",
                                    "center",
                                    "center_opt",
                                    "return2",
                                    "excess",
                                ]
                            ]
                            for r in x["rows"][::2]
                        ]
                        for x in subset
                    ],
                    0,
                ),
                3,
            )
        )
