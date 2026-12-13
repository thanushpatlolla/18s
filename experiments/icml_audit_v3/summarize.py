"""Rebuild the descriptive tables and paired seed bootstrap. Run after copying results."""

import json, glob, numpy as np
from collections import defaultdict
from scipy.stats import spearmanr


def get(path):
    return [json.load(open(f)) for f in sorted(glob.glob("results/" + path + ".json"))]


def avg(x):
    return np.mean(x, 0)


def fmt(x):
    return np.round(x, 4).tolist()


def ci(x):
    x = np.array(x)
    t = np.random.default_rng(836).choice(x, (10000, len(x))).mean(1)
    return fmt([x.mean(), *np.quantile(t, [0.025, 0.975])])


def factor():
    D = get("f*")
    for ex in [1.2, 1.0]:

        def rows(t, group):
            return sorted(
                [
                    x
                    for x in D
                    if x["ex"] == ex and x["theta"] == t and x["seed"] in group
                ],
                key=lambda x: x["seed"],
            )

        test = range(100, 120)
        pilot = [90, 91, 92]
        stats = []
        if ex == 1.2:
            for t in [0, -1, 0.35, 0.75, 1.57]:
                print(
                    "original",
                    t,
                    fmt(
                        avg(
                            [
                                [g["time90"] for g in r["grid"]]
                                for r in rows(t, range(8))
                            ]
                        )
                    ),
                )
        for t in [0, 0.35, 0.75, 1.57]:
            w = rows(t, test)
            x = np.array([[g["time90"] for g in r["grid"]] for r in w])
            spread = np.array([r["grid"][0]["spread"] for r in w])
            print("factor", ex, t, fmt(avg(x)), fmt(avg(x < 350)), fmt(avg(spread)))
            a = spread > 0.73
            y = np.column_stack(
                [
                    x[:, 2],
                    x[:, 5],
                    x[:, 8],
                    np.where(a, x[:, 5], x[:, 2]),
                    np.zeros_like(x[:, 0]),
                    np.where(a, x[:, 1], x[:, 2]),
                    x[:, 6],
                    x[:, 0],
                    x[:, 1],
                ]
            )
            stats.append(y)
            if ex == 1.2 and t in [0, 1.57]:
                print(
                    "bound8,40",
                    fmt(
                        avg(
                            [
                                [q["bound"]["path"] for q in r["grid"][2]["diag"]]
                                for r in w
                            ]
                        )
                    ),
                )
                for b in [0, 0.7, 0.99]:
                    for state in ["inherit", "reset"]:
                        z = []
                        for arm in ["high", "low", "sham", "mid", "continue"]:
                            pairs = [
                                [
                                    a
                                    for a in r["arms"]
                                    if a["b"] == b
                                    and a["state"] == state
                                    and a["arm"] == arm
                                ]
                                for r in w
                            ]
                            z.append(
                                np.array(
                                    [
                                        avg(
                                            [
                                                [
                                                    v["time90"],
                                                    v["hit"],
                                                    (
                                                        np.mean(v["assigned"][:16])
                                                        if v["assigned"]
                                                        else 0
                                                    ),
                                                    np.mean(v["alt"][:16]),
                                                    v["loss0"],
                                                    v["loss"],
                                                    v["weak0"],
                                                    v["q"] or 0,
                                                ]
                                                for v in group
                                            ]
                                        )
                                        for group in pairs
                                    ]
                                )
                            )
                        if b != 0 or state == "reset":
                            print(
                                "arms",
                                t,
                                b,
                                state,
                                fmt(avg(np.array(z).transpose(1, 0, 2))[:, :4]),
                                "low-high",
                                ci(z[1][:, 0] - z[0][:, 0]),
                                "initial q and loss",
                                fmt(avg(np.array(z[:2]).transpose(1, 0, 2))[:, [7, 4]]),
                            )
            if t == 1.57:
                print(
                    "paired Muon - beta.7",
                    ci(x[:, 2] - x[:, 5]),
                    "log orientation",
                    ci(
                        np.log(x[:, 2] / stats[0][:, 0])
                        - np.log(x[:, 0] / stats[0][:, 7])
                    ),
                )
        S = np.array(stats)
        # rotate assignments across orientations to preserve the fraction switched
        S[:, :, 4] = np.where(
            np.roll(
                np.array(
                    [
                        [r["grid"][0]["spread"] > 0.73 for r in rows(t, test)]
                        for t in [0, 0.35, 0.75, 1.57]
                    ]
                ),
                1,
                axis=0,
            ),
            S[:, :, 1],
            S[:, :, 0],
        )
        print(
            "policy",
            ex,
            fmt(S.mean((0, 1))),
            ci((S[:, :, 3] - S[:, :, 1]).mean(0)),
            ci((S[:, :, 3] - S[:, :, 4]).mean(0)),
        )
        x = np.array(
            [
                [[g["time90"] for g in r["grid"]] for r in rows(t, pilot)]
                for t in [0, 0.35, 0.75, 1.57]
            ]
        )
        print("pilot", fmt(x.mean((0, 1))))


def compact():
    for i in range(6):
        for j in [0, 1]:
            R = [x[j] for x in get("twin" + str(i) + "_*")]
            if i == 5:
                print(
                    "SK", j, fmt(avg([r["SK"]["path"] + r["SK"]["frozen"] for r in R]))
                )
                continue
            print(
                "twin",
                i,
                j,
                "G path,frozen,rot frozen,half path,H path,local,real alt,quad alt",
                fmt(
                    avg(
                        [
                            r["G"]["path"]
                            + r["G"]["frozen"]
                            + r["rot"]["frozen"]
                            + r["half"]["path"]
                            + r["H"]["path"]
                            + r["H"]["local"]
                            + [np.mean(r["real"]["alt"]), np.mean(r["quad"]["alt"])]
                            for r in R
                        ]
                    )
                ),
            )
            print(
                "rot diff frozen relative to L",
                ci([r["rot"]["frozen"][1] - r["G"]["frozen"][1] for r in R]),
            )
    D = [r for x in get("a*") for r in x]
    print("divergent", sum(r["diverged"] for r in D), len(D))
    for mode in ["gd", "polar"]:
        for match in [True, False]:

            def pool(ds, test, i):
                return sorted(
                    [
                        r
                        for r in D
                        if r["matched"] == match
                        and r["ds"] == ds
                        and r["mode"] == mode
                        and (r["seed"] >= 8) == test
                        and r["i"] == i
                    ],
                    key=lambda x: x["seed"],
                )

            means = [
                avg([r.get("val", 100) for r in pool(0, False, i)]) for i in range(8)
            ]
            win = np.argsort(means)[:2]
            print("selection", mode, match, fmt(means), win)
            if not match:
                continue
            for ds in range(2):
                v = np.array(
                    [
                        [
                            [
                                r.get("val", 100),
                                *r["polar"]["frozen"],
                                *r["sign"]["frozen"],
                                *r["polar"]["path"],
                            ]
                            for r in pool(ds, True, i)
                        ]
                        for i in range(8)
                    ]
                )
                print(
                    "test",
                    ds,
                    "pool",
                    fmt(v.mean((0, 1))),
                    "selected",
                    fmt(v[win].mean((0, 1))),
                    "polar frozen L delta",
                    ci(v[win, :, 2].mean(0) - v[:, :, 2].mean(0)),
                )
                print("cells", fmt(v.mean(1)[:, [0, 2, 4]]))
    R = [r for x in get("twin*") for r in x if "G" in r]
    print(
        "H,G,spectrum errors",
        np.max([[r["hErr"], r["gErr"], r["specErr"]] for r in R], 0),
    )

    def pull(x):
        if isinstance(x, dict):
            if "slack" in x:
                yield x
            for v in x.values():
                yield from pull(v)
        if isinstance(x, list):
            for v in x:
                yield from pull(v)

    cert = list(pull(get("*")))
    assert all(a["slack"] > 0 and a["U"] >= a["L"] for a in cert)
    print("cert", len(cert), min(r["slack"] for r in cert))


def spin():
    d = get("spin")[0]
    for b in [0, 0.7, 0.99]:
        for state in ["reset", "inherit"]:
            for target in ["hi", "lo"]:
                groups = []
                for arm in ["hi", "lo", "random", "continue"]:
                    pairs = [
                        r
                        for r in d["slow"]
                        if r["b"] == b
                        and r["state"] == state
                        and r["target"] == target
                        and r["arm"] == arm
                    ]
                    groups.append(
                        avg(
                            [
                                [r[k] for k in ["cost", "overlap", "y16", "y64"]]
                                for r in pairs
                            ]
                        )
                    )
                print("slow", b, state, target, fmt(groups))
    for s in [False, True]:
        a = [x for x in d["changing"] if bool(x["shape"]) == s]
        print(
            "changing",
            s,
            fmt(
                avg(
                    [
                        [
                            x["warm"] / x.get("opt", x["bound"]["L"]),
                            x["warm"] / x["bound"]["U"],
                        ]
                        for x in a
                    ]
                )
            ),
        )


def scale():
    for net in ["Tiny", "Modern"]:
        D = get("scale_" + net + "*")
        for b in [0, 0.7]:
            for tau in [0, 0.05]:
                a = (
                    np.array(
                        [
                            [
                                [
                                    r["last"],
                                    r["test"],
                                    r["acc"],
                                    r["relative"][0],
                                    *r["ritz180"],
                                ]
                                for r in D
                                if r["b"] == b and r["tau"] == tau and r["lr"] == lr
                            ]
                            for lr in [0.008, 0.016, 0.032]
                        ],
                        dtype=float,
                    )
                    if len(D) == 36
                    else None
                )
                if a is not None:
                    print("scale", net, b, tau, fmt(a.mean(1)))


if __name__ == "__main__":
    factor()
    compact()
    spin()
    scale()
