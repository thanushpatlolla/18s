from summarize import *


def compare():
    for i in range(7):
        for j in [0, 1]:
            a = [x[j] for x in get("cross%d_*" % i)]
            assert len(a) == 8
            print(
                "cross",
                i,
                j,
                "alternative G path,frozen,H path",
                fmt(
                    avg([r["G"]["path"] + r["G"]["frozen"] + r["H"]["path"] for r in a])
                ),
                max(r.get("permutation", 0) for r in a),
            )
            if i >= 5:
                print(
                    "teacher own G",
                    fmt(avg([r["own"]["path"] + r["own"]["frozen"] for r in a])),
                )
    for c in [0.0, 0.03, 0.1, 0.3, 0.8, 1.5]:
        a = [x for x in get("unlock")[0] if x["c"] == c]
        print(
            "unlock",
            c,
            fmt(
                avg(
                    [
                        [
                            r["diag"],
                            r["L"],
                            r["upper"],
                            r["diagonalMass"],
                            r["actual"] / r["upper"],
                            r["actual"] / r["L"],
                            r["bound"]["warm"] / r["upper"],
                            r["bound"]["warm"] / r["L"],
                        ]
                        for r in a
                    ]
                )
            ),
            sum(x["diag"] + 1e-6 < x["L"] for x in a),
            sum(x["bound"]["lmin"] < -1e-9 for x in a),
        )
    for b in [0, 0.7]:
        d = [r for r in get("match*") if r["b"] == b]
        if d:
            print(
                "normmatch",
                b,
                fmt(
                    avg(
                        [
                            [
                                r["lr"],
                                r["last"],
                                r["test"],
                                r["acc"],
                                r["relative"][0],
                                r["ritz180"][0],
                            ]
                            for r in d
                        ]
                    )
                ),
            )
    D = get("f*")
    for t in [0, 1.57]:
        d = [r for r in D if r["seed"] >= 100 and r["theta"] == t and r["ex"] == 1.2]
        for j in [0, 2, 5, 6, 7]:
            print(
                "factor end",
                t,
                j,
                fmt(
                    avg(
                        [
                            [
                                r["grid"][j][k]
                                for k in ["time10", "loss", "off", "micros"]
                            ]
                            for r in d
                        ]
                    )
                ),
            )
        print("eligible", sum(r["arms"][0]["weak0"] >= 0.9 for r in d))


if __name__ == "__main__":
    compare()
