"""Exact Hurwitz certificate for a two-row reentrant branch."""

import sympy as sp
import numpy as np

A = sp.Matrix([[156, 0, 35], [0, 24, 20], [35, 20, 49]]) / 50
b, t, z, d = sp.symbols("b t z d")
E = sp.eye(3)[:, :2]


def joint(A, E, b, d):
    R = (1 - b) * (1 - d) * E.T * A
    return (
        (2 * A - sp.eye(A.rows) - 2 * E * R)
        .row_join(-2 * b * E)
        .col_join(R.row_join(b * sp.eye(E.cols)))
    )


def hurwitz(damp):
    J = joint(A, E, b, damp)
    coeff = J.charpoly(t).all_coeffs()
    poly = sp.Poly(
        sum(x * (1 + z) ** (5 - i) * (1 - z) ** i for i, x in enumerate(coeff)), z
    )
    a = poly.all_coeffs()
    D = sp.Matrix(5, 5, lambda i, j: a[2 * j - i + 1] if 0 <= 2 * j - i + 1 <= 5 else 0)
    return a, [sp.factor(D[:i, :i].det()) for i in range(1, 6)]


if __name__ == "__main__":
    for x in [sp.Rational(0), sp.Rational(1, 100), sp.Rational(1, 10)]:
        a, H = hurwitz(x)
        print(x, "coefficients", a)
        for k in [a[0], *H[:4], a[-1]]:
            print(
                k,
                (
                    [
                        (float(i), float(j), m)
                        for (i, j), m in sp.intervals(
                            k, eps=sp.Rational(1, 10**10), inf=0, sup=1
                        )
                        if k.has(b)
                    ]
                    if k.has(b)
                    else ""
                ),
            )
        for p in [24, 33, 42, 60]:
            val = sp.Rational(p, 100)
            print(
                p,
                [sp.sign(h.subs(b, val)) for h in H],
                max(abs(np.linalg.eigvals(np.array(joint(A, E, val, x), float)))),
            )
