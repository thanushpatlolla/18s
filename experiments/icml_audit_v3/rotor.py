"""Transverse co-rotating Jacobian of the undamped, active-column rotor.
Parametrization from 70c4859 docs/shampoo-regime-boundaries.md.
All algebra over Q(k), with T = tan(phi/2)^2 and D = diag(1,sqrt(T)).
"""

import sympy as s
import json

k, z = s.symbols("k z")
f = s.factor
b = f((k**2 - 1) / (14 - 2 * k))
Q = b + k
T = f(((1 + b) * Q - (1 + 6 * b + b**2)) / (2 * (1 - b)))
a2 = (k + 1) * (k**2 - 2 * k + 13) / (4 * (k + 5))
h = f((k**2 - 1) / (k + 5) / (1 + T))
p = f(1 + T + h * T)
# D^-1 S D and D^-1 R^T D
S = s.Matrix([[p, -h * T], [-h, h]]).applyfunc(f)
R = (s.Matrix([[1 - T, 2 * T], [-2, 1 - T]]) / (1 + T)).applyfunc(f)
e = s.Matrix([1, 0])
I = s.eye(2)
assert (R * (2 * S.inv() - I) * e - e).applyfunc(f) == s.zeros(2, 1)
M = (S * S * s.diag(1, 1 / T) / a2).applyfunc(f)
assert (b * R * M * R.T + (1 - b) * e * e.T - M).applyfunc(f) == s.zeros(2)


def jac():
    u, v, r, l, w = s.symbols("u v r l w")
    args = [u, v, r, l, w]
    x = s.Matrix([u, v])
    Y = s.Matrix([[r, l], [l, w]])
    F = b * Y + (1 - b) * (x * e.T + e * x.T)
    a, c, d = s.symbols("a c d")
    K = s.Matrix([[a, c], [c, d]])
    L = S * K + K * S.T

    def flat(A):
        return s.Matrix([A[0, 0], A[0, 1], A[1, 1]])

    J = (flat(L).jacobian([a, c, d]).inv() * a2 * flat(F).jacobian(args)).applyfunc(
        f
    ) * s.Matrix(args)
    Z = s.Matrix([[J[0], J[1]], [J[1], J[2]]]) * s.diag(1, T)
    B = S.inv().applyfunc(f)
    xp = R * ((2 * B - I) * x - 2 * B * Z * B * e)
    return xp.col_join(flat(R * F * R.T)).jacobian(args).applyfunc(f)


if __name__ == "__main__":
    J = jac()
    # Avoid rational-function blowup in charpoly via traces
    coeff = [1]
    W = s.eye(5)
    tr = []
    for i in range(1, 6):
        W = (W * J).applyfunc(f)
        tr.append(f(W.trace()))
        coeff.append(f(-sum(coeff[j] * tr[-1 - j] for j in range(i)) / i))
    assert f(sum(coeff)) == 0
    poly = s.Poly(
        sum(
            f(sum(coeff[: i + 1])) * (1 + z) ** (4 - i) * (1 - z) ** i for i in range(5)
        ),
        z,
    )
    a = list(map(f, poly.all_coeffs()))
    H = [
        a[0],
        a[1],
        f(a[1] * a[2] - a[0] * a[3]),
        f(a[1] * a[2] * a[3] - a[0] * a[3] ** 2 - a[1] ** 2 * a[4]),
        a[4],
    ]
    assert [s.sign(h.subs(k, 2)) for h in H] == [1] * 5
    for j, h0 in enumerate(H):
        num, den = s.fraction(h0)

        def zeros(poly):
            return (
                s.Poly(poly, k).count_roots(1, 3)
                - int(poly.subs(k, 1) == 0)
                - int(poly.subs(k, 3) == 0)
            )

        assert zeros(den) == 0 and zeros(num) == int(j == 0)
        if j == 0:
            assert (
                s.Poly(num, k).count_roots(
                    s.Rational("1.6303316969854"), s.Rational("1.6303316969858")
                )
                == 1
            )
            assert s.sign(h0.subs(k, s.Rational(3, 2))) == -1
        print(h0, flush=True)
        for t in s.fraction(h0):
            if t.has(k):
                print(
                    [
                        (float(lo), float(hi), m, float(b.subs(k, lo)))
                        for (lo, hi), m in s.intervals(
                            t, inf=1, sup=3, eps=s.Rational(1, 10**12)
                        )
                    ]
                )
    with open("results/rotor.json", "w") as g:
        json.dump(dict(coeff=list(map(str, a)), tests=list(map(str, H))), g, indent=2)
