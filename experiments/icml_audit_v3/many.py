"""Exact contraction proof for arbitrarily many stability components.
All inequalities in certificate() are rational. nsolve only proposes illustrative examples.
"""

import sympy as s
import reentry as re
import json

u, v = s.symbols("u v")
b = re.b


def family():
    A = re.A.copy()
    A[1, 1] = u
    A[0, 2] = A[2, 0] = v
    old = re.A
    try:
        re.A = A
        co, H = re.hurwitz(0)
    finally:
        re.A = old
    return A, co, H


def certificate():
    A, co, H = family()
    F = s.cancel(H[3] / b / (1 - b))
    G = s.Matrix([F, F.diff(b)])
    J = G.jacobian([u, v])
    p = s.Rational(37, 100)
    center = s.Matrix([s.Rational("0.524722687842"), s.Rational("0.717189030227")])
    c = {u: center[0], v: center[1], b: p}
    r = s.Rational(1, 10**8)
    B = J.subs(c).inv()

    def bound(f):
        # Sum absolute Taylor coefficients after substituting the box center plus radius.
        return sum(
            abs(x)
            for x in s.Poly(
                s.expand(f.subs(b, p)).subs({u: u * r + c[u], v: v * r + c[v]}), u, v
            ).coeffs()
        )

    def lower(f):
        z = f.subs(c)
        return z - bound(f - z)

    L = max(sum(bound(x) for x in line) for line in (s.eye(2) - B * J).tolist())
    residual = max(abs(x) for x in B * G.subs(c))
    assert L < s.Rational(1, 100) and residual < r / 100
    tests = [co[0], co[-1], *H[:3], F.diff(b, 2), A.det(), u, 1 - u, v, 1 - v]
    bounds = [lower(f) for f in tests]
    assert min(bounds) > 0 and bounds[5] > 100000
    print(
        "residual, Lipschitz, lower bounds",
        float(residual),
        float(L),
        list(map(float, bounds)),
    )
    out = dict(
        center=list(map(str, center)),
        r=str(r),
        residual=str(residual),
        L=str(L),
        lower=list(map(str, bounds)),
    )
    # Construct 5 rational blocks. Exact sign checks at 11 rational beta values.
    rows = []
    for k in range(-2, 3):
        target = p + s.Rational(k, 5000)
        a = s.nsolve(
            G.subs(b, target) - s.Matrix([-s.Rational(1, 10000), 0]),
            [u, v],
            center,
            prec=32,
        )
        x, y = [s.Rational(round(float(z) * 10**11), 10**11) for z in a]
        assert 0 < x < 1 and 0 < y < 1 and A.det().subs({u: x, v: y}) > 0
        status = []
        for j in range(-5, 6):
            D = {u: x, v: y, b: p + s.Rational(j, 10000)}
            signs = [int(s.sign(f.subs(D))) for f in [co[0], co[-1], *H[:4]]]
            assert signs == [1] * 5 + [-1 if j == 2 * k else 1]
            status.append(signs[-1])
        rows.append(dict(u=str(x), v=str(y), fourth=status))
    out.update(blocks=rows)
    with open("results/many.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    certificate()
