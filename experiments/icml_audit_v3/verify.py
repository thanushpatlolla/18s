"""Independently differentiate the full update and test the reduced algebra."""

from reentry import A, E, joint, hurwitz, b, sp
import numpy as np, json
from scipy.linalg import solve_sylvester, block_diag
from scipy.optimize import linear_sum_assignment
from numpy.linalg import eigvals, eigvalsh, norm, eigh
from itertools import product


def columns(f, n):
    return np.column_stack([f(y).flatten() for y in np.eye(n)])


def fd(f, x, h=2e-6):
    return columns(lambda v: (f(x + h * v) - f(x - h * v)) / (2 * h), len(x))


def power(M, t):
    w, v = eigh(M)
    return (v * w**t) @ v.T


def polar(X):
    a, s, v = np.linalg.svd(X, full_matrices=False)
    return a @ v


def action(H, X):
    return (H @ X.ravel()).reshape(X.shape)


def check(H, P, S, d, beta, simulate=False):
    m, n = S.shape
    D = m * n
    ii = np.triu_indices(m)

    def pack(X, V):
        return np.r_[X.ravel(), V[ii]]

    def unpack(y):
        V = np.zeros_like(P)
        V[ii] = y[D:]
        V[ii[::-1]] = y[D:]
        return y[:D].reshape(S.shape), V

    I = np.eye(m)

    def step(y):
        X, V = unpack(y)
        g = action(H, X)
        W = beta * V + (1 - beta) * g @ g.T
        return pack(2 * power(W + d * I, -0.5) @ g - X, W)

    state = pack(S, P @ P - d * I)
    assert norm(step(state) - state) < 1e-12

    def linear(y):
        X, V = unpack(y)
        F = action(H, X)
        Z = F @ S.T @ P
        W = beta * V + (1 - beta) * (Z + Z.T)
        return pack(2 * np.linalg.solve(P, F - solve_sylvester(P, P, W) @ S) - X, W)

    J = columns(linear, len(state))
    err = norm(fd(step, state) - J)
    R = np.kron(power(P, -0.5), np.eye(n))
    M = R @ H @ R

    def normal(x):
        X = (R @ x).reshape(m, n)
        Z = P @ X @ S.T @ P
        return R @ (solve_sylvester(P, P, Z + Z.T) @ S).ravel()

    N = columns(normal, D)
    assert (
        norm(N - N.T) < 1e-10
        and min(eigvalsh(N)) > -1e-9
        and max(eigvalsh(N)) < 1 + 1e-9
    )
    Id = np.eye(D)
    K = power(M, 0.5) @ (Id - N) @ power(M, 0.5)
    c = (1 - beta) / (2 * beta)
    mass = M + c * K
    C = (1 + c) * Id - M
    stiffness = c * (Id - K)
    companion = np.block(
        [[0 * Id, Id], [-np.linalg.solve(mass, stiffness), -np.linalg.solve(mass, C)]]
    )
    roots = eigvals(companion)
    t = (1 + roots) / (1 - roots)
    actual = np.r_[eigvals(J), np.repeat(beta, 2 * D - len(J))]
    dist = abs(t[:, None] - actual[None, :])
    match = dist[linear_sum_assignment(dist)].max()
    gamma = max(eigvalsh(M))
    rad = max(abs(actual))
    if rad < 1 - 1e-8:
        assert (
            min(eigvalsh(stiffness)) > 0
            and gamma < (np.sqrt(c) + np.sqrt(1 + 2 * c)) ** 2
        )
    if gamma < 1 + c - 1e-9 and min(eigvalsh(stiffness)) > 1e-9:
        assert rad < 1 + 1e-10
    row = dict(
        beta=beta,
        d=d,
        error=err,
        pencilErr=match,
        gamma=gamma,
        radius=rad,
        minK=min(eigvalsh(stiffness)),
    )
    if simulate:
        w, U = np.linalg.eig(J)
        v = U[:, abs(w).argmax()].real
        v = v / norm(v)
        env = []
        for eps in [1e-6, 1e-4]:
            y = state + eps * v
            trace = []
            for _ in range(500):
                y = step(y)
                trace.append(norm(y - state) / eps)
                if trace[-1] * eps > 0.05:
                    break
            env.append(trace)
        row.update(trace=env)
    return row


def generate(m, n, d, r):
    Q = np.linalg.qr(r.normal(size=(m, m)))[0]
    P = (Q * r.uniform(1.0, 2.0, m)) @ Q.T
    S = power(np.eye(m) - d * np.linalg.inv(P @ P), 0.5) @ polar(r.normal(size=(m, n)))
    y = (P @ S).flatten()
    x = S.flatten()
    x = x / norm(x)
    B = np.eye(len(x)) - np.outer(x, x)
    U = r.normal(size=B.shape)
    H = (
        np.outer(y, y) / (y @ S.ravel())
        + B @ (0.25 * np.eye(len(x)) + 0.5 * U.T @ U / len(x)) @ B
    )
    return H, P, S


def transverse(H, S, sign=False):
    m, n = S.shape
    D = m * n
    v = S.ravel()
    a = 1.12
    Q = np.eye(D) - np.outer(v, v) / (v @ v)

    def oracle(x):
        return np.sign(x) if sign else polar(x.reshape(m, n)).ravel()

    F = H @ v
    P = F.reshape(m, n) @ S.T
    if sign:
        DH = 0 * Q
    else:

        def derivative(x):
            Y = action(H, x.reshape(m, n))
            L = Y @ S.T @ P
            return np.linalg.solve(P, Y - solve_sylvester(P, P, L + L.T) @ S)

        DH = columns(derivative, D)
    out = {}
    for key, w in [("unscaled", None), ("paper", D if sign else m), ("code", 1)]:

        def step(x):
            z = H @ x
            u = oracle(z)
            return x - a * u * (1 if w is None else z @ u / w)

        if w is None:
            y = v * a / 2
            J = np.eye(D) - 2 * DH
            out[key] = norm(fd(lambda x: step(step(x)), y) - J @ J)
        else:
            r = 1 - a * (v @ F) / w

            def chart(x):
                z = step(v + Q @ x)
                return Q @ z * (v @ v) / (v @ z)

            out[key] = norm(fd(chart, 0 * v) - Q @ (np.eye(D) - (1 - r) * DH) @ Q / r)
    return out


def example():
    R = np.array([[1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1, -1, 0]]) / np.sqrt(
        2.0
    )
    return R.T @ block_diag(1, np.array(A, float)) @ R


def exact():
    assert A.is_positive_definite and (sp.eye(3) - sp.diag(0, 0, 1) * A).det() > 0
    rows = []
    for damp in [0, sp.Rational(1, 100), sp.Rational(1, 10)]:
        a, H = hurwitz(damp)
        poles = [a[0], *H[:4], a[-1]]
        isol = []
        for k in poles:
            assert sp.Poly(k, b).count_roots(0, 1) == len(sp.intervals(k, inf=0, sup=1))
            isol.append(
                [
                    [str(i), str(j), m]
                    for (i, j), m in sp.intervals(
                        k, eps=sp.Rational(1, 10**12), inf=0, sup=1
                    )
                ]
            )
        interior = sorted(
            [
                (sp.Rational(i), sp.Rational(j))
                for ints in isol
                for i, j, m in ints
                if sp.Rational(i) > 0 and sp.Rational(j) < 1
            ]
        )
        signs = []
        for lo, hi in zip(
            [0] + [u for l, u in interior], [l for l, u in interior] + [1]
        ):
            assert lo < hi
            x = (lo + hi) / 2
            signs.append([int(sp.sign(y.subs(b, x))) for y in poles])
        rows.append(
            dict(
                d=float(damp),
                coeff=list(map(str, a)),
                tests=list(map(str, poles)),
                isol=isol,
                signs=signs,
                stable=[min(row) > 0 for row in signs],
            )
        )
    return rows


if __name__ == "__main__":
    r = np.random.default_rng(1409)
    random = []
    trans = []
    for seed in range(60):
        m, n = 2 + seed % 3, 4 + seed % 2
        d = [0.0, 0.01, 0.3][(seed // 3) % 3]
        H, P, S = generate(m, n, d, r)
        for beta in [0.1, 0.51, 0.96]:
            random.append(check(H, P, S, d, beta))
        if d == 0:
            trans.append(transverse(H, S))
    trans.append(
        transverse(4 * np.eye(3) - np.ones((3, 3)), np.array([[1.0, 1.0, -1.0]]), True)
    )
    example_rows = []
    for d in [0.0, 0.01, 0.1]:
        for beta in [0.24, 0.33, 0.37, 0.41, 0.42, 0.6]:
            ex = check(example(), np.eye(2), np.sqrt(1 - d) * np.eye(2), d, beta, True)
            reduced = np.array(joint(A, E, beta, d), float)
            radial = max(abs(np.roots([1, 1 - 3 * beta - 2 * d * (1 - beta), beta])))
            assert abs(ex["radius"] - max(radial, max(abs(eigvals(reduced))))) < 1e-9
            example_rows.append(ex)
    col = []
    for m in [2, 3, 5]:
        hs = np.geomspace(1, 2.7, m)
        P = np.diag(hs)
        for d in [0.0, 0.4, 0.9]:
            S = np.diag(np.sqrt(1 - d / hs**2))
            crit = min(
                (1 - d / a / c) / (2 * (a / c + c / a) - 3 - d / a / c)
                for i, a in enumerate(hs)
                for c in hs[i + 1 :]
            )
            for beta in [crit - 0.002, crit + 0.002]:
                rec = check(np.kron(np.eye(m), P), P, S, d, beta)
                assert (rec["radius"] > 1 + 1e-6) == (beta > crit)
                col.append(dict(m=m, crit=crit, **rec))
    for key in ["error", "pencilErr"]:
        err = max(x[key] for x in random + example_rows + col)
        print(key, err)
        assert err < 1e-6
    print("transverse", max(max(x.values()) for x in trans))
    with open("results/theory.json", "w") as f:
        json.dump(
            dict(
                exact=exact(),
                random=random,
                transverse=trans,
                example=example_rows,
                columns=col,
            ),
            f,
            allow_nan=False,
        )
