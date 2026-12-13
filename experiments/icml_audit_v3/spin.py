"""Clean reconstruction of Figure 1 quadratics, cut tests, and nonlinear coupling."""

import torch, numpy as np, json
from bounds import audit, project
from itertools import product

torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
torch.set_default_dtype(torch.float64)


def sk(n, seed, ridge=0.05, sign=-1):
    a = np.triu(np.random.default_rng(seed).choice([-1.0, 1.0], (n, n)), 1)
    a = sign * (a + a.T) / np.sqrt(n)
    return a + np.eye(n) * (ridge - np.linalg.eigvalsh(a)[0])


def init(n, i, length):
    v = torch.randn(n, generator=torch.Generator().manual_seed(i)).numpy()
    return v * length / np.linalg.norm(v)


def enum(H):
    n = len(H)
    s = 1.0 - 2 * ((np.arange(2 ** (n - 1))[:, None] >> np.arange(n)) & 1)
    f = (s @ H) * s
    v = f.sum(1)
    return (
        v.max(),
        s[v.argmax()],
        s[(f > 0).all(1)],
        int((f >= np.diag(H) - 1e-12).all(1).sum()),
    )


def O(r, g):
    q, a = np.linalg.qr(g.normal(size=(r, r)))
    return q * np.sign(a.diagonal())


def sync():
    g = np.random.default_rng(29)
    A = np.zeros((40, 40))
    for i in range(10):
        for j in range(i + 1, 10):
            A[i * 4 : i * 4 + 4, j * 4 : j * 4 + 4] = (
                g.choice([-1.0, 1.0]) / np.sqrt(10) * O(4, g)
            )
    A += A.T.copy()
    return np.kron(A + (0.12 - min(np.linalg.eigvalsh(A))) * np.eye(40), np.eye(4))


def pi(H, z, shape, t):
    best = -np.inf
    for _ in range(t + 1):
        h = H @ z
        best = max(best, z @ h)
        z = project(h[:, None], shape).ravel()
    return best


def play(H, sh, lr, length, exact=False):
    base = np.trace(H) / (sh[0][1] if sh else 1)
    q = []
    q0 = []
    for seed in range(15):
        w = init(len(H), seed, length)
        for _ in range(250):
            w -= lr * project((H @ w)[:, None], sh).ravel()
        g = H @ w
        v = project(g[:, None], sh).ravel()
        q.append(pi(H, v, sh, 50))
        q0.append(v @ H @ v)
    B = audit(H, g, sh, 17)
    B["L"] = max(B["L"], max(q))
    assert B["L"] <= B["U"]
    if exact:
        a, _, s, k = enum(H)
        B.update(opt=a, fixed=len(s), oneFlip=k)
    return dict(raw=q0, warm=q, base=base, bounds=B)


def changing():
    a = np.random.default_rng(17).choice([-1.0, 1.0], (18,) * 3)
    from itertools import permutations

    J = sum(a.transpose(*p) for p in permutations(range(3))) * 0.65 / 108
    for i in range(18):
        J[i, i, :] = J[:, i, i] = J[i, :, i] = 0
    A = 0.45 * sk(18, 117, 0.08)
    rows = []
    for sh in [[], [(3, 6)]]:
        for i in range(15):
            w = init(18, i, 1.35)
            for t in range(251):
                g = A @ w + 0.5 * (J @ w) @ w + 0.25 * (w @ w - 2.25) * w + 0.15 * w**3
                v = project(g[:, None], sh).ravel()
                if t < 250:
                    w -= 0.03 * v
            H = (
                A
                + J @ w
                + 0.25 * ((w @ w - 2.25) * np.eye(18) + 2 * np.outer(w, w))
                + 0.45 * np.diag(w * w)
            )
            wt = torch.tensor(w)
            jt = torch.tensor(J)
            at = torch.tensor(A)
            exact = torch.autograd.functional.hessian(
                lambda z: z @ (jt @ z) @ z / 6
                + 0.5 * z @ at @ z
                + 0.0625 * (z @ z - 2.25) ** 2
                + 0.0375 * (z**4).sum(),
                wt,
            )
            row = dict(
                seed=i,
                shape=sh,
                analyticErr=np.linalg.norm(H - exact.numpy()),
                bound=audit(H, g, sh, i),
                warm=pi(H, v, sh, 40),
                base=np.trace(H) / (6 if sh else 1),
            )
            if not sh:
                row["opt"] = enum(H)[0]
            rows.append(row)
    return rows


def boundary():
    rows = []
    for seed in range(20):
        H = sk(12, 1600 + seed, 0.12)
        opt, s, all_s, flip = enum(H)
        r = np.random.default_rng(seed + 30)
        for v in [s, *all_s[r.choice(len(all_s), 2, replace=False)]]:
            d = v * (H @ v)
            M = H / np.sqrt(np.outer(d, d))
            gamma = max(np.linalg.eigvalsh(M))
            crit = 1 / (2 * gamma - 1)
            for b in [crit * 0.95, min(crit * 1.05, 0.999)]:

                def step(z):
                    x, a = np.split(z, 2)
                    g = H @ x
                    f = b * a + (1 - b) * g * g
                    return np.r_[2 * g / np.sqrt(f) - x, f]

                w = np.r_[v, d * d]
                err = []
                h = 1e-6 * min(1.0, min(d * d))
                J = np.stack(
                    [(step(w + h * e) - step(w - h * e)) / (2 * h) for e in np.eye(24)],
                    1,
                )
                rad = max(abs(np.linalg.eigvals(J)))
                pred = max(
                    max(abs(np.roots([1, 1 - b * (2 * z + 1), b * (2 * z - 1)])))
                    for z in np.linalg.eigvalsh(M)
                )
                assert (rad < 1) == (b < crit + 1e-10)
                rows.append(
                    dict(
                        seed=seed,
                        crit=crit,
                        b=b,
                        rad=rad,
                        pred=pred,
                        score=v @ H @ v,
                        opt=opt,
                        count=len(all_s),
                        flip=flip,
                    )
                )
    return rows


def slow():
    # y-dependent ridged Laplacian on locked axes. Add quartic term, random orthogonal hidden basis implicit.
    rows = []
    for seed in range(20):
        r = np.random.default_rng(7000 + seed)
        hi = np.array([1.0, -1.0, 1.0, -1.0])
        lo = np.array([1.0, -1.0, -1.0, 1.0])
        J = np.eye(4) - np.roll(np.eye(4), -1, axis=0)
        A = J.T @ np.diag([2, 1, 2, 1] + r.uniform(-0.1, 0.1, 4)) @ J + np.eye(4)
        for target in [hi, lo]:
            v = target / 2

            def grad(X, y):
                s = X.diagonal()
                g = A @ s + y * (s @ v) * v + 0.05 * s**3
                return np.diag(g) + 0.3 * (X - np.diag(s)), y - 1 + 0.5 * (s @ v) ** 2

            for b in [0, 0.7, 0.99]:

                def step(X, y, M):
                    G, h = grad(X, y)
                    V, t = M
                    V = b * V + (1 - b) * G @ G.T
                    if b:
                        a, u = np.linalg.eigh(V / (1 - b ** (t + 1)))
                        Z = (u / np.sqrt(np.maximum(a, 0) + 1e-12)) @ u.T @ G
                    else:
                        u, _, z = np.linalg.svd(G)
                        Z = u @ z
                    return X - 2 * Z, y - 0.002 * h, (V, t + 1), Z

                X = O(4, r)
                M = (np.zeros((4, 4)), 0)
                for _ in range(8):
                    X, _, M, _ = step(X, 0, M)
                sham = O(4, r)
                for state in ["inherit", "reset"]:
                    for arm, C in [
                        ("hi", np.diag(hi)),
                        ("lo", np.diag(lo)),
                        ("random", sham),
                        ("continue", X),
                    ]:
                        for phase in ([-1, 1] if arm != "continue" else [1]):
                            W = phase * C
                            y = 0
                            mem = M if state == "inherit" else (np.zeros((4, 4)), 0)
                            s = W.diagonal()
                            cost = (
                                0.5 * s @ A @ s
                                + 0.0125 * (s**4).sum()
                                + 0.15 * ((W - np.diag(s)) ** 2).sum()
                            )
                            # deterministic small disturbance to expose unstable orbits
                            W = W + phase * 1e-5 * r.normal(size=W.shape)
                            ys = []
                            ov = []
                            for _ in range(64):
                                W, y, mem, u = step(W, y, mem)
                                ys.append(y)
                                ov.append(
                                    abs((u * C).sum())
                                    / np.linalg.norm(u)
                                    / np.linalg.norm(C)
                                )
                            rows.append(
                                dict(
                                    seed=seed,
                                    target="hi" if target is hi else "lo",
                                    b=b,
                                    arm=arm,
                                    phase=phase,
                                    state=state,
                                    cost=cost,
                                    y1=ys[0],
                                    y16=ys[15],
                                    y64=y,
                                    overlap=np.mean(ov[:16]),
                                )
                            )
    return rows


if __name__ == "__main__":
    A = 0.55 * sk(16, 117, 0.06)
    off = []
    for key, H in [("audit1", sk(16, 17, 0.12, 1)), ("val1", A)]:
        opt, s, _, _ = enum(H)
        for c in [0.0, 1.5, 4.0]:
            B = c * np.eye(256)
            B[::17, ::17] = H
            bound = audit(B, np.diag(s).flatten(), [(16, 16)], 17)
            off.append(
                dict(
                    case=key,
                    c=c,
                    diag=opt,
                    permutation=c * 16,
                    eigmax=max(np.linalg.eigvalsh(H)),
                    bound=bound,
                )
            )
    result = dict(
        static=[play(sk(18, 17, d), [], 0.04, 1, True) for d in [0.05, 0.5, 2.0]],
        locked=play(A, [], 0.04, 1.3, True),
        sync=[play(sync(), s, 0.05, 4) for s in [[], [(4, 4)] * 10]],
        changing=changing(),
        off=off,
        cut=boundary(),
        slow=slow(),
    )
    with open("results/spin.json", "w") as f:
        json.dump(result, f, allow_nan=False)
