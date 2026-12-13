"""Physical coordinates, orthogonal pullback gradients. No checkpoint files."""

import numpy as np, json, time, sys, os
from scipy.linalg import expm, block_diag
from bounds import project, audit
from multiprocessing import Pool

norm = np.linalg.norm


def orth(m, r):
    q, b = np.linalg.qr(r.normal(size=(m, m)))
    return q * np.sign(np.diag(b))


def setup(seed, theta, m=16, ex=1.2):
    r = np.random.default_rng(seed)
    U, V = orth(m, r), orth(m, r)
    sv = np.arange(1, 9) ** (-ex)
    T = (U[:, :8] * sv) @ V[:, :8].T
    w = r.normal(size=(2, m, m)) * 0.08
    r = np.random.default_rng(seed + 500)
    sym = [np.kron(orth(m, r), orth(m, r)) for i in range(2)]
    A = r.normal(size=(2, m * m, m * m))
    A = (A - A.transpose(0, 2, 1)) / np.sqrt(2 * m * m)
    R = np.array(sym) if theta == -1 else np.array([expm(theta * a) for a in A])

    def rot(x, back=False):
        return np.stack(
            [((a.T if back else a) @ b.ravel()).reshape(m, m) for a, b in zip(R, x)]
        )

    def evalG(w):
        a, b = w
        E = b @ a - T
        return E, rot([b.T @ E, E @ a.T], True)

    def hess(w):
        a, b = w
        E = b @ a - T
        I = np.eye(m)
        K = np.eye(m * m)[np.arange(m * m).reshape(m, m).T.ravel()]
        C = np.kron(b.T, a.T) + np.kron(I, E.T) @ K
        B = block_diag(*R)
        return (
            B.T @ np.block([[np.kron(b.T @ b, I), C], [C.T, np.kron(I, a @ a.T)]]) @ B
        )

    def update(g, M, b):
        if b == "gd":
            return g, M
        if b == 0:
            u, s, v = np.linalg.svd(g)
            return u @ v, M
        A, t = M
        A = b * A + (1 - b) * g @ g.transpose(0, 2, 1)
        e, v = np.linalg.eigh(A / (1 - b ** (t + 1)))
        return (
            (v / np.sqrt(np.maximum(e[:, None, :], 0) + 1e-8)) @ v.transpose(0, 2, 1)
        ) @ g, (A, t + 1)

    def train(w, b, lr, H=350, M=(0.0, 0), branch=None, cert=False):
        loss = []
        weak = []
        off = []
        alt = []
        ov = []
        ret = []
        diag = []
        prev = None
        elapsed = 0
        for t in range(H + 1):
            start = time.perf_counter()
            E, g = evalG(w)
            u, M = update(g, M, b if b != "switch" else (0 if t < 8 else 0.7))
            d = rot(u)
            wn = w - lr * d
            elapsed += time.perf_counter() - start
            if t == 0:
                s = np.linalg.svd(g, compute_uv=False)
                spread = np.mean(s.sum(1) / norm(s, axis=1) / np.sqrt(m))
                overlap = (g * u).sum() / norm(g) / norm(u)
            loss.append(0.5 * norm(E) ** 2)
            proj = np.diag(U.T @ (E + T) @ V)[:8]
            weak.append(min(proj[4:] / sv[4:]))
            off.append(norm(E + T) ** 2 - proj @ proj)
            if prev is not None:
                alt.append(-(d * prev).sum() / norm(d) / norm(prev))
                ret.append(norm(prev + d) / norm(d))
            if branch is not None:
                ov.append(abs((u * branch).sum()) / norm(u) / norm(branch))
            if (branch is not None and t < 16) or (cert and t in [8, 40]):
                B = hess(w)
                q = u.ravel() @ B @ u.ravel()
                den = (u * g).sum()
                row = dict(
                    t=t,
                    den=den,
                    balance=lr * q / (2 * den),
                    resid=0.5 * norm(evalG(wn)[0]) ** 2
                    - loss[-1]
                    + lr * den
                    - 0.5 * lr**2 * q,
                )
                if cert:
                    row["bound"] = audit(B, g.ravel(), [(m, m)] * 2, seed + t)
                diag.append(row)
            if t == H:
                break
            prev = d
            w = wn
        hit = next((i for i in range(H - 8) if min(weak[i : i + 10]) >= 0.9), H)
        return dict(
            time90=hit,
            hit=hit < H,
            time10=next((i for i, l in enumerate(loss) if l <= 0.1 * loss[0]), H),
            loss0=loss[0],
            loss=loss[-1],
            off=off[-1],
            weak0=weak[0],
            weak=weak[-1],
            spread=spread,
            gradCos=overlap,
            alt=alt[:64],
            returns=ret[:64],
            assigned=ov[:64],
            diag=diag,
            micros=elapsed * 1e6 / (H + 1),
        )

    return w, rot, evalG, hess, update, train


def job(spec):
    seed, theta, ex = spec
    name = f"results/f{seed}_{theta}_{ex}.json"
    if os.path.exists(name):
        return
    w, rot, e, h, upd, train = setup(seed, theta, ex=ex)
    grid = []
    for b in ["gd", 0, 0.7, 0.99, "switch"]:
        for lr in (
            [0.45]
            if b == "gd"
            else (
                [0.025]
                if b in ["switch", 0.99] or seed < 8 or theta == -1
                else [0.0125, 0.025, 0.0375]
            )
        ):
            grid.append(
                dict(
                    b=b,
                    lr=lr,
                    **train(
                        w,
                        b,
                        lr,
                        cert=(
                            b == 0
                            and lr == 0.025
                            and theta in [0, 1.57]
                            and 100 <= seed < 120
                            and ex == 1.2
                        ),
                    ),
                )
            )
    arms = []
    if theta in [0, 1.57] and 100 <= seed < 120 and ex == 1.2:
        # Common Muon prefix. Shadow EMAs use its actual gradients.
        Ms = {b: (0.0, 0) for b in [0, 0.7, 0.99]}
        for t in range(8):
            E, g = e(w)
            for b in Ms:
                _, Ms[b] = upd(g, Ms[b], b)
            last = w
            w = w - 0.025 * rot(upd(g, None, 0)[0])
        mid = (last + w) / 2
        B = h(mid)
        r = np.random.default_rng(seed + 77)
        sh = [(16, 16)] * 2
        Y = project(r.normal(size=(512, 101)), sh)
        sham = Y[:, -1]
        Y = Y[:, :100]
        shift = max(0.0, -min(np.linalg.eigvalsh(B)))
        for _ in range(70):
            Y = project(B @ Y + shift * Y, sh)
        vals = (Y * (B @ Y)).sum(0)
        for b in Ms:
            for state in ["reset", "inherit"]:
                for arm, vec in [
                    ("high", Y[:, vals.argmax()]),
                    ("low", Y[:, vals.argmin()]),
                    ("sham", sham),
                    ("mid", None),
                    ("continue", None),
                ]:
                    for phase in ([-1, 1] if vec is not None else [0]):
                        v = None if vec is None else vec.reshape(2, 16, 16)
                        a = (
                            w
                            if arm == "continue"
                            else (
                                mid
                                if v is None
                                else mid + phase * 0.08 * rot(v) / norm(v)
                            )
                        )
                        stat = train(
                            a,
                            b,
                            0.025,
                            120,
                            Ms[b] if state == "inherit" else (0.0, 0),
                            v,
                        )
                        arms.append(
                            dict(
                                arm=arm,
                                b=b,
                                state=state,
                                phase=phase,
                                q=None if v is None else vec @ B @ vec,
                                **stat,
                            )
                        )
    with open(name, "w") as f:
        json.dump(
            dict(seed=seed, theta=theta, ex=ex, grid=grid, arms=arms),
            f,
            allow_nan=False,
        )
    print(spec, flush=True)


if __name__ == "__main__":
    jobs = [(s, t, 1.2) for s in range(8) for t in [0, -1, 0.35, 0.75, 1.57]]
    jobs += [
        (s, t, ex)
        for ex in [1.2, 1.0]
        for s in [90, 91, 92, *range(100, 120)]
        for t in [0, 0.35, 0.75, 1.57]
    ]
    with Pool(10) as p:
        list(p.imap_unordered(job, jobs))
