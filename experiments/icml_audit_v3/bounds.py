"""Row-major per-layer short-side constraints. No silent shifts of training."""

import numpy as np
from scipy.linalg import block_diag


def project(v, sh):
    if not sh:
        return np.where(v >= 0, 1.0, -1.0)
    z = []
    j = 0
    for a, b in sh:
        M = v[j : j + a * b].T.reshape(-1, a, b)
        u, _, w = np.linalg.svd(M, full_matrices=False)
        z.append((u @ w).reshape(len(u), -1).T)
        j += a * b
    return np.vstack(z)


def dual(H, sh, rng):
    # X=YY' factor iterate. Only the explicitly checked dual bounds the optimum.
    d = len(H)
    rank = 14
    Y = rng.normal(size=(d, rank))

    def normalize(Z):
        if not sh:
            return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-30)
        out = []
        j = 0
        for a, b in sh:
            M = Z[j : j + a * b].reshape(a, -1)
            u, s, w = np.linalg.svd(M, full_matrices=False)
            out.append((u @ w).reshape(a * b, -1))
            j += a * b
        return np.vstack(out)

    Y = normalize(Y)
    mine = np.linalg.eigvalsh(H)[0]
    shift = max(0.0, -mine)
    for _ in range(250):
        Z = normalize(H @ Y + shift * Y)
        if np.linalg.norm(Z - Y) < 1e-10:
            break
        Y = Z
    F = H @ Y
    if not sh:
        P = np.diag((F * Y).sum(1))
        tr = np.trace(P)
        k = d
    else:
        blocks = []
        j = 0
        tr = k = 0
        for a, b in sh:
            A = F[j : j + a * b].reshape(a, -1) @ Y[j : j + a * b].reshape(a, -1).T
            blocks.append(np.kron((A + A.T) / 2, np.eye(b)))
            tr += np.trace(A)
            k += a
            j += a * b
        P = block_diag(*blocks)
    M = P - H
    raw = np.linalg.eigvalsh(M)[0]
    scale = np.linalg.norm(M) + np.linalg.norm(H)
    repair = max(0.0, -raw) + 1e-9 * scale
    A = M + repair * np.eye(d)
    slack = np.linalg.eigvalsh(A)[0]
    C = np.linalg.cholesky(A)
    err = np.linalg.norm(A - C @ C.T) + 20 * d * np.finfo(float).eps * (
        scale + np.sum(C * C)
    )
    assert slack > 0
    return dict(
        U=tr + k * (repair + err),
        slack=slack,
        rawSlack=raw,
        pad=err,
        shift=repair,
        lmin=mine,
        traceRank=k,
    )


def audit(H, g, sh, seed):
    H = (H + H.T) / 2
    rng = np.random.default_rng(123 + seed)
    V = project(np.column_stack([g, rng.normal(size=(len(g), 100))]), sh)
    start = V.copy()
    best = V.copy()
    score = np.full(101, -np.inf)
    cert = dual(H, sh, rng)
    for t in range(81):
        f = H @ V
        q = (f * V).sum(0)
        if t == 0:
            q0 = q[0]
            init = q.copy()
        keep = q > score
        best[:, keep] = V[:, keep]
        score[keep] = q[keep]
        if t == 50:
            raw = score.copy()
            V = best.copy()
        elif t < 50:
            V = project(f, sh)
        elif t < 80:
            if sh:
                V = project(f + max(0.0, -cert["lmin"]) * V, sh)
            else:
                gain = np.diag(H)[:, None] - f * V
                i = gain.argmax(0)
                j = np.where(gain.max(0) > 1e-13)[0]
                V[i[j], j] *= -1
    L = score.max()
    U = cert["U"]
    assert 0 < L <= U, (L, U)

    def ratios(q):
        return sorted([q / U, q / L])

    def curve(x):
        return [x[1:].reshape(-1, k).max(1).mean() for k in [1, 5, 20, 100]]

    s = best[:, 0]
    f = H @ s
    extra = dict(fixedResidual=np.linalg.norm(s - project(f[:, None], sh).ravel()))
    if not sh:
        extra.update(minField=min(s * f), minFlipMargin=min(s * f - np.diag(H)))
    else:
        j = 0
        vals = []
        for a, b in sh:
            vals.append(
                np.linalg.svd(f[j : j + a * b].reshape(a, b), compute_uv=False)[-1]
            )
            j += a * b
        extra.update(minFieldSV=min(vals))
    return dict(
        **cert,
        **extra,
        L=L,
        q0=q0,
        warm=score[0],
        cold=np.median(score[1:]),
        path=ratios(q0),
        local=ratios(score[0]),
        frozen=ratios(np.median(score[1:])),
        before=curve(raw),
        after=curve(score),
        initial=curve(init),
        coldScores=score[1:].tolist()
    )
