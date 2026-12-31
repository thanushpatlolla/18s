"""SignGD replica sweeps at real image-classification checkpoints."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .images import load, subset
else:
    from images import load, subset

WIDTH = 16
RIDGES = (0., .125, .25, .375, .5, .625, .75, 1., 1.25, 1.5, 2.)
MOVES = ("base", "half", "one", "one_half", "two", "sphere")


def initialize(inputs, generator, width=WIDTH):
    shapes = [(width, inputs), (width, width), (10, width)]
    params = []
    for out, fan in shapes:
        for size in (out * fan, out):
            params.append(torch.empty(size, dtype=torch.float64).uniform_(
                -1/math.sqrt(fan), 1/math.sqrt(fan), generator=generator))
    return torch.cat(params)[None, :]


class Classifier:
    """Two tanh layers, batched parameters, same training subset across replicas."""

    def __init__(self, x, y, width=WIDTH):
        self.x = x
        self.y = y
        self.labels = torch.nn.functional.one_hot(y, 10).to(x.dtype)
        self.width = width
        self.sizes = (x.size(1)*width, width, width*width, width, width*10, 10)

    def split(self, w):
        a, b, c, d, e, f = w.split(self.sizes, dim=1)
        h = self.width
        return (a, b[:, :, None], c.reshape(-1, h, h), d[:, :, None],
                e.reshape(-1, 10, h), f[:, :, None])

    def first(self, a, b):
        # One large GEMM shares x across all parameter vectors.
        return (a.reshape(-1, self.x.size(1)) @ self.x.T).reshape(
            len(a), self.width, -1) + b

    def forward(self, w):
        a, b, c, d, e, f = self.split(w)
        u = self.first(a, b).tanh()
        v = (c @ u + d).tanh()
        logits = (e @ v + f).transpose(1, 2).contiguous()
        return u, v, logits

    def loss(self, w):
        logits = self.forward(w)[2]
        ce = -(logits.log_softmax(-1) * self.labels).sum(2).mean(1)
        acc = (logits.argmax(2) == self.y).to(w.dtype).mean(1)
        return ce, acc

    def grad(self, w):
        _, _, c, _, e, _ = self.split(w)
        u, v, logits = self.forward(w)
        r = (logits.softmax(-1) - self.labels).transpose(1, 2) / len(self.x)
        dv = (e.mT @ r) * (1 - v.square())
        du = (c.mT @ dv) * (1 - u.square())
        return self.pack(du, dv, r, dv @ u.mT, r @ v.mT)

    def pack(self, du, dv, r, dc, de):
        da = du.reshape(-1, len(self.x)) @ self.x
        return torch.cat([da.reshape(len(du), -1), du.sum(2), dc.flatten(1),
                          dv.sum(2), de.flatten(1), r.sum(2)], 1)

    def linearize(self, w):
        """Exact Hessian product including the second derivatives of both tanhs."""
        _, _, c, _, e, _ = self.split(w)
        u, v, logits = self.forward(w)
        p = logits.softmax(-1).transpose(1, 2)
        r = (p - self.labels.T) / len(self.x)
        tu, tv = 1 - u.square(), 1 - v.square()
        gv = (e.mT @ r) * tv
        gu = (c.mT @ gv) * tu

        def hvp(delta):
            da, db, dc, dd, de, df = self.split(delta)
            du = self.first(da, db) * tu
            dv = (dc @ u + c @ du + dd) * tv
            dz = de @ v + e @ dv + df
            dr = p * (dz - (p * dz).sum(1, keepdim=True)) / len(self.x)
            dgv = (de.mT @ r + e.mT @ dr) * tv - 2 * v * dv * (e.mT @ r)
            dgu = (dc.mT @ gv + c.mT @ dgv) * tu - 2 * u * du * (c.mT @ gv)
            return self.pack(dgu, dgv, dr, dgv @ u.mT + gv @ du.mT,
                             dr @ v.mT + r @ dv.mT)
        return self.pack(gu, gv, r, gv @ u.mT, r @ v.mT), hvp


def replicas(size, n, rng):
    shape = (n, size)
    base = torch.rand(shape, generator=rng, dtype=torch.float64) * 2 - 1
    sign = torch.randn(shape, generator=rng, dtype=base.dtype).sign()
    sphere = torch.randn(shape, generator=rng, dtype=base.dtype)
    sphere = sphere * (math.sqrt(size) / sphere.norm(dim=1, keepdim=True))
    return torch.stack([base, base + .5*sign, base + sign, base + 1.5*sign,
                        base + 2*sign, base + sphere])


def scale_estimate(hvp, v):
    for _ in range(20):
        u = hvp(v)
        v = u / u.norm()
    return hvp(v).norm(), v


def ritz_basis(hvp, start, iterations=10):
    """Symmetric subspace iteration, rows ordered by absolute Ritz value."""
    q = torch.linalg.qr(start.T, mode="reduced").Q.T.contiguous()
    for _ in range(iterations):
        q = torch.linalg.qr(hvp(q).T, mode="reduced").Q.T.contiguous()
    hq = hvp(q)
    small = hq @ q.T
    vals, rotation = torch.linalg.eigh((small + small.T) / 2)
    order = vals.abs().argsort(descending=True)
    basis = rotation[:, order].T @ q
    residual = (rotation[:, order].T @ hq - vals[order, None]*basis).norm(dim=1)
    return vals[order], basis, residual


def truncate(g0, values, basis):
    return lambda v: g0 + ((v @ basis.T) * values) @ basis


def observe(model, w, moves, eta, rho, gradient, steps):
    # Keep integer step counts so tiny roundoff cannot accumulate on a two-cycle.
    m, n, d = moves.shape
    v = moves.flatten(0, 1).repeat(len(rho), 1)
    coeff = rho.repeat_interleave(m*n)[:, None]
    offset = torch.zeros_like(v)
    prev = torch.zeros_like(v)
    for t in range(steps + 1):
        delta = eta * (v + offset)
        g = gradient(delta) + coeff * delta
        s = g.sign()
        if t == steps:
            break
        prev = s
        offset -= s
    if not torch.isfinite(g).all() or (s == 0).any():
        raise ValueError("Tied or invalid endpoint")
    rev = (s == -prev)
    last = s.view(len(rho), m, n, d)
    signed = (last * last[:, :1]).mean(3)
    overlap = signed.abs()
    mid = w + delta - .5 * eta * s
    _, hvp = model.linearize(mid)
    curvature = (s * hvp(s)).mean(1)
    loss, acc = model.loss(mid)
    result = dict(overlap=overlap, signed=signed, cycle=rev.all(1).to(s.dtype),
                  reversal=rev.to(s.dtype).mean(1), midpoint_ce=loss,
                  midpoint_accuracy=acc, midpoint_curvature=curvature,
                  distance=delta.norm(dim=1)/w.norm())
    return {k: a.reshape(len(rho), m, n) for k, a in result.items()}, last


@torch.no_grad()
def trial(data, name, seed, device, n=4, steps=128, points=(32, 256), eta=.001,
          transfer=False, ranks=False):
    x, y, tx, ty = [torch.as_tensor(a, device=device) for a in data]
    model, test = Classifier(x, y), Classifier(tx, ty)
    rng = torch.Generator().manual_seed(seed)
    initial = initialize(x.size(1), rng).to(device)
    counts = torch.zeros_like(initial)
    rows = []
    for t in range(max(points) + 1):
        w = initial + eta * counts
        if t in points:
            g0, hvp = model.linearize(w)
            vec = torch.randn(w.shape, generator=rng, dtype=w.dtype).to(device)
            scale, top = scale_estimate(hvp, vec)
            factors = (0., .25, .5, .625, .75, 1., 1.25, 2.) if transfer else RIDGES
            if ranks:
                factors = (0., .25, .5, .75, 1.)
            rho = scale * w.new_tensor(factors)
            train_ce, train_acc = model.loss(w)
            test_ce, test_acc = test.loss(w)
            moves = replicas(w.size(1), n, rng).to(device)
            live_sign = None
            methods = {"live": lambda v: model.grad(w + v), "taylor": lambda v: g0 + hvp(v)}
            if ranks:
                block = torch.randn((80, w.size(1)), generator=rng, dtype=w.dtype).to(device)
                values, basis, residual = ritz_basis(hvp, block)
                for k in (1, 2, 4, 8, 16, 32, 64):
                    methods[f"rank_{k}"] = truncate(g0, values[:k], basis[:k])
            elif transfer:
                # Retain the same checkpoint gradient and signed Rayleigh quotient.
                rayleigh = (top * hvp(top)).sum()
                methods["one_mode"] = lambda v: g0 + rayleigh * (v @ top.T) * top
            for method, grad in methods.items():
                obs, last = observe(model, w, moves, eta, rho, grad, steps)
                if live_sign is None:
                    live_sign = last
                obs["live_agreement"] = (last * live_sign).mean(3).abs()
                obs["mode"] = (last * top).sum(3).abs() / math.sqrt(w.size(1))
                if transfer or ranks:
                    if method == "live":
                        live_overlap = obs["overlap"]
                    obs["one_error"] = (obs["overlap"] - live_overlap).abs()
                vals = {k: a.mean(2).cpu().numpy() for k, a in obs.items()}
                for i, factor in enumerate(factors):
                    row = dict(dataset=name, seed=seed, checkpoint=t, factor=factor,
                               method=method, scale=scale.item(), train_ce=train_ce.item(),
                               train_acc=train_acc.item(), test_ce=test_ce.item(),
                               test_acc=test_acc.item())
                    q = vals["overlap"][i]
                    row.update({k: a[i, 0] for k, a in vals.items()
                                if k not in ("overlap", "signed", "one_error")})
                    if transfer or ranks:
                        row["one_error"] = vals["one_error"][i, 2]
                        if method.startswith("rank_"):
                            k = int(method.split("_")[1])
                            row["max_residual"] = (residual[:k].max() / scale).item()
                        elif transfer and not ranks:
                            row["relative_rayleigh"] = (rayleigh / scale).item()
                    row.update({key: value for key, value in zip(MOVES[1:], q[1:])})
                    row.update(signed_one=vals["signed"][i, 2], signed_two=vals["signed"][i, 4])
                    row.update(peak=q[2] - (q[1]+q[3])/2, advantage=q[2]-q[5])
                    rows.append(row)
        if t < max(points):
            counts -= model.grad(w).sign()
    return rows


def summary(rows):
    groups = {}
    keys = ("dataset", "checkpoint", "factor", "method")
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    for key, block in groups.items():
        assert len({r["seed"] for r in block}) == len(block)
        idx = np.random.default_rng(182).integers(len(block), size=(5000, len(block)))
        for metric in block[0]:
            if metric in (*keys, "seed"):
                continue
            values = np.array([r[metric] for r in block])
            lo, hi = np.quantile(values[idx].mean(1), [.025, .975])
            yield dict(zip(keys, key), seeds=len(block), metric=metric,
                       mean=float(values.mean()), low=float(lo), high=float(hi))


def save(rows, path):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="data/spin")
    p.add_argument("--names", nargs="+", default=["mnist", "cifar10"])
    p.add_argument("--seeds", type=int, default=12)
    p.add_argument("--first", type=int, default=1200)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--eta", type=float, default=.001)
    p.add_argument("--ranks", action="store_true")
    p.add_argument("--transfer", action="store_true")
    p.add_argument("--out", default="checkpoints.csv")
    args = p.parse_args()
    rows = []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    for name in args.names:
        images = load(name, args.root)
        for seed in range(args.first, args.first + args.seeds):
            rows.extend(trial(subset(name, images, seed), name, seed, device,
                              args.n, args.steps, eta=args.eta, transfer=args.transfer,
                              points=(256,) if args.ranks else (32, 256), ranks=args.ranks))
            print(name, seed, flush=True)
    save(list(summary(rows)), args.out)
