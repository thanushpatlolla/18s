"""Factorial selection split at seed 8. Common per-example data, fixed full batch."""

from twin import *
import itertools, multiprocessing as mp


class Deep(nn.Module):
    def __init__(self, ln, res, gain, x, match):
        super().__init__()
        self.w = nn.ParameterList(
            [nn.Parameter(torch.randn(4, 64) / 8)]
            + [nn.Parameter(torch.randn(4, 4) / 2) for _ in range(6)]
            + [nn.Parameter(torch.randn(10, 4) / 2)]
        )
        self.ln = ln
        self.res = res
        self.sc = []
        with torch.no_grad():
            for p in self.w[:-1]:
                p.mul_(gain)
            self.forward(x, True, match)

    def forward(self, x, initial=False, match=False):
        h = x.flatten(1)
        for j, w in enumerate(self.w[:-1]):
            a = F.linear(h, w)
            if self.ln:
                a = F.layer_norm(a, (4,))
            a = torch.tanh(a)
            h = (a + h) / math.sqrt(2) if j and self.res else a
            if initial:
                self.sc.append(0.7 / h.square().mean().sqrt().item() if match else 1.0)
            h = self.sc[j] * h
        return F.linear(h, self.w[-1])


def run_arch(job):
    ds, seed, i = job
    fn = f"results/a{ds}_{seed}_{i}.json"
    if os.path.exists(fn):
        return
    x, y = DATA[ds]
    xv, yv = x[128:], y[128:]
    x, y = x[:128], y[:128]
    args = list(itertools.product([False, True], [False, True], [1.0, 2.8]))[i]
    out = []
    for mode, match in itertools.product(["gd", "polar"], [False, True]):
        torch.manual_seed(400 + seed)
        m = Deep(*args, x, match)
        p = list(m.parameters())
        sh = [tuple(w.shape) for w in p]
        ls = []
        for t in range(80):
            l = 0.5 * F.mse_loss(m(x), y)
            ls.append(l.item())
            g = torch.autograd.grad(l, p)
            u = list(g)
            if mode == "polar":
                u = []
                for h in g:
                    a, _, v = torch.linalg.svd(h, full_matrices=False)
                    u.append(a @ v)
            with torch.no_grad():
                if not t:
                    ratio = math.sqrt(
                        sum(w.square().sum() for w in u)
                        / sum(w.square().sum() for w in p)
                    )
                    lr = 0.008 / ratio if match else (0.08 if mode == "gd" else 0.01)
                for w, h in zip(p, u):
                    w.add_(h, alpha=-lr)
            if not math.isfinite(l.item()) or l > 100:
                break
        r = dict(
            mode=mode,
            matched=match,
            args=args,
            seed=seed,
            ds=ds,
            i=i,
            lr=lr,
            relative=lr * ratio,
            sc=m.sc,
            steps=len(ls),
            diverged=bool(not math.isfinite(l.item()) or l > 100),
        )
        if not r["diverged"]:
            r.update(train=ls[-1], val=0.5 * F.mse_loss(m(xv), yv).item())
            if match and seed >= 8:
                H, G, g = compute_exact_H_and_G(m, x, y)
                r.update(sign=audit(G, g, [], seed), polar=audit(G, g, sh, seed))
        out.append(r)
    with open(fn, "w") as f:
        json.dump(out, f, allow_nan=False)


if __name__ == "__main__":
    DATA = [inputs(cls, 256) for cls in [MNIST, data().FashionMNIST]]
    with mp.get_context("fork").Pool(10) as pool:
        for _ in pool.imap_unordered(
            run_arch,
            [
                (ds, s, i)
                for ds in range(2)
                for s in range(8 * ds, 16)
                for i in range(8)
            ],
        ):
            pass
