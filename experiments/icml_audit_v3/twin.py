"""Compact cases and task conventions adapted from audit_exp3. Full FP64."""

from typing import Tuple
import torch, numpy as np, math, json, sys, os
import torch.nn as nn
import torch.nn.functional as F
from torchvision.datasets import MNIST
from bounds import audit, project

torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)


def rand_orth_np(d: int, rng: np.random.Generator) -> np.ndarray:
    Q, R = np.linalg.qr(rng.standard_normal((d, d)))
    s = np.sign(np.diag(R))
    s[s == 0] = 1.0
    return Q * s[None, :]


class CompactTanhMLP(nn.Module):
    """64 -> 6 -> 10 (d = 444 params)."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64, 6, bias=False)
        self.fc2 = nn.Linear(6, 10, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x.reshape(x.shape[0], -1))))


class CompactDepth6ChaoticMLP(nn.Module):
    """64 -> 6 -> 6 -> 6 -> 6 -> 6 -> 10 (d = 588 params, high gain=2.6, no LN/Res)."""

    def __init__(self, gain: float = 2.6):
        super().__init__()
        dims = [64, 6, 6, 6, 6, 6, 10]
        self.layers = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1], bias=False) for i in range(len(dims) - 1)]
        )
        for i, lyr in enumerate(self.layers):
            g = gain if i < len(self.layers) - 1 else 1.0
            nn.init.normal_(lyr.weight, 0.0, g / math.sqrt(lyr.weight.shape[1]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.reshape(x.shape[0], -1)
        for lyr in self.layers[:-1]:
            h = torch.tanh(lyr(h))
        return self.layers[-1](h)


class CompactConvNet(nn.Module):
    """1x8x8 -> Conv(1,6,k=3,p=1) -> Pool(2) -> Conv(6,6,k=3,p=1) -> MeanPool -> Linear(6,10) (d = 438)."""

    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 6, kernel_size=3, padding=1, bias=False)
        self.c2 = nn.Conv2d(6, 6, kernel_size=3, padding=1, bias=False)
        self.fc = nn.Linear(6, 10, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.avg_pool2d(torch.tanh(self.c1(x)), 2)
        h = torch.tanh(self.c2(h)).mean(dim=(2, 3))
        return self.fc(h)


def compute_exact_H_and_G(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact dense d x d Hessian H, exact dense Gauss-Newton G = (1/NC) J^T J,
    and flat gradient g for loss = 0.5 * F.mse_loss(model(x), y) in float64."""
    params = list(model.parameters())
    d = sum(p.numel() for p in params)
    out = model(x)  # (N, C)
    scale = 1.0 / float(out.numel())
    loss = 0.5 * F.mse_loss(out, y)
    grads = list(torch.autograd.grad(loss, params, create_graph=True))
    g_flat = torch.cat([g.reshape(-1) for g in grads])

    # Exact dense Hessian H
    H = torch.zeros((d, d), dtype=torch.float64, device=x.device)
    for i in range(d):
        hi = torch.autograd.grad(g_flat[i], params, retain_graph=True)
        H[i] = torch.cat([h.reshape(-1) for h in hi]).detach().to(torch.float64)
    H_np = 0.5 * (H.cpu().numpy() + H.cpu().numpy().T)

    # Exact dense Gauss-Newton G = scale * J^T J via Jacobian rows (or column JVP)
    # Using z-trick for each basis e_j (d <= 600 -> fast!)
    z = torch.zeros_like(out, requires_grad=True)
    jt_z = torch.cat(
        [
            t.reshape(-1)
            for t in torch.autograd.grad((out * z).sum(), params, create_graph=True)
        ]
    )
    J = torch.zeros((out.numel(), d), dtype=torch.float64, device=x.device)
    for j in range(d):
        jv = (
            torch.autograd.grad(jt_z[j], z, retain_graph=True)[0]
            .detach()
            .reshape(-1)
            .to(torch.float64)
        )
        J[:, j] = jv
    G_np = scale * (J.T @ J).cpu().numpy()
    G_np = 0.5 * (G_np + G_np.T)
    return H_np, G_np, g_flat.detach().cpu().numpy().astype(np.float64)


def data():
    from torchvision import datasets

    return datasets


def inputs(ds, N=1000):
    o = ds(root=os.getenv("DATA", "../../data"), train=True)
    x = o.data.double().reshape(-1, 784) / 255
    x = (x[:N] - x.mean(0)) / x.std(0).clamp(min=1e-4)
    return (
        F.interpolate(
            x.reshape(-1, 1, 28, 28), size=(8, 8), mode="bilinear", align_corners=False
        ),
        F.one_hot(o.targets[:N], 10).double() - 0.1,
    )


def run(job):
    case, seed = job
    fn = f"results/twin{case}_{seed}.json"
    if os.path.exists(fn):
        return
    x, y = X, Y
    if case == 1:
        y = Yp
    if case == 2:
        x = Xg
    results = []
    if case == 5:
        rg = np.random.default_rng(2000 + seed)
        d = 444
        A = np.triu(rg.choice([-1.0, 1.0], (d, d)), 1)
        A = (A + A.T) / math.sqrt(d)
        H = A + (0.15 - np.linalg.eigvalsh(A)[0]) * np.eye(d)
        w = rg.normal(size=d)
        w = w * 4 / np.linalg.norm(w)
        for mode, sh in [("sign", []), ("polar", [(6, 64), (10, 6)])]:
            z = w.copy()
            for _ in range(200):
                z -= 0.05 * project((H @ z)[:, None], sh).ravel()
            results.append(dict(mode=mode, SK=audit(H, H @ z, sh, seed)))
    else:
        for mode in ["sign", "polar"]:
            torch.manual_seed(seed)
            model = [CompactTanhMLP] * 3 + [CompactDepth6ChaoticMLP, CompactConvNet]
            m = model[case]()
            p = list(m.parameters())
            sh = (
                [(w.shape[0], w.numel() // w.shape[0]) for w in p]
                if mode == "polar"
                else []
            )
            lr = 0.004 if case == 3 else 0.008

            def step():
                l = 0.5 * F.mse_loss(m(x), y)
                gs = torch.autograd.grad(l, p)
                u = project(
                    torch.cat([a.flatten() for a in gs]).numpy()[:, None], sh
                ).ravel()
                with torch.no_grad():
                    for w, v in zip(
                        p, torch.split(torch.from_numpy(u), [w.numel() for w in p])
                    ):
                        w.add_(v.view_as(w), alpha=-lr)
                return l.item(), u

            hist = [step() for _ in range(160)]
            H, G, g = compute_exact_H_and_G(m, x, y)
            Q = rand_orth_np(len(H), np.random.default_rng(700 + seed))
            vals, v = np.linalg.eigh(G)
            rec = dict(
                mode=mode,
                loss=hist[-1][0],
                rank=np.trace(G) / vals[-1],
                flat=np.abs(v[:, -1]).sum() ** 2 / len(g),
                specErr=np.max(np.abs(np.linalg.eigvalsh(Q.T @ G @ Q) - vals)),
            )

            # independent directional finite differences
            def probe(t):
                with torch.no_grad():
                    for w, h in zip(
                        p, torch.split(torch.tensor(Q[:, 0]), [w.numel() for w in p])
                    ):
                        w.add_(h.view_as(w), alpha=t)
                o = m(x)
                grad = torch.cat(
                    [
                        a.flatten()
                        for a in torch.autograd.grad(0.5 * F.mse_loss(o, y), p)
                    ]
                )
                return grad.numpy(), o.detach().numpy()

            gp, op = probe(1e-5)
            gm, om = probe(-2e-5)
            probe(1e-5)
            rec.update(
                hErr=np.linalg.norm((gp - gm) / 2e-5 - H @ Q[:, 0]),
                gErr=abs(np.mean(((op - om) / 2e-5) ** 2) - Q[:, 0] @ G @ Q[:, 0]),
            )
            for key, A in [
                ("G", G),
                ("rot", Q.T @ G @ Q),
                ("half", (H + G) / 2),
                ("H", H),
            ]:
                rec[key] = audit(A, Q.T @ g if key == "rot" else g, sh, seed)
            for typ in ["real", "quad"]:
                delta = 0 * g
                us = []
                ls = []
                for t in range(32):
                    if typ == "real":
                        l, u = step()
                    else:
                        l = delta @ g + 0.5 * delta @ H @ delta
                        u = project((g + H @ delta)[:, None], sh).ravel()
                        delta -= lr * u
                    us.append(u)
                    ls.append(l)
                us = np.array(us)
                rec[typ] = dict(
                    deltaLoss=ls[-1] - ls[0],
                    alt=(-np.sum(us[1:] * us[:-1], 1) / (us[0] @ us[0])).tolist(),
                )
            results.append(rec)
    with open(fn, "w") as f:
        json.dump(results, f, allow_nan=False)
    print(job, flush=True)


if __name__ == "__main__":
    import multiprocessing as mp

    X, Y = inputs(MNIST)
    r = torch.Generator().manual_seed(999)
    Yp = Y[torch.randperm(1000, generator=r)]
    x = X.flatten(1)
    e, v = torch.linalg.eigh(torch.cov(x.T) + 1e-5 * torch.eye(64))
    Xg = (x.mean(0) + torch.randn(x.shape, generator=r) @ (v * e.sqrt()) @ v.T).view_as(
        X
    )
    with mp.get_context("fork").Pool(10) as pool:
        list(
            pool.imap_unordered(
                run, [(c, s) for s in range(8) for c in [0, 3, 4, 1, 2, 5]]
            )
        )
