from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.hessian import HVPOperator, flatten_tensors, lanczos_top_k, unflatten_like
from src.models import load_cifar10_subset
from src.sharpness import compute_effective_sharpness

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ResBlockGN(nn.Module):
    def __init__(self, ch: int, groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(groups, ch, affine=False)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups, ch, affine=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = F.silu(self.gn2(self.conv2(h)))
        return x + h


class ModernResNet9GN(nn.Module):
    """~1.54M-parameter modern ResNet-9 with GroupNorm + SiLU (exact deterministic full-batch Hessian)."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False)
        self.gn_stem = nn.GroupNorm(8, 64, affine=False)
        self.down1 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, 128, affine=False)
        self.res1 = ResBlockGN(128, groups=8)
        self.down2 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(16, 256, affine=False)
        self.res2 = ResBlockGN(256, groups=16)
        self.head = nn.Linear(256, num_classes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn_stem(self.stem(x)))
        h = F.silu(self.gn1(self.down1(h)))
        h = self.res1(h)
        h = F.silu(self.gn2(self.down2(h)))
        h = self.res2(h)
        h = h.mean(dim=(2, 3))
        return self.head(h)


class FastOneSidedShampoo:
    """One-sided Shampoo on matrix/conv layers (row Gram V = G G^T in float64) with optional eigenvalue floor."""

    def __init__(
        self,
        params: List[nn.Parameter],
        lr: float,
        beta2: float,
        eps: float = 1e-6,
        rel_floor_tau: float = 0.0,
    ):
        self.params = list(params)
        self.lr = lr
        self.beta2 = beta2
        self.eps = eps
        self.rel_floor_tau = rel_floor_tau
        self.V = [
            torch.zeros((p.shape[0], p.shape[0]), dtype=torch.float64, device=p.device)
            for p in self.params
        ]
        self.t = 0

    def _B_power(self, V_mat: torch.Tensor, power: float) -> torch.Tensor:
        V_sym = 0.5 * (V_mat + V_mat.T)
        evals, evecs = torch.linalg.eigh(V_sym)
        evals = torch.clamp(evals, min=0.0)
        if self.rel_floor_tau > 0.0:
            floor_val = max(self.rel_floor_tau * float(evals[-1].item()), self.eps)
            eff = torch.clamp(evals, min=floor_val)
        else:
            eff = evals + self.eps
        return (evecs * (eff**power).unsqueeze(0)) @ evecs.T

    def apply_B_half(self, vecs: List[torch.Tensor]) -> List[torch.Tensor]:
        out = []
        for V_mat, v in zip(self.V, vecs):
            V_eff = V_mat / (1.0 - self.beta2**self.t) if self.beta2 > 0.0 else V_mat
            B_half = self._B_power(V_eff, power=-0.25)
            mat = v.to(torch.float64).reshape(v.shape[0], -1)
            out.append((B_half @ mat).reshape_as(v).to(v.dtype))
        return out

    def step_and_return(self, grads: List[torch.Tensor]) -> List[torch.Tensor]:
        self.t += 1
        updates = []
        for i, (p, g) in enumerate(zip(self.params, grads)):
            G_mat = g.detach().to(torch.float64).reshape(g.shape[0], -1)
            gram = G_mat @ G_mat.T
            if self.beta2 <= 0.0:
                self.V[i] = gram
            else:
                self.V[i].mul_(self.beta2).add_(gram, alpha=1.0 - self.beta2)
            V_eff = (
                self.V[i] / (1.0 - self.beta2**self.t)
                if self.beta2 > 0.0
                else self.V[i]
            )
            B = self._B_power(V_eff, power=-0.5)
            updates.append((B @ G_mat).reshape_as(p).to(p.dtype))
        return updates

    def apply_update(self, updates: List[torch.Tensor]) -> None:
        with torch.no_grad():
            for p, u in zip(self.params, updates):
                p.add_(u, alpha=-self.lr)


# Model and Shampoo class adapted from runpod icml_exp5_modern_scale_sanity.py
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(16, 32)
        self.qkv = nn.Linear(32, 96, bias=False)
        self.proj = nn.Linear(32, 32, bias=False)
        self.ff = nn.Sequential(
            nn.Linear(32, 64, bias=False), nn.GELU(), nn.Linear(64, 32, bias=False)
        )
        self.out = nn.Linear(32, 16, bias=False)
        self.norm = nn.LayerNorm(32, elementwise_affine=False)
        self.register_buffer("pos", torch.randn(16, 32) * 0.2)

    def forward(self, x):
        h = self.emb(x) + self.pos
        q, k, v = self.qkv(self.norm(h)).chunk(3, -1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + self.proj(a)
        h = h + self.ff(self.norm(h))
        return self.out(self.norm(h)).flatten(0, 1)


def experiment(net, seed, b, tau, lr):
    set_seed(seed)
    model = net().cuda()
    params = list(model.parameters())
    opt = FastOneSidedShampoo(params, lr, b, 1e-6, tau)
    losses = []
    metrics = []
    deltas = []
    t0 = time.time()
    for t in range(220):
        loss = F.cross_entropy(model(x), y)
        losses.append(loss.item())
        g = torch.autograd.grad(loss, params)
        u = opt.step_and_return(g)
        if t in [0, 179, 219]:
            deltas.append(
                lr
                * math.sqrt(
                    sum((a * a).sum().item() for a in u)
                    / sum((a * a).sum().item() for a in params)
                )
            )
        if t == 180 and net == ModernResNet9GN:
            lf = lambda: F.cross_entropy(model(x), y)
            hv = HVPOperator(lf, params)

            def mv(v):
                return flatten_tensors(
                    opt.apply_B_half(
                        hv.hvp_list(opt.apply_B_half(unflatten_like(v, params)))
                    ),
                    dtype=v.dtype,
                )

            ev, _ = lanczos_top_k(
                mv,
                dim=sum(w.numel() for w in params),
                k=2,
                num_iters=24,
                device=x.device,
                seed=t,
            )
            metrics.append(0.5 * lr * ev[0].item())
            hv.close()
        opt.apply_update(u)
    with torch.no_grad():
        test = model(xt)
        row = dict(
            net=net.__name__,
            seed=seed,
            n=len(x),
            lr=lr,
            b=b,
            tau=tau,
            start=losses[0],
            last=np.mean(losses[-10:]),
            test=F.cross_entropy(test, yt).item(),
            acc=(test.argmax(-1) == yt).float().mean().item(),
            relative=deltas,
            ritz180=metrics,
            sec=time.time() - t0,
        )
    print(row, flush=True)
    return row


if __name__ == "__main__":
    for net in (Tiny, ModernResNet9GN):
        if net == Tiny:
            set_seed(901)
            z = torch.randint(16, (512, 17), device="cuda")
            for i in range(2, 17):
                z[:, i] = (z[:, i - 2] + z[:, i - 1]) % 16
            x, y, xt, yt = (
                z[:256, :-1],
                z[:256, 1:].flatten(),
                z[256:, :-1],
                z[256:, 1:].flatten(),
            )
        else:
            x, y, xt, yt = load_cifar10_subset(
                "../../data", 2048, 1000, False, 32, 0, torch.device("cuda")
            )
        for seed in range(3):
            for b in [0.0, 0.7]:
                for lr in [0.008, 0.016, 0.032]:
                    for tau in [0.0, 0.05]:
                        fn = f"results/scale_{net.__name__}_{seed}_{b}_{lr}_{tau}.json"
                        if os.path.exists(fn):
                            continue
                        row = experiment(net, seed, b, tau, lr)
                        with open(fn, "w") as f:
                            json.dump(row, f, allow_nan=False)
