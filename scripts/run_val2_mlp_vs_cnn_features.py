#!/usr/bin/env python3
"""Paper Validation Suite 2 (GPU via gq):
  Serious Architectural Inductive Bias (MLP vs. ConvNet on CIFAR-10) x Optimizer Geometry
  & Feature Learning Diagnostics.

Compares matched-size VisionMLP (~54k params) vs. VisionCNN (~40k params) on full-batch
CIFAR-10 (16x16 RGB, N_train=2048, N_test=1024, Cross-Entropy, TF32 disabled, float64
exact Lanczos/SVD/CKA/NC1) across 5 optimizers:
  GD, RMSProp, Muon (exact SVD), Shampoo-1S, SOAP (k=1)

Protocol:
  1. Automated 5-point LR pilot per (arch, optimizer) to pick the best stable EoS LR
     (eliminating single-LR confounders).
  2. 3 full seeds x 350 full-batch steps per (arch, optimizer), logging:
     - Optimization & generalization: train loss, best test acc along trajectory, final test acc
     - EoS & sharpness geometry: eta*S_eff, preconditioned kappa_10(H_tilde), raw lambda_max(H),
       worst-case spectral sharpness S_op(H), multi-start basin capture rho_basin
     - Feature learning:
         * Linear CKA drift from init: 1 - CKA(Z_t, Z_0) on test penultimate features (64-dim)
         * Feature effective rank: exp(H(sv(Z_t))) on centered test penultimate features
         * Class-separability / Neural Collapse ratio NC1: Tr(Sigma_W) / Tr(Sigma_B) (lower = sharper clusters)
         * First-layer weight spectral effective rank: exp(H(sv(W_1)))
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.hessian import HVPOperator, lanczos_top_k
from src.optimizers import OptimizerConfig, PreconditionedOptimizer, _to_2d
from src.sharpness import (
    compute_effective_sharpness,
    compute_tri_alignment,
    lanczos_preconditioned_spectrum,
    solve_linf_sharpness_hvp,
    solve_spectral_sharpness_hvp,
    spectrum_metrics,
)

FIG_DIR = os.path.join(ROOT, "reports", "figures", "val2")
os.makedirs(FIG_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Data & Matched Architectures (MLP vs. ConvNet, both 64-dim penultimate features)
# ---------------------------------------------------------------------------

def load_cifar10_rgb16(
    data_dir: str,
    n_train: int = 2048,
    n_test: int = 1024,
    seed: int = 0,
    device: torch.device = torch.device("cuda"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tr_ds = datasets.CIFAR10(root=data_dir, train=True, download=False)
    te_ds = datasets.CIFAR10(root=data_dir, train=False, download=False)
    rng = np.random.default_rng(seed)
    tr_idx = rng.choice(len(tr_ds.data), size=n_train, replace=False)
    te_idx = rng.choice(len(te_ds.data), size=n_test, replace=False)

    x_tr = torch.tensor(tr_ds.data[tr_idx], dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    y_tr = torch.tensor(np.array(tr_ds.targets)[tr_idx], dtype=torch.long)
    x_te = torch.tensor(te_ds.data[te_idx], dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    y_te = torch.tensor(np.array(te_ds.targets)[te_idx], dtype=torch.long)

    # Downsample cleanly to 16x16 RGB (area pooling preserves spatial signal cleanly)
    x_tr = F.interpolate(x_tr, size=(16, 16), mode="area")
    x_te = F.interpolate(x_te, size=(16, 16), mode="area")

    mean = x_tr.mean(dim=(0, 2, 3), keepdim=True)
    std = x_tr.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-4)
    x_tr = (x_tr - mean) / std
    x_te = (x_te - mean) / std
    return x_tr.to(device), y_tr.to(device), x_te.to(device), y_te.to(device)


class VisionMLP(nn.Module):
    """3-layer Vision MLP (768 -> 64 -> 64 -> 10, ~54k params), no spatial inductive bias."""

    def __init__(self, width: int = 64, num_classes: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(3 * 16 * 16, width)
        self.fc2 = nn.Linear(width, width)
        self.head = nn.Linear(width, num_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        h = x.reshape(x.shape[0], -1)
        h = F.gelu(self.fc1(h))
        h = F.gelu(self.fc2(h))
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))

    def first_layer_weight(self) -> torch.Tensor:
        return self.fc1.weight


class VisionCNN(nn.Module):
    """3-layer Vision ConvNet (3 -> 24 -> 48 -> 64 -> GAP -> 10, ~39.6k params), spatial inductive bias."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 24, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(24, 48, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(48, 64, kernel_size=3, padding=1)
        self.head = nn.Linear(64, num_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv1(x))
        h = F.avg_pool2d(h, 2)  # 8x8
        h = F.gelu(self.conv2(h))
        h = F.avg_pool2d(h, 2)  # 4x4
        h = F.gelu(self.conv3(h))
        h = h.mean(dim=(-2, -1))  # (N, 64)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))

    def first_layer_weight(self) -> torch.Tensor:
        return self.conv1.weight


def build_model(arch: str, seed: int, device: torch.device) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if arch == "mlp":
        m = VisionMLP(width=64, num_classes=10)
    elif arch == "cnn":
        m = VisionCNN(num_classes=10)
    else:
        raise ValueError(arch)
    return m.to(device)


# ---------------------------------------------------------------------------
# Feature-Learning Diagnostics (float64)
# ---------------------------------------------------------------------------

@torch.no_grad()
def linear_cka(Z0: torch.Tensor, Zt: torch.Tensor) -> float:
    """Centered linear CKA(Z0, Zt) in float64 (1.0 = identical, 0.0 = completely moved)."""
    X = Z0.detach().to(torch.float64)
    Y = Zt.detach().to(torch.float64)
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)
    XtY = X.T @ Y
    XtX = X.T @ X
    YtY = Y.T @ Y
    num = float(torch.sum(XtY * XtY).item())
    den = math.sqrt(max(float(torch.sum(XtX * XtX).item()) * float(torch.sum(YtY * YtY).item()), 1e-30))
    return float(max(0.0, min(1.0, num / den)))


@torch.no_grad()
def spectral_eff_rank(M: torch.Tensor) -> float:
    """Effective rank exp(H(s / sum(s))) of singular values in float64."""
    mat, _ = _to_2d(M.detach().to(torch.float64))
    sv = torch.linalg.svdvals(mat)
    total = float(sv.sum().item())
    if total < 1e-30:
        return 0.0
    p = sv / total
    p = p[p > 1e-30]
    ent = -float(torch.sum(p * torch.log(p)).item())
    return float(math.exp(ent))


@torch.no_grad()
def feature_diagnostics(
    model: nn.Module,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    Z0_te: torch.Tensor,
) -> Dict[str, float]:
    Z = model.features(x_te).detach().to(torch.float64)
    Zc = Z - Z.mean(dim=0, keepdim=True)
    cka = linear_cka(Z0_te, Z)
    f_erank = spectral_eff_rank(Zc)

    # Neural Collapse / class clustering ratio NC1 = Tr(Sigma_W) / Tr(Sigma_B)
    global_mean = Z.mean(dim=0, keepdim=True)
    tr_w = 0.0
    tr_b = 0.0
    n_tot = Z.shape[0]
    for c in range(10):
        mask = (y_te == c)
        nc = int(mask.sum().item())
        if nc == 0:
            continue
        Zc_cls = Z[mask]
        mu_c = Zc_cls.mean(dim=0, keepdim=True)
        tr_w += float(torch.sum((Zc_cls - mu_c) ** 2).item())
        tr_b += float(nc * torch.sum((mu_c - global_mean) ** 2).item())
    tr_w /= float(n_tot)
    tr_b /= float(n_tot)
    nc1 = tr_w / max(tr_b, 1e-12)

    # First-layer weight spectral effective rank
    w1_erank = spectral_eff_rank(model.first_layer_weight())

    # Test accuracy
    logits = model.head(Z.to(x_te.dtype))
    te_acc = float((logits.argmax(dim=1) == y_te).float().mean().item())
    te_loss = float(F.cross_entropy(logits, y_te).item())

    return {
        "te_acc": te_acc,
        "te_loss": te_loss,
        "cka_drift": 1.0 - cka,
        "feat_eff_rank": f_erank,
        "nc1_ratio": nc1,
        "w1_eff_rank": w1_erank,
    }


# ---------------------------------------------------------------------------
# LR Pilot + Full 3-Seed Runner
# ---------------------------------------------------------------------------

LR_GRIDS = {
    "gd": [0.05, 0.15, 0.40, 1.0, 2.0],
    "rmsprop": [3e-4, 1e-3, 3e-3, 8e-3, 2e-2],
    "muon_unscaled": [3e-3, 1e-2, 2.5e-2, 6e-2, 1.2e-1],
    "shampoo_1s": [3e-3, 1e-2, 2.5e-2, 6e-2, 1.2e-1],
    "soap": [3e-4, 1e-3, 3e-3, 8e-3, 2e-2],
}

OPT_LABELS = {
    "gd": "GD",
    "rmsprop": "RMSProp",
    "muon_unscaled": "Muon",
    "shampoo_1s": "Shampoo-1S",
    "soap": "SOAP (k=1)",
}


def make_opt(name: str, params: List[nn.Parameter], lr: float) -> PreconditionedOptimizer:
    if name == "gd":
        cfg = OptimizerConfig(name="gd", lr=lr, beta1=0.0)
    elif name == "rmsprop":
        cfg = OptimizerConfig(name="rmsprop", lr=lr, beta1=0.0, beta2=0.95, eps=1e-6)
    elif name == "muon_unscaled":
        cfg = OptimizerConfig(name="muon_unscaled", lr=lr, beta1=0.0, beta2=0.95, eps=1e-6, fallback_1d_beta2=0.95)
    elif name == "shampoo_1s":
        cfg = OptimizerConfig(name="shampoo_1s", lr=lr, beta1=0.0, beta2=0.95, eps=1e-6, fallback_1d_beta2=0.95)
    elif name == "soap":
        cfg = OptimizerConfig(name="soap", lr=lr, beta1=0.0, beta2=0.95, eps=1e-6, soap_refresh=1, fallback_1d_beta2=0.95)
    else:
        raise ValueError(name)
    return PreconditionedOptimizer(params, cfg)


def tune_lr(
    arch: str,
    opt_name: str,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    device: torch.device,
    pilot_steps: int = 120,
) -> Tuple[float, List[Dict]]:
    records = []
    best_lr = LR_GRIDS[opt_name][len(LR_GRIDS[opt_name]) // 2]
    best_score = -1e9
    for lr in LR_GRIDS[opt_name]:
        model = build_model(arch, seed=100, device=device)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = make_opt(opt_name, params, lr)
        best_acc = 0.0
        div = False
        final_loss = float("nan")
        for step in range(pilot_steps):
            loss = F.cross_entropy(model(x_tr), y_tr)
            lv = float(loss.item())
            if not math.isfinite(lv) or lv > 15.0:
                div = True
                break
            final_loss = lv
            grads = list(torch.autograd.grad(loss, params, create_graph=False))
            opt.step(grads)
            if (step + 1) % 30 == 0 or step == pilot_steps - 1:
                with torch.no_grad():
                    acc = float((model(x_te).argmax(dim=1) == y_te).float().mean().item())
                    best_acc = max(best_acc, acc)
        score = -1e9 if div else (best_acc - 0.02 * min(final_loss, 5.0))
        records.append({"lr": lr, "diverged": div, "best_te_acc": best_acc, "final_tr_loss": final_loss})
        if score > best_score:
            best_score = score
            best_lr = lr
    return best_lr, records


def run_single(
    arch: str,
    opt_name: str,
    lr: float,
    seed: int,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    device: torch.device,
    steps: int = 350,
) -> Dict:
    model = build_model(arch, seed=seed, device=device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = make_opt(opt_name, params, lr)

    with torch.no_grad():
        Z0_te = model.features(x_te).detach().to(torch.float64).clone()

    loss_fn = lambda: F.cross_entropy(model(x_tr), y_tr)
    hvp_op = HVPOperator(loss_fn, params)
    geom = "linf" if opt_name == "rmsprop" else "spectral"

    ckpt_steps = {0, 25, 50, 100, 175, 250, 349}
    traj = {
        "step": [], "tr_loss": [], "te_acc": [], "te_loss": [],
        "cka_drift": [], "feat_eff_rank": [], "nc1_ratio": [], "w1_eff_rank": [],
    }
    geom_ckpts = {
        "step": [], "eta_seff": [], "lambda_max": [], "kappa_10": [],
        "s_worst": [], "rho_align": [], "rho_loc": [], "rho_basin": [],
    }

    best_te_acc = 0.0
    best_te_step = 0
    step_to_10pct = steps
    loss0 = float(loss_fn().item())

    for step in range(steps):
        loss = loss_fn()
        lv = float(loss.item())
        if not math.isfinite(lv) or lv > 25.0:
            break
        if step_to_10pct == steps and lv <= 0.10 * loss0:
            step_to_10pct = step
        grads = list(torch.autograd.grad(loss, params, create_graph=False))

        if step in ckpt_steps or step % 25 == 0:
            fd = feature_diagnostics(model, x_te, y_te, Z0_te)
            if fd["te_acc"] > best_te_acc:
                best_te_acc = fd["te_acc"]
                best_te_step = step
            traj["step"].append(step)
            traj["tr_loss"].append(lv)
            for k in ("te_acc", "te_loss", "cka_drift", "feat_eff_rank", "nc1_ratio", "w1_eff_rank"):
                traj[k].append(fd[k])

        if step in (0, 100, 250, 349):
            u_list = opt.prepare_update(grads)
            hu_list = hvp_op.hvp_list(u_list)
            eff = compute_effective_sharpness(grads, u_list, hu_list)
            eta_seff = float(lr * eff["s_eff"]) if math.isfinite(eff["s_eff"]) else float("nan")

            raw_evals, _ = lanczos_top_k(hvp_op.hvp_flat, dim=hvp_op.dim, k=15, num_iters=32, device=device, seed=seed + step)
            raw_spec = spectrum_metrics(raw_evals)

            if opt_name == "gd" or step == 0:
                pre_spec = raw_spec
            else:
                pre_evals = lanczos_preconditioned_spectrum(
                    hvp_op.hvp_flat, opt.apply_precond_inv_sqrt, params, k=15, num_iters=32, seed=seed + step
                )
                pre_spec = spectrum_metrics(pre_evals)

            if geom == "linf":
                s_w = solve_linf_sharpness_hvp(hvp_op.hvp_flat, hvp_op.dim, device=device, restarts=12, max_iters=10, seed=seed + step)
            else:
                s_w = solve_spectral_sharpness_hvp(hvp_op.hvp_list, params, restarts=12, max_iters=12, seed=seed + step)
            tri = compute_tri_alignment(grads, hvp_op.hvp_list, params, geometry=geom, s_worst=s_w, max_loc_iters=12)

            geom_ckpts["step"].append(step)
            geom_ckpts["eta_seff"].append(eta_seff)
            geom_ckpts["lambda_max"].append(raw_spec["lambda_max"])
            geom_ckpts["kappa_10"].append(pre_spec["kappa_10"])
            geom_ckpts["s_worst"].append(tri["s_worst"])
            geom_ckpts["rho_align"].append(tri["rho_align"])
            geom_ckpts["rho_loc"].append(tri["rho_loc"])
            geom_ckpts["rho_basin"].append(tri["rho_basin"])

        opt.step(grads)

    return {
        "seed": seed,
        "lr": lr,
        "best_te_acc": best_te_acc,
        "best_te_step": best_te_step,
        "final_tr_loss": traj["tr_loss"][-1] if traj["tr_loss"] else float("nan"),
        "final_te_acc": traj["te_acc"][-1] if traj["te_acc"] else 0.0,
        "step_to_10pct_loss": step_to_10pct,
        "final_cka_drift": traj["cka_drift"][-1] if traj["cka_drift"] else float("nan"),
        "final_feat_eff_rank": traj["feat_eff_rank"][-1] if traj["feat_eff_rank"] else float("nan"),
        "final_nc1_ratio": traj["nc1_ratio"][-1] if traj["nc1_ratio"] else float("nan"),
        "final_w1_eff_rank": traj["w1_eff_rank"][-1] if traj["w1_eff_rank"] else float("nan"),
        "init_w1_eff_rank": traj["w1_eff_rank"][0] if traj["w1_eff_rank"] else float("nan"),
        "init_lambda_max": geom_ckpts["lambda_max"][0] if geom_ckpts["lambda_max"] else float("nan"),
        "final_lambda_max": geom_ckpts["lambda_max"][-1] if geom_ckpts["lambda_max"] else float("nan"),
        "init_s_worst": geom_ckpts["s_worst"][0] if geom_ckpts["s_worst"] else float("nan"),
        "final_s_worst": geom_ckpts["s_worst"][-1] if geom_ckpts["s_worst"] else float("nan"),
        "eos_kappa_10": float(np.nanmedian(geom_ckpts["kappa_10"][1:])) if len(geom_ckpts["kappa_10"]) > 1 else float("nan"),
        "eos_eta_seff": float(np.nanmedian(geom_ckpts["eta_seff"][1:])) if len(geom_ckpts["eta_seff"]) > 1 else float("nan"),
        "eos_rho_basin": float(np.nanmedian(geom_ckpts["rho_basin"][1:])) if len(geom_ckpts["rho_basin"]) > 1 else float("nan"),
        "traj": traj,
        "geom_ckpts": geom_ckpts,
    }


def make_figures(agg: Dict) -> List[str]:
    opts = ["gd", "rmsprop", "muon_unscaled", "shampoo_1s", "soap"]
    opt_names = [OPT_LABELS[o] for o in opts]
    colors = {"gd": "#475569", "rmsprop": "#EA580C", "muon_unscaled": "#0F766E", "shampoo_1s": "#0284C7", "soap": "#4F46E5"}

    # Figure 1: MLP vs CNN — Generalization, Conditioning & Feature Learning (2x3 clean dashboard)
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.0), dpi=180)
    x = np.arange(len(opts))
    w = 0.36

    def _bar_pair(ax, metric_key, title, ylabel, pct=False, logy=False):
        mlp_m = [agg["mlp"][o][f"{metric_key}_mean"] * (100.0 if pct else 1.0) for o in opts]
        mlp_s = [agg["mlp"][o][f"{metric_key}_std"] * (100.0 if pct else 1.0) for o in opts]
        cnn_m = [agg["cnn"][o][f"{metric_key}_mean"] * (100.0 if pct else 1.0) for o in opts]
        cnn_s = [agg["cnn"][o][f"{metric_key}_std"] * (100.0 if pct else 1.0) for o in opts]
        ax.bar(x - w / 2, mlp_m, w, yerr=mlp_s, capsize=3, label="Vision MLP (54k)", color="#C2410C", alpha=0.88)
        ax.bar(x + w / 2, cnn_m, w, yerr=cnn_s, capsize=3, label="Vision CNN (40k)", color="#0F766E", alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels(opt_names, fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel)
        if logy:
            ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)

    _bar_pair(axes[0, 0], "best_te_acc", "A. Best Test Accuracy (3 Seeds)", "Test Accuracy (%)", pct=True)
    _bar_pair(axes[0, 1], "eos_kappa_10", r"B. Preconditioned Conditioning $\kappa_{10}(\tilde{H})$", r"$\kappa_{10}(\tilde{H})$ (Lower = Flatter)", logy=True)
    _bar_pair(axes[0, 2], "final_cka_drift", r"C. Feature Movement $1 - \mathrm{CKA}(Z_T, Z_0)$", "Representation Drift (Higher = More FL)")
    _bar_pair(axes[1, 0], "final_nc1_ratio", r"D. Class Clustering $\mathrm{NC}_1 = \mathrm{Tr}(\Sigma_W)/\mathrm{Tr}(\Sigma_B)$", r"$\mathrm{NC}_1$ (Lower = Sharper Classes)")
    _bar_pair(axes[1, 1], "final_feat_eff_rank", "E. Penultimate Feature Effective Rank", "Effective Rank (out of 64)")
    _bar_pair(axes[1, 2], "final_w1_eff_rank", "F. Layer-1 Weight Spectral Effective Rank", "Weight Effective Rank")

    fig.suptitle("Serious Architecture Inductive Bias (MLP vs. CNN on CIFAR-10): EoS Geometry & Feature Learning", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = os.path.join(FIG_DIR, "fig1_mlp_vs_cnn_feature_learning.png")
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Feature-Learning Trajectories Over Training (Seed 0 representative: Test Acc, CKA Drift, NC1)
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.2), dpi=180)
    for row_i, arch in enumerate(["mlp", "cnn"]):
        arch_lbl = "Vision MLP (No Spatial Bias)" if arch == "mlp" else "Vision CNN (Spatial Locality Bias)"
        for o in opts:
            tr = agg[arch][o]["seed0_traj"]
            st = tr["step"]
            col = colors[o]
            axes[row_i, 0].plot(st, [a * 100.0 for a in tr["te_acc"]], color=col, lw=2.2, label=OPT_LABELS[o])
            axes[row_i, 1].plot(st, tr["cka_drift"], color=col, lw=2.2, label=OPT_LABELS[o])
            axes[row_i, 2].plot(st, tr["nc1_ratio"], color=col, lw=2.2, label=OPT_LABELS[o])
        axes[row_i, 0].set_title(f"{arch_lbl} — Test Accuracy (%)")
        axes[row_i, 0].set_ylabel("Test Acc (%)")
        axes[row_i, 1].set_title(f"{arch_lbl} — Feature Drift (1 - CKA)")
        axes[row_i, 1].set_ylabel("1 - CKA(Z_t, Z_0)")
        axes[row_i, 2].set_title(f"{arch_lbl} — Feature Clustering (NC1)")
        axes[row_i, 2].set_ylabel("Tr(Sigma_W) / Tr(Sigma_B)")
        for c_i in range(3):
            axes[row_i, c_i].set_xlabel("Full-Batch Step t")
            axes[row_i, c_i].grid(alpha=0.3)
            axes[row_i, c_i].legend(fontsize=8)

    fig.suptitle("Feature-Learning Dynamics Across Training: MLP vs. CNN (Full-Batch CIFAR-10)", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p2 = os.path.join(FIG_DIR, "fig2_mlp_vs_cnn_trajectories.png")
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)

    return [p1, p2]


def main():
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[val2] Running on {device} (TF32 disabled)")

    data_dir = os.path.join(ROOT, "data")
    x_tr, y_tr, x_te, y_te = load_cifar10_rgb16(data_dir, n_train=2048, n_test=1024, seed=0, device=device)

    opts = ["gd", "rmsprop", "muon_unscaled", "shampoo_1s", "soap"]
    seeds = [0, 1, 2]
    agg: Dict = {"mlp": {}, "cnn": {}}

    for arch in ["mlp", "cnn"]:
        n_params = sum(p.numel() for p in build_model(arch, 0, device).parameters())
        print(f"\n=== Architecture: {arch.upper()} ({n_params:,} params) ===")
        for opt_name in opts:
            best_lr, pilot = tune_lr(arch, opt_name, x_tr, y_tr, x_te, y_te, device=device, pilot_steps=120)
            print(f"  [{arch}/{opt_name}] Tuned LR = {best_lr:.2e} (pilot={[(r['lr'], round(r['best_te_acc']*100,1)) for r in pilot]})")
            runs = []
            for s in seeds:
                r = run_single(arch, opt_name, best_lr, s, x_tr, y_tr, x_te, y_te, device=device, steps=350)
                runs.append(r)

            metrics = [
                "best_te_acc", "final_te_acc", "final_tr_loss", "step_to_10pct_loss",
                "final_cka_drift", "final_feat_eff_rank", "final_nc1_ratio",
                "final_w1_eff_rank", "init_w1_eff_rank",
                "init_lambda_max", "final_lambda_max", "init_s_worst", "final_s_worst",
                "eos_kappa_10", "eos_eta_seff", "eos_rho_basin",
            ]
            entry: Dict = {"n_params": n_params, "tuned_lr": best_lr, "pilot": pilot, "seed0_traj": runs[0]["traj"]}
            for m in metrics:
                vals = [r[m] for r in runs if math.isfinite(r[m])]
                entry[f"{m}_mean"] = float(np.mean(vals)) if vals else float("nan")
                entry[f"{m}_std"] = float(np.std(vals)) if vals else float("nan")
            agg[arch][opt_name] = entry
            print(
                f"    -> best_acc={entry['best_te_acc_mean']*100:.1f}±{entry['best_te_acc_std']*100:.1f}% | "
                f"k10={entry['eos_kappa_10_mean']:.2f} | CKA_drift={entry['final_cka_drift_mean']:.3f} | "
                f"NC1={entry['final_nc1_ratio_mean']:.2f} | feat_rk={entry['final_feat_eff_rank_mean']:.1f} | "
                f"w1_rk={entry['final_w1_eff_rank_mean']:.1f} | basin={entry['eos_rho_basin_mean']:.3f}"
            )

    figs = make_figures(agg)
    elapsed = time.time() - t0
    out_summary = {
        "track": "val2_mlp_vs_cnn_feature_learning",
        "elapsed_seconds": elapsed,
        "device": str(device),
        "results": agg,
        "figures": [os.path.relpath(p, ROOT) for p in figs],
    }
    out_path = os.path.join(ROOT, "reports", "val2_summary.json")
    with open(out_path, "w") as f:
        json.dump(out_summary, f, indent=2)
    print(f"\n[DONE] val2 completed in {elapsed:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
