#!/usr/bin/env python3
"""Follow-Up 2 (exp/arch-interaction-and-frustration-boundary):
Unconfounded Architecture x Optimizer Interactions, Depth Scaling, and Frustration Boundary.

1. Part 2A: Full 6-Point LR-Envelope Difference-in-Differences (3 Seeds, Fixed Data)
   - ICL Transformer (MSE) across 5 architectures x 5 optimizers x 6 LRs x 3 seeds
   - CIFAR-10 MLP (MSE on centered one-hot AND CE best-val-acc along trajectory)
     across 4 architectures x 5 optimizers x 6 LRs x 3 seeds
   - Reports BOTH best-LR envelope AND EoS-matched (eta*S_eff ~ 2) performance,
     plus explicit difference-in-differences interaction Delta_int vs GD with 3-seed error bars.

2. Part 2B: Depth Scaling for LayerNorm Codesign (depth in {2, 6, 10})
   - ICL Transformer: Pre-LN + Res vs No-LN + Res across depth in {2, 6, 10}
     for GD, RMSProp, Muon (exact SVD), SOAP (6-pt LR envelope x 3 seeds),
     plus Lanczos kappa_10(H_tilde) and tri-alignment at optimal LR.

3. Part 2C: Architectural Boundary of Max-Cut Frustration (rho_basin << 1)
   - Stress-tests 5 architectures (ConvNet C=10 baseline, Wide-Head C=64, Wide-Head C=128,
     Unshared Random-Sign Dense Mixing, Depth-8 Chaotic-Init Unnormalized MLP)
     across SignGD-Unscaled, RMSProp, and Muon-Unscaled (3 seeds each),
     measuring rho_loc, rho_basin, rho_align (linf & spectral) and effective rank Tr(H)/lambda_1.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.hessian import HVPOperator, flatten_tensors, lanczos_top_k
from src.models import (
    AblationICLTransformer,
    CIFARConvNet,
    load_cifar10_subset,
    make_icl_regression_data,
)
from src.optimizers import OptimizerConfig, PreconditionedOptimizer
from src.sharpness import (
    compute_effective_sharpness,
    compute_tri_alignment,
    hutchinson_trace,
    lanczos_preconditioned_spectrum,
    solve_linf_sharpness_hvp,
    solve_spectral_sharpness_hvp,
)

# Strictly enforce IEEE FP32 (TF32 disabled)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sf(x: Any) -> Optional[float]:
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _ms(vals: List[Optional[float]]) -> Tuple[Optional[float], Optional[float]]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None, None
    arr = np.array(clean, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0))


# ---------------------------------------------------------------------------
# Architectures for Parts 2A and 2C
# ---------------------------------------------------------------------------

class AblationCIFARMLP(nn.Module):
    """3-layer CIFAR-10 MLP supporting Pre-LN, Post-LN, No-LN, and Residual toggle."""

    def __init__(
        self,
        in_dim: int = 768,
        width: int = 64,
        num_classes: int = 10,
        norm_type: str = "pre",
        use_residual: bool = True,
    ):
        super().__init__()
        self.norm_type = norm_type
        self.use_residual = use_residual
        self.in_proj = nn.Linear(in_dim, width, bias=False)
        self.ln1 = nn.LayerNorm(width) if norm_type != "none" else nn.Identity()
        self.fc1 = nn.Linear(width, width, bias=False)
        self.ln2 = nn.LayerNorm(width) if norm_type != "none" else nn.Identity()
        self.fc2 = nn.Linear(width, width, bias=False)
        self.ln_f = nn.LayerNorm(width) if norm_type == "pre" else nn.Identity()
        self.head = nn.Linear(width, num_classes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x.reshape(x.shape[0], -1))
        if self.norm_type == "pre":
            u1 = F.gelu(self.fc1(self.ln1(h)))
            h = (h + u1) if self.use_residual else u1
            u2 = F.gelu(self.fc2(self.ln2(h)))
            h = (h + u2) if self.use_residual else u2
            return self.head(self.ln_f(h))
        elif self.norm_type == "post":
            u1 = F.gelu(self.fc1(h))
            h = self.ln1((h + u1) if self.use_residual else u1)
            u2 = F.gelu(self.fc2(h))
            h = self.ln2((h + u2) if self.use_residual else u2)
            return self.head(h)
        else:
            u1 = F.gelu(self.fc1(h))
            h = (h + u1) if self.use_residual else u1
            u2 = F.gelu(self.fc2(h))
            h = (h + u2) if self.use_residual else u2
            return self.head(h)


class DeepChaoticMLP(nn.Module):
    """Depth-8 unnormalized, no-residual Tanh MLP initialized at chaotic high gain."""

    def __init__(self, in_dim: int = 768, width: int = 48, depth: int = 8, num_classes: int = 10, gain: float = 2.8):
        super().__init__()
        layers = [nn.Linear(in_dim, width, bias=False)]
        for _ in range(depth - 2):
            layers.append(nn.Linear(width, width, bias=False))
        layers.append(nn.Linear(width, num_classes, bias=False))
        self.layers = nn.ModuleList(layers)
        for idx, lyr in enumerate(self.layers):
            nn.init.normal_(lyr.weight, mean=0.0, std=(gain if idx < len(self.layers) - 1 else 1.0) / math.sqrt(lyr.weight.shape[1]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.reshape(x.shape[0], -1)
        for lyr in self.layers[:-1]:
            h = torch.tanh(lyr(h))
        return self.layers[-1](h)


class UnsharedRandomSignMLP(nn.Module):
    """Unshared fixed random-sign (+-1) dense mixing layer destroying spatial weight sharing."""

    def __init__(self, in_dim: int = 768, mix_dim: int = 128, width: int = 64, num_classes: int = 10, mix_seed: int = 999):
        super().__init__()
        rng = np.random.default_rng(mix_seed)
        R = rng.choice([-1.0, 1.0], size=(in_dim, mix_dim)).astype(np.float32) / math.sqrt(in_dim)
        self.register_buffer("R_mix", torch.tensor(R))
        self.fc1 = nn.Linear(mix_dim, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, num_classes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(x.reshape(x.shape[0], -1) @ self.R_mix)
        h = torch.tanh(self.fc1(h))
        h = torch.tanh(self.fc2(h))
        return self.head(h)


class WideHeadMLP(nn.Module):
    """2-layer Tanh MLP with high-fanout wide output head (C=64 or C=128 random targets)."""

    def __init__(self, in_dim: int = 768, width: int = 64, num_targets: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, num_targets, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.fc1(x.reshape(x.shape[0], -1)))
        h = torch.tanh(self.fc2(h))
        return self.head(h)


# ---------------------------------------------------------------------------
# Fast Envelope Runner (6 LRs x 3 Seeds)
# ---------------------------------------------------------------------------

def run_lr_point(
    make_model_fn: Callable[[], nn.Module],
    loss_fn_builder: Callable[[nn.Module], Callable[[], torch.Tensor]],
    eval_fn_builder: Callable[[nn.Module], Callable[[], Dict[str, float]]],
    opt_name: str,
    lr: float,
    steps: int = 180,
    eval_every: int = 15,
    mode: str = "mse",  # 'mse' (minimize test_mse) or 'ce' (maximize best_test_acc)
) -> Dict[str, Any]:
    model = make_model_fn()
    params = [p for p in model.parameters() if p.requires_grad]
    loss_fn = loss_fn_builder(model)
    eval_fn = eval_fn_builder(model)
    opt = PreconditionedOptimizer(
        params,
        OptimizerConfig(name=opt_name, lr=lr, beta1=0.0, beta2=0.99, soap_refresh=5),
    )

    with torch.no_grad():
        l0 = float(loss_fn().item())
    diverged = False
    best_te_acc = 0.0
    best_te_mse = float("inf")
    final_eval: Dict[str, float] = {}
    tail_es: List[float] = []
    l_end = l0

    for step in range(steps):
        loss = loss_fn()
        lv = float(loss.item())
        if not math.isfinite(lv) or lv > max(l0 * 15.0, 50.0):
            diverged = True
            break
        l_end = lv
        grads = list(torch.autograd.grad(loss, params, create_graph=False))
        u_list = opt.prepare_update(grads)

        if step in (steps - 20, steps - 1):
            hvp_op = HVPOperator(loss_fn, params)
            try:
                hu = hvp_op.hvp_list(u_list)
            finally:
                hvp_op.close()
            se = compute_effective_sharpness(grads, u_list, hu)["s_eff"]
            if math.isfinite(se):
                tail_es.append(lr * se)

        if (step % eval_every == 0) or (step == steps - 1):
            with torch.no_grad():
                ev = eval_fn()
            final_eval = ev
            if "test_acc" in ev and ev["test_acc"] > best_te_acc:
                best_te_acc = ev["test_acc"]
            if "test_mse" in ev and ev["test_mse"] < best_te_mse:
                best_te_mse = ev["test_mse"]

        opt.apply_update(u_list)

    if diverged:
        return {
            "lr": lr, "diverged": True, "train_loss": None, "eta_seff": None,
            "final_test_mse": None, "best_test_mse": None, "final_test_acc": None, "best_test_acc": None,
        }

    return {
        "lr": lr,
        "diverged": False,
        "train_loss": _sf(l_end),
        "eta_seff": _sf(np.median(tail_es)) if tail_es else None,
        "final_test_mse": _sf(final_eval.get("test_mse")),
        "best_test_mse": _sf(best_te_mse if math.isfinite(best_te_mse) else None),
        "final_test_acc": _sf(final_eval.get("test_acc")),
        "best_test_acc": _sf(best_te_acc if "test_acc" in final_eval else None),
    }


def summarize_lr_envelope(lr_points: List[Dict[str, Any]], metric: str, higher_is_better: bool) -> Dict[str, Any]:
    valid = [p for p in lr_points if not p["diverged"] and p.get(metric) is not None]
    if not valid:
        return {"best_val": None, "best_lr": None, "eos_val": None, "eos_lr": None, "eos_eta_seff": None}
    best_p = max(valid, key=lambda p: p[metric]) if higher_is_better else min(valid, key=lambda p: p[metric])
    # EoS-matched: LR whose eta*S_eff is closest to 2.0 among non-diverged runs with eta*S_eff in [0.8, 3.5]
    eos_cands = [p for p in valid if p.get("eta_seff") is not None and 0.8 <= p["eta_seff"] <= 3.5]
    if eos_cands:
        eos_p = min(eos_cands, key=lambda p: abs(p["eta_seff"] - 2.0))
    else:
        eos_p = min(valid, key=lambda p: abs((p.get("eta_seff") or 0.0) - 2.0))
    return {
        "best_val": best_p[metric],
        "best_lr": best_p["lr"],
        "eos_val": eos_p[metric],
        "eos_lr": eos_p["lr"],
        "eos_eta_seff": eos_p.get("eta_seff"),
    }


def compute_did_table(
    arch_results: Dict[str, Dict[str, Any]],
    pairs: List[Tuple[str, str, str]],  # (label, A1_base, A2_alt)
    optimizers: List[str],
    field: str = "best_val",  # or 'eos_val'
) -> Dict[str, Dict[str, Any]]:
    """Compute Difference-in-Differences Delta_int = [Perf(A2, O) - Perf(A1, O)] - [Perf(A2, GD) - Perf(A1, GD)] across 3 seeds."""
    out: Dict[str, Dict[str, Any]] = {}
    for pname, a1, a2 in pairs:
        out[pname] = {}
        gd1 = arch_results[a1]["gd"]["per_seed_summary"]
        gd2 = arch_results[a2]["gd"]["per_seed_summary"]
        for opt_name in optimizers:
            o1 = arch_results[a1][opt_name]["per_seed_summary"]
            o2 = arch_results[a2][opt_name]["per_seed_summary"]
            diffs_raw = []
            dids = []
            for s_idx in range(min(len(o1), len(o2), len(gd1), len(gd2))):
                v1, v2 = o1[s_idx].get(field), o2[s_idx].get(field)
                g1, g2 = gd1[s_idx].get(field), gd2[s_idx].get(field)
                if v1 is not None and v2 is not None:
                    diffs_raw.append(v2 - v1)
                    if g1 is not None and g2 is not None:
                        dids.append((v2 - v1) - (g2 - g1))
            dm, ds = _ms(diffs_raw)
            im, isd = _ms(dids)
            out[pname][opt_name] = {
                "raw_diff_mean": dm, "raw_diff_std": ds,
                "did_mean": im, "did_std": isd,
            }
    return out


# ---------------------------------------------------------------------------
# Part 2A: Full 6-Point LR-Envelope DiD (ICL MSE + CIFAR-MLP MSE & CE)
# ---------------------------------------------------------------------------

def run_part_2a(device: torch.device) -> Dict[str, Any]:
    print("\n" + "=" * 76)
    print("PART 2A: Full 6-Point LR-Envelope Difference-in-Differences (3 Seeds)")
    print("=" * 76)
    t0 = time.time()

    seeds = [0, 1, 2]
    opts = ["gd", "rmsprop", "muon_unscaled", "hyperball_muon", "soap"]

    # --- 2A.1: ICL Transformer (MSE) ---
    ix_tr, iy_tr, ix_te, iy_te = make_icl_regression_data(
        n_train=512, n_test=256, n_pairs=8, d_x=4, seed=42, device=device
    )
    icl_archs = [
        ("Pre-LN + Res (Bundled)", dict(norm_type="pre", use_residual=True, bundled_qkv=True)),
        ("Pre-LN + Res (Split QKV)", dict(norm_type="pre", use_residual=True, bundled_qkv=False)),
        ("Post-LN + Res", dict(norm_type="post", use_residual=True, bundled_qkv=True)),
        ("No-LN + Res", dict(norm_type="none", use_residual=True, bundled_qkv=True)),
        ("Pre-LN + No-Res", dict(norm_type="pre", use_residual=False, bundled_qkv=True)),
    ]
    icl_lr_grids = {
        "gd": [3e-3, 1e-2, 3e-2, 8e-2, 2e-1, 5e-1],
        "rmsprop": [2e-4, 6e-4, 1.5e-3, 4e-3, 1e-2, 2.5e-2],
        "muon_unscaled": [1e-3, 3e-3, 8e-3, 2e-2, 5e-2, 1.2e-1],
        "hyperball_muon": [2e-3, 6e-3, 1.8e-2, 5e-2, 1.2e-1, 2.5e-1],
        "soap": [2e-4, 6e-4, 1.8e-3, 5e-3, 1.5e-2, 4e-2],
    }

    icl_res: Dict[str, Any] = {}
    for aname, akw in icl_archs:
        icl_res[aname] = {}
        print(f"  [ICL 6-LR x 3-seed] {aname}")
        for opt_name in opts:
            per_seed = []
            for seed in seeds:
                pts = []
                for lr in icl_lr_grids[opt_name]:
                    def make_m(s=seed, kw=akw):
                        set_seed(s)
                        return AblationICLTransformer(d_x=4, seq_len=9, d_model=48, n_heads=2, n_layers=2, mlp_mult=1, **kw).to(device)
                    r = run_lr_point(
                        make_model_fn=make_m,
                        loss_fn_builder=lambda m: (lambda: 0.5 * F.mse_loss(m(ix_tr), iy_tr)),
                        eval_fn_builder=lambda m: (lambda: {"test_mse": float(0.5 * F.mse_loss(m(ix_te), iy_te).item())}),
                        opt_name=opt_name, lr=lr, steps=180, eval_every=20, mode="mse",
                    )
                    pts.append(r)
                per_seed.append(summarize_lr_envelope(pts, metric="best_test_mse", higher_is_better=False))
            bm, bs = _ms([x["best_val"] for x in per_seed])
            em, es = _ms([x["eos_val"] for x in per_seed])
            icl_res[aname][opt_name] = {
                "best_mean": bm, "best_std": bs, "eos_mean": em, "eos_std": es,
                "per_seed_summary": per_seed,
            }
            print(f"    {opt_name:15s} | best_MSE={bm:.4f}±{bs:.4f} | eos_MSE={em:.4f}±{es:.4f}")
        torch.cuda.empty_cache()

    icl_pairs = [
        ("Split QKV vs Bundled", "Pre-LN + Res (Bundled)", "Pre-LN + Res (Split QKV)"),
        ("Post-LN vs Pre-LN", "Pre-LN + Res (Bundled)", "Post-LN + Res"),
        ("No-LN vs Pre-LN", "Pre-LN + Res (Bundled)", "No-LN + Res"),
        ("No-Res vs Res", "Pre-LN + Res (Bundled)", "Pre-LN + No-Res"),
    ]
    icl_did_best = compute_did_table(icl_res, icl_pairs, opts, field="best_val")
    icl_did_eos = compute_did_table(icl_res, icl_pairs, opts, field="eos_val")

    # --- 2A.2: CIFAR-10 MLP (MSE on centered one-hot + Best-Val-Acc along CE trajectory) ---
    cx_tr, cy_tr, cx_te, cy_te = load_cifar10_subset(
        data_dir=os.path.join(ROOT, "data"), n_train=2000, n_test=1000, grayscale=False, img_size=16, seed=0, device=device
    )
    cy_tr_oh = F.one_hot(cy_tr, num_classes=10).float() - 0.1
    cy_te_oh = F.one_hot(cy_te, num_classes=10).float() - 0.1

    cifar_archs = [
        ("Pre-LN + Res", dict(norm_type="pre", use_residual=True)),
        ("Post-LN + Res", dict(norm_type="post", use_residual=True)),
        ("No-LN + Res", dict(norm_type="none", use_residual=True)),
        ("Pre-LN + No-Res", dict(norm_type="pre", use_residual=False)),
    ]
    cifar_lr_grids = {
        "gd": [1e-2, 4e-2, 1.2e-1, 3.5e-1, 1.0, 2.5],
        "rmsprop": [2e-4, 7e-4, 2e-3, 6e-3, 1.8e-2, 5e-2],
        "muon_unscaled": [1e-3, 3e-3, 1e-2, 3e-2, 8e-2, 2e-1],
        "hyperball_muon": [2e-3, 6e-3, 2e-2, 6e-2, 1.5e-1, 3.5e-1],
        "soap": [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 8e-2],
    }

    cifar_mse_res: Dict[str, Any] = {}
    cifar_ce_res: Dict[str, Any] = {}
    for aname, akw in cifar_archs:
        cifar_mse_res[aname] = {}
        cifar_ce_res[aname] = {}
        print(f"  [CIFAR-MLP MSE & CE 6-LR x 3-seed] {aname}")
        for opt_name in opts:
            per_seed_mse, per_seed_ce = [], []
            for seed in seeds:
                pts_mse, pts_ce = [], []
                for lr in cifar_lr_grids[opt_name]:
                    def make_m(s=seed, kw=akw):
                        set_seed(s)
                        return AblationCIFARMLP(in_dim=3 * 16 * 16, width=64, num_classes=10, **kw).to(device)
                    # MSE run
                    r_m = run_lr_point(
                        make_model_fn=make_m,
                        loss_fn_builder=lambda m: (lambda: 0.5 * F.mse_loss(m(cx_tr), cy_tr_oh)),
                        eval_fn_builder=lambda m: (lambda: {
                            "test_mse": float(0.5 * F.mse_loss(m(cx_te), cy_te_oh).item()),
                            "test_acc": float((m(cx_te).argmax(dim=-1) == cy_te).float().mean().item()),
                        }),
                        opt_name=opt_name, lr=lr, steps=160, eval_every=16, mode="mse",
                    )
                    pts_mse.append(r_m)
                    # CE run (logging peak validation acc along trajectory to eliminate overfitting confounder!)
                    r_c = run_lr_point(
                        make_model_fn=make_m,
                        loss_fn_builder=lambda m: (lambda: F.cross_entropy(m(cx_tr), cy_tr)),
                        eval_fn_builder=lambda m: (lambda: {
                            "test_acc": float((m(cx_te).argmax(dim=-1) == cy_te).float().mean().item()),
                        }),
                        opt_name=opt_name, lr=lr, steps=160, eval_every=16, mode="ce",
                    )
                    pts_ce.append(r_c)
                per_seed_mse.append(summarize_lr_envelope(pts_mse, metric="best_test_mse", higher_is_better=False))
                per_seed_ce.append(summarize_lr_envelope(pts_ce, metric="best_test_acc", higher_is_better=True))

            bm_m, bs_m = _ms([x["best_val"] for x in per_seed_mse])
            em_m, es_m = _ms([x["eos_val"] for x in per_seed_mse])
            bm_c, bs_c = _ms([x["best_val"] for x in per_seed_ce])
            em_c, es_c = _ms([x["eos_val"] for x in per_seed_ce])
            cifar_mse_res[aname][opt_name] = {"best_mean": bm_m, "best_std": bs_m, "eos_mean": em_m, "eos_std": es_m, "per_seed_summary": per_seed_mse}
            cifar_ce_res[aname][opt_name] = {"best_mean": bm_c, "best_std": bs_c, "eos_mean": em_c, "eos_std": es_c, "per_seed_summary": per_seed_ce}
            print(f"    {opt_name:15s} | MSE={bm_m:.4f}±{bs_m:.4f} | CE_peak_acc={100*bm_c:4.1f}%±{100*bs_c:3.1f}% (EoS={100*em_c:4.1f}%)")
        torch.cuda.empty_cache()

    cifar_pairs = [
        ("Post-LN vs Pre-LN", "Pre-LN + Res", "Post-LN + Res"),
        ("No-LN vs Pre-LN", "Pre-LN + Res", "No-LN + Res"),
        ("No-Res vs Res", "Pre-LN + Res", "Pre-LN + No-Res"),
    ]
    cifar_did_mse = compute_did_table(cifar_mse_res, cifar_pairs, opts, field="best_val")
    cifar_did_ce = compute_did_table(cifar_ce_res, cifar_pairs, opts, field="best_val")

    print(f"Part 2A completed in {time.time() - t0:.1f}s")
    return {
        "icl": {"raw": icl_res, "did_best": icl_did_best, "did_eos": icl_did_eos},
        "cifar_mse": {"raw": cifar_mse_res, "did_best": cifar_did_mse},
        "cifar_ce": {"raw": cifar_ce_res, "did_best": cifar_did_ce},
    }


# ---------------------------------------------------------------------------
# Part 2B: Depth Scaling for LayerNorm Codesign (depth in {2, 6, 10})
# ---------------------------------------------------------------------------

def run_part_2b_depth_scaling(device: torch.device) -> Dict[str, Any]:
    print("\n" + "=" * 76)
    print("PART 2B: Depth Scaling for LayerNorm Codesign (depth in {2, 6, 10}, 3 Seeds)")
    print("=" * 76)
    t0 = time.time()

    ix_tr, iy_tr, ix_te, iy_te = make_icl_regression_data(
        n_train=512, n_test=256, n_pairs=8, d_x=4, seed=42, device=device
    )
    depths = [2, 6, 10]
    norms = ["pre", "none"]
    opts = ["gd", "rmsprop", "muon_unscaled", "soap"]
    seeds = [0, 1, 2]
    lr_grids = {
        "gd": [2e-3, 8e-3, 2.5e-2, 7e-2, 1.8e-1, 4e-1],
        "rmsprop": [1e-4, 4e-4, 1.2e-3, 3.5e-3, 1e-2, 2.5e-2],
        "muon_unscaled": [5e-4, 2e-3, 6e-3, 1.8e-2, 5e-2, 1.2e-1],
        "soap": [1e-4, 4e-4, 1.2e-3, 4e-3, 1.2e-2, 3.5e-2],
    }

    res: Dict[str, Any] = {"depths": depths, "optimizers": opts, "by_depth": {}}
    for depth in depths:
        dkey = str(depth)
        res["by_depth"][dkey] = {}
        for nt in norms:
            res["by_depth"][dkey][nt] = {}
            print(f"  [Depth={depth:2d}, norm={nt:4s}]")
            for opt_name in opts:
                per_seed = []
                for seed in seeds:
                    pts = []
                    for lr in lr_grids[opt_name]:
                        def make_m(s=seed, d=depth, n_=nt):
                            set_seed(s)
                            return AblationICLTransformer(
                                d_x=4, seq_len=9, d_model=48, n_heads=2, n_layers=d, mlp_mult=1,
                                norm_type=n_, use_residual=True, bundled_qkv=True,
                            ).to(device)
                        r = run_lr_point(
                            make_model_fn=make_m,
                            loss_fn_builder=lambda m: (lambda: 0.5 * F.mse_loss(m(ix_tr), iy_tr)),
                            eval_fn_builder=lambda m: (lambda: {"test_mse": float(0.5 * F.mse_loss(m(ix_te), iy_te).item())}),
                            opt_name=opt_name, lr=lr, steps=160, eval_every=20, mode="mse",
                        )
                        pts.append(r)
                    per_seed.append(summarize_lr_envelope(pts, metric="best_test_mse", higher_is_better=False))

                # Measure Lanczos kappa_10 & spectral tri-alignment on seed 0 at best LR
                best_lr0 = per_seed[0]["best_lr"] or lr_grids[opt_name][2]
                set_seed(0)
                m0 = AblationICLTransformer(
                    d_x=4, seq_len=9, d_model=48, n_heads=2, n_layers=depth, mlp_mult=1,
                    norm_type=nt, use_residual=True, bundled_qkv=True,
                ).to(device)
                ps0 = [p for p in m0.parameters() if p.requires_grad]
                lf0 = lambda: 0.5 * F.mse_loss(m0(ix_tr), iy_tr)
                opt0 = PreconditionedOptimizer(ps0, OptimizerConfig(name=opt_name, lr=best_lr0, beta1=0.0, beta2=0.99, soap_refresh=5))
                geom = "linf" if opt_name == "rmsprop" else "spectral"
                diag_geom = {"spec_rho_align": None, "spec_rho_basin": None, "kappa_10": None}
                ok0 = True
                for st in range(160):
                    loss = lf0()
                    if not math.isfinite(float(loss.item())) or float(loss.item()) > 50.0:
                        ok0 = False
                        break
                    gs = list(torch.autograd.grad(loss, ps0, create_graph=False))
                    ul = opt0.prepare_update(gs)
                    if st == 159:
                        dim = sum(p.numel() for p in ps0)
                        hvp_op = HVPOperator(lf0, ps0)
                        try:
                            s_op = solve_spectral_sharpness_hvp(hvp_op.hvp_list, ps0, restarts=6, max_iters=8, seed=0)
                            tri = compute_tri_alignment(gs, hvp_op.hvp_list, ps0, "spectral", s_worst=s_op, max_loc_iters=10)
                            pev = lanczos_preconditioned_spectrum(hvp_op.hvp_flat, opt0.apply_precond_inv_sqrt, ps0, k=10, num_iters=24, seed=0)
                            k10 = float(pev[0].item()) / max(abs(float(pev[min(9, len(pev) - 1)].item())), 1e-9)
                            diag_geom = {
                                "spec_rho_align": _sf(tri["rho_align"]),
                                "spec_rho_basin": _sf(tri["rho_basin"]),
                                "kappa_10": _sf(k10),
                            }
                        finally:
                            hvp_op.close()
                    opt0.apply_update(ul)

                bm, bs = _ms([x["best_val"] for x in per_seed])
                em, es = _ms([x["eos_val"] for x in per_seed])
                res["by_depth"][dkey][nt][opt_name] = {
                    "best_mean": bm, "best_std": bs, "eos_mean": em, "eos_std": es,
                    "per_seed": per_seed, "geom": diag_geom,
                }
                print(
                    f"    {opt_name:14s} | best_MSE={bm if bm is not None else float('nan'):.4f}±{bs if bs is not None else float('nan'):.4f} | "
                    f"k10={diag_geom['kappa_10']} | spec_align={diag_geom['spec_rho_align']} basin={diag_geom['spec_rho_basin']}"
                )
                torch.cuda.empty_cache()

    print(f"Part 2B completed in {time.time() - t0:.1f}s")
    return res


# ---------------------------------------------------------------------------
# Part 2C: Architectural Boundary of Max-Cut Frustration (rho_basin << 1)
# ---------------------------------------------------------------------------

def run_part_2c_frustration_boundary(device: torch.device) -> Dict[str, Any]:
    print("\n" + "=" * 76)
    print("PART 2C: Architectural Boundary of Max-Cut Frustration (Stress-Testing rho_basin)")
    print("=" * 76)
    t0 = time.time()

    cx_tr, cy_tr, _, _ = load_cifar10_subset(
        data_dir=os.path.join(ROOT, "data"), n_train=1000, n_test=200, grayscale=False, img_size=16, seed=0, device=device
    )
    cy_oh10 = F.one_hot(cy_tr, num_classes=10).float() - 0.1
    rng = torch.Generator(device="cpu").manual_seed(2026)
    y_rand64 = torch.randn(1000, 64, generator=rng).to(device)
    y_rand128 = torch.randn(1000, 128, generator=rng).to(device)
    x_iso = torch.randn(cx_tr.shape, generator=rng).to(device)

    stress_archs = [
        (
            "ConvNet (C=10, Shared)",
            lambda s: (set_seed(s), CIFARConvNet(in_channels=3, num_classes=10).to(device))[1],
            lambda m: (lambda: 0.5 * F.mse_loss(m(cx_tr), cy_oh10)),
        ),
        (
            "Wide-Head MLP (C=64 Rand)",
            lambda s: (set_seed(s), WideHeadMLP(in_dim=768, width=64, num_targets=64).to(device))[1],
            lambda m: (lambda: 0.5 * F.mse_loss(m(x_iso), y_rand64)),
        ),
        (
            "Wide-Head MLP (C=128 Rand)",
            lambda s: (set_seed(s), WideHeadMLP(in_dim=768, width=64, num_targets=128).to(device))[1],
            lambda m: (lambda: 0.5 * F.mse_loss(m(x_iso), y_rand128)),
        ),
        (
            "Unshared ±1 Mixing MLP",
            lambda s: (set_seed(s), UnsharedRandomSignMLP(in_dim=768, mix_dim=128, width=64, num_classes=10).to(device))[1],
            lambda m: (lambda: 0.5 * F.mse_loss(m(x_iso), cy_oh10)),
        ),
        (
            "Depth-8 Chaotic MLP (No LN/Res)",
            lambda s: (set_seed(s), DeepChaoticMLP(in_dim=768, width=48, depth=8, num_classes=10, gain=2.8).to(device))[1],
            lambda m: (lambda: 0.5 * F.mse_loss(m(cx_tr), cy_oh10)),
        ),
    ]

    opts = ["signgd_unscaled", "rmsprop", "muon_unscaled"]
    lr_grids = {
        "signgd_unscaled": [3e-4, 1e-3, 3e-3, 1e-2],
        "rmsprop": [3e-4, 1e-3, 3e-3, 1e-2],
        "muon_unscaled": [1e-3, 4e-3, 1.5e-2, 4e-2],
    }
    seeds = [0, 1, 2]
    res: Dict[str, Any] = {}

    for aname, make_fn, loss_builder in stress_archs:
        res[aname] = {}
        print(f"  [Boundary Stress Test] {aname}")
        for opt_name in opts:
            # Quick pilot bracket on seed 0 targeting EoS
            best_lr = lr_grids[opt_name][1]
            best_sc = -1e9
            for cand_lr in lr_grids[opt_name]:
                m_p = make_fn(0)
                ps_p = [p for p in m_p.parameters() if p.requires_grad]
                lf_p = loss_builder(m_p)
                op_p = PreconditionedOptimizer(ps_p, OptimizerConfig(name=opt_name, lr=cand_lr, beta1=0.0, beta2=0.99))
                l0 = float(lf_p().item())
                div = False
                es_v = 0.0
                for st in range(50):
                    loss = lf_p()
                    lv = float(loss.item())
                    if not math.isfinite(lv) or lv > l0 * 10.0 + 20.0:
                        div = True
                        break
                    gs = list(torch.autograd.grad(loss, ps_p, create_graph=False))
                    ul = op_p.prepare_update(gs)
                    if st == 49:
                        hvp_op = HVPOperator(lf_p, ps_p)
                        try:
                            hu = hvp_op.hvp_list(ul)
                        finally:
                            hvp_op.close()
                        se = compute_effective_sharpness(gs, ul, hu)["s_eff"]
                        es_v = cand_lr * se if math.isfinite(se) else 0.0
                    op_p.apply_update(ul)
                if not div:
                    sc = (2.0 if 1.2 <= es_v <= 2.5 else 0.0) - abs(es_v - 2.0)
                    if sc > best_sc:
                        best_sc = sc
                        best_lr = cand_lr

            seed_recs = []
            for seed in seeds:
                model = make_fn(seed)
                params = [p for p in model.parameters() if p.requires_grad]
                dim = sum(p.numel() for p in params)
                lf = loss_builder(model)
                opt = PreconditionedOptimizer(params, OptimizerConfig(name=opt_name, lr=best_lr, beta1=0.0, beta2=0.99))
                for st in range(180):
                    loss = lf()
                    if not math.isfinite(float(loss.item())) or float(loss.item()) > 1e4:
                        break
                    gs = list(torch.autograd.grad(loss, params, create_graph=False))
                    ul = opt.prepare_update(gs)
                    if st == 179:
                        hvp_op = HVPOperator(lf, params)
                        try:
                            ev, _ = lanczos_top_k(hvp_op.hvp_flat, dim=dim, k=10, num_iters=28, device=device, seed=seed)
                            lam1 = float(ev[0].item())
                            lam10 = float(ev[min(9, len(ev) - 1)].item())
                            tr_h = hutchinson_trace(hvp_op.hvp_flat, dim=dim, device=device, num_probes=14, seed=seed + 5)
                            eff_rk = tr_h / max(abs(lam1), 1e-9)
                            s_inf = solve_linf_sharpness_hvp(hvp_op.hvp_flat, dim=dim, device=device, restarts=12, max_iters=12, seed=seed)
                            s_op = solve_spectral_sharpness_hvp(hvp_op.hvp_list, params, restarts=12, max_iters=12, seed=seed)
                            t_linf = compute_tri_alignment(gs, hvp_op.hvp_list, params, "linf", s_worst=s_inf, max_loc_iters=15)
                            t_spec = compute_tri_alignment(gs, hvp_op.hvp_list, params, "spectral", s_worst=s_op, max_loc_iters=15)
                            hu = hvp_op.hvp_list(ul)
                            se = compute_effective_sharpness(gs, ul, hu)["s_eff"]
                        finally:
                            hvp_op.close()
                        seed_recs.append({
                            "seed": seed,
                            "eta_seff": _sf(best_lr * se),
                            "lambda_max": _sf(lam1),
                            "spike_ratio": _sf(lam1 / max(abs(lam10), 1e-9)),
                            "eff_rank": _sf(eff_rk),
                            "linf_rho_loc": _sf(t_linf["rho_loc"]),
                            "linf_rho_basin": _sf(t_linf["rho_basin"]),
                            "linf_rho_align": _sf(t_linf["rho_align"]),
                            "spec_rho_loc": _sf(t_spec["rho_loc"]),
                            "spec_rho_basin": _sf(t_spec["rho_basin"]),
                            "spec_rho_align": _sf(t_spec["rho_align"]),
                        })
                    opt.apply_update(ul)
                torch.cuda.empty_cache()

            agg = {"lr": best_lr, "seeds": seed_recs}
            for k in ("eta_seff", "spike_ratio", "eff_rank", "linf_rho_loc", "linf_rho_basin", "linf_rho_align", "spec_rho_loc", "spec_rho_basin", "spec_rho_align"):
                m_v, s_v = _ms([x[k] for x in seed_recs])
                agg[f"{k}_mean"] = m_v
                agg[f"{k}_std"] = s_v
            res[aname][opt_name] = agg
            print(
                f"    {opt_name:15s} lr={best_lr:.1e} | eff_rk={agg['eff_rank_mean']:.1f} | "
                f"linf(loc={agg['linf_rho_loc_mean']:.2f}, basin={agg['linf_rho_basin_mean']:.3f}) | "
                f"spec(loc={agg['spec_rho_loc_mean']:.2f}, basin={agg['spec_rho_basin_mean']:.3f})"
            )

    print(f"Part 2C completed in {time.time() - t0:.1f}s")
    return res


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.25, linewidth=0.7)


OPT_META = {
    "gd": ("GD", "#64748b"),
    "rmsprop": ("RMSProp", "#ea580c"),
    "muon_unscaled": ("Muon", "#0d9488"),
    "hyperball_muon": ("Hyperball", "#65a30d"),
    "soap": ("SOAP", "#2563eb"),
}


def plot_fig1_did_interactions(part_2a: Dict[str, Any], out_path: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.6), dpi=180)
    opts = ["gd", "rmsprop", "muon_unscaled", "hyperball_muon", "soap"]
    non_gd = ["rmsprop", "muon_unscaled", "hyperball_muon", "soap"]

    # Row 0: ICL Transformer (MSE)
    icl_raw = part_2a["icl"]["raw"]
    icl_archs = list(icl_raw.keys())
    short_a = ["Pre-LN\nBundled", "Pre-LN\nSplit QKV", "Post-LN\n+Res", "No-LN\n+Res", "Pre-LN\nNo-Res"]
    x = np.arange(len(icl_archs))
    w = 0.16

    # Top-Left: Best-LR Envelope Test MSE
    ax = axes[0, 0]
    _style_ax(ax)
    for i, o in enumerate(opts):
        lab, col = OPT_META[o]
        ms = [icl_raw[a][o]["best_mean"] or np.nan for a in icl_archs]
        ss = [icl_raw[a][o]["best_std"] or 0.0 for a in icl_archs]
        ax.bar(x + (i - 2) * w, ms, yerr=ss, width=w, color=col, capsize=2, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(short_a, fontsize=8.2)
    ax.set_ylabel("Best-LR Test MSE (lower = better)")
    ax.set_title("A1. ICL Transformer: Best-LR Envelope (6 LRs × 3 Seeds)", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=7.3, ncol=2)

    # Top-Mid: EoS-Matched Test MSE
    ax = axes[0, 1]
    _style_ax(ax)
    for i, o in enumerate(opts):
        lab, col = OPT_META[o]
        ms = [icl_raw[a][o]["eos_mean"] or np.nan for a in icl_archs]
        ss = [icl_raw[a][o]["eos_std"] or 0.0 for a in icl_archs]
        ax.bar(x + (i - 2) * w, ms, yerr=ss, width=w, color=col, capsize=2, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(short_a, fontsize=8.2)
    ax.set_ylabel("EoS-Matched Test MSE")
    ax.set_title("A2. ICL Transformer: EoS-Matched ($\\eta S_{\\mathrm{eff}}\\approx 2$)", fontsize=10.0, fontweight="bold")

    # Top-Right: DiD Interaction Delta_int (negative = Alt helps Opt MORE than GD!)
    ax = axes[0, 2]
    _style_ax(ax)
    did_icl = part_2a["icl"]["did_best"]
    pnames = list(did_icl.keys())
    px = np.arange(len(pnames))
    w2 = 0.19
    ax.axhline(0.0, color="#0f172a", ls="--", lw=1.2)
    for i, o in enumerate(non_gd):
        lab, col = OPT_META[o]
        ms = [did_icl[p][o]["did_mean"] or 0.0 for p in pnames]
        ss = [did_icl[p][o]["did_std"] or 0.0 for p in pnames]
        ax.bar(px + (i - 1.5) * w2, ms, yerr=ss, width=w2, color=col, capsize=2.5, label=lab)
    ax.set_xticks(px)
    ax.set_xticklabels(["Split QKV\nvs Bundled", "Post-LN\nvs Pre-LN", "No-LN\nvs Pre-LN", "No-Res\nvs Res"], fontsize=8.2)
    ax.set_ylabel(r"DiD $\Delta_{\mathrm{int}}$ MSE (< 0 favors Opt over GD)")
    ax.set_title("A3. ICL Difference-in-Differences Interaction", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=7.3)

    # Row 1: CIFAR-10 MLP (MSE Best-LR + CE Peak Val Acc + DiD)
    cm_raw = part_2a["cifar_mse"]["raw"]
    cc_raw = part_2a["cifar_ce"]["raw"]
    c_archs = list(cm_raw.keys())
    cx = np.arange(len(c_archs))

    ax = axes[1, 0]
    _style_ax(ax)
    for i, o in enumerate(opts):
        lab, col = OPT_META[o]
        ms = [cm_raw[a][o]["best_mean"] or np.nan for a in c_archs]
        ss = [cm_raw[a][o]["best_std"] or 0.0 for a in c_archs]
        ax.bar(cx + (i - 2) * w, ms, yerr=ss, width=w, color=col, capsize=2, label=lab)
    ax.set_xticks(cx)
    ax.set_xticklabels(["Pre-LN\n+Res", "Post-LN\n+Res", "No-LN\n+Res", "Pre-LN\nNo-Res"], fontsize=8.5)
    ax.set_ylabel("Best-LR Test MSE (Centered 1-Hot)")
    ax.set_title("B1. CIFAR-10 MLP (MSE): Unconfounded Envelope", fontsize=10.0, fontweight="bold")

    ax = axes[1, 1]
    _style_ax(ax)
    for i, o in enumerate(opts):
        lab, col = OPT_META[o]
        ms = [100.0 * (cc_raw[a][o]["best_mean"] or 0.0) for a in c_archs]
        ss = [100.0 * (cc_raw[a][o]["best_std"] or 0.0) for a in c_archs]
        ax.bar(cx + (i - 2) * w, ms, yerr=ss, width=w, color=col, capsize=2, label=lab)
    ax.set_xticks(cx)
    ax.set_xticklabels(["Pre-LN\n+Res", "Post-LN\n+Res", "No-LN\n+Res", "Pre-LN\nNo-Res"], fontsize=8.5)
    ax.set_ylabel("Peak Validation Accuracy Along Trajectory (%)")
    ax.set_title("B2. CIFAR-10 MLP (CE): Peak Val Acc (No Overfit Confound)", fontsize=10.0, fontweight="bold")

    ax = axes[1, 2]
    _style_ax(ax)
    did_ce = part_2a["cifar_ce"]["did_best"]
    cpnames = list(did_ce.keys())
    cpx = np.arange(len(cpnames))
    ax.axhline(0.0, color="#0f172a", ls="--", lw=1.2)
    for i, o in enumerate(non_gd):
        lab, col = OPT_META[o]
        ms = [100.0 * (did_ce[p][o]["did_mean"] or 0.0) for p in cpnames]
        ss = [100.0 * (did_ce[p][o]["did_std"] or 0.0) for p in cpnames]
        ax.bar(cpx + (i - 1.5) * w2, ms, yerr=ss, width=w2, color=col, capsize=2.5, label=lab)
    ax.set_xticks(cpx)
    ax.set_xticklabels(["Post-LN\nvs Pre-LN", "No-LN\nvs Pre-LN", "No-Res\nvs Res"], fontsize=8.5)
    ax.set_ylabel(r"DiD $\Delta_{\mathrm{int}}$ Val Acc (% pts, > 0 favors Opt)")
    ax.set_title("B3. CIFAR-10 Difference-in-Differences Interaction", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=7.3)

    fig.suptitle("Follow-Up 2A — Unconfounded Full LR-Envelope Architecture × Optimizer Interactions (6 LRs × 3 Seeds)", fontsize=12.8, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_depth_scaling(part_2b: Dict[str, Any], out_path: str) -> None:
    depths = part_2b["depths"]
    opts = part_2b["optimizers"]
    by_d = part_2b["by_depth"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)
    for ax in axes:
        _style_ax(ax)

    # Panel A: No-LN minus Pre-LN Test MSE vs Depth (negative = No-LN wins, positive = Pre-LN wins!)
    ax = axes[0]
    ax.axhline(0.0, color="#0f172a", ls="--", lw=1.2)
    for o in opts:
        lab, col = OPT_META[o]
        diffs, sds = [], []
        for d in depths:
            dk = str(d)
            p_s = by_d[dk]["pre"][o]["per_seed"]
            n_s = by_d[dk]["none"][o]["per_seed"]
            ds_arr = [n["best_val"] - p["best_val"] for p, n in zip(p_s, n_s) if p["best_val"] is not None and n["best_val"] is not None]
            m, s = _ms(ds_arr)
            diffs.append(m if m is not None else np.nan)
            sds.append(s if s is not None else 0.0)
        ax.errorbar(depths, diffs, yerr=sds, marker="o", color=col, lw=2.2, capsize=3.5, label=lab)
    ax.set_xticks(depths)
    ax.set_xlabel("Transformer Depth (Layers)")
    ax.set_ylabel(r"$\mathrm{MSE}(\mathrm{No\text{-}LN}) - \mathrm{MSE}(\mathrm{Pre\text{-}LN})$")
    ax.set_title("A. Does No-LN Advantage Reverse with Depth?\n(> 0 means Pre-LN Wins)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.2)

    # Panel B: Preconditioned Conditioning kappa_10 vs Depth (Pre-LN solid, No-LN dashed)
    ax = axes[1]
    for o in opts:
        lab, col = OPT_META[o]
        k_pre = [by_d[str(d)]["pre"][o]["geom"]["kappa_10"] or np.nan for d in depths]
        k_non = [by_d[str(d)]["none"][o]["geom"]["kappa_10"] or np.nan for d in depths]
        ax.plot(depths, k_pre, "o-", color=col, lw=2.1, label=f"{lab} (Pre-LN)")
        ax.plot(depths, k_non, "s--", color=col, lw=1.7, alpha=0.75, label=f"{lab} (No-LN)")
    ax.set_yscale("log")
    ax.set_xticks(depths)
    ax.set_xlabel("Transformer Depth (Layers)")
    ax.set_ylabel(r"Preconditioned $\kappa_{10}(\tilde{H})$ (log)")
    ax.set_title("B. Conditioning vs. Depth (Pre-LN vs. No-LN)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=6.8, ncol=2)

    # Panel C: Spectral Alignment & Basin Ratio vs Depth (Muon & SOAP)
    ax = axes[2]
    for o, mk in [("muon_unscaled", "o"), ("soap", "s")]:
        lab, col = OPT_META[o]
        ra_pre = [by_d[str(d)]["pre"][o]["geom"]["spec_rho_align"] or np.nan for d in depths]
        ra_non = [by_d[str(d)]["none"][o]["geom"]["spec_rho_align"] or np.nan for d in depths]
        rb_non = [by_d[str(d)]["none"][o]["geom"]["spec_rho_basin"] or np.nan for d in depths]
        ax.plot(depths, ra_pre, marker=mk, ls="-", color=col, lw=2.1, label=rf"{lab} Pre-LN $\rho_{{\mathrm{{align}}}}$")
        ax.plot(depths, ra_non, marker=mk, ls="--", color=col, lw=1.9, label=rf"{lab} No-LN $\rho_{{\mathrm{{align}}}}$")
        ax.plot(depths, rb_non, marker="^", ls=":", color=col, lw=1.6, alpha=0.8, label=rf"{lab} No-LN $\rho_{{\mathrm{{basin}}}}$")
    ax.set_xticks(depths)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Transformer Depth (Layers)")
    ax.set_ylabel("Spectral Alignment Ratio")
    ax.set_title("C. Spectral Geometry Across Depth", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.2, loc="lower left")

    fig.suptitle("Follow-Up 2B — LayerNorm × Optimizer Depth Scaling (ICL Transformer, Depths 2, 6, 10)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_frustration_boundary(part_2c: Dict[str, Any], out_path: str) -> None:
    archs = list(part_2c.keys())
    short_a = ["ConvNet\n(C=10 Shared)", "Wide Head\n(C=64 Rand)", "Wide Head\n(C=128 Rand)", "Unshared ±1\nMixing MLP", "Depth-8\nChaotic MLP"]
    x = np.arange(len(archs))

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 4.9), dpi=180)
    for ax in axes:
        _style_ax(ax)

    # Panel A: Basin Ratio rho_basin & Local Alignment rho_loc across stress-tested architectures
    ax = axes[0]
    w = 0.20
    sg_bas = [part_2c[a]["signgd_unscaled"]["linf_rho_basin_mean"] or 0.0 for a in archs]
    sg_bsd = [part_2c[a]["signgd_unscaled"]["linf_rho_basin_std"] or 0.0 for a in archs]
    rm_bas = [part_2c[a]["rmsprop"]["linf_rho_basin_mean"] or 0.0 for a in archs]
    rm_bsd = [part_2c[a]["rmsprop"]["linf_rho_basin_std"] or 0.0 for a in archs]
    mu_bas = [part_2c[a]["muon_unscaled"]["spec_rho_basin_mean"] or 0.0 for a in archs]
    mu_bsd = [part_2c[a]["muon_unscaled"]["spec_rho_basin_std"] or 0.0 for a in archs]
    sg_loc = [part_2c[a]["signgd_unscaled"]["linf_rho_loc_mean"] or 0.0 for a in archs]

    ax.bar(x - 1.5 * w, sg_loc, width=w, color="#f97316", alpha=0.55, label=r"SignGD $\rho_{\mathrm{loc}}$ ($\ell_\infty$)")
    ax.bar(x - 0.5 * w, sg_bas, yerr=sg_bsd, width=w, color="#dc2626", capsize=2.5, label=r"SignGD $\rho_{\mathrm{basin}}$ ($\ell_\infty$)")
    ax.bar(x + 0.5 * w, rm_bas, yerr=rm_bsd, width=w, color="#2563eb", capsize=2.5, label=r"RMSProp $\rho_{\mathrm{basin}}$ ($\ell_\infty$)")
    ax.bar(x + 1.5 * w, mu_bas, yerr=mu_bsd, width=w, color="#0d9488", capsize=2.5, label=r"Muon $\rho_{\mathrm{basin}}$ (spectral)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_a, fontsize=8.4)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Alignment / Frustration Ratio (3 seeds)")
    ax.set_title("A. Architectural Stress Tests: What Breaks $\\rho_{\\mathrm{basin}} \\approx 1$?", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower left", ncol=2)

    # Panel B: Effective Rank Tr(H)/lambda_1 vs rho_basin scatter
    ax = axes[1]
    markers = ["o", "s", "^", "D", "P"]
    for idx_a, a in enumerate(archs):
        for o, col in [("signgd_unscaled", "#dc2626"), ("rmsprop", "#2563eb"), ("muon_unscaled", "#0d9488")]:
            rk = part_2c[a][o]["eff_rank_mean"]
            rb = part_2c[a][o]["spec_rho_basin_mean" if o == "muon_unscaled" else "linf_rho_basin_mean"]
            if rk is not None and rb is not None:
                ax.scatter(rk, rb, color=col, marker=markers[idx_a], s=78, edgecolor="white", linewidth=0.7, zorder=4)
    # Legend proxies
    for o, col, lab in [("signgd_unscaled", "#dc2626", "SignGD ($\\ell_\\infty$)"), ("rmsprop", "#2563eb", "RMSProp ($\\ell_\\infty$)"), ("muon_unscaled", "#0d9488", "Muon (spectral)")]:
        ax.scatter([], [], color=col, s=60, label=lab)
    for idx_a, slab in enumerate(["ConvNet C=10", "Wide C=64", "Wide C=128", "Unshared ±1", "Depth-8 Chaotic"]):
        ax.scatter([], [], color="#334155", marker=markers[idx_a], s=55, label=slab)
    ax.set_xscale("log")
    ax.set_ylim(0.4, 1.05)
    ax.set_xlabel(r"Hessian Effective Rank $\mathrm{Tr}(H) / \lambda_{\max}(H)$ (log)")
    ax.set_ylabel(r"Basin-to-Global Ratio $\rho_{\mathrm{basin}}$")
    ax.set_title("B. Effective Rank vs. Frustration Across Architectures", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.2, loc="lower left", ncol=2)

    fig.suptitle("Follow-Up 2C — Where Do Neural Architectures Cross Into Max-Cut Frustration?", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Follow-Up 2 running on device={device} (TF32={torch.backends.cuda.matmul.allow_tf32})")

    fig_dir = os.path.join(ROOT, "reports", "figures", "fu2")
    os.makedirs(fig_dir, exist_ok=True)

    p2a = run_part_2a(device)
    p2b = run_part_2b_depth_scaling(device)
    p2c = run_part_2c_frustration_boundary(device)

    plot_fig1_did_interactions(p2a, os.path.join(fig_dir, "fig1_did_interactions.png"))
    plot_fig2_depth_scaling(p2b, os.path.join(fig_dir, "fig2_depth_scaling_ln.png"))
    plot_fig3_frustration_boundary(p2c, os.path.join(fig_dir, "fig3_frustration_boundary.png"))

    summary = {
        "track": "fu2_arch_interaction_and_frustration_boundary",
        "elapsed_seconds": round(time.time() - t0, 2),
        "part_2a_did": p2a,
        "part_2b_depth_scaling": p2b,
        "part_2c_frustration_boundary": p2c,
        "figures": [
            "reports/figures/fu2/fig1_did_interactions.png",
            "reports/figures/fu2/fig2_depth_scaling_ln.png",
            "reports/figures/fu2/fig3_frustration_boundary.png",
        ],
    }
    out_json = os.path.join(ROOT, "reports", "fu2_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_json} and 3 figures in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
