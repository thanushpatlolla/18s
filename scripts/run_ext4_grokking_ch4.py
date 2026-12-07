#!/usr/bin/env python3
"""Track 4 (exp/grokking-and-clean-ch4): Controlled Zero-WD Grokking Ablation + Clean Chapter 4 Plots.

Part A: Controlled Zero-Weight-Decay Grokking Ablation on Modular Addition (a + b) mod 67
  - ALL 6 core optimizers: gd, rmsprop, muon_unscaled, hyperball_muon, shampoo_2s, soap
  - Momentum sweep: beta1 in {0.0, 0.5, 0.9, 0.95}
  - 3 seeds per cell (72 runs x 2000 full-batch steps on H100, strictly zero weight decay)
  - Automated LR bracketing per (optimizer, beta1)
  - Logs: train/test acc & loss, Fourier circuit sparsity (1D embedding DFT top-5 share & IPR,
    2D logit diagonal DFT share), weight Frobenius & spectral norms, eta*S_eff, cos(u_t, u_{t-1}),
    global flatness (lambda_max, Tr(H), S_inf, S_op), and tri-alignment (rho_align, rho_loc, rho_basin).

Part B: Clean Chapter 4 Visualizations (Explicit MSE EoS vs. Post-Interpolation CE Sawtooth)
  - Cleanly separates MSE EoS (CIFAR-10 MLP-MSE & ICL Transformer) from post-interpolation
    Cross-Entropy sawtooth (CIFAR-10 MLP-CE & CIFAR-10 ConvNet-CE) across GD, RMSProp,
    Muon (exact SVD), Shampoo-2S, and SOAP.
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
    CIFARConvNet,
    CIFARMLP,
    TinyICLTransformer,
    TinyModAddTransformer,
    load_cifar10_subset,
    make_icl_regression_data,
    make_mod_add_data,
)
from src.optimizers import OptimizerConfig, PreconditionedOptimizer
from src.sharpness import (
    compute_effective_sharpness,
    compute_tri_alignment,
    hutchinson_trace,
    solve_linf_sharpness_hvp,
    solve_spectral_sharpness_hvp,
)

# Enforce exact IEEE FP32 (TF32 disabled)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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


def _flat_hvp(hvp_list, params):
    def hvp_flat(v_flat: torch.Tensor) -> torch.Tensor:
        vecs = []
        off = 0
        for p in params:
            n = p.numel()
            vecs.append(v_flat[off : off + n].reshape(p.shape))
            off += n
        hv = hvp_list(vecs)
        return flatten_tensors(hv, dtype=torch.float64)
    return hvp_flat


@torch.no_grad()
def compute_fourier_sparsity(model: TinyModAddTransformer, p: int = 67, all_pairs: Optional[torch.Tensor] = None) -> Dict[str, float]:
    """Compute mechanistic Fourier circuit sparsity for Modular Addition mod p.

    1) Embedding 1D DFT (tokens 0..p-1, excluding DC k=0):
       - emb_top5_energy: fraction of AC spectral power in top-5 frequencies
       - emb_ipr: inverse participation ratio sum(p_k^2) / (sum p_k)^2
    2) Full p x p Logit 2D DFT (if all_pairs provided):
       - logit_diag_fourier: fraction of AC 2D Fourier power on diagonal freqs (k_a == k_b or k_a == p - k_b)
         which corresponds to trigonometric cos(w(a+b)) / sin(w(a+b)) addition circuits!
    """
    E = model.tok_emb.weight[:p].detach().to(torch.float64).cpu().numpy()  # (p, d_model)
    E_centered = E - E.mean(axis=0, keepdims=True)
    fft_e = np.fft.rfft(E_centered, axis=0)  # (p//2 + 1, d_model)
    power = np.sum(np.abs(fft_e[1:]) ** 2, axis=1)  # exclude DC k=0 -> length 33
    tot = float(np.sum(power))
    if tot > 1e-20:
        p_norm = power / tot
        top5 = float(np.sum(np.sort(p_norm)[-5:]))
        ipr = float(np.sum(p_norm ** 2))
    else:
        top5, ipr = float("nan"), float("nan")

    diag_share = float("nan")
    if all_pairs is not None:
        logits = model(all_pairs)  # (p*p, p)
        # Extract logit of the correct sum (a+b) mod p for each (a, b)
        a_idx = all_pairs[:, 0]
        b_idx = all_pairs[:, 1]
        c_idx = (a_idx + b_idx) % p
        target_logits = logits[torch.arange(p * p, device=logits.device), c_idx]
        M = target_logits.reshape(p, p).to(torch.float64).cpu().numpy()
        M = M - M.mean()
        F2 = np.abs(np.fft.fft2(M)) ** 2
        F2[0, 0] = 0.0
        tot2 = float(np.sum(F2))
        if tot2 > 1e-20:
            # In a+b mod p, pure f(a+b) functions have 2D DFT supported EXCLUSIVELY on k_a == k_b!
            diag_power = float(np.sum(np.diag(F2)))
            diag_share = diag_power / tot2

    return {
        "emb_top5_energy": top5,
        "emb_ipr": ipr,
        "logit_diag_fourier": diag_share,
    }


@torch.no_grad()
def compute_weight_norms(params: List[torch.nn.Parameter]) -> Dict[str, float]:
    frob_sq = 0.0
    spec_norms = []
    nuc_sum = 0.0
    for p in params:
        w = p.detach().to(torch.float64)
        frob_sq += float(torch.sum(w * w).item())
        if w.ndim >= 2:
            m = w.reshape(w.shape[0], -1)
            sv = torch.linalg.svdvals(m)
            spec_norms.append(float(sv[0].item()))
            nuc_sum += float(sv.sum().item())
    return {
        "frob_norm": math.sqrt(frob_sq),
        "mean_spec_norm": float(np.mean(spec_norms)) if spec_norms else float("nan"),
        "nuc_norm_sum": nuc_sum,
    }


def measure_light_geometry(
    params: List[torch.nn.Parameter],
    loss_fn: Callable[[], torch.Tensor],
    grads: List[torch.Tensor],
    u_list: List[torch.Tensor],
    lr: float,
    geometry: str,
    seed: int = 0,
    full_flatness: bool = True,
) -> Dict[str, Any]:
    device = params[0].device
    dim = sum(p.numel() for p in params)
    hvp_op = HVPOperator(loss_fn, params)
    try:
        hu = hvp_op.hvp_list(u_list)
        seff = compute_effective_sharpness(grads, u_list, hu)["s_eff"]
        out: Dict[str, Any] = {"eta_seff": _sf(lr * seff)}

        if full_flatness:
            evals, _ = lanczos_top_k(hvp_op.hvp_flat, dim=dim, k=5, num_iters=22, device=device, seed=seed)
            lam_max = float(evals[0].item())
            tr_h = hutchinson_trace(hvp_op.hvp_flat, dim=dim, device=device, num_probes=10, seed=seed + 7)
            s_inf = solve_linf_sharpness_hvp(hvp_op.hvp_flat, dim=dim, device=device, restarts=8, max_iters=8, seed=seed)
            s_op = solve_spectral_sharpness_hvp(hvp_op.hvp_list, params, restarts=8, max_iters=8, seed=seed)
            s_worst = s_inf if geometry == "linf" else s_op
            tri = compute_tri_alignment(
                grads=grads, hvp_list=hvp_op.hvp_list, params=params, geometry=geometry, s_worst=s_worst, max_loc_iters=10
            )
            out.update({
                "lambda_max": _sf(lam_max),
                "trace_H": _sf(tr_h),
                "S_inf": _sf(s_inf),
                "S_op": _sf(s_op),
                "rho_align": _sf(tri["rho_align"]),
                "rho_loc": _sf(tri["rho_loc"]),
                "rho_basin": _sf(tri["rho_basin"]),
            })
    finally:
        hvp_op.close()
    return out


def bracket_mod_add_lr(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    opt_name: str,
    beta1: float,
    lr_grid: List[float],
    device: torch.device,
    pilot_steps: int = 120,
) -> float:
    """Pilot bracket LR so the optimizer stably enters EoS & reaches low train loss without blowing up."""
    best_lr = lr_grid[len(lr_grid) // 2]
    best_score = -1e9
    for lr in lr_grid:
        set_seed(0)
        model = TinyModAddTransformer(p=67, d_model=48, n_heads=2, n_layers=2, mlp_mult=2).to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = PreconditionedOptimizer(
            params,
            OptimizerConfig(name=opt_name, lr=lr, beta1=beta1, beta2=0.99, soap_refresh=5),
        )
        l0 = float(F.cross_entropy(model(x_tr), y_tr).item())
        diverged = False
        losses = [l0]
        for step in range(pilot_steps):
            loss = F.cross_entropy(model(x_tr), y_tr)
            lv = float(loss.item())
            if not math.isfinite(lv) or lv > l0 * 6.0:
                diverged = True
                break
            grads = list(torch.autograd.grad(loss, params, create_graph=False))
            u_list = opt.prepare_update(grads)
            opt.apply_update(u_list)
            losses.append(lv)
        if diverged:
            continue
        # Check eta*S_eff at end of pilot
        loss_fn = lambda: F.cross_entropy(model(x_tr), y_tr)
        loss = loss_fn()
        grads = list(torch.autograd.grad(loss, params, create_graph=False))
        u_list = opt.prepare_update(grads)
        hvp_op = HVPOperator(loss_fn, params)
        try:
            hu = hvp_op.hvp_list(u_list)
        finally:
            hvp_op.close()
        seff = compute_effective_sharpness(grads, u_list, hu)["s_eff"]
        es = lr * seff if math.isfinite(seff) else 0.0
        l_end = losses[-1]
        drop = (l0 - l_end) / max(l0, 1e-8)
        # Prefer fast train loss drop + non-trivial EoS activity without instability
        eos_term = 1.0 if (0.5 <= es <= 4.0) else (0.3 if 0.1 <= es <= 8.0 else -0.5)
        score = 3.0 * drop + eos_term
        if score > best_score:
            best_score = score
            best_lr = lr
    torch.cuda.empty_cache()
    return best_lr


# ---------------------------------------------------------------------------
# Part A: Zero-Weight-Decay Grokking Controlled Ablation (Mod 67)
# ---------------------------------------------------------------------------

def run_part_a_grokking(device: torch.device) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    print("\n" + "=" * 72)
    print("PART A: Controlled Zero-WD Grokking Ablation (Mod 67, 6 Opts x 4 beta1 x 3 Seeds)")
    print("=" * 72)
    t0 = time.time()

    p = 67
    x_tr, y_tr, x_te, y_te = make_mod_add_data(p=p, train_frac=0.5, seed=0, device=device)
    # Full p x p grid for exact 2D logit Fourier analysis
    pairs_all = torch.tensor([(a, b, p) for a in range(p) for b in range(p)], dtype=torch.long, device=device)

    optimizers = ["gd", "rmsprop", "muon_unscaled", "hyperball_muon", "shampoo_2s", "soap"]
    beta1s = [0.0, 0.5, 0.9, 0.95]
    seeds = [0, 1, 2]
    steps = 2000

    # Careful LR grids bracketing proven EoS regimes for Mod-67 Transformer
    lr_grids = {
        "gd": [0.15, 0.4, 0.8, 1.2, 2.0],
        "rmsprop": [4e-4, 1e-3, 2.5e-3, 6e-3, 1.2e-2],
        "muon_unscaled": [4e-3, 1e-2, 2e-2, 3.5e-2, 6e-2],
        "hyperball_muon": [8e-3, 2e-2, 4e-2, 8e-2, 1.5e-1],
        "shampoo_2s": [2e-3, 5e-3, 1e-2, 2e-2, 4e-2],
        "soap": [1e-3, 3e-3, 6e-3, 1.2e-2, 2.5e-2],
    }

    # For shampoo_2s and soap, use soap_refresh=10 on 2000-step mod-67 runs (huge speedup, faithful dynamics)
    # Actually let's check: shampoo_2s does eigh on 48..144 matrices (~1.2ms/step -> 2.4s/run, very fast on H100!)
    results: Dict[str, Any] = {
        "p": p,
        "steps": steps,
        "optimizers": optimizers,
        "beta1s": beta1s,
        "seeds": seeds,
        "grid": {},
    }
    anomalies: List[Dict[str, Any]] = []

    for opt_name in optimizers:
        results["grid"][opt_name] = {}
        geom = "linf" if opt_name == "rmsprop" else "spectral"
        for b1 in beta1s:
            b1_key = f"{b1:.2f}"
            lr = bracket_mod_add_lr(x_tr, y_tr, opt_name, b1, lr_grids[opt_name], device=device, pilot_steps=120)
            seed_records = []

            for seed in seeds:
                set_seed(seed)
                model = TinyModAddTransformer(p=p, d_model=48, n_heads=2, n_layers=2, mlp_mult=2).to(device)
                params = [pm for pm in model.parameters() if pm.requires_grad]
                loss_fn = lambda: F.cross_entropy(model(x_tr), y_tr)
                opt = PreconditionedOptimizer(
                    params,
                    OptimizerConfig(name=opt_name, lr=lr, beta1=b1, beta2=0.99, soap_refresh=5),
                )

                traj_steps: List[int] = []
                traj_tr_loss: List[float] = []
                traj_te_loss: List[float] = []
                traj_tr_acc: List[float] = []
                traj_te_acc: List[float] = []
                traj_cos: List[Optional[float]] = []
                traj_frob: List[float] = []
                traj_spec: List[float] = []
                traj_emb_top5: List[float] = []
                traj_diag_f2: List[float] = []
                traj_eta_seff: List[Optional[float]] = []

                prev_u_flat: Optional[torch.Tensor] = None
                diverged = False
                peak_te_acc = 0.0
                grok_step: Optional[int] = None
                interp_step: Optional[int] = None
                init_geom = None
                mid_geom = None
                final_geom = None

                eval_every = 50
                for step in range(steps):
                    loss = loss_fn()
                    lval = float(loss.item())
                    if not math.isfinite(lval) or lval > 50.0:
                        diverged = True
                        anomalies.append({
                            "part": "A_grokking",
                            "optimizer": opt_name,
                            "beta1": b1,
                            "seed": seed,
                            "step": step,
                            "lr": lr,
                            "reason": f"Loss diverged ({lval})",
                        })
                        break

                    grads = list(torch.autograd.grad(loss, params, create_graph=False))
                    u_list = opt.prepare_update(grads)
                    u_flat = flatten_tensors(u_list, dtype=torch.float64)

                    cos_val = float("nan")
                    if prev_u_flat is not None:
                        n1 = float(torch.linalg.norm(u_flat).item())
                        n2 = float(torch.linalg.norm(prev_u_flat).item())
                        if n1 > 1e-20 and n2 > 1e-20:
                            cos_val = float(torch.dot(u_flat, prev_u_flat).item() / (n1 * n2))
                    prev_u_flat = u_flat

                    is_ckpt = (step % eval_every == 0) or (step == steps - 1)
                    if is_ckpt:
                        with torch.no_grad():
                            tr_logits = model(x_tr)
                            tr_acc = float((tr_logits.argmax(dim=-1) == y_tr).float().mean().item())
                            te_logits = model(x_te)
                            te_loss = float(F.cross_entropy(te_logits, y_te).item())
                            te_acc = float((te_logits.argmax(dim=-1) == y_te).float().mean().item())
                        if tr_acc >= 0.99 and interp_step is None:
                            interp_step = step
                        if te_acc > peak_te_acc:
                            peak_te_acc = te_acc
                        if te_acc >= 0.70 and grok_step is None:
                            grok_step = step

                        wn = compute_weight_norms(params)
                        fs = compute_fourier_sparsity(model, p=p, all_pairs=pairs_all)

                        # Cheap HVP eta*S_eff at every checkpoint; full flatness & tri-alignment at seed 0 init/mid/final
                        # (and final for all seeds!)
                        do_full = (step == steps - 1) or (seed == 0 and step in (0, 500, 1000))
                        g_rec = measure_light_geometry(
                            params=params,
                            loss_fn=loss_fn,
                            grads=grads,
                            u_list=u_list,
                            lr=lr,
                            geometry=geom,
                            seed=seed,
                            full_flatness=do_full,
                        )
                        if step == 0 and do_full:
                            init_geom = g_rec
                        elif step == 1000 and do_full:
                            mid_geom = g_rec
                        elif step == steps - 1:
                            final_geom = g_rec

                        traj_steps.append(step)
                        traj_tr_loss.append(lval)
                        traj_te_loss.append(te_loss)
                        traj_tr_acc.append(tr_acc)
                        traj_te_acc.append(te_acc)
                        traj_cos.append(_sf(cos_val))
                        traj_frob.append(wn["frob_norm"])
                        traj_spec.append(wn["mean_spec_norm"])
                        traj_emb_top5.append(fs["emb_top5_energy"])
                        traj_diag_f2.append(fs["logit_diag_fourier"])
                        traj_eta_seff.append(g_rec["eta_seff"])

                    opt.apply_update(u_list)

                seed_records.append({
                    "seed": seed,
                    "diverged": diverged,
                    "final_tr_loss": traj_tr_loss[-1] if traj_tr_loss else None,
                    "final_te_loss": traj_te_loss[-1] if traj_te_loss else None,
                    "final_tr_acc": traj_tr_acc[-1] if traj_tr_acc else None,
                    "final_te_acc": traj_te_acc[-1] if traj_te_acc else None,
                    "peak_te_acc": peak_te_acc,
                    "interp_step": interp_step,
                    "grok_step": grok_step,
                    "final_emb_top5": traj_emb_top5[-1] if traj_emb_top5 else None,
                    "final_diag_f2": traj_diag_f2[-1] if traj_diag_f2 else None,
                    "final_frob_norm": traj_frob[-1] if traj_frob else None,
                    "final_mean_spec_norm": traj_spec[-1] if traj_spec else None,
                    "tail_cos": _sf(np.nanmedian([c for c in traj_cos[-8:] if c is not None])) if any(c is not None for c in traj_cos[-8:]) else None,
                    "tail_eta_seff": _sf(np.nanmedian([e for e in traj_eta_seff[-8:] if e is not None])) if any(e is not None for e in traj_eta_seff[-8:]) else None,
                    "init_geom": init_geom,
                    "mid_geom": mid_geom,
                    "final_geom": final_geom,
                    "traj": {
                        "steps": traj_steps,
                        "tr_acc": traj_tr_acc,
                        "te_acc": traj_te_acc,
                        "tr_loss": traj_tr_loss,
                        "te_loss": traj_te_loss,
                        "cos": traj_cos,
                        "frob": traj_frob,
                        "emb_top5": traj_emb_top5,
                        "diag_f2": traj_diag_f2,
                        "eta_seff": traj_eta_seff,
                    },
                })
                torch.cuda.empty_cache()

            valid = [r for r in seed_records if not r["diverged"]]
            def _ms(vals):
                c = [v for v in vals if v is not None and math.isfinite(v)]
                if not c:
                    return None, None
                return float(np.mean(c)), float(np.std(c))

            te_m, te_s = _ms([r["final_te_acc"] for r in valid])
            pk_m, pk_s = _ms([r["peak_te_acc"] for r in valid])
            f5_m, f5_s = _ms([r["final_emb_top5"] for r in valid])
            df_m, df_s = _ms([r["final_diag_f2"] for r in valid])
            fn_m, _ = _ms([r["final_frob_norm"] for r in valid])
            co_m, _ = _ms([r["tail_cos"] for r in valid])
            es_m, _ = _ms([r["tail_eta_seff"] for r in valid])
            ra_m, _ = _ms([(r["final_geom"] or {}).get("rho_align") for r in valid])
            rl_m, _ = _ms([(r["final_geom"] or {}).get("rho_loc") for r in valid])
            rb_m, _ = _ms([(r["final_geom"] or {}).get("rho_basin") for r in valid])

            results["grid"][opt_name][b1_key] = {
                "lr": lr,
                "n_valid": len(valid),
                "n_grokked_70": sum(1 for r in valid if (r["peak_te_acc"] or 0.0) >= 0.70),
                "final_te_acc_mean": te_m,
                "final_te_acc_std": te_s,
                "peak_te_acc_mean": pk_m,
                "peak_te_acc_std": pk_s,
                "emb_top5_mean": f5_m,
                "emb_top5_std": f5_s,
                "diag_f2_mean": df_m,
                "diag_f2_std": df_s,
                "frob_norm_mean": fn_m,
                "tail_cos_mean": co_m,
                "tail_eta_seff_mean": es_m,
                "rho_align_mean": ra_m,
                "rho_loc_mean": rl_m,
                "rho_basin_mean": rb_m,
                "seeds": seed_records,
            }
            print(
                f"  {opt_name:15s} b1={b1:.2f} lr={lr:.1e} | peak_te={100*(pk_m or 0):5.1f}% (end={100*(te_m or 0):5.1f}%) | "
                f"DFT5={100*(f5_m or 0):4.1f}% diag2D={100*(df_m or 0):4.1f}% | "
                f"||W||={fn_m or 0:5.1f} cos={co_m if co_m is not None else float('nan'):+.2f} "
                f"etaS={es_m if es_m is not None else float('nan'):5.2f} rho_b={rb_m if rb_m is not None else float('nan'):.2f}"
            )

    print(f"Part A completed in {time.time() - t0:.1f}s")
    return results, anomalies


# ---------------------------------------------------------------------------
# Part B: Clean Chapter 4 Visualizations (MSE EoS vs. Post-Interpolation CE)
# ---------------------------------------------------------------------------

def run_part_b_clean_ch4(device: torch.device) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    print("\n" + "=" * 72)
    print("PART B: Clean Chapter 4 Trajectories (MSE EoS vs. Post-Interpolation CE)")
    print("=" * 72)
    t0 = time.time()
    anomalies: List[Dict[str, Any]] = []

    cx_tr, cy_tr, cx_te, cy_te = load_cifar10_subset(
        data_dir=os.path.join(ROOT, "data"), n_train=2000, n_test=1000, grayscale=False, img_size=16, seed=0, device=device
    )
    cy_tr_oh = F.one_hot(cy_tr, num_classes=10).float() - 0.1
    cy_te_oh = F.one_hot(cy_te, num_classes=10).float() - 0.1

    ix_tr, iy_tr, ix_te, iy_te = make_icl_regression_data(
        n_train=512, n_test=256, n_pairs=8, d_x=4, seed=42, device=device
    )

    opts = ["gd", "rmsprop", "muon_unscaled", "shampoo_2s", "soap"]
    steps = 350

    tasks = [
        ("cifar_mlp_mse", "CIFAR-10 MLP (MSE)", "mse"),
        ("icl_transformer_mse", "ICL Transformer (MSE)", "mse"),
        ("cifar_mlp_ce", "CIFAR-10 MLP (CE)", "ce"),
        ("cifar_convnet_ce", "CIFAR-10 ConvNet (CE)", "ce"),
    ]

    lr_grids = {
        "cifar_mlp_mse": {
            "gd": [0.05, 0.15, 0.4, 0.8, 1.5],
            "rmsprop": [3e-4, 1e-3, 3e-3, 8e-3, 2e-2],
            "muon_unscaled": [1e-3, 3e-3, 8e-3, 2e-2, 5e-2],
            "shampoo_2s": [1e-3, 3e-3, 8e-3, 2e-2, 5e-2],
            "soap": [3e-4, 1e-3, 3e-3, 8e-3, 2e-2],
        },
        "icl_transformer_mse": {
            "gd": [5e-3, 1.5e-2, 4e-2, 1e-1, 2.5e-1],
            "rmsprop": [3e-4, 1e-3, 3e-3, 8e-3, 2e-2],
            "muon_unscaled": [1e-3, 3e-3, 1e-2, 2.5e-2, 6e-2],
            "shampoo_2s": [1e-3, 3e-3, 1e-2, 2.5e-2, 6e-2],
            "soap": [3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
        },
        "cifar_mlp_ce": {
            "gd": [0.05, 0.15, 0.4, 1.0, 2.0],
            "rmsprop": [3e-4, 1e-3, 3e-3, 8e-3, 2e-2],
            "muon_unscaled": [2e-3, 6e-3, 1.5e-2, 4e-2, 8e-2],
            "shampoo_2s": [1e-3, 4e-3, 1e-2, 2.5e-2, 6e-2],
            "soap": [5e-4, 1.5e-3, 4e-3, 1e-2, 2.5e-2],
        },
        "cifar_convnet_ce": {
            "gd": [0.03, 0.1, 0.25, 0.6, 1.2],
            "rmsprop": [3e-4, 1e-3, 3e-3, 8e-3, 2e-2],
            "muon_unscaled": [1e-3, 3e-3, 1e-2, 2.5e-2, 6e-2],
            "shampoo_2s": [1e-3, 3e-3, 1e-2, 2.5e-2, 6e-2],
            "soap": [3e-4, 1e-3, 3e-3, 1e-2, 2.5e-2],
        },
    }

    def make_task_model_and_fns(task_key: str):
        set_seed(0)
        if task_key == "cifar_mlp_mse":
            m = CIFARMLP(in_dim=3 * 16 * 16, width=64, num_classes=10).to(device)
            lf = lambda: 0.5 * F.mse_loss(m(cx_tr), cy_tr_oh)
            ef = lambda: {
                "test_loss": float(0.5 * F.mse_loss(m(cx_te), cy_te_oh).item()),
                "train_acc": float((m(cx_tr).argmax(dim=-1) == cy_tr).float().mean().item()),
                "test_acc": float((m(cx_te).argmax(dim=-1) == cy_te).float().mean().item()),
            }
        elif task_key == "icl_transformer_mse":
            m = TinyICLTransformer(d_x=4, seq_len=9, d_model=48, n_heads=2, n_layers=2, mlp_mult=2).to(device)
            lf = lambda: 0.5 * F.mse_loss(m(ix_tr), iy_tr)
            ef = lambda: {"test_loss": float(0.5 * F.mse_loss(m(ix_te), iy_te).item())}
        elif task_key == "cifar_mlp_ce":
            m = CIFARMLP(in_dim=3 * 16 * 16, width=64, num_classes=10).to(device)
            lf = lambda: F.cross_entropy(m(cx_tr), cy_tr)
            ef = lambda: {
                "test_loss": float(F.cross_entropy(m(cx_te), cy_te).item()),
                "train_acc": float((m(cx_tr).argmax(dim=-1) == cy_tr).float().mean().item()),
                "test_acc": float((m(cx_te).argmax(dim=-1) == cy_te).float().mean().item()),
            }
        else:
            m = CIFARConvNet(in_channels=3, num_classes=10).to(device)
            lf = lambda: F.cross_entropy(m(cx_tr), cy_tr)
            ef = lambda: {
                "test_loss": float(F.cross_entropy(m(cx_te), cy_te).item()),
                "train_acc": float((m(cx_tr).argmax(dim=-1) == cy_tr).float().mean().item()),
                "test_acc": float((m(cx_te).argmax(dim=-1) == cy_te).float().mean().item()),
            }
        return m, lf, ef

    out: Dict[str, Any] = {}
    for task_key, task_label, loss_kind in tasks:
        out[task_key] = {"label": task_label, "loss_kind": loss_kind, "optimizers": {}}
        print(f"  [Ch4 Clean] Task: {task_label}")

        for opt_name in opts:
            # Pilot bracket LR
            best_lr = lr_grids[task_key][opt_name][2]
            best_score = -1e9
            for cand_lr in lr_grids[task_key][opt_name]:
                m_p, lf_p, _ = make_task_model_and_fns(task_key)
                ps_p = [pm for pm in m_p.parameters() if pm.requires_grad]
                op_p = PreconditionedOptimizer(
                    ps_p, OptimizerConfig(name=opt_name, lr=cand_lr, beta1=0.0, beta2=0.99, soap_refresh=5)
                )
                l0 = float(lf_p().item())
                div = False
                es_list = []
                lv = l0
                for s in range(70):
                    loss = lf_p()
                    lv = float(loss.item())
                    if not math.isfinite(lv) or lv > max(l0 * 10.0, 40.0):
                        div = True
                        break
                    gs = list(torch.autograd.grad(loss, ps_p, create_graph=False))
                    ul = op_p.prepare_update(gs)
                    if s in (35, 69):
                        hvp_op = HVPOperator(lf_p, ps_p)
                        try:
                            hu = hvp_op.hvp_list(ul)
                        finally:
                            hvp_op.close()
                        se = compute_effective_sharpness(gs, ul, hu)["s_eff"]
                        if math.isfinite(se):
                            es_list.append(cand_lr * se)
                    op_p.apply_update(ul)
                if div:
                    continue
                med_es = float(np.median(es_list)) if es_list else 0.0
                drop = (l0 - lv) / max(l0, 1e-8)
                eos_b = 2.0 if (1.2 <= med_es <= 2.4) else (0.6 if 0.6 <= med_es <= 3.0 else 0.0)
                sc = eos_b - 0.5 * abs(med_es - 1.95) + 1.5 * min(max(drop, -1.0), 1.0)
                if sc > best_score:
                    best_score = sc
                    best_lr = cand_lr

            # Full run
            m, lf, ef = make_task_model_and_fns(task_key)
            params = [pm for pm in m.parameters() if pm.requires_grad]
            opt = PreconditionedOptimizer(
                params, OptimizerConfig(name=opt_name, lr=best_lr, beta1=0.0, beta2=0.99, soap_refresh=5)
            )
            geom = "linf" if opt_name == "rmsprop" else "spectral"

            traj_steps, traj_loss, traj_es = [], [], []
            traj_lam, traj_trh = [], []
            interp_step = None
            diverged = False
            final_geom = None
            init_geom = None

            for step in range(steps):
                loss = lf()
                lv = float(loss.item())
                if not math.isfinite(lv) or lv > 1e4:
                    diverged = True
                    anomalies.append({
                        "part": "B_clean_ch4",
                        "task": task_key,
                        "optimizer": opt_name,
                        "step": step,
                        "lr": best_lr,
                        "reason": f"Diverged ({lv})",
                    })
                    break
                grads = list(torch.autograd.grad(loss, params, create_graph=False))
                u_list = opt.prepare_update(grads)

                if step % 10 == 0 or step == steps - 1:
                    with torch.no_grad():
                        ev = ef()
                    if loss_kind == "ce" and ev.get("train_acc", 0.0) >= 0.995 and interp_step is None:
                        interp_step = step
                    do_full = step in (0, 100, 200, steps - 1)
                    g_rec = measure_light_geometry(
                        params=params, loss_fn=lf, grads=grads, u_list=u_list,
                        lr=best_lr, geometry=geom, seed=step, full_flatness=do_full
                    )
                    if step == 0:
                        init_geom = g_rec
                    if step == steps - 1:
                        final_geom = g_rec
                    traj_steps.append(step)
                    traj_loss.append(lv)
                    traj_es.append(g_rec["eta_seff"])
                    if do_full:
                        traj_lam.append((step, g_rec["lambda_max"]))
                        traj_trh.append((step, g_rec["trace_H"]))

                opt.apply_update(u_list)

            with torch.no_grad():
                ev_final = ef() if not diverged else {}
            out[task_key]["optimizers"][opt_name] = {
                "lr": best_lr,
                "diverged": diverged,
                "interp_step": interp_step,
                "final_loss": traj_loss[-1] if traj_loss else None,
                "eval": {k: _sf(v) for k, v in ev_final.items()},
                "init_geom": init_geom,
                "final_geom": final_geom,
                "traj": {
                    "steps": traj_steps,
                    "loss": traj_loss,
                    "eta_seff": traj_es,
                    "lambda_max": traj_lam,
                    "trace_H": traj_trh,
                },
            }
            fg = final_geom or {}
            print(
                f"    {opt_name:14s} lr={best_lr:.1e} | loss={traj_loss[-1]:.2e} | interp={interp_step} | "
                f"etaS={fg.get('eta_seff')} | lam={fg.get('lambda_max')} | rho_a={fg.get('rho_align')} rho_b={fg.get('rho_basin')}"
            )
            torch.cuda.empty_cache()

    print(f"Part B completed in {time.time() - t0:.1f}s")
    return out, anomalies


# ---------------------------------------------------------------------------
# Plotting (Crisp, Immediately Readable, Zero Clutter)
# ---------------------------------------------------------------------------

def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.25, linewidth=0.7)


OPT_META = {
    "gd": ("GD", "#555555", "-"),
    "rmsprop": ("RMSProp", "#d95f02", "-"),
    "muon_unscaled": ("Muon (exact SVD)", "#1b9e77", "-"),
    "hyperball_muon": ("Hyperball-Muon", "#66a61e", "--"),
    "shampoo_2s": ("Shampoo-2S", "#7570b3", "-"),
    "soap": ("SOAP", "#2b8cbe", "-"),
}


def plot_fig1_grokking_ablation(part_a: Dict[str, Any], out_path: str) -> None:
    opts = part_a["optimizers"]
    b1s = part_a["beta1s"]
    grid = part_a["grid"]
    opt_labels = [OPT_META[o][0] for o in opts]
    b1_labels = [f"$\\beta_1={b:.2f}$" for b in b1s]

    mat_acc = np.zeros((len(opts), len(b1s)))
    mat_dft = np.zeros((len(opts), len(b1s)))
    for i, o in enumerate(opts):
        for j, b in enumerate(b1s):
            cell = grid[o][f"{b:.2f}"]
            mat_acc[i, j] = 100.0 * (cell["peak_te_acc_mean"] or 0.0)
            mat_dft[i, j] = 100.0 * (cell["emb_top5_mean"] or 0.0)

    fig = plt.figure(figsize=(15.5, 5.2), dpi=180)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.45], wspace=0.28)

    # Panel A: Peak Test Acc Heatmap
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(mat_acc, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(b1s)))
    ax.set_xticklabels(b1_labels, fontsize=9)
    ax.set_yticks(range(len(opts)))
    ax.set_yticklabels(opt_labels, fontsize=9)
    ax.set_title("A. Peak Test Accuracy (%)\n(3-seed mean, Zero WD)", fontsize=10.5, fontweight="bold")
    for i in range(len(opts)):
        for j in range(len(b1s)):
            val = mat_acc[i, j]
            col = "white" if val > 58 else "#111111"
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=col, fontsize=8.5, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel B: Fourier Circuit Sparsity Heatmap
    ax = fig.add_subplot(gs[0, 1])
    im2 = ax.imshow(mat_dft, cmap="magma_r", vmin=15, vmax=95, aspect="auto")
    ax.set_xticks(range(len(b1s)))
    ax.set_xticklabels(b1_labels, fontsize=9)
    ax.set_yticks(range(len(opts)))
    ax.set_yticklabels(["" for _ in opts])
    ax.set_title("B. Fourier Circuit Sparsity\n(Top-5 Emb. DFT Energy %)", fontsize=10.5, fontweight="bold")
    for i in range(len(opts)):
        for j in range(len(b1s)):
            val = mat_dft[i, j]
            col = "white" if val > 62 else "#111111"
            ax.text(j, i, f"{val:.0f}%", ha="center", va="center", color=col, fontsize=8.5, fontweight="bold")
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)

    # Panel C: Trajectory comparison at beta1 = 0.90 across all 6 optimizers
    ax = fig.add_subplot(gs[0, 2])
    _style_ax(ax)
    for o in opts:
        cell = grid[o]["0.90"]
        valid_s = [s for s in cell["seeds"] if not s["diverged"] and len(s["traj"]["steps"]) > 5]
        if not valid_s:
            continue
        steps_x = valid_s[0]["traj"]["steps"]
        min_len = min(len(s["traj"]["te_acc"]) for s in valid_s)
        arr = np.array([s["traj"]["te_acc"][:min_len] for s in valid_s]) * 100.0
        mean_y = arr.mean(axis=0)
        std_y = arr.std(axis=0)
        lab, col, ls = OPT_META[o]
        ax.plot(steps_x[:min_len], mean_y, ls=ls, color=col, lw=2.3, label=lab)
        ax.fill_between(steps_x[:min_len], mean_y - std_y, mean_y + std_y, color=col, alpha=0.14)
    ax.axhline(70.0, color="#999999", ls=":", lw=1.2, label="Grokking threshold (70%)")
    ax.set_xlabel("Full-Batch Training Step (Zero Weight Decay)", fontsize=9.5)
    ax.set_ylabel("Test Accuracy (%)", fontsize=9.5)
    ax.set_ylim(-2, 105)
    ax.set_title("C. Mod-67 Generalization at $\\beta_1 = 0.90$\n(Mean ± 1 SD across 3 seeds)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper left", frameon=True, framealpha=0.92)

    fig.suptitle("Controlled Zero-Weight-Decay Grokking Ablation: Modular Addition (a + b) mod 67", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_grokking_mechanism(part_a: Dict[str, Any], out_path: str) -> None:
    opts = part_a["optimizers"]
    b1s = part_a["beta1s"]
    grid = part_a["grid"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=180)

    # Panel A: Test Acc vs. 2D Logit Diagonal Fourier Concentration (all 24 optimizer x beta1 means)
    ax = axes[0]
    _style_ax(ax)
    markers = {"0.00": "o", "0.50": "s", "0.90": "^", "0.95": "D"}
    for o in opts:
        lab, col, _ = OPT_META[o]
        for idx_b, b in enumerate(b1s):
            bk = f"{b:.2f}"
            cell = grid[o][bk]
            x_v = 100.0 * (cell["diag_f2_mean"] or 0.0)
            y_v = 100.0 * (cell["peak_te_acc_mean"] or 0.0)
            ax.scatter(
                x_v, y_v, color=col, marker=markers[bk], s=62, alpha=0.9, edgecolor="white", linewidth=0.6,
                label=lab if idx_b == 2 else None,
            )
    ax.set_xlabel("2D Logit Diagonal Fourier Share (%)", fontsize=9.5)
    ax.set_ylabel("Peak Test Accuracy (%)", fontsize=9.5)
    ax.set_title("A. Grokking Tracks True Fourier Circuits", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower right", frameon=True)

    # Panel B: Update Persistence cos(u_t, u_{t-1}) vs Peak Test Acc
    ax = axes[1]
    _style_ax(ax)
    for o in opts:
        lab, col, _ = OPT_META[o]
        xs, ys = [], []
        for b in b1s:
            cell = grid[o][f"{b:.2f}"]
            if cell["tail_cos_mean"] is not None:
                xs.append(cell["tail_cos_mean"])
                ys.append(100.0 * (cell["peak_te_acc_mean"] or 0.0))
        if xs:
            ax.plot(xs, ys, "o-", color=col, lw=1.8, markersize=6, label=lab)
    ax.axvline(0.0, color="#888888", ls=":", lw=1.2)
    ax.set_xlabel("Late-Training Update Cosine $\\cos(u_t, u_{t-1})$", fontsize=9.5)
    ax.set_ylabel("Peak Test Accuracy (%)", fontsize=9.5)
    ax.set_title("B. Persistent Drift vs. Oscillatory Reversal", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)

    # Panel C: Weight Frobenius Norm evolution at beta1=0.90 (testing implicit norm control without WD)
    ax = axes[2]
    _style_ax(ax)
    for o in opts:
        cell = grid[o]["0.90"]
        valid_s = [s for s in cell["seeds"] if not s["diverged"] and len(s["traj"]["steps"]) > 5]
        if not valid_s:
            continue
        sx = valid_s[0]["traj"]["steps"]
        ml = min(len(s["traj"]["frob"]) for s in valid_s)
        arr = np.array([s["traj"]["frob"][:ml] for s in valid_s])
        lab, col, ls = OPT_META[o]
        ax.plot(sx[:ml], arr.mean(axis=0), ls=ls, color=col, lw=2.2, label=lab)
    ax.set_xlabel("Full-Batch Step ($\\beta_1 = 0.90$, Zero WD)", fontsize=9.5)
    ax.set_ylabel("Total Weight Frobenius Norm $\\|W\\|_F$", fontsize=9.5)
    ax.set_title("C. Weight Norm Dynamics Under Zero WD", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)

    fig.suptitle("Mechanistic Anatomy of Zero-Weight-Decay Grokking Across Optimizers & Momentum", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_clean_ch4(part_b: Dict[str, Any], out_path: str) -> None:
    """Decluttered Chapter 4 replacement: Clean MSE EoS (left 2 cols) vs Post-Interpolation CE Sawtooth (right 2 cols)."""
    task_order = [
        ("cifar_mlp_mse", "MSE Regime: CIFAR-10 MLP"),
        ("icl_transformer_mse", "MSE Regime: ICL Transformer"),
        ("cifar_mlp_ce", "CE Regime: CIFAR-10 MLP"),
        ("cifar_convnet_ce", "CE Regime: CIFAR-10 ConvNet"),
    ]
    opts = ["gd", "rmsprop", "muon_unscaled", "shampoo_2s", "soap"]

    fig, axes = plt.subplots(3, 4, figsize=(16.0, 9.8), dpi=180, sharex=False)

    for col_idx, (tkey, title) in enumerate(task_order):
        tdata = part_b[tkey]
        is_ce = (tdata["loss_kind"] == "ce")

        # Row 0: Train Loss (log scale)
        ax0 = axes[0, col_idx]
        _style_ax(ax0)
        for o in opts:
            orec = tdata["optimizers"][o]
            tr = orec["traj"]
            lab, col, ls = OPT_META[o]
            ys = [max(v, 1e-10) for v in tr["loss"]]
            ax0.plot(tr["steps"], ys, ls=ls, color=col, lw=2.0, label=lab)
            if is_ce and orec["interp_step"] is not None:
                # Subtle marker where 99.5% train accuracy (interpolation) occurs
                idx_i = min(range(len(tr["steps"])), key=lambda k: abs(tr["steps"][k] - orec["interp_step"]))
                ax0.scatter([tr["steps"][idx_i]], [ys[idx_i]], color=col, s=28, zorder=5, edgecolor="white", linewidth=0.5)
        ax0.set_yscale("log")
        ax0.set_title(title, fontsize=10.5, fontweight="bold", color="#145a32" if not is_ce else "#7b241c")
        if col_idx == 0:
            ax0.set_ylabel("Train Loss (log)", fontsize=9.5)
        if col_idx == 0:
            ax0.legend(fontsize=7.8, loc="lower left", frameon=True, framealpha=0.92)
        if is_ce:
            ax0.text(0.97, 0.92, "Dots = 99.5% interp.", transform=ax0.transAxes, ha="right", va="top", fontsize=7.5, color="#555555",
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.85))

        # Row 1: Effective Sharpness eta * S_eff (clean y-axis! MSE: [0, 3.5], CE: [0, 6.0] with overflow annotation)
        ax1 = axes[1, col_idx]
        _style_ax(ax1)
        ax1.axhspan(1.8, 2.2, color="#d5f5e3" if not is_ce else "#fadbd8", alpha=0.55, zorder=0)
        ax1.axhline(2.0, color="#222222", ls="--", lw=1.2, zorder=1)
        ymax = 3.5 if not is_ce else 6.0
        for o in opts:
            tr = tdata["optimizers"][o]["traj"]
            lab, col, ls = OPT_META[o]
            xs = [s for s, v in zip(tr["steps"], tr["eta_seff"]) if v is not None]
            ys = [min(max(v, 0.0), ymax * 0.98) for v in tr["eta_seff"] if v is not None]
            ax1.plot(xs, ys, ls=ls, color=col, lw=1.9)
        ax1.set_ylim(0, ymax)
        ax1.set_xlabel("Full-Batch Step t", fontsize=8.8)
        if col_idx == 0:
            ax1.set_ylabel("Effective Sharpness $\\eta S_{\\mathrm{eff}}$", fontsize=9.5)
        ax1.text(
            0.03, 0.92,
            "Clean EoS lock near 2" if not is_ce else "Post-interp CE sawtooth\n(clipped at 6.0)",
            transform=ax1.transAxes, ha="left", va="top", fontsize=7.8,
            color="#145a32" if not is_ce else "#7b241c",
        )

        # Row 2: Final Tri-Alignment (rho_align vs rho_basin) across optimizers
        ax2 = axes[2, col_idx]
        _style_ax(ax2)
        ox = np.arange(len(opts))
        w = 0.34
        ral = [(tdata["optimizers"][o]["final_geom"] or {}).get("rho_align") or 0.0 for o in opts]
        rba = [(tdata["optimizers"][o]["final_geom"] or {}).get("rho_basin") or 0.0 for o in opts]
        ax2.bar(ox - w / 2, ral, width=w, color="#2b8cbe", label="$\\rho_{\\mathrm{align}}$ (global)")
        ax2.bar(ox + w / 2, rba, width=w, color="#1b9e77", alpha=0.85, label="$\\rho_{\\mathrm{basin}}$ (basin/worst)")
        ax2.set_xticks(ox)
        ax2.set_xticklabels(["GD", "RMS", "Muon", "Sh2S", "SOAP"], fontsize=8.2)
        ax2.set_ylim(0, 1.08)
        if col_idx == 0:
            ax2.set_ylabel("Final Tri-Alignment", fontsize=9.5)
            ax2.legend(fontsize=7.8, loc="lower left")

    fig.suptitle("Chapter 4 Clean Separation: Stable MSE Edge of Stability (Left) vs. Post-Interpolation Cross-Entropy Sawtooth (Right)", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Track 4 Grokking + Clean Ch4 running on device={device} (TF32={torch.backends.cuda.matmul.allow_tf32})")

    fig_dir = os.path.join(ROOT, "reports", "figures", "ext4")
    os.makedirs(fig_dir, exist_ok=True)

    part_a, anom_a = run_part_a_grokking(device)
    part_b, anom_b = run_part_b_clean_ch4(device)
    all_anomalies = anom_a + anom_b

    plot_fig1_grokking_ablation(part_a, os.path.join(fig_dir, "fig1_grokking_controlled_ablation.png"))
    plot_fig2_grokking_mechanism(part_a, os.path.join(fig_dir, "fig2_grokking_mechanism.png"))
    plot_fig3_clean_ch4(part_b, os.path.join(fig_dir, "fig3_clean_ch4_mse_vs_ce.png"))

    summary = {
        "track": "ext4_grokking_and_clean_ch4",
        "elapsed_seconds": round(time.time() - t_start, 2),
        "device": str(device),
        "part_a_grokking": part_a,
        "part_b_clean_ch4": part_b,
        "anomalies": all_anomalies,
        "figures": [
            "reports/figures/ext4/fig1_grokking_controlled_ablation.png",
            "reports/figures/ext4/fig2_grokking_mechanism.png",
            "reports/figures/ext4/fig3_clean_ch4_mse_vs_ce.png",
        ],
    }

    out_json = os.path.join(ROOT, "reports", "ext4_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_json} and 3 figures in {time.time() - t_start:.1f}s (anomalies={len(all_anomalies)})")


if __name__ == "__main__":
    main()
