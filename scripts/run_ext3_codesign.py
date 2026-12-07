#!/usr/bin/env python3
"""Track 3 (exp/codesign-feasibility): Architecture + Data + Optimizer Codesign.

Tests the feasibility of non-Euclidean EoS geometry across three controlled studies:
  Part A: Controlled Frustration Dial (alpha in {0.0, 0.25, 0.50, 0.75, 1.0})
          Exact float64 80-param FrustrationDialMLP interpolating from structured
          low-rank/Kronecker data to isotropic/spin-glass frustrated couplings.
          Measures SDP hardness gap, tri-alignment (rho_align, rho_loc, rho_basin),
          5-seed "many edges" spread, global flatness, and Muon/SOAP speedup over GD.
  Part B: Architecture Ablation on Fixed Data (ICL Transformer + CIFAR-10 MLP, H100)
          Ablates Pre-LN vs Post-LN vs No-LN, Residuals on/off, Bundled vs Split QKV,
          and Hyperball on/off. Measures diagonal & spectral tri-alignment,
          preconditioned conditioning kappa_10(H_tilde), global flatness, and generalization.
  Part C: Data-Structure Ablation on Fixed Architecture (CIFAR-10 ConvNet + ICL Transformer, H100)
          Compares (a) real structured labels, (b) random labels (memorization), and
          (c) isotropic Gaussian inputs — testing whether structured data creates the
          low-rank spiked Hessian making Max-Cut/spectral alignment feasible.
"""

from __future__ import annotations

import copy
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

from src.hessian import (
    HVPOperator,
    compute_exact_hessian,
    flatten_tensors,
    lanczos_top_k,
)
from src.models import (
    AblationICLTransformer,
    CIFARConvNet,
    FrustrationDialMLP,
    load_cifar10_subset,
    make_frustration_dial_problem,
    make_icl_regression_data,
)
from src.optimizers import OptimizerConfig, PreconditionedOptimizer
from src.sharpness import (
    compute_effective_sharpness,
    compute_tri_alignment,
    hutchinson_trace,
    lanczos_preconditioned_spectrum,
    solve_linf_sdp_upper_bound,
    solve_linf_sharpness_exact_matrix,
    solve_linf_sharpness_hvp,
    solve_spectral_sharpness_hvp,
    solve_spectral_sharpness_matrix,
)

# Enforce exact IEEE FP32 on H100 (no TF32 rounding)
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


def _safe_float(x: float) -> Optional[float]:
    if x is None or not math.isfinite(float(x)):
        return None
    return float(x)


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return float("nan"), float("nan")
    arr = np.array(clean, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0))


def _flat_hvp_from_list(hvp_list, params):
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


def bracket_lr_generic(
    make_model_fn: Callable[[], nn.Module],
    loss_fn_builder: Callable[[nn.Module], Callable[[], torch.Tensor]],
    opt_name: str,
    lr_grid: List[float],
    pilot_steps: int = 80,
    beta2: float = 0.99,
    soap_refresh: int = 5,
) -> Tuple[float, Dict[str, Any]]:
    """Automated pilot LR bracketing targeting the EoS window (eta * S_eff ~ 2 without divergence)."""
    best_lr = lr_grid[len(lr_grid) // 2]
    best_score = -1e9
    pilot_log = []

    for lr in lr_grid:
        model = make_model_fn()
        params = [p for p in model.parameters() if p.requires_grad]
        loss_fn = loss_fn_builder(model)
        opt = PreconditionedOptimizer(
            params,
            OptimizerConfig(name=opt_name, lr=lr, beta1=0.0, beta2=beta2, soap_refresh=soap_refresh),
        )
        with torch.no_grad():
            l0 = float(loss_fn().item())
        diverged = False
        eta_seffs = []
        losses = [l0]

        for step in range(pilot_steps):
            loss = loss_fn()
            lval = float(loss.item())
            if not math.isfinite(lval) or lval > max(l0 * 12.0, l0 + 10.0, 50.0):
                diverged = True
                break
            grads = list(torch.autograd.grad(loss, params, create_graph=False))
            u_list = opt.prepare_update(grads)
            if step in (pilot_steps // 2, pilot_steps - 1):
                hvp_op = HVPOperator(loss_fn, params)
                try:
                    hu = hvp_op.hvp_list(u_list)
                finally:
                    hvp_op.close()
                seff = compute_effective_sharpness(grads, u_list, hu)["s_eff"]
                if math.isfinite(seff):
                    eta_seffs.append(lr * seff)
            opt.apply_update(u_list)
            losses.append(lval)

        l_end = losses[-1]
        med_es = float(np.median(eta_seffs)) if eta_seffs else float("nan")
        pilot_log.append({
            "lr": lr,
            "diverged": diverged,
            "l0": l0,
            "l_end": l_end,
            "eta_seff": _safe_float(med_es),
        })
        if diverged or not math.isfinite(l_end):
            continue
        # Score: strongly prefer reaching EoS (1.3 <= eta*S_eff <= 2.4) while actually reducing loss
        loss_improve = (l0 - l_end) / max(abs(l0), 1e-8)
        if math.isfinite(med_es) and med_es > 0.0:
            eos_closeness = -abs(med_es - 1.95)
            eos_bonus = 2.0 if (1.35 <= med_es <= 2.35) else (0.7 if 0.8 <= med_es <= 2.6 else 0.0)
        else:
            eos_closeness = -3.0
            eos_bonus = 0.0
        score = eos_bonus + 0.6 * eos_closeness + 1.5 * min(max(loss_improve, -1.0), 1.0)
        if score > best_score:
            best_score = score
            best_lr = lr

    return best_lr, {"selected_lr": best_lr, "grid": pilot_log}


# ---------------------------------------------------------------------------
# Part A: Controlled Frustration Dial (Exact float64, d=80)
# ---------------------------------------------------------------------------

def run_part_a_frustration_dial() -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    print("\n" + "=" * 72)
    print("PART A: Controlled Frustration Dial (alpha in {0.0, 0.25, 0.50, 0.75, 1.0})")
    print("=" * 72)
    t0 = time.time()

    alphas = [0.0, 0.25, 0.50, 0.75, 1.0]
    optimizers = ["gd", "signgd_unscaled", "muon_unscaled", "soap"]
    seeds = [0, 1, 2, 3, 4]
    steps = 300
    d_in, d_hid, d_out = 6, 8, 4  # d_tot = 48 + 32 = 80 (exact SDP dual tractable!)
    c_sg = 1.6  # Strong enough spin-glass term at alpha=1 to dominate curvature

    lr_grids = {
        "gd": [0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5],
        "signgd_unscaled": [5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 4e-2],
        "muon_unscaled": [2e-3, 5e-3, 1e-2, 2e-2, 4e-2, 8e-2, 1.5e-1],
        "soap": [2e-3, 5e-3, 1e-2, 2e-2, 4e-2, 8e-2, 1.5e-1],
    }

    results: Dict[str, Any] = {"alphas": alphas, "optimizers": optimizers, "seeds": seeds, "by_alpha": {}}
    anomalies: List[Dict[str, Any]] = []

    for alpha in alphas:
        X, Y, H_sg = make_frustration_dial_problem(
            alpha=alpha, n_samples=128, d_in=d_in, d_hid=d_hid, d_out=d_out, seed=42
        )
        # Shift H_sg slightly positive-definite with mean-0 off-diagonal frustration intact
        H_sg = H_sg * c_sg

        def make_loss_fn(model: FrustrationDialMLP):
            def loss_fn():
                pred = model(X)
                mse = 0.5 * torch.mean((pred - Y) ** 2)
                if alpha > 0.0:
                    w = flatten_tensors([model.W1, model.W2], dtype=torch.float64)
                    sg = 0.5 * alpha * torch.dot(w, H_sg @ w)
                    return mse + sg
                return mse
            return loss_fn

        alpha_entry: Dict[str, Any] = {"bracketed_lrs": {}, "optimizers": {}}

        # Compute baseline GD reference loss drop across seeds for speedup calculation
        for opt_name in optimizers:
            lr, pilot_info = bracket_lr_generic(
                make_model_fn=lambda: FrustrationDialMLP(d_in=d_in, d_hid=d_hid, d_out=d_out, seed=0),
                loss_fn_builder=make_loss_fn,
                opt_name=opt_name,
                lr_grid=lr_grids[opt_name],
                pilot_steps=90,
                beta2=0.95,
                soap_refresh=5,
            )
            alpha_entry["bracketed_lrs"][opt_name] = lr

            seed_runs = []
            for seed in seeds:
                model = FrustrationDialMLP(d_in=d_in, d_hid=d_hid, d_out=d_out, seed=seed)
                params = [model.W1, model.W2]
                loss_fn = make_loss_fn(model)
                opt = PreconditionedOptimizer(
                    params,
                    OptimizerConfig(name=opt_name, lr=lr, beta1=0.0, beta2=0.95, soap_refresh=5),
                )
                geom = "linf" if opt_name == "signgd_unscaled" else "spectral"

                losses: List[float] = []
                eta_seffs: List[float] = []
                quads_tail: List[float] = []
                flatness_log = []
                tri_tail = []
                diverged = False

                for step in range(steps):
                    loss = loss_fn()
                    lval = float(loss.item())
                    if not math.isfinite(lval) or lval > 1e5:
                        diverged = True
                        anomalies.append({
                            "part": "A_frustration_dial",
                            "alpha": alpha,
                            "optimizer": opt_name,
                            "seed": seed,
                            "step": step,
                            "reason": f"Loss diverged ({lval})",
                        })
                        break
                    losses.append(lval)
                    grads = list(torch.autograd.grad(loss, params, create_graph=False))
                    u_list = opt.prepare_update(grads)

                    measure_now = (step in (0, 50, 150, steps - 1)) or (step >= steps - 30 and step % 10 == 0)
                    if measure_now:
                        H = compute_exact_hessian(loss_fn, params)
                        evals = torch.linalg.eigvalsh(H)
                        lam_max = float(evals[-1].item())
                        tr_h = float(evals.sum().item())

                        def hvp_list(vecs):
                            vf = flatten_tensors(vecs, dtype=torch.float64)
                            hvf = H @ vf
                            out = []
                            off = 0
                            for p in params:
                                n = p.numel()
                                out.append(hvf[off : off + n].reshape(p.shape))
                                off += n
                            return out

                        hu = hvp_list(u_list)
                        seff = compute_effective_sharpness(grads, u_list, hu)["s_eff"]
                        if math.isfinite(seff):
                            eta_seffs.append(lr * seff)

                        if step in (0, steps - 1):
                            s_inf, _ = solve_linf_sharpness_exact_matrix(H, restarts=40, max_power_iters=30, seed=seed)
                            s_sdp = solve_linf_sdp_upper_bound(H, maxiter=150)
                            s_op = solve_spectral_sharpness_matrix(H, params, restarts=25, max_iters=25, seed=seed)
                            s_worst = s_inf if geom == "linf" else s_op
                            tri = compute_tri_alignment(
                                grads=grads,
                                hvp_list=hvp_list,
                                params=params,
                                geometry=geom,
                                s_worst=s_worst,
                                s_sdp=s_sdp if geom == "linf" else None,
                                H_exact=H if geom == "linf" else None,
                            )
                            sdp_gap = max(0.0, (s_sdp - s_inf) / max(s_sdp, 1e-12))
                            rec = {
                                "step": step,
                                "loss": lval,
                                "lambda_max": lam_max,
                                "trace_H": tr_h,
                                "S_inf": s_inf,
                                "S_op": s_op,
                                "S_sdp": s_sdp,
                                "sdp_hardness_gap": sdp_gap,
                                "eta_seff": _safe_float(lr * seff),
                                "rho_align": tri["rho_align"],
                                "rho_loc": tri["rho_loc"],
                                "rho_basin": tri["rho_basin"],
                                "quad": tri["quad"],
                                "spike_ratio": float(evals[-1].item() / max(abs(evals[-10].item()), 1e-9)),
                            }
                            flatness_log.append(rec)
                            if step == steps - 1:
                                tri_tail.append(rec)
                                quads_tail.append(tri["quad"])

                    opt.apply_update(u_list)

                l0 = losses[0] if losses else float("nan")
                l_end = losses[-1] if losses else float("nan")
                init_rec = flatness_log[0] if flatness_log else {}
                final_rec = flatness_log[-1] if flatness_log else {}
                seed_runs.append({
                    "seed": seed,
                    "diverged": diverged,
                    "l0": l0,
                    "l_end": l_end,
                    "loss_curve_checkpoints": [losses[i] for i in range(0, len(losses), 15)],
                    "tail_eta_seff": float(np.median(eta_seffs[-3:])) if eta_seffs else float("nan"),
                    "init": init_rec,
                    "final": final_rec,
                })

            # Aggregate across 5 seeds
            valid = [r for r in seed_runs if not r["diverged"] and r["final"]]
            es_vals = [r["tail_eta_seff"] for r in valid]
            quad_vals = [r["final"]["quad"] for r in valid]
            es_mean, es_std = _mean_std(es_vals)
            q_mean, q_std = _mean_std(quad_vals)

            def _agg(key: str, where: str = "final"):
                m, s = _mean_std([r[where][key] for r in valid if key in r[where]])
                return {"mean": _safe_float(m), "std": _safe_float(s)}

            l0_m, _ = _mean_std([r["l0"] for r in valid])
            lend_m, lend_s = _mean_std([r["l_end"] for r in valid])

            alpha_entry["optimizers"][opt_name] = {
                "lr": lr,
                "n_valid": len(valid),
                "l0_mean": _safe_float(l0_m),
                "l_end_mean": _safe_float(lend_m),
                "l_end_std": _safe_float(lend_s),
                "eta_seff_mean": _safe_float(es_mean),
                "eta_seff_std": _safe_float(es_std),
                "eta_seff_cv": _safe_float(es_std / max(abs(es_mean), 1e-12)),
                "quad_cv": _safe_float(q_std / max(abs(q_mean), 1e-12)),
                "rho_align": _agg("rho_align"),
                "rho_loc": _agg("rho_loc"),
                "rho_basin": _agg("rho_basin"),
                "sdp_hardness_gap": _agg("sdp_hardness_gap"),
                "spike_ratio_init": _agg("spike_ratio", "init"),
                "spike_ratio_final": _agg("spike_ratio", "final"),
                "lambda_max_init": _agg("lambda_max", "init"),
                "lambda_max_final": _agg("lambda_max", "final"),
                "trace_H_init": _agg("trace_H", "init"),
                "trace_H_final": _agg("trace_H", "final"),
                "S_inf_init": _agg("S_inf", "init"),
                "S_inf_final": _agg("S_inf", "final"),
                "S_op_init": _agg("S_op", "init"),
                "S_op_final": _agg("S_op", "final"),
                "seeds": seed_runs,
            }

        # Compute speedup relative to GD at this alpha
        gd_rec = alpha_entry["optimizers"]["gd"]
        gd_l0 = gd_rec["l0_mean"] or 1.0
        gd_lend = gd_rec["l_end_mean"] or 1.0
        # Target loss = GD final loss; find step where each opt first reaches gd_lend
        for opt_name in optimizers:
            orec = alpha_entry["optimizers"][opt_name]
            steps_to_gd = []
            for sr in orec["seeds"]:
                if sr["diverged"]:
                    continue
                curve = sr["loss_curve_checkpoints"]
                hit = steps
                for idx_c, val_c in enumerate(curve):
                    if val_c <= gd_lend * 1.02:
                        hit = max(idx_c * 15, 1)
                        break
                steps_to_gd.append(hit)
            med_hit = float(np.median(steps_to_gd)) if steps_to_gd else float(steps)
            orec["steps_to_gd_final"] = med_hit
            orec["speedup_vs_gd"] = float(steps / max(med_hit, 1.0))
            orec["loss_ratio_gd_over_opt"] = float(gd_lend / max(orec["l_end_mean"] or 1e-12, 1e-12))

        results["by_alpha"][f"{alpha:.2f}"] = alpha_entry
        print(
            f"  alpha={alpha:.2f} | SDP gap={alpha_entry['optimizers']['signgd_unscaled']['sdp_hardness_gap']['mean']:.3f} | "
            f"SignGD rho_loc={alpha_entry['optimizers']['signgd_unscaled']['rho_loc']['mean']:.3f}, "
            f"rho_basin={alpha_entry['optimizers']['signgd_unscaled']['rho_basin']['mean']:.3f}, "
            f"CV={alpha_entry['optimizers']['signgd_unscaled']['eta_seff_cv']:.3f} | "
            f"Muon rho_basin={alpha_entry['optimizers']['muon_unscaled']['rho_basin']['mean']:.3f}, "
            f"speedup={alpha_entry['optimizers']['muon_unscaled']['speedup_vs_gd']:.1f}x | "
            f"SOAP speedup={alpha_entry['optimizers']['soap']['speedup_vs_gd']:.1f}x"
        )

    print(f"Part A completed in {time.time() - t0:.1f}s")
    return results, anomalies


# ---------------------------------------------------------------------------
# GPU Diagnostic Bundle (for Parts B and C)
# ---------------------------------------------------------------------------

def measure_gpu_geometry(
    model: nn.Module,
    loss_fn: Callable[[], torch.Tensor],
    grads: List[torch.Tensor],
    u_list: List[torch.Tensor],
    opt: PreconditionedOptimizer,
    lr: float,
    seed: int = 0,
    include_precond_spec: bool = True,
) -> Dict[str, Any]:
    """Compute global flatness, spectral spike ratio, tri-alignment (both linf & spectral),
    preconditioned kappa_10, and Kronecker subspace overlap in float64."""
    params = [p for p in model.parameters() if p.requires_grad]
    device = params[0].device
    dim = sum(p.numel() for p in params)

    hvp_op = HVPOperator(loss_fn, params)
    try:
        # Top-10 raw Hessian eigenvalues via float64 Lanczos
        raw_evals, raw_evecs = lanczos_top_k(
            hvp_op.hvp_flat, dim=dim, k=10, num_iters=28, device=device, seed=seed, return_evecs=True
        )
        lam_1 = float(raw_evals[0].item())
        lam_10 = float(raw_evals[min(9, len(raw_evals) - 1)].item())
        spike_ratio = lam_1 / max(abs(lam_10), 1e-9)

        # Hutchinson trace
        tr_h = hutchinson_trace(hvp_op.hvp_flat, dim=dim, device=device, num_probes=12, seed=seed + 11)
        eff_rank = tr_h / max(abs(lam_1), 1e-9)

        # Worst-case sharpness S_inf and S_op
        s_inf = solve_linf_sharpness_hvp(hvp_op.hvp_flat, dim=dim, device=device, restarts=6, max_iters=8, seed=seed)
        s_op = solve_spectral_sharpness_hvp(hvp_op.hvp_list, params, restarts=6, max_iters=8, seed=seed)

        # Tri-alignment for BOTH geometries (linf = diagonal/SignGD, spectral = matrix/Muon)
        tri_linf = compute_tri_alignment(
            grads=grads, hvp_list=hvp_op.hvp_list, params=params, geometry="linf", s_worst=s_inf, max_loc_iters=10
        )
        tri_spec = compute_tri_alignment(
            grads=grads, hvp_list=hvp_op.hvp_list, params=params, geometry="spectral", s_worst=s_op, max_loc_iters=10
        )

        hu = hvp_op.hvp_list(u_list)
        seff = compute_effective_sharpness(grads, u_list, hu)["s_eff"]

        # Preconditioned Hessian top-10 eigenvalues & kappa_10(H_tilde)
        kappa_10 = float("nan")
        lam1_pre = float("nan")
        if include_precond_spec and opt.has_preconditioner_state():
            pre_evals = lanczos_preconditioned_spectrum(
                hvp_op.hvp_flat, opt.apply_precond_inv_sqrt, params, k=10, num_iters=24, seed=seed + 23
            )
            lam1_pre = float(pre_evals[0].item())
            lam10_pre = float(pre_evals[min(9, len(pre_evals) - 1)].item())
            kappa_10 = lam1_pre / max(abs(lam10_pre), 1e-9)
    finally:
        hvp_op.close()

    # Gradient-Hessian Kronecker subspace overlap (how much of top-3 Hessian eigenvectors
    # aligns with the rank-1/low-rank Kronecker outer product subspace of the gradients)
    kron_overlap = float("nan")
    try:
        # Measure fraction of top-3 Hessian eigenvector energy captured by left/right top-4 singular
        # subspaces of current gradients on 2D+ matrices
        captured = 0.0
        total_e = 0.0
        for eig_idx in range(min(3, raw_evecs.shape[1])):
            v_flat = raw_evecs[:, eig_idx]
            off = 0
            for p, g in zip(params, grads):
                n = p.numel()
                vp = v_flat[off : off + n].reshape(p.shape).to(torch.float64)
                off += n
                if p.ndim >= 2:
                    vm = vp.reshape(vp.shape[0], -1)
                    gm = g.detach().to(torch.float64).reshape(g.shape[0], -1)
                    e_tot = float(torch.sum(vm * vm).item())
                    total_e += e_tot
                    if e_tot > 1e-20 and torch.linalg.norm(gm) > 1e-20:
                        Ug, _, Vhg = torch.linalg.svd(gm, full_matrices=False)
                        r = min(4, Ug.shape[1], Vhg.shape[0])
                        Ul = Ug[:, :r]
                        Ur = Vhg[:r, :].T
                        # Projection onto span(Ul) x span(Ur)
                        proj = Ul @ (Ul.T @ vm @ Ur) @ Ur.T
                        captured += float(torch.sum(proj * proj).item())
        if total_e > 1e-20:
            kron_overlap = captured / total_e
    except Exception:
        pass

    return {
        "lambda_max": lam_1,
        "lambda_10": lam_10,
        "spike_ratio": spike_ratio,
        "trace_H": tr_h,
        "eff_rank": eff_rank,
        "S_inf": s_inf,
        "S_op": s_op,
        "eta_seff": _safe_float(lr * seff),
        "linf_rho_align": tri_linf["rho_align"],
        "linf_rho_loc": tri_linf["rho_loc"],
        "linf_rho_basin": tri_linf["rho_basin"],
        "spec_rho_align": tri_spec["rho_align"],
        "spec_rho_loc": tri_spec["rho_loc"],
        "spec_rho_basin": tri_spec["rho_basin"],
        "lam1_precond": _safe_float(lam1_pre),
        "kappa_10_precond": _safe_float(kappa_10),
        "kron_subspace_overlap": _safe_float(kron_overlap),
    }


# ---------------------------------------------------------------------------
# Configurable CIFAR MLP for Part B2
# ---------------------------------------------------------------------------

class AblationCIFARMLP(nn.Module):
    """3-layer CIFAR-10 MLP supporting Pre-LN, Post-LN, No-LN and Residual toggle."""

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


def train_and_profile_gpu(
    make_model_fn: Callable[[], nn.Module],
    loss_fn_builder: Callable[[nn.Module], Callable[[], torch.Tensor]],
    eval_fn_builder: Callable[[nn.Module], Callable[[], Dict[str, float]]],
    opt_name: str,
    lr_grid: List[float],
    steps: int = 250,
    beta2: float = 0.99,
    soap_refresh: int = 5,
    tag: str = "",
    anomalies: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    lr, _ = bracket_lr_generic(
        make_model_fn=make_model_fn,
        loss_fn_builder=loss_fn_builder,
        opt_name=opt_name,
        lr_grid=lr_grid,
        pilot_steps=45,
        beta2=beta2,
        soap_refresh=soap_refresh,
    )
    model = make_model_fn()
    params = [p for p in model.parameters() if p.requires_grad]
    loss_fn = loss_fn_builder(model)
    eval_fn = eval_fn_builder(model)
    opt = PreconditionedOptimizer(
        params,
        OptimizerConfig(name=opt_name, lr=lr, beta1=0.0, beta2=beta2, soap_refresh=soap_refresh),
    )

    init_geom = None
    final_geom = None
    losses = []
    diverged = False

    for step in range(steps):
        loss = loss_fn()
        lval = float(loss.item())
        if not math.isfinite(lval) or lval > 1e4:
            diverged = True
            if anomalies is not None:
                anomalies.append({"tag": tag, "optimizer": opt_name, "step": step, "lr": lr, "reason": f"Diverged ({lval})"})
            break
        losses.append(lval)
        grads = list(torch.autograd.grad(loss, params, create_graph=False))
        u_list = opt.prepare_update(grads)

        if step == 0:
            init_geom = measure_gpu_geometry(model, loss_fn, grads, u_list, opt, lr, seed=0, include_precond_spec=False)
        if step == steps - 1:
            final_geom = measure_gpu_geometry(model, loss_fn, grads, u_list, opt, lr, seed=1, include_precond_spec=True)

        opt.apply_update(u_list)

    eval_metrics = eval_fn() if not diverged else {"test_loss": float("nan")}
    torch.cuda.empty_cache()

    return {
        "optimizer": opt_name,
        "lr": lr,
        "diverged": diverged,
        "steps_done": len(losses),
        "train_loss_init": _safe_float(losses[0]) if losses else None,
        "train_loss_final": _safe_float(losses[-1]) if losses else None,
        "eval": {k: _safe_float(v) for k, v in eval_metrics.items()},
        "init_geom": init_geom,
        "final_geom": final_geom,
    }


# ---------------------------------------------------------------------------
# Part B: Architecture Ablation (Fixed Data — ICL Transformer + CIFAR-10 MLP)
# ---------------------------------------------------------------------------

def run_part_b_arch_ablation(device: torch.device) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    print("\n" + "=" * 72)
    print("PART B: Architecture Ablation (Fixed Data — ICL Transformer & CIFAR-10 MLP)")
    print("=" * 72)
    t0 = time.time()
    anomalies: List[Dict[str, Any]] = []

    # B1: ICL Transformer
    x_tr, y_tr, x_te, y_te = make_icl_regression_data(
        n_train=512, n_test=256, n_pairs=8, d_x=4, seed=42, device=device
    )
    icl_variants = [
        ("Pre-LN + Res (Bundled QKV)", dict(norm_type="pre", use_residual=True, bundled_qkv=True)),
        ("Post-LN + Res", dict(norm_type="post", use_residual=True, bundled_qkv=True)),
        ("No-LN + Res", dict(norm_type="none", use_residual=True, bundled_qkv=True)),
        ("Pre-LN + No-Res", dict(norm_type="pre", use_residual=False, bundled_qkv=True)),
        ("Pre-LN + Res (Split Q/K/V)", dict(norm_type="pre", use_residual=True, bundled_qkv=False)),
    ]
    icl_opts = ["gd", "rmsprop", "muon_unscaled", "hyperball_muon", "soap"]
    icl_grids = {
        "gd": [3e-3, 1e-2, 3e-2, 8e-2, 2e-1],
        "rmsprop": [3e-4, 1e-3, 3e-3, 8e-3, 2e-2],
        "muon_unscaled": [1e-3, 3e-3, 1e-2, 2.5e-2, 6e-2],
        "hyperball_muon": [3e-3, 1e-2, 3e-2, 8e-2, 2e-1],
        "soap": [3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
    }

    icl_results: Dict[str, Any] = {}
    for vname, vkwargs in icl_variants:
        icl_results[vname] = {}
        print(f"  [ICL] Variant: {vname}")
        for opt_name in icl_opts:
            def make_m(kw=vkwargs):
                set_seed(0)
                return AblationICLTransformer(
                    d_x=4, seq_len=9, d_model=48, n_heads=2, n_layers=2, mlp_mult=1, **kw
                ).to(device)

            def build_loss(m):
                return lambda: 0.5 * F.mse_loss(m(x_tr), y_tr)

            def build_eval(m):
                def _ev():
                    with torch.no_grad():
                        te_mse = float(0.5 * F.mse_loss(m(x_te), y_te).item())
                    return {"test_mse": te_mse}
                return _ev

            rec = train_and_profile_gpu(
                make_model_fn=make_m,
                loss_fn_builder=build_loss,
                eval_fn_builder=build_eval,
                opt_name=opt_name,
                lr_grid=icl_grids[opt_name],
                steps=250,
                beta2=0.99,
                soap_refresh=5,
                tag=f"B1_ICL/{vname}",
                anomalies=anomalies,
            )
            icl_results[vname][opt_name] = rec
            fg = rec["final_geom"] or {}
            print(
                f"    {opt_name:15s} | lr={rec['lr']:.1e} | tr={rec['train_loss_final']} te={rec['eval'].get('test_mse')} | "
                f"spec(align={fg.get('spec_rho_align', float('nan')):.2f}, basin={fg.get('spec_rho_basin', float('nan')):.2f}) | "
                f"linf(align={fg.get('linf_rho_align', float('nan')):.2f}) | k10={fg.get('kappa_10_precond')}"
            )

    # B2: CIFAR-10 MLP (Fixed 2000 train / 1000 test, 16x16 RGB)
    cx_tr, cy_tr, cx_te, cy_te = load_cifar10_subset(
        data_dir=os.path.join(ROOT, "data"), n_train=2000, n_test=1000, grayscale=False, img_size=16, seed=0, device=device
    )
    cifar_variants = [
        ("Pre-LN + Res", dict(norm_type="pre", use_residual=True)),
        ("Post-LN + Res", dict(norm_type="post", use_residual=True)),
        ("No-LN + No-Res (Plain)", dict(norm_type="none", use_residual=False)),
    ]
    cifar_opts = ["rmsprop", "muon_unscaled", "hyperball_muon", "soap"]
    cifar_grids = {
        "rmsprop": [3e-4, 1e-3, 3e-3, 8e-3, 2e-2],
        "muon_unscaled": [1e-3, 3e-3, 1e-2, 2.5e-2, 6e-2],
        "hyperball_muon": [3e-3, 1e-2, 3e-2, 8e-2, 2e-1],
        "soap": [3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
    }

    cifar_results: Dict[str, Any] = {}
    for vname, vkwargs in cifar_variants:
        cifar_results[vname] = {}
        print(f"  [CIFAR-MLP] Variant: {vname}")
        for opt_name in cifar_opts:
            def make_m(kw=vkwargs):
                set_seed(0)
                return AblationCIFARMLP(in_dim=3 * 16 * 16, width=64, num_classes=10, **kw).to(device)

            def build_loss(m):
                return lambda: F.cross_entropy(m(cx_tr), cy_tr)

            def build_eval(m):
                def _ev():
                    with torch.no_grad():
                        logits = m(cx_te)
                        te_loss = float(F.cross_entropy(logits, cy_te).item())
                        te_acc = float((logits.argmax(dim=-1) == cy_te).float().mean().item())
                        tr_acc = float((m(cx_tr).argmax(dim=-1) == cy_tr).float().mean().item())
                    return {"test_loss": te_loss, "test_acc": te_acc, "train_acc": tr_acc}
                return _ev

            rec = train_and_profile_gpu(
                make_model_fn=make_m,
                loss_fn_builder=build_loss,
                eval_fn_builder=build_eval,
                opt_name=opt_name,
                lr_grid=cifar_grids[opt_name],
                steps=200,
                beta2=0.99,
                soap_refresh=5,
                tag=f"B2_CIFAR_MLP/{vname}",
                anomalies=anomalies,
            )
            cifar_results[vname][opt_name] = rec
            fg = rec["final_geom"] or {}
            print(
                f"    {opt_name:15s} | lr={rec['lr']:.1e} | acc={rec['eval'].get('test_acc')} | "
                f"spec(align={fg.get('spec_rho_align', float('nan')):.2f}, basin={fg.get('spec_rho_basin', float('nan')):.2f}) | "
                f"linf(align={fg.get('linf_rho_align', float('nan')):.2f})"
            )

    print(f"Part B completed in {time.time() - t0:.1f}s")
    return {"icl_transformer": icl_results, "cifar_mlp": cifar_results}, anomalies


# ---------------------------------------------------------------------------
# Part C: Data-Structure Ablation (Fixed Architecture — ConvNet & ICL)
# ---------------------------------------------------------------------------

def run_part_c_data_ablation(device: torch.device) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    print("\n" + "=" * 72)
    print("PART C: Data-Structure Ablation (Structured vs Random Labels vs Isotropic Gaussian)")
    print("=" * 72)
    t0 = time.time()
    anomalies: List[Dict[str, Any]] = []

    opts = ["gd", "rmsprop", "muon_unscaled", "soap"]

    # --- C1: CIFAR-10 ConvNet (2-layer ConvNet + GAP) ---
    cx_tr, cy_tr, cx_te, cy_te = load_cifar10_subset(
        data_dir=os.path.join(ROOT, "data"), n_train=2000, n_test=1000, grayscale=False, img_size=16, seed=0, device=device
    )
    rng = torch.Generator(device="cpu").manual_seed(777)
    y_rand_tr = torch.randint(0, 10, cy_tr.shape, generator=rng).to(device)
    y_rand_te = torch.randint(0, 10, cy_te.shape, generator=rng).to(device)
    x_iso_tr = torch.randn(cx_tr.shape, generator=rng).to(device)
    x_iso_te = torch.randn(cx_te.shape, generator=rng).to(device)

    conv_regimes = [
        ("Structured (Real)", cx_tr, cy_tr, cx_te, cy_te),
        ("Random Labels", cx_tr, y_rand_tr, cx_te, y_rand_te),
        ("Isotropic Gaussian", x_iso_tr, y_rand_tr, x_iso_te, y_rand_te),
    ]
    conv_grids = {
        "gd": [2e-2, 6e-2, 1.5e-1, 4e-1, 1.0],
        "rmsprop": [3e-4, 1e-3, 3e-3, 8e-3, 2e-2],
        "muon_unscaled": [1e-3, 3e-3, 1e-2, 2.5e-2, 6e-2],
        "soap": [3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
    }

    conv_results: Dict[str, Any] = {}
    for rname, xtr, ytr, xte, yte in conv_regimes:
        conv_results[rname] = {}
        print(f"  [ConvNet] Regime: {rname}")
        for opt_name in opts:
            def make_m():
                set_seed(0)
                return CIFARConvNet(in_channels=3, num_classes=10).to(device)

            def build_loss(m, x_=xtr, y_=ytr):
                return lambda: F.cross_entropy(m(x_), y_)

            def build_eval(m, xt_=xte, yt_=yte, xtr_=xtr, ytr_=ytr):
                def _ev():
                    with torch.no_grad():
                        lo = m(xt_)
                        return {
                            "test_loss": float(F.cross_entropy(lo, yt_).item()),
                            "test_acc": float((lo.argmax(dim=-1) == yt_).float().mean().item()),
                            "train_acc": float((m(xtr_).argmax(dim=-1) == ytr_).float().mean().item()),
                        }
                return _ev

            rec = train_and_profile_gpu(
                make_model_fn=make_m,
                loss_fn_builder=build_loss,
                eval_fn_builder=build_eval,
                opt_name=opt_name,
                lr_grid=conv_grids[opt_name],
                steps=220,
                beta2=0.99,
                soap_refresh=5,
                tag=f"C1_ConvNet/{rname}",
                anomalies=anomalies,
            )
            conv_results[rname][opt_name] = rec
            fg = rec["final_geom"] or {}
            print(
                f"    {opt_name:15s} | spike={fg.get('spike_ratio', float('nan')):.2f} eff_rk={fg.get('eff_rank', float('nan')):.1f} | "
                f"spec(align={fg.get('spec_rho_align', float('nan')):.2f}, loc={fg.get('spec_rho_loc', float('nan')):.2f}, basin={fg.get('spec_rho_basin', float('nan')):.2f}) | "
                f"linf(align={fg.get('linf_rho_align', float('nan')):.2f}, basin={fg.get('linf_rho_basin', float('nan')):.2f})"
            )

    # --- C2: ICL Transformer (Pre-LN + Res + Bundled QKV) ---
    ix_tr, iy_tr, ix_te, iy_te = make_icl_regression_data(
        n_train=512, n_test=256, n_pairs=8, d_x=4, seed=42, device=device
    )
    rng2 = torch.Generator(device="cpu").manual_seed(888)
    iy_rand_tr = torch.randn(iy_tr.shape, generator=rng2).to(device) * iy_tr.std()
    iy_rand_te = torch.randn(iy_te.shape, generator=rng2).to(device) * iy_te.std()
    ix_iso_tr = torch.randn(ix_tr.shape, generator=rng2).to(device)
    ix_iso_te = torch.randn(ix_te.shape, generator=rng2).to(device)

    icl_regimes = [
        ("Structured (Real)", ix_tr, iy_tr, ix_te, iy_te),
        ("Random Labels", ix_tr, iy_rand_tr, ix_te, iy_rand_te),
        ("Isotropic Gaussian", ix_iso_tr, iy_rand_tr, ix_iso_te, iy_rand_te),
    ]
    icl_grids = {
        "gd": [3e-3, 1e-2, 3e-2, 8e-2, 2e-1],
        "rmsprop": [3e-4, 1e-3, 3e-3, 8e-3, 2e-2],
        "muon_unscaled": [1e-3, 3e-3, 1e-2, 2.5e-2, 6e-2],
        "soap": [3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
    }

    icl_data_results: Dict[str, Any] = {}
    for rname, xtr, ytr, xte, yte in icl_regimes:
        icl_data_results[rname] = {}
        print(f"  [ICL] Regime: {rname}")
        for opt_name in opts:
            def make_m():
                set_seed(0)
                return AblationICLTransformer(
                    d_x=4, seq_len=9, d_model=48, n_heads=2, n_layers=2, mlp_mult=1,
                    norm_type="pre", use_residual=True, bundled_qkv=True,
                ).to(device)

            def build_loss(m, x_=xtr, y_=ytr):
                return lambda: 0.5 * F.mse_loss(m(x_), y_)

            def build_eval(m, xt_=xte, yt_=yte):
                def _ev():
                    with torch.no_grad():
                        return {"test_mse": float(0.5 * F.mse_loss(m(xt_), yt_).item())}
                return _ev

            rec = train_and_profile_gpu(
                make_model_fn=make_m,
                loss_fn_builder=build_loss,
                eval_fn_builder=build_eval,
                opt_name=opt_name,
                lr_grid=icl_grids[opt_name],
                steps=250,
                beta2=0.99,
                soap_refresh=5,
                tag=f"C2_ICL/{rname}",
                anomalies=anomalies,
            )
            icl_data_results[rname][opt_name] = rec
            fg = rec["final_geom"] or {}
            print(
                f"    {opt_name:15s} | spike={fg.get('spike_ratio', float('nan')):.2f} eff_rk={fg.get('eff_rank', float('nan')):.1f} | "
                f"spec(align={fg.get('spec_rho_align', float('nan')):.2f}, loc={fg.get('spec_rho_loc', float('nan')):.2f}, basin={fg.get('spec_rho_basin', float('nan')):.2f}) | "
                f"linf(align={fg.get('linf_rho_align', float('nan')):.2f}, basin={fg.get('linf_rho_basin', float('nan')):.2f})"
            )

    print(f"Part C completed in {time.time() - t0:.1f}s")
    return {"cifar_convnet": conv_results, "icl_transformer": icl_data_results}, anomalies


# ---------------------------------------------------------------------------
# Plotting (Crisp, Distill-Ready Figures — Zero Clutter, Zero Raw Underscores)
# ---------------------------------------------------------------------------

def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.28, linewidth=0.7)


def plot_fig1_frustration_dial(part_a: Dict[str, Any], out_path: str) -> None:
    alphas = part_a["alphas"]
    by_a = part_a["by_alpha"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=180)

    # Panel A: Tri-alignment + SDP hardness gap
    ax = axes[0]
    _style_ax(ax)
    sdp_gaps = [by_a[f"{a:.2f}"]["optimizers"]["signgd_unscaled"]["sdp_hardness_gap"]["mean"] for a in alphas]
    sg_loc = [by_a[f"{a:.2f}"]["optimizers"]["signgd_unscaled"]["rho_loc"]["mean"] for a in alphas]
    sg_bas = [by_a[f"{a:.2f}"]["optimizers"]["signgd_unscaled"]["rho_basin"]["mean"] for a in alphas]
    sg_ali = [by_a[f"{a:.2f}"]["optimizers"]["signgd_unscaled"]["rho_align"]["mean"] for a in alphas]
    mu_bas = [by_a[f"{a:.2f}"]["optimizers"]["muon_unscaled"]["rho_basin"]["mean"] for a in alphas]
    mu_ali = [by_a[f"{a:.2f}"]["optimizers"]["muon_unscaled"]["rho_align"]["mean"] for a in alphas]

    ax.plot(alphas, sg_loc, "o-", color="#d95f02", lw=2.2, label="SignGD local alignment ($\\rho_{\\mathrm{loc}}$)")
    ax.plot(alphas, sg_bas, "s--", color="#d95f02", lw=2.0, alpha=0.85, label="SignGD basin ratio ($\\rho_{\\mathrm{basin}}$)")
    ax.plot(alphas, mu_bas, "^-", color="#1b9e77", lw=2.2, label="Muon basin ratio ($\\rho_{\\mathrm{basin}}$)")
    ax.plot(alphas, mu_ali, "D:", color="#1b9e77", lw=1.8, alpha=0.85, label="Muon global align ($\\rho_{\\mathrm{align}}$)")
    ax.fill_between(alphas, 0, sdp_gaps, color="#7570b3", alpha=0.22, label="SDP hardness gap")
    ax.plot(alphas, sdp_gaps, "v-", color="#7570b3", lw=1.6)
    ax.set_xlabel("Frustration Dial $\\alpha$ (0 = Structured, 1 = Spin-Glass)", fontsize=10)
    ax.set_ylabel("Ratio (0 to 1)", fontsize=10)
    ax.set_title("A. Alignment vs. Frustration Hardness", fontsize=11, fontweight="bold")
    ax.set_ylim(-0.02, 1.06)
    ax.legend(fontsize=7.8, loc="center left", frameon=True, framealpha=0.9)

    # Panel B: Seed-to-seed "many edges" spread (CV of directional sharpness)
    ax = axes[1]
    _style_ax(ax)
    opt_styles = [
        ("gd", "GD", "#555555", "o--"),
        ("signgd_unscaled", "SignGD", "#d95f02", "s-"),
        ("muon_unscaled", "Muon (exact SVD)", "#1b9e77", "^-"),
        ("soap", "SOAP", "#2b8cbe", "D-"),
    ]
    for key, label, col, fmt in opt_styles:
        cvs = [by_a[f"{a:.2f}"]["optimizers"][key]["quad_cv"] or 0.0 for a in alphas]
        ax.plot(alphas, cvs, fmt, color=col, lw=2.1, markersize=6, label=label)
    ax.set_xlabel("Frustration Dial $\\alpha$", fontsize=10)
    ax.set_ylabel("Seed-to-Seed CV of $\\hat{u}^\\top H \\hat{u}$ (5 seeds)", fontsize=10)
    ax.set_title("B. 'Many Edges' Dispersion Across Seeds", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5, frameon=True, framealpha=0.9)

    # Panel C: Loss Advantage over GD (GD final loss / Opt final loss)
    ax = axes[2]
    _style_ax(ax)
    for key, label, col, fmt in opt_styles[1:]:
        ratios = [by_a[f"{a:.2f}"]["optimizers"][key]["loss_ratio_gd_over_opt"] for a in alphas]
        ax.plot(alphas, ratios, fmt, color=col, lw=2.2, markersize=6, label=label)
    ax.axhline(1.0, color="#555555", ls=":", lw=1.4, label="GD parity (1.0×)")
    ax.set_yscale("log")
    ax.set_xlabel("Frustration Dial $\\alpha$", fontsize=10)
    ax.set_ylabel("Final Loss Ratio ($L_{\\mathrm{GD}} / L_{\\mathrm{opt}}$, higher = better)", fontsize=10)
    ax.set_title("C. Non-Euclidean Advantage vs. Frustration", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5, frameon=True, framealpha=0.9)

    fig.suptitle("Controlled Frustration Dial: From Structured Low-Rank to Spin-Glass Couplings (d=80, float64)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_arch_codesign(part_b: Dict[str, Any], out_path: str) -> None:
    icl = part_b["icl_transformer"]
    cifar = part_b["cifar_mlp"]

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2), dpi=180)

    # --- Top Row: ICL Transformer ---
    vnames = list(icl.keys())
    short_v = ["Pre-LN\n+Res", "Post-LN\n+Res", "No-LN\n+Res", "Pre-LN\nNo-Res", "Pre-LN\nSplit QKV"]
    x = np.arange(len(vnames))

    # Top-Left: Spectral vs Diagonal Alignment (Muon vs RMSProp)
    ax = axes[0, 0]
    _style_ax(ax)
    w = 0.25
    mu_ali = [(icl[v]["muon_unscaled"]["final_geom"] or {}).get("spec_rho_align", np.nan) for v in vnames]
    hb_ali = [(icl[v]["hyperball_muon"]["final_geom"] or {}).get("spec_rho_align", np.nan) for v in vnames]
    rm_ali = [(icl[v]["rmsprop"]["final_geom"] or {}).get("linf_rho_align", np.nan) for v in vnames]
    ax.bar(x - w, mu_ali, width=w, color="#1b9e77", label="Muon (spectral $\\rho_{\\mathrm{align}}$)")
    ax.bar(x, hb_ali, width=w, color="#66a61e", label="Hyperball-Muon (spectral)")
    ax.bar(x + w, rm_ali, width=w, color="#d95f02", label="RMSProp ($\\ell_\\infty$ $\\rho_{\\mathrm{align}}$)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_v, fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Global Alignment $\\rho_{\\mathrm{align}}$", fontsize=9.5)
    ax.set_title("ICL Transformer: Geometric Alignment", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower right")

    # Top-Mid: Preconditioned Conditioning kappa_10(H_tilde)
    ax = axes[0, 1]
    _style_ax(ax)
    w = 0.20
    for idx, (ok, lab, col) in enumerate([
        ("gd", "GD", "#666666"),
        ("rmsprop", "RMSProp", "#d95f02"),
        ("muon_unscaled", "Muon", "#1b9e77"),
        ("soap", "SOAP", "#2b8cbe"),
    ]):
        vals = [(icl[v][ok]["final_geom"] or {}).get("kappa_10_precond") or np.nan for v in vnames]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=lab)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(short_v, fontsize=8.5)
    ax.set_ylabel("$\\kappa_{10}(\\tilde{H})$ (lower = better conditioned)", fontsize=9.5)
    ax.set_title("ICL Transformer: Preconditioned Conditioning", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8)

    # Top-Right: Test MSE across architectures & optimizers
    ax = axes[0, 2]
    _style_ax(ax)
    w = 0.16
    for idx, (ok, lab, col) in enumerate([
        ("gd", "GD", "#666666"),
        ("rmsprop", "RMSProp", "#d95f02"),
        ("muon_unscaled", "Muon", "#1b9e77"),
        ("hyperball_muon", "Hyperball", "#66a61e"),
        ("soap", "SOAP", "#2b8cbe"),
    ]):
        vals = [icl[v][ok]["eval"].get("test_mse") or np.nan for v in vnames]
        ax.bar(x + (idx - 2.0) * w, vals, width=w, color=col, label=lab)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(short_v, fontsize=8.5)
    ax.set_ylabel("Test MSE (lower = better)", fontsize=9.5)
    ax.set_title("ICL Transformer: Generalization", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.5, ncol=2)

    # --- Bottom Row: CIFAR-10 MLP ---
    cvnames = list(cifar.keys())
    short_cv = ["Pre-LN\n+Res", "Post-LN\n+Res", "No-LN\nNo-Res (Plain)"]
    cx = np.arange(len(cvnames))

    # Bottom-Left: Spectral & Diagonal Alignment
    ax = axes[1, 0]
    _style_ax(ax)
    w = 0.22
    for idx, (ok, metric, lab, col) in enumerate([
        ("muon_unscaled", "spec_rho_align", "Muon (spectral)", "#1b9e77"),
        ("hyperball_muon", "spec_rho_align", "Hyperball-Muon", "#66a61e"),
        ("soap", "spec_rho_align", "SOAP (spectral)", "#2b8cbe"),
        ("rmsprop", "linf_rho_align", "RMSProp ($\\ell_\\infty$)", "#d95f02"),
    ]):
        vals = [(cifar[v][ok]["final_geom"] or {}).get(metric, np.nan) for v in cvnames]
        ax.bar(cx + (idx - 1.5) * w, vals, width=w, color=col, label=lab)
    ax.set_xticks(cx)
    ax.set_xticklabels(short_cv, fontsize=9)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Global Alignment $\\rho_{\\mathrm{align}}$", fontsize=9.5)
    ax.set_title("CIFAR-10 MLP: Geometric Alignment", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper center", ncol=2, frameon=True, framealpha=0.92)

    # Bottom-Mid: Global Flatness (Raw lambda_max)
    ax = axes[1, 1]
    _style_ax(ax)
    w = 0.20
    for idx, (ok, lab, col) in enumerate([
        ("rmsprop", "RMSProp", "#d95f02"),
        ("muon_unscaled", "Muon", "#1b9e77"),
        ("hyperball_muon", "Hyperball", "#66a61e"),
        ("soap", "SOAP", "#2b8cbe"),
    ]):
        vals = [(cifar[v][ok]["final_geom"] or {}).get("lambda_max", np.nan) for v in cvnames]
        ax.bar(cx + (idx - 1.5) * w, vals, width=w, color=col, label=lab)
    ax.set_yscale("log")
    ax.set_xticks(cx)
    ax.set_xticklabels(short_cv, fontsize=9)
    ax.set_ylabel("Final Raw $\\lambda_{\\max}(H)$", fontsize=9.5)
    ax.set_title("CIFAR-10 MLP: Global Sharpness", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8)

    # Bottom-Right: CIFAR-10 Test Accuracy
    ax = axes[1, 2]
    _style_ax(ax)
    w = 0.20
    for idx, (ok, lab, col) in enumerate([
        ("rmsprop", "RMSProp", "#d95f02"),
        ("muon_unscaled", "Muon", "#1b9e77"),
        ("hyperball_muon", "Hyperball", "#66a61e"),
        ("soap", "SOAP", "#2b8cbe"),
    ]):
        vals = [100.0 * (cifar[v][ok]["eval"].get("test_acc") or 0.0) for v in cvnames]
        ax.bar(cx + (idx - 1.5) * w, vals, width=w, color=col, label=lab)
    ax.set_xticks(cx)
    ax.set_xticklabels(short_cv, fontsize=9)
    ax.set_ylabel("Test Accuracy (%)", fontsize=9.5)
    ax.set_title("CIFAR-10 MLP: Test Accuracy", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8)

    fig.suptitle("Architecture–Optimizer Codesign on Fixed Data (ICL Transformer & CIFAR-10 MLP)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_data_ablation(part_c: Dict[str, Any], out_path: str) -> None:
    regimes = ["Structured (Real)", "Random Labels", "Isotropic Gaussian"]
    short_r = ["Structured\n(Real Data)", "Random\nLabels", "Isotropic\nGaussian"]
    x = np.arange(len(regimes))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.0), dpi=180)

    for col_idx, (arch_key, arch_title) in enumerate([
        ("cifar_convnet", "CIFAR-10 ConvNet (Fixed Architecture)"),
        ("icl_transformer", "ICL Transformer (Fixed Architecture)"),
    ]):
        data = part_c[arch_key]

        # Top panel: Spectral Spike Ratio (lambda_1 / lambda_10) & Effective Rank
        ax = axes[0, col_idx]
        _style_ax(ax)
        w = 0.20
        for idx, (ok, lab, col) in enumerate([
            ("gd", "GD", "#666666"),
            ("rmsprop", "RMSProp", "#d95f02"),
            ("muon_unscaled", "Muon", "#1b9e77"),
            ("soap", "SOAP", "#2b8cbe"),
        ]):
            spikes = [(data[r][ok]["final_geom"] or {}).get("spike_ratio", np.nan) for r in regimes]
            ax.bar(x + (idx - 1.5) * w, spikes, width=w, color=col, label=lab)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(short_r, fontsize=9.5)
        ax.set_ylabel("Hessian Spike Ratio ($\\lambda_1 / \\lambda_{10}$, log)", fontsize=9.5)
        ax.set_title(f"{arch_title}\nHessian Spectral Spikiness", fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8.2, loc="upper left" if col_idx == 0 else "upper right")

        # Bottom panel: Tri-Alignment Breakdown (Muon spectral & RMSProp l_inf)
        ax = axes[1, col_idx]
        _style_ax(ax)
        w = 0.19
        mu_loc = [(data[r]["muon_unscaled"]["final_geom"] or {}).get("spec_rho_loc", np.nan) for r in regimes]
        mu_bas = [(data[r]["muon_unscaled"]["final_geom"] or {}).get("spec_rho_basin", np.nan) for r in regimes]
        rm_loc = [(data[r]["rmsprop"]["final_geom"] or {}).get("linf_rho_loc", np.nan) for r in regimes]
        rm_bas = [(data[r]["rmsprop"]["final_geom"] or {}).get("linf_rho_basin", np.nan) for r in regimes]

        ax.bar(x - 1.5 * w, mu_loc, width=w, color="#1b9e77", label="Muon $\\rho_{\\mathrm{loc}}$ (spectral)")
        ax.bar(x - 0.5 * w, mu_bas, width=w, color="#66c2a5", hatch="//", edgecolor="#1b9e77", label="Muon $\\rho_{\\mathrm{basin}}$ (spectral)")
        ax.bar(x + 0.5 * w, rm_loc, width=w, color="#d95f02", label="RMSProp $\\rho_{\\mathrm{loc}}$ ($\\ell_\\infty$)")
        ax.bar(x + 1.5 * w, rm_bas, width=w, color="#fc8d62", hatch="//", edgecolor="#d95f02", label="RMSProp $\\rho_{\\mathrm{basin}}$ ($\\ell_\\infty$)")
        ax.set_xticks(x)
        ax.set_xticklabels(short_r, fontsize=9.5)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Alignment Ratio (0 to 1)", fontsize=9.5)
        ax.set_title("Feasibility of Non-Euclidean Alignment ($\\rho_{\\mathrm{loc}}$ vs. $\\rho_{\\mathrm{basin}}$)", fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=7.8, loc="lower left", ncol=2)

    fig.suptitle("Data-Structure Ablation: Does Structured Data Make Non-Euclidean EoS Feasible?", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Track 3 Codesign running on device={device} (TF32={torch.backends.cuda.matmul.allow_tf32})")

    fig_dir = os.path.join(ROOT, "reports", "figures", "ext3")
    os.makedirs(fig_dir, exist_ok=True)

    part_a, anom_a = run_part_a_frustration_dial()
    part_b, anom_b = run_part_b_arch_ablation(device)
    part_c, anom_c = run_part_c_data_ablation(device)

    all_anomalies = anom_a + anom_b + anom_c

    plot_fig1_frustration_dial(part_a, os.path.join(fig_dir, "fig1_frustration_dial.png"))
    plot_fig2_arch_codesign(part_b, os.path.join(fig_dir, "fig2_architecture_codesign.png"))
    plot_fig3_data_ablation(part_c, os.path.join(fig_dir, "fig3_data_structure_ablation.png"))

    summary = {
        "track": "ext3_codesign_feasibility",
        "elapsed_seconds": round(time.time() - t_start, 2),
        "device": str(device),
        "part_a_frustration_dial": part_a,
        "part_b_architecture_ablation": part_b,
        "part_c_data_structure_ablation": part_c,
        "anomalies": all_anomalies,
        "figures": [
            "reports/figures/ext3/fig1_frustration_dial.png",
            "reports/figures/ext3/fig2_architecture_codesign.png",
            "reports/figures/ext3/fig3_data_structure_ablation.png",
        ],
    }

    out_json = os.path.join(ROOT, "reports", "ext3_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_json} and 3 figures in {time.time() - t_start:.1f}s (anomalies={len(all_anomalies)})")


if __name__ == "__main__":
    main()
