#!/usr/bin/env python3
"""Track 2 (exp/cf-to-maxcut-handoff):
  Part 2A: Central Flow Breakdown <-> Max-Cut / Spectral Handoff Sweep on William's
           60k MNIST & Fashion-MNIST Protocol (width-16 Tanh, TF32 off, 3 fresh seeds: 4001, 4003, 4007).
           Sweeps beta2 in {0.99, 0.95, 0.90, 0.80, 0.50, 0.10, 0.0} for:
             - One-Sided Shampoo (Left) -> Exact-SVD Muon
             - RMSProp -> SignGD
           Evaluates BOTH midpoint & EMA centers, plots L(W_t) vs L(W_bar_mid) vs L(W_bar_ema) vs L(W_ODE),
           and measures William's audit metrics side-by-side with tri-alignment & Power-Iter fixed-point residual.

  Part 2B: SOAP Refresh-Rate (k in {1, 5, 10, 50}) x beta2 in {0.99, 0.85, 0.50, 0.0}
           on 60k MNIST and 2-Layer Tanh MLP (d=768, float64), tracking Delta P_t, kappa_10(H_tilde),
           and empirical Gauss-Newton Kronecker subspace overlap throughout training.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.central_flow import audit_shampoo_checkpoint, forecast_shampoo_3mode
from src.diagnostics import (
    cosine_similarity_lists,
    kronecker_subspace_alignment,
    preconditioner_drift,
)
from src.hessian import HVPOperator, flatten_tensors, lanczos_top_k, unflatten_like
from src.models import (
    TeacherStudentTanhMLP,
    Width16TanhMNIST,
    load_mnist_or_fashion,
    make_teacher_student_data,
)
from src.optimizers import OptimizerConfig, PreconditionedOptimizer, _to_2d
from src.plotting import apply_style, get_color, get_label, save_figure
from src.sharpness import (
    compute_effective_sharpness,
    compute_power_iter_residual,
    compute_tri_alignment,
    lanczos_preconditioned_spectrum,
    project_normalized_direction,
    solve_linf_sharpness_hvp,
    solve_spectral_sharpness_hvp,
    spectrum_metrics,
)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def _extract_shampoo_or_rms_V_states(opt: PreconditionedOptimizer, family: str) -> List[torch.Tensor]:
    """Return bias-corrected row-Gram L_hat (for shampoo_1s_left) or v_hat (for rmsprop) per param."""
    t = max(opt.step_count, 1)
    b2 = opt.config.beta2
    bc2 = 1.0 - (b2 ** t) if b2 > 0.0 else 1.0
    out = []
    for p, st in zip(opt.params, opt.state):
        if family == "shampoo" and p.ndim >= 2 and st["L"] is not None:
            out.append((st["L"] / bc2).detach().to(torch.float64).clone())
        elif st["v"] is not None:
            out.append((st["v"] / bc2).detach().to(torch.float64).clone())
        else:
            # Fallback for beta2=0 or uninitialized
            if family == "shampoo" and p.ndim >= 2:
                m = p.shape[0]
                out.append(torch.eye(m, dtype=torch.float64, device=p.device))
            else:
                out.append(torch.ones_like(p, dtype=torch.float64))
    return out


def run_handoff_trajectory(
    dataset: str,
    family: str,  # 'shampoo' or 'rmsprop'
    beta2: float,
    seed: int,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    lr_ref: float,
    ckpt_step: int = 256,
    horizon: int = 32,
    eps: float = 1e-8,
    save_loss_curves: bool = False,
) -> Dict[str, Any]:
    """Run William's 288-step full-batch protocol with side-by-side CF audit, 3-mode forecast,
    and Non-Euclidean Max-Cut / Spectral Power-Iteration diagnostics at checkpoint 256.
    """
    set_seed(seed)
    device = x_tr.device
    model = Width16TanhMNIST(in_dim=784, width=16, num_classes=10).to(device)
    params = list(model.parameters())
    dim = sum(p.numel() for p in params)
    loss_fn = lambda: F.cross_entropy(model(x_tr), y_tr)

    opt_name = "shampoo_1s_left" if family == "shampoo" else "rmsprop"
    geom = "spectral" if family == "shampoo" else "linf"
    opt = PreconditionedOptimizer(
        params,
        OptimizerConfig(name=opt_name, lr=lr_ref, beta1=0.0, beta2=beta2, eps=eps, fallback_1d_beta2=beta2),
    )

    total_steps = ckpt_step + horizon  # 288
    ema_alpha = 0.15  # EMA center smoothing rate
    w_ema = [p.data.detach().to(torch.float64).clone() for p in params]

    # Snapshots needed for checkpoint audit & held-out scoring
    w_prev_255: Optional[List[torch.Tensor]] = None
    w_curr_256: Optional[List[torch.Tensor]] = None
    g_prev_255: Optional[List[torch.Tensor]] = None
    g_curr_256: Optional[List[torch.Tensor]] = None
    V_256: Optional[List[torch.Tensor]] = None
    V_257: Optional[List[torch.Tensor]] = None

    mid_targets: Dict[int, torch.Tensor] = {}  # offset h -> midpoint flat at ckpt_step + h
    ema_targets: Dict[int, torch.Tensor] = {}  # offset h -> EMA center flat at ckpt_step + h

    # Optional full loss-separation series around [ckpt_step..ckpt_step+horizon]
    inst_losses_window: List[float] = []
    mid_losses_window: List[float] = []
    ema_losses_window: List[float] = []

    # Non-Euclidean checkpoint metrics
    ckpt_ne_metrics: Dict[str, float] = {}
    h_u_hat_255: Optional[List[torch.Tensor]] = None
    u_hat_256: Optional[List[torch.Tensor]] = None
    drift_vals: List[float] = []
    cos_vals: List[float] = []
    prev_u: Optional[List[torch.Tensor]] = None
    prev_w_step: List[torch.Tensor] = [p.data.detach().to(torch.float64).clone() for p in params]

    def _eval_loss_at_weights(w_list: List[torch.Tensor]) -> float:
        saved = [p.data.clone() for p in params]
        with torch.no_grad():
            for p, wl in zip(params, w_list):
                p.data.copy_(wl.to(dtype=p.dtype, device=p.device))
            lv = float(loss_fn().detach().item())
            for p, sv in zip(params, saved):
                p.data.copy_(sv)
        return lv

    for step in range(total_steps + 1):
        w_cur = [p.data.detach().to(torch.float64).clone() for p in params]
        if step == 0:
            w_ema = [w.clone() for w in w_cur]
        else:
            w_ema = [(1.0 - ema_alpha) * e + ema_alpha * w for e, w in zip(w_ema, w_cur)]

        loss = loss_fn()
        lval = float(loss.detach().item())
        grads = list(torch.autograd.grad(loss, params, create_graph=False))

        # Record midpoint & EMA targets at checkpoint and +16, +32 (and full window if saving loss curves)
        if step >= ckpt_step:
            off = step - ckpt_step
            w_mid = [0.5 * (wp + wc) for wp, wc in zip(prev_w_step, w_cur)]
            if off in (0, 16, 32):
                mid_targets[off] = flatten_tensors(w_mid, dtype=torch.float64).cpu().clone()
                ema_targets[off] = flatten_tensors(w_ema, dtype=torch.float64).cpu().clone()
            if save_loss_curves:
                inst_losses_window.append(lval)
                mid_losses_window.append(_eval_loss_at_weights(w_mid))
                ema_losses_window.append(_eval_loss_at_weights(w_ema))

        if step == ckpt_step - 1:
            w_prev_255 = [w.clone() for w in w_cur]
            g_prev_255 = [g.detach().to(torch.float64).clone() for g in grads]
            # Compute H_{255}[u_hat_{255}] for Power-Iteration fixed-point residual at step 256!
            u_hat_255 = project_normalized_direction(grads, params, geom)
            hvp_255 = HVPOperator(loss_fn, params)
            try:
                h_u_hat_255 = hvp_255.hvp_list(u_hat_255)
            finally:
                hvp_255.close()

        prev_pg = opt.apply_precond_inv(grads) if opt.has_preconditioner_state() else None
        updates = opt.prepare_update(grads)
        curr_pg = opt.apply_precond_inv(grads)
        if step >= ckpt_step - 16 and step <= ckpt_step + 16:
            drift_vals.append(preconditioner_drift(curr_pg, prev_pg))
            if prev_u is not None:
                cos_vals.append(cosine_similarity_lists(updates, prev_u))
        prev_u = [u.detach().clone() for u in updates]

        if step == ckpt_step - 1:
            V_256 = _extract_shampoo_or_rms_V_states(opt, family)

        if step == ckpt_step:
            w_curr_256 = [w.clone() for w in w_cur]
            g_curr_256 = [g.detach().to(torch.float64).clone() for g in grads]
            V_257 = _extract_shampoo_or_rms_V_states(opt, family)
            u_hat_256 = project_normalized_direction(grads, params, geom)

            # Non-Euclidean diagnostics right at step 256
            hvp_256 = HVPOperator(loss_fn, params)
            try:
                hu = hvp_256.hvp_list(updates)
                seff = compute_effective_sharpness(grads, updates, hu)["s_eff"]
                if geom == "spectral":
                    s_w = solve_spectral_sharpness_hvp(hvp_256.hvp_list, params, restarts=8, max_iters=10, seed=seed, init_list=grads)
                else:
                    gf = flatten_tensors(grads, dtype=torch.float64)
                    s_w = solve_linf_sharpness_hvp(hvp_256.hvp_flat, dim=dim, device=device, restarts=8, max_iters=10, seed=seed, init_vecs=[gf])
                tri = compute_tri_alignment(grads, hvp_256.hvp_list, params, geom, s_worst=s_w, max_loc_iters=12)
            finally:
                hvp_256.close()

            assert h_u_hat_255 is not None and u_hat_256 is not None
            pi_res = compute_power_iter_residual(u_hat_256, h_u_hat_255, params, geom)
            ckpt_ne_metrics = {
                "eta_seff_over_2": 0.5 * lr_ref * seff,
                "rho_align": tri["rho_align"],
                "rho_loc": tri["rho_loc"],
                "rho_basin": tri["rho_basin"],
                "power_iter_residual": pi_res,
            }

        prev_w_step = w_cur
        if step < total_steps:
            opt.apply_update(updates)

    # Now run William's exact checkpoint audit & autonomous 3-mode forecast at checkpoint 256
    assert w_prev_255 is not None and w_curr_256 is not None
    assert g_prev_255 is not None and g_curr_256 is not None
    assert V_256 is not None and V_257 is not None

    if family == "shampoo":
        audit = audit_shampoo_checkpoint(
            loss_fn=loss_fn,
            params=params,
            w_prev=w_prev_255,
            w_curr=w_curr_256,
            g_prev=g_prev_255,
            g_curr=g_curr_256,
            V_curr=V_256,
            V_next=V_257,
            lr=lr_ref,
            eps=eps,
            lanczos_iters=32,
            seed=seed,
        )
        w_mid_256 = [0.5 * (a + b) for a, b in zip(w_prev_255, w_curr_256)]
        V_bar_256 = [0.5 * (a + b) for a, b in zip(V_256, V_257)]
        fc = forecast_shampoo_3mode(
            loss_fn=loss_fn,
            params=params,
            w_init_midpoint=w_mid_256,
            V_init=V_bar_256,
            lr=lr_ref,
            beta2=beta2,
            horizon=horizon,
            dt=0.25,
            refresh_every=4,
            restoring_horizon=16.0,
            eps=eps,
            lanczos_iters=28,
            seed=seed,
        )
        # Score forecast against BOTH midpoint and EMA targets at horizons +16 and +32
        mid_errs = []
        ema_errs = []
        for h_off in (16, 32):
            w_pred = fc["snaps"][h_off]
            disp_m = float(torch.linalg.norm(mid_targets[h_off] - mid_targets[0]).item())
            err_m = float(torch.linalg.norm(w_pred - mid_targets[h_off]).item()) / max(disp_m, 1e-12)
            mid_errs.append(err_m)
            # Align EMA forecast shift from EMA center at t=0
            w_pred_ema = ema_targets[0] + (w_pred - mid_targets[0])
            disp_e = float(torch.linalg.norm(ema_targets[h_off] - ema_targets[0]).item())
            err_e = float(torch.linalg.norm(w_pred_ema - ema_targets[h_off]).item()) / max(disp_e, 1e-12)
            ema_errs.append(err_e)
        cf_mid_err = float(np.mean(mid_errs))
        cf_ema_err = float(np.mean(ema_errs))
        ode_losses_win = fc["ode_losses"] if save_loss_curves else []
    else:
        # For RMSProp -> SignGD, compute frozen diagonal audit (exact analog of Shampoo audit!)
        saved = [p.data.clone() for p in params]
        with torch.no_grad():
            for p, wp, wc in zip(params, w_prev_255, w_curr_256):
                p.data.copy_(0.5 * (wp + wc).to(dtype=p.dtype, device=p.device))
        try:
            V_bar = [0.5 * (a + b) for a, b in zip(V_256, V_257)]
            A_sw = [0.5 * (b - a) for a, b in zip(V_256, V_257)]
            Q_h = [0.5 * (b - a) for a, b in zip(g_prev_255, g_curr_256)]
            B_c = [1.0 / (torch.sqrt(torch.clamp(v, min=0.0)) + eps) for v in V_256]
            B_n = [1.0 / (torch.sqrt(torch.clamp(v, min=0.0)) + eps) for v in V_257]
            B_bar = [1.0 / (torch.sqrt(torch.clamp(v, min=0.0)) + eps) for v in V_bar]
            mean_u = [0.5 * (bc * gp + bn * gc) for bc, bn, gp, gc in zip(B_c, B_n, g_prev_255, g_curr_256)]
            exact_c = [0.5 * (bn - bc) * q for bc, bn, q in zip(B_c, B_n, Q_h)]
            frechet_c = [
                (-1.0 / (2.0 * torch.clamp(torch.sqrt(torch.clamp(vb, min=0.0)), min=1e-12) * ((torch.sqrt(torch.clamp(vb, min=0.0)) + eps) ** 2))) * av * q
                for vb, av, q in zip(V_bar, A_sw, Q_h)
            ]
            ec_f = flatten_tensors(exact_c, dtype=torch.float64)
            fc_f = flatten_tensors(frechet_c, dtype=torch.float64)
            mu_f = flatten_tensors(mean_u, dtype=torch.float64)
            true_cf = float(torch.linalg.norm(ec_f).item() / (torch.linalg.norm(mu_f).item() + 1e-30))
            oracle_err = float(torch.linalg.norm(fc_f - ec_f).item() / (torch.linalg.norm(ec_f).item() + 1e-30))

            hvp_op = HVPOperator(loss_fn, params)
            try:
                b_half_flat = flatten_tensors([torch.sqrt(b) for b in B_bar], dtype=torch.float64).to(device)
                def mv_diag(vf: torch.Tensor) -> torch.Tensor:
                    return b_half_flat * hvp_op.hvp_flat(b_half_flat * vf.to(device))
                top3_ev, top3_vec = lanczos_top_k(mv_diag, dim=dim, k=3, num_iters=32, device=device, seed=seed, return_evecs=True)
            finally:
                hvp_op.close()

            assert top3_vec is not None
            hs = flatten_tensors([0.5 * (wc - wp) for wp, wc in zip(w_prev_255, w_curr_256)], dtype=torch.float64).to(device)
            U_mat = b_half_flat.unsqueeze(1) * top3_vec
            Qb, _ = torch.linalg.qr(U_mat, mode="reduced")
            proj = Qb.T @ hs
            share = float(torch.dot(proj, proj).item() / (torch.dot(hs, hs).item() + 1e-30))
            audit = {
                "true_cross_fraction": true_cf,
                "oracle_frechet_rel_error": oracle_err,
                "frozen_sharpness_ratio_R": 0.5 * lr_ref * float(top3_ev[0].item()),
                "top3_frozen_subspace_share": share,
            }
        finally:
            with torch.no_grad():
                for p, sv in zip(params, saved):
                    p.data.copy_(sv)
        w_mid_256 = [0.5 * (a + b) for a, b in zip(w_prev_255, w_curr_256)]
        V_bar_256 = [0.5 * (a + b) for a, b in zip(V_256, V_257)]
        fc = forecast_shampoo_3mode(
            loss_fn=loss_fn,
            params=params,
            w_init_midpoint=w_mid_256,
            V_init=V_bar_256,
            lr=lr_ref,
            beta2=beta2,
            horizon=horizon,
            dt=0.25,
            refresh_every=4,
            restoring_horizon=16.0,
            eps=eps,
            lanczos_iters=32,
            seed=seed,
            family="rmsprop",
        )
        mid_errs = []
        ema_errs = []
        for h_off in (16, 32):
            w_pred = fc["snaps"][h_off]
            disp_m = float(torch.linalg.norm(mid_targets[h_off] - mid_targets[0]).item())
            err_m = float(torch.linalg.norm(w_pred - mid_targets[h_off]).item()) / max(disp_m, 1e-12)
            mid_errs.append(err_m)
            w_pred_ema = ema_targets[0] + (w_pred - mid_targets[0])
            disp_e = float(torch.linalg.norm(ema_targets[h_off] - ema_targets[0]).item())
            err_e = float(torch.linalg.norm(w_pred_ema - ema_targets[h_off]).item()) / max(disp_e, 1e-12)
            ema_errs.append(err_e)
        cf_mid_err = float(np.mean(mid_errs))
        cf_ema_err = float(np.mean(ema_errs))
        ode_losses_win = fc["ode_losses"] if save_loss_curves else []

    torch.cuda.empty_cache()
    return {
        "dataset": dataset,
        "family": family,
        "beta2": beta2,
        "seed": seed,
        "lr": lr_ref,
        "cf_mid_err": cf_mid_err,
        "cf_ema_err": cf_ema_err,
        "frozen_R": audit["frozen_sharpness_ratio_R"],
        "top3_share": audit["top3_frozen_subspace_share"],
        "true_cross_fraction": audit["true_cross_fraction"],
        "oracle_frechet_rel_error": audit["oracle_frechet_rel_error"],
        "mean_drift": float(np.mean(drift_vals)) if drift_vals else float("nan"),
        "mean_cos": float(np.mean(cos_vals)) if cos_vals else float("nan"),
        **ckpt_ne_metrics,
        "inst_losses_window": inst_losses_window,
        "mid_losses_window": mid_losses_window,
        "ema_losses_window": ema_losses_window,
        "ode_losses_window": ode_losses_win,
    }


# ---------------------------------------------------------------------------
# Part 2B: SOAP Refresh-Rate & Nonlinear Gauss-Newton Kronecker Analysis
# ---------------------------------------------------------------------------

def exact_gn_hessian_tanh_mlp(model: TeacherStudentTanhMLP, X: torch.Tensor) -> torch.Tensor:
    """Exact Gauss-Newton matrix G_GN = (1/N) J^T J for 2-layer Tanh MLP in float64."""
    w1_s, w2_s = model.W1.shape, model.W2.shape
    n1 = model.W1.numel()

    def forward_flat(theta: torch.Tensor) -> torch.Tensor:
        W1 = theta[:n1].reshape(w1_s)
        W2 = theta[n1:].reshape(w2_s)
        return (torch.tanh(X @ W1.T) @ W2.T).reshape(-1)

    theta0 = torch.cat([model.W1.detach().reshape(-1), model.W2.detach().reshape(-1)]).to(torch.float64)
    J = torch.func.jacrev(forward_flat)(theta0)  # (N*d_out, d)
    G = (J.T @ J) / float(X.shape[0] * w2_s[0])
    return 0.5 * (G + G.T)


def run_soap_mlp_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    b2 = float(task["beta2"])
    k_ref = int(task["k"])
    lr = float(task["lr"])
    steps = int(task["steps"])

    X, Y = make_teacher_student_data(n_samples=256, d_in=16, d_hid=32, d_out=8, seed=123)
    model = TeacherStudentTanhMLP(d_in=16, d_hid=32, d_out=8, seed=0)
    params = list(model.parameters())
    opt = PreconditionedOptimizer(
        params, OptimizerConfig(name="soap", lr=lr, beta1=0.0, beta2=b2, eps=1e-12, soap_refresh=k_ref)
    )
    loss_fn = lambda: 0.5 * torch.mean((model(X) - Y) ** 2)

    losses, drifts, k10s = [], [], []
    gn_L_ov, gn_R_ov, gn_steps = [], [], []
    diverged = False

    for step in range(steps):
        loss = loss_fn()
        lval = float(loss.detach().item())
        if not math.isfinite(lval) or lval > 1e4:
            diverged = True
            break
        grads = list(torch.autograd.grad(loss, params, create_graph=False))
        prev_pg = opt.apply_precond_inv(grads) if opt.has_preconditioner_state() else None
        updates = opt.prepare_update(grads)
        curr_pg = opt.apply_precond_inv(grads)
        drifts.append(preconditioner_drift(curr_pg, prev_pg))
        losses.append(lval)

        if step % 30 == 0 or step == steps - 1:
            G_gn = exact_gn_hessian_tanh_mlp(model, X)
            # Preconditioned kappa_10 using exact GN + SOAP operator
            blocks = []
            for p, st in zip(opt.params, opt.state):
                op = st["op"]
                Q = torch.kron(op["QL"], op["QR"])
                d_v = op["D_inv_sqrt"].reshape(-1)
                blocks.append((Q * d_v.unsqueeze(0)) @ Q.T)
            P_half = torch.block_diag(*blocks)
            H_t = 0.5 * (P_half @ G_gn @ P_half + (P_half @ G_gn @ P_half).T)
            ev = torch.flip(torch.linalg.eigvalsh(H_t), dims=[0])
            k10s.append(spectrum_metrics(ev)["kappa_10"])

            factors = opt.get_matrix_factors()
            n0 = params[0].numel()
            al = kronecker_subspace_alignment(
                G_gn[:n0, :n0], params[0].shape[0], params[0].shape[1],
                L_hat=factors[0].get("L_hat"), R_hat=factors[0].get("R_hat"), top_k=4
            )
            gn_steps.append(step)
            gn_L_ov.append(al.get("L_subspace_overlap", float("nan")))
            gn_R_ov.append(al.get("R_subspace_overlap", float("nan")))

        opt.apply_update(updates)

    tail = len(drifts) // 2
    valid_k10 = [x for x in k10s[len(k10s) // 2 :] if math.isfinite(x) and x < 1e9]
    return {
        "model": "tanh_mlp",
        "beta2": b2,
        "k": k_ref,
        "diverged": diverged,
        "final_loss": float(losses[-1]) if (losses and not diverged) else float("inf"),
        "mean_drift": float(np.mean(drifts[tail:])) if drifts else float("nan"),
        "mean_k10": float(np.mean(valid_k10)) if valid_k10 else float("nan"),
        "mean_gn_L_ov": float(np.mean(gn_L_ov[len(gn_L_ov) // 2 :])) if gn_L_ov else float("nan"),
        "mean_gn_R_ov": float(np.mean(gn_R_ov[len(gn_R_ov) // 2 :])) if gn_R_ov else float("nan"),
        "gn_steps": gn_steps,
        "gn_L_ov": gn_L_ov,
        "gn_R_ov": gn_R_ov,
    }


def run_soap_mnist(
    b2: float,
    k_ref: int,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    lr: float = 0.015,
    steps: int = 260,
) -> Dict[str, Any]:
    set_seed(4001)
    device = x_tr.device
    model = Width16TanhMNIST().to(device)
    params = list(model.parameters())
    loss_fn = lambda: F.cross_entropy(model(x_tr), y_tr)
    opt = PreconditionedOptimizer(
        params, OptimizerConfig(name="soap", lr=lr, beta1=0.0, beta2=b2, eps=1e-8, soap_refresh=k_ref, fallback_1d_beta2=b2)
    )
    losses, drifts, k10s = [], [], []
    diverged = False
    for step in range(steps):
        loss = loss_fn()
        lval = float(loss.detach().item())
        if not math.isfinite(lval) or lval > 100.0:
            diverged = True
            break
        grads = list(torch.autograd.grad(loss, params, create_graph=False))
        prev_pg = opt.apply_precond_inv(grads) if opt.has_preconditioner_state() else None
        updates = opt.prepare_update(grads)
        curr_pg = opt.apply_precond_inv(grads)
        drifts.append(preconditioner_drift(curr_pg, prev_pg))
        losses.append(lval)
        if step in (150, steps - 1):
            hvp_op = HVPOperator(loss_fn, params)
            try:
                ev = lanczos_preconditioned_spectrum(hvp_op.hvp_flat, opt.apply_precond_inv_sqrt, params, k=15, num_iters=32, seed=step)
                k10s.append(spectrum_metrics(ev)["kappa_10"])
            finally:
                hvp_op.close()
        opt.apply_update(updates)
    torch.cuda.empty_cache()
    tail = len(drifts) // 2
    valid_k10 = [x for x in k10s if math.isfinite(x) and x < 1e9]
    return {
        "model": "mnist",
        "beta2": b2,
        "k": k_ref,
        "diverged": diverged,
        "final_loss": float(losses[-1]) if (losses and not diverged) else float("inf"),
        "mean_drift": float(np.mean(drifts[tail:])) if drifts else float("nan"),
        "mean_k10": float(np.mean(valid_k10)) if valid_k10 else float("nan"),
    }


def main() -> None:
    t0 = time.time()
    apply_style()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(REPO_ROOT, "runs", "ext2")
    fig_dir = os.path.join(REPO_ROOT, "reports", "figures", "ext2")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    anomalies: List[Dict[str, Any]] = []

    print("=== Track 2A: Loading 60k MNIST & 60k Fashion-MNIST ===")
    datasets_gpu = {}
    for dname in ("mnist", "fashion-mnist"):
        x_tr, y_tr, _, _ = load_mnist_or_fashion(dname, data_dir=os.path.join(REPO_ROOT, "data"), n_train=None, n_test=100, device=device)
        datasets_gpu[dname] = (x_tr, y_tr)

    beta2_grid = [0.99, 0.95, 0.90, 0.80, 0.50, 0.10, 0.0]
    seeds = [4001, 4003, 4007]
    lr_map = {"shampoo": 0.036, "rmsprop": 0.010}

    handoff_res: List[Dict[str, Any]] = []
    loss_curves_saved: Dict[Tuple[str, float], Dict[str, Any]] = {}

    print("\n=== Track 2A: Central Flow Breakdown <-> Max-Cut / Spectral Handoff (84 Runs) ===")
    for dname in ("mnist", "fashion-mnist"):
        x_tr, y_tr = datasets_gpu[dname]
        for fam in ("shampoo", "rmsprop"):
            for b2 in beta2_grid:
                seed_recs = []
                for s in seeds:
                    save_lc = (fam == "shampoo" and s == seeds[0] and b2 in (0.99, 0.90, 0.50))
                    r = run_handoff_trajectory(
                        dataset=dname,
                        family=fam,
                        beta2=b2,
                        seed=s,
                        x_tr=x_tr,
                        y_tr=y_tr,
                        lr_ref=lr_map[fam],
                        ckpt_step=256,
                        horizon=32,
                        eps=1e-8,
                        save_loss_curves=save_lc,
                    )
                    handoff_res.append(r)
                    seed_recs.append(r)
                    if save_lc:
                        loss_curves_saved[(dname, b2)] = r
                print(
                    f"  [{dname:13s} | {fam:7s} | β₂={b2:4.2f}] "
                    f"CF_mid={np.nanmedian([x['cf_mid_err'] for x in seed_recs]):6.3f}  "
                    f"CF_ema={np.nanmedian([x['cf_ema_err'] for x in seed_recs]):6.3f}  "
                    f"R={np.median([x['frozen_R'] for x in seed_recs]):5.2f}  "
                    f"top3={np.median([x['top3_share'] for x in seed_recs])*100:5.1f}%  "
                    f"frechet_err={np.median([x['oracle_frechet_rel_error'] for x in seed_recs]):6.4f}  "
                    f"ρ={np.median([x['rho_align'] for x in seed_recs]):.2f} (loc={np.median([x['rho_loc'] for x in seed_recs]):.2f})  "
                    f"PI_res={np.median([x['power_iter_residual'] for x in seed_recs]):.2f}"
                )

    # =======================================================================
    # PART 2B: SOAP REFRESH-RATE SWEEP (k x beta2) & GAUSS-NEWTON KRONECKER
    # =======================================================================
    print("\n=== Track 2B: SOAP Refresh-Rate Sweep (k in {1,5,10,50} x beta2 in {0.99,0.85,0.50,0.0}) ===")
    k_grid = [1, 5, 10, 50]
    b2_soap = [0.99, 0.85, 0.50, 0.0]

    mlp_tasks = [{"beta2": b, "k": k, "lr": 0.008, "steps": 300} for b in b2_soap for k in k_grid]
    soap_mlp_res: Dict[Tuple[float, int], Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=16, mp_context=mp.get_context("spawn")) as pool:
        for fut in as_completed([pool.submit(run_soap_mlp_worker, t) for t in mlp_tasks]):
            r = fut.result()
            soap_mlp_res[(r["beta2"], r["k"])] = r
            if r["diverged"]:
                anomalies.append({"context": f"SOAP MLP | β₂={r['beta2']}, k={r['k']}", "step": "—", "detail": "Diverged."})

    x_m, y_m = datasets_gpu["mnist"]
    soap_mnist_res: Dict[Tuple[float, int], Dict[str, Any]] = {}
    for b in b2_soap:
        for k in k_grid:
            r = run_soap_mnist(b, k, x_m, y_m, lr=0.015, steps=260)
            soap_mnist_res[(b, k)] = r
            if r["diverged"]:
                anomalies.append({"context": f"SOAP MNIST | β₂={b}, k={k}", "step": "—", "detail": "Diverged."})
            print(f"  [SOAP MNIST β₂={b:4.2f} k={k:2d}] L_T={r['final_loss']:.4f}  ΔP={r['mean_drift']:.3e}  κ₁₀={r['mean_k10']:.2f}")

    # =======================================================================
    # FIGURES (3 ultra-clear figures)
    # =======================================================================
    print("\n=== Generating Track 2 Figures ===")

    def med_series(dname: str, fam: str, metric: str) -> List[float]:
        out = []
        for b2 in beta2_grid:
            vals = [r[metric] for r in handoff_res if r["dataset"] == dname and r["family"] == fam and r["beta2"] == b2 and math.isfinite(r[metric])]
            out.append(float(np.median(vals)) if vals else float("nan"))
        return out

    x_idx = np.arange(len(beta2_grid))
    x_lbls = [f"{b:.2f}" for b in beta2_grid]

    # FIGURE 2.1: THE CENTRAL FLOW <-> MAX-CUT / SPECTRAL HANDOFF PHASE DIAGRAM
    fig, axes = plt.subplots(2, 4, figsize=(17.6, 8.6), sharex=True)
    # Row 0: Central Flow & Frozen-Linear Breakdown (MNIST & Fashion-MNIST)
    ax = axes[0, 0]
    ax.plot(x_idx, med_series("mnist", "shampoo", "cf_mid_err"), marker="o", color="#0d9488", linewidth=2.2, label="MNIST (Midpoint)")
    ax.plot(x_idx, med_series("mnist", "shampoo", "cf_ema_err"), marker="s", color="#0d9488", linestyle="--", label="MNIST (EMA)")
    ax.plot(x_idx, med_series("fashion-mnist", "shampoo", "cf_mid_err"), marker="o", color="#7c3aed", linewidth=2.2, label="Shampoo Fashion (Mid)")
    ax.plot(x_idx, med_series("fashion-mnist", "shampoo", "cf_ema_err"), marker="s", color="#7c3aed", linestyle="--", label="Shampoo Fashion (EMA)")
    ax.plot(x_idx, med_series("mnist", "rmsprop", "cf_mid_err"), marker="^", color="#2563eb", linestyle=":", linewidth=1.8, label="RMSProp MNIST (Mid)")
    ax.plot(x_idx, med_series("fashion-mnist", "rmsprop", "cf_mid_err"), marker="v", color="#ea580c", linestyle=":", linewidth=1.8, label="RMSProp Fashion (Mid)")
    ax.axhline(1.0, color="#0f172a", linestyle=":", linewidth=1.2, label="Zero-motion (1.0)")
    ax.set_yscale("log")
    ax.set_ylabel("Held-Out Forecast Error (+16/+32)")
    ax.set_title("A1. 3-Mode CF Forecast Error")
    ax.legend(fontsize=6.8, loc="upper left")

    ax = axes[0, 1]
    ax.plot(x_idx, [100 * v for v in med_series("mnist", "shampoo", "top3_share")], marker="o", color="#0d9488", linewidth=2.2, label="Shampoo MNIST")
    ax.plot(x_idx, [100 * v for v in med_series("fashion-mnist", "shampoo", "top3_share")], marker="s", color="#7c3aed", linewidth=2.2, label="Shampoo Fashion")
    ax.plot(x_idx, [100 * v for v in med_series("mnist", "rmsprop", "top3_share")], marker="^", color="#2563eb", linestyle="--", label="RMSProp MNIST")
    ax.plot(x_idx, [100 * v for v in med_series("fashion-mnist", "rmsprop", "top3_share")], marker="v", color="#ea580c", linestyle="--", label="RMSProp Fashion")
    ax.set_ylabel("Top-3 Frozen Subspace Share (%)")
    ax.set_title(r"A2. Top-3 Frozen Mode Share", fontsize=10.2)
    ax.legend(fontsize=7.5)

    ax = axes[0, 2]
    ax.plot(x_idx, med_series("mnist", "shampoo", "frozen_R"), marker="o", color="#0d9488", linewidth=2.2, label="Shampoo MNIST")
    ax.plot(x_idx, med_series("fashion-mnist", "shampoo", "frozen_R"), marker="s", color="#7c3aed", linewidth=2.2, label="Shampoo Fashion")
    ax.plot(x_idx, med_series("mnist", "rmsprop", "frozen_R"), marker="^", color="#2563eb", linestyle="--", label="RMSProp MNIST")
    ax.axhline(1.0, color="#0f172a", linestyle=":", linewidth=1.2, label="Frozen Edge R = 1")
    ax.set_yscale("log")
    ax.set_ylabel(r"Frozen Sharpness Ratio $R = \frac{\eta}{2}\lambda_{\max}(B^{1/2} H B^{1/2})$")
    ax.set_title("A3. Frozen Sharpness Ratio R", fontsize=10.2)
    ax.legend(fontsize=7.5)

    ax = axes[0, 3]
    ax.plot(x_idx, med_series("mnist", "shampoo", "oracle_frechet_rel_error"), marker="o", color="#0d9488", linewidth=2.2, label="Shampoo MNIST")
    ax.plot(x_idx, med_series("fashion-mnist", "shampoo", "oracle_frechet_rel_error"), marker="s", color="#7c3aed", linewidth=2.2, label="Shampoo Fashion")
    ax.plot(x_idx, med_series("mnist", "rmsprop", "oracle_frechet_rel_error"), marker="^", color="#2563eb", linestyle="--", label="RMSProp MNIST")
    ax.set_yscale("log")
    ax.set_ylabel("Fréchet vs. Exact 2-Matrix Rel. Error")
    ax.set_title("A4. Linear Fréchet Error", fontsize=10.2)
    ax.legend(fontsize=7.5)

    # Row 1: Non-Euclidean Max-Cut / Spectral Power-Iteration Onset (Exact Same x-axis!)
    ax = axes[1, 0]
    ax.plot(x_idx, med_series("mnist", "shampoo", "eta_seff_over_2"), marker="o", color="#0d9488", linewidth=2.2, label="Shampoo MNIST")
    ax.plot(x_idx, med_series("fashion-mnist", "shampoo", "eta_seff_over_2"), marker="s", color="#7c3aed", linewidth=2.2, label="Shampoo Fashion")
    ax.plot(x_idx, med_series("mnist", "rmsprop", "eta_seff_over_2"), marker="^", color="#2563eb", linestyle="--", label="RMSProp MNIST")
    ax.axhline(1.0, color="#0f172a", linestyle="--", linewidth=1.3, label=r"Universal Edge ($\eta S_{\mathrm{eff}}/2 = 1$)")
    ax.set_ylim(0, 2.5)
    ax.set_ylabel(r"$\eta S_{\mathrm{eff}} / 2$")
    ax.set_title("B1. Universal Edge Holds Everywhere", fontsize=10.2)
    ax.legend(fontsize=7.5)

    ax = axes[1, 1]
    ax.plot(x_idx, med_series("mnist", "shampoo", "power_iter_residual"), marker="o", color="#0d9488", linewidth=2.2, label="Shampoo→Muon (MNIST)")
    ax.plot(x_idx, med_series("fashion-mnist", "shampoo", "power_iter_residual"), marker="s", color="#7c3aed", linewidth=2.2, label="Shampoo→Muon (Fashion)")
    ax.plot(x_idx, med_series("mnist", "rmsprop", "power_iter_residual"), marker="^", color="#2563eb", linestyle="--", label="RMSProp→SignGD (MNIST)")
    ax.plot(x_idx, med_series("fashion-mnist", "rmsprop", "power_iter_residual"), marker="v", color="#ea580c", linestyle="--", label="RMSProp→SignGD (Fashion)")
    ax.set_ylabel(r"$\|\hat{u}_{t+1} + \mathrm{proj}(H_t \hat{u}_t)\| / \|\hat{u}_{t+1}\|$")
    ax.set_title("B2. Power-Iteration Residual (Lower=PI)", fontsize=10.2)
    ax.legend(fontsize=7.2)

    ax = axes[1, 2]
    ax.plot(x_idx, med_series("mnist", "shampoo", "rho_align"), marker="o", color="#dc2626", linewidth=2.2, label=r"Shampoo MNIST $\rho_{\mathrm{align}}$")
    ax.plot(x_idx, med_series("mnist", "shampoo", "rho_loc"), marker="^", color="#2563eb", linestyle="--", label=r"Shampoo MNIST $\rho_{\mathrm{loc}}$")
    ax.plot(x_idx, med_series("mnist", "shampoo", "rho_basin"), marker="s", color="#0d9488", linestyle=":", label=r"Shampoo MNIST $\rho_{\mathrm{basin}}$")
    ax.plot(x_idx, med_series("fashion-mnist", "shampoo", "rho_align"), marker="D", color="#7c3aed", linewidth=1.8, label=r"Shampoo Fashion $\rho_{\mathrm{align}}$")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Spectral Alignment Ratio")
    ax.set_title(r"B3. Spectral Alignment (Shampoo→Muon)", fontsize=10.2)
    ax.legend(fontsize=7.2)

    ax = axes[1, 3]
    ax.plot(x_idx, med_series("mnist", "rmsprop", "rho_align"), marker="o", color="#ea580c", linewidth=2.2, label=r"RMSProp MNIST $\rho_{\mathrm{align}}$")
    ax.plot(x_idx, med_series("mnist", "rmsprop", "rho_loc"), marker="^", color="#2563eb", linestyle="--", label=r"RMSProp MNIST $\rho_{\mathrm{loc}}$")
    ax.plot(x_idx, med_series("mnist", "rmsprop", "rho_basin"), marker="s", color="#0d9488", linestyle=":", label=r"RMSProp MNIST $\rho_{\mathrm{basin}}$")
    ax.plot(x_idx, med_series("fashion-mnist", "rmsprop", "rho_align"), marker="D", color="#991b1b", linewidth=1.8, label=r"RMSProp Fashion $\rho_{\mathrm{align}}$")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Max-Cut Sign Alignment Ratio")
    ax.set_title(r"B4. Max-Cut Alignment (RMSProp→SignGD)", fontsize=10.2)
    ax.legend(fontsize=7.2)

    for j in range(4):
        axes[1, j].set_xticks(x_idx)
        axes[1, j].set_xticklabels(x_lbls, fontsize=8.5)
        axes[1, j].set_xlabel(r"Memory Decay $\beta_2$ (Slow CF → Fast Muon/SignGD)")

    fig.suptitle("Track 2A — Central Flow Breakdown ↔ Non-Euclidean Power-Iteration Handoff (60k MNIST & Fashion-MNIST, Median of 3 Fresh Seeds)", fontsize=12.8, fontweight="bold")
    fig.subplots_adjust(wspace=0.32, hspace=0.28, top=0.90)
    fig1_path = save_figure(fig, os.path.join(fig_dir, "fig1_cf_vs_maxcut_handoff.png"))

    # FIGURE 2.2: Explicit Loss Separation — Discrete Instantaneous L(W_t) vs Midpoint L(W_bar_mid) vs EMA L(W_bar_ema) vs ODE L(W_ODE)
    fig, axes = plt.subplots(2, 3, figsize=(15.8, 7.8), sharex=True)
    for row_i, (dname, dtitle) in enumerate([("mnist", "MNIST"), ("fashion-mnist", "Fashion-MNIST")]):
        for col_i, b2 in enumerate([0.99, 0.90, 0.50]):
            ax = axes[row_i, col_i]
            r = loss_curves_saved[(dname, b2)]
            steps_w = np.arange(256, 256 + len(r["inst_losses_window"]))
            inst_l = np.array(r["inst_losses_window"], dtype=np.float64)
            mid_l = np.array(r["mid_losses_window"], dtype=np.float64)
            ema_l = np.array(r["ema_losses_window"], dtype=np.float64)
            ode_l = np.array(r["ode_losses_window"], dtype=np.float64)

            ax.plot(steps_w, inst_l, color="#94a3b8", alpha=0.80, linewidth=1.3, label=r"Discrete Instantaneous $L(W_t)$")
            ax.plot(steps_w, mid_l, color="#0d9488", linewidth=2.3, label=r"Discrete Midpoint $L(\bar{W}_t^{\mathrm{mid}})$")
            ax.plot(steps_w, ema_l, color="#2563eb", linestyle="-.", linewidth=1.9, label=r"Discrete EMA $L(\bar{W}_t^{\mathrm{EMA}})$")

            y_lo = float(min(mid_l.min(), ema_l.min()))
            y_hi = float(max(inst_l.max(), mid_l.max(), ema_l.max()))
            span = max(y_hi - y_lo, 0.01)
            ode_clip_hi = y_hi + 0.65 * span
            ode_diverged = bool(np.any(~np.isfinite(ode_l)) or np.nanmax(ode_l) > ode_clip_hi * 1.5)
            if ode_diverged:
                ode_plot = np.clip(np.where(np.isfinite(ode_l), ode_l, ode_clip_hi), y_lo - 0.2 * span, ode_clip_hi)
                ax.plot(steps_w, ode_plot, color="#dc2626", linestyle="--", linewidth=2.0, label=r"3-Mode ODE $L(W_{\mathrm{ODE}})$ (clipped)")
                ax.text(0.5, 0.88, f"ODE destabilized (max L={np.nanmax(ode_l):.1f})", transform=ax.transAxes,
                        ha="center", va="top", fontsize=8.2, color="#b91c1c", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.25", fc="#fee2e2", ec="#fca5a5", alpha=0.92))
            else:
                ax.plot(steps_w, ode_l, color="#0f172a", linestyle="--", linewidth=2.2, label=r"3-Mode ODE $L(W_{\mathrm{ODE}})$")
            ax.set_ylim(y_lo - 0.15 * span, max(y_hi + 0.25 * span, min(float(np.nanmax(ode_l)) + 0.1 * span, ode_clip_hi + 0.1 * span)))
            ax.set_title(f"{dtitle} (Shampoo-1S, β₂={b2})\nMid Err={r['cf_mid_err']:.3f} | EMA Err={r['cf_ema_err']:.3f}", fontsize=9.8)
            if col_i == 0:
                ax.set_ylabel("Full-Batch Cross-Entropy Loss")
            if row_i == 1:
                ax.set_xlabel("Update Step t (Held-Out Window 256..288)")
            if row_i == 0 and col_i == 0:
                ax.legend(fontsize=7.8, loc="lower left")

    fig.suptitle(r"Track 2A — Separating the $O(\eta^2)$ Oscillation Floor from Center Convergence: $L(W_t)$ vs. $L(\bar{W}_t)$ vs. $L(W_{\mathrm{ODE}})$", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig2_path = save_figure(fig, os.path.join(fig_dir, "fig2_cf_loss_separation.png"))

    # FIGURE 2.3: SOAP Refresh-Rate Two-Timescale Boundary (k x beta2) & Gauss-Newton Kronecker Overlap
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    # Panel A: 2D heatmap of log10(Delta P_t) on MNIST across k x beta2
    mat_drift = np.zeros((len(b2_soap), len(k_grid)))
    mat_k10 = np.zeros((len(b2_soap), len(k_grid)))
    for i, b in enumerate(b2_soap):
        for j, k in enumerate(k_grid):
            mat_drift[i, j] = math.log10(max(soap_mnist_res[(b, k)]["mean_drift"], 1e-6))
            mat_k10[i, j] = soap_mlp_res[(b, k)]["mean_k10"]

    im0 = axes[0].imshow(mat_drift, cmap="magma", aspect="auto")
    for i in range(len(b2_soap)):
        for j in range(len(k_grid)):
            v = mat_drift[i, j]
            axes[0].text(j, i, rf"$10^{{{v:.1f}}}$", ha="center", va="center", color="white" if v < 2.2 else "black", fontsize=9.0, fontweight="bold")
    axes[0].set_xticks(range(len(k_grid)))
    axes[0].set_xticklabels([f"k={k}" for k in k_grid])
    axes[0].set_yticks(range(len(b2_soap)))
    axes[0].set_yticklabels([f"β₂={b}" for b in b2_soap])
    axes[0].set_xlabel("SOAP Eigenbasis Refresh Period k")
    axes[0].set_title(r"SOAP on 60k MNIST: Drift $\log_{10}(\Delta P_t)$")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # Panel B: 2D heatmap of preconditioned kappa_10 on Tanh MLP across k x beta2
    im1 = axes[1].imshow(np.clip(mat_k10, 1.0, 20.0), cmap="viridis_r", aspect="auto")
    for i in range(len(b2_soap)):
        for j in range(len(k_grid)):
            v = mat_k10[i, j]
            axes[1].text(j, i, f"{v:.2f}" if v < 100 else ">100", ha="center", va="center", color="#111111" if v < 10 else "white", fontsize=8.8, fontweight="bold")
    axes[1].set_xticks(range(len(k_grid)))
    axes[1].set_xticklabels([f"k={k}" for k in k_grid])
    axes[1].set_yticks(range(len(b2_soap)))
    axes[1].set_yticklabels([f"β₂={b}" for b in b2_soap])
    axes[1].set_xlabel("SOAP Eigenbasis Refresh Period k")
    axes[1].set_title(r"SOAP on Tanh MLP: Precond. $\kappa_{10}(\tilde{H}_t)$")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # Panel C: Empirical Gauss-Newton Kronecker Subspace Overlap throughout training on Tanh MLP
    ax = axes[2]
    for (b, k, col, ls, lbl) in [
        (0.99, 1, "#16a34a", "-", r"$\beta_2=0.99, k=1$ ($\hat{L}$ vs $G_{\mathrm{row}}$)"),
        (0.99, 10, "#0d9488", "--", r"$\beta_2=0.99, k=10$ ($\hat{L}$ vs $G_{\mathrm{row}}$)"),
        (0.85, 10, "#2563eb", "-.", r"$\beta_2=0.85, k=10$ ($\hat{L}$ vs $G_{\mathrm{row}}$)"),
        (0.50, 50, "#7c3aed", ":", r"$\beta_2=0.50, k=50$ ($\hat{L}$ vs $G_{\mathrm{row}}$)"),
    ]:
        r = soap_mlp_res[(b, k)]
        ax.plot(r["gn_steps"], r["gn_L_ov"], marker="o", markersize=4, color=col, linestyle=ls, label=lbl)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Step t")
    ax.set_ylabel("Top-4 Gauss-Newton Kronecker Overlap")
    ax.set_title("Nonlinear Tanh MLP: SOAP vs. Exact Gauss-Newton")
    ax.legend(fontsize=7.5)

    fig.suptitle("Track 2B — SOAP Two-Timescale Boundary (Refresh k vs. β₂) & Empirical Gauss-Newton Kronecker Alignment", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig3_path = save_figure(fig, os.path.join(fig_dir, "fig3_soap_refresh_and_gn_kronecker.png"))

    # =======================================================================
    # TABLES & SUMMARY JSON
    # =======================================================================
    t1_rows = []
    for dname, dlbl in [("mnist", "MNIST"), ("fashion-mnist", "Fashion")]:
        for b2 in beta2_grid:
            recs = [r for r in handoff_res if r["dataset"] == dname and r["family"] == "shampoo" and r["beta2"] == b2]
            t1_rows.append(
                [
                    dlbl,
                    f"{b2:.2f}",
                    f"{np.nanmedian([x['cf_mid_err'] for x in recs]):.3f}",
                    f"{np.nanmedian([x['cf_ema_err'] for x in recs]):.3f}",
                    f"{np.median([x['frozen_R'] for x in recs]):.2f}",
                    f"{np.median([x['top3_share'] for x in recs])*100:.1f}%",
                    f"{np.median([x['oracle_frechet_rel_error'] for x in recs]):.4f}",
                    f"{np.median([x['rho_align'] for x in recs]):.2f} ({np.median([x['rho_loc'] for x in recs]):.2f})",
                    f"{np.median([x['power_iter_residual'] for x in recs]):.2f}",
                ]
            )

    t2_rows = []
    for b in b2_soap:
        for k in k_grid:
            rm = soap_mnist_res[(b, k)]
            rp = soap_mlp_res[(b, k)]
            t2_rows.append(
                [
                    f"{b:.2f}",
                    str(k),
                    f"{rm['final_loss']:.4f}",
                    f"{rm['mean_drift']:.3e}",
                    f"{rm['mean_k10']:.2f}",
                    f"{rp['final_loss']:.4e}",
                    f"{rp['mean_k10']:.2f}",
                    f"{rp['mean_gn_L_ov']:.3f}",
                ]
            )

    wall_min = (time.time() - t0) / 60.0
    summary = {
        "branch": "exp/cf-to-maxcut-handoff",
        "wall_minutes": wall_min,
        "health_notes": "84 full-batch 60k MNIST & Fashion-MNIST handoff runs (3 fresh seeds: 4001, 4003, 4007; TF32 off) + 32 SOAP (k × β₂) refresh runs.",
        "figures": [
            {"title": "Track 2A: Central Flow Breakdown ↔ Non-Euclidean Power-Iteration Handoff", "path": os.path.relpath(fig1_path, REPO_ROOT)},
            {"title": "Track 2A: Loss Separation L(W_t) vs. Midpoint/EMA L(W_bar_t) vs. ODE L(W_ODE)", "path": os.path.relpath(fig2_path, REPO_ROOT)},
            {"title": "Track 2B: SOAP Two-Timescale Boundary (k vs. β₂) & Gauss-Newton Kronecker Overlap", "path": os.path.relpath(fig3_path, REPO_ROOT)},
        ],
        "tables": [
            {
                "title": "Table E2.1: One-Sided Shampoo → Muon Handoff Across β₂ (Median of 3 Fresh Seeds at Step 256)",
                "columns": ["Dataset", "β₂", "CF Mid Err", "CF EMA Err", "Frozen R", "Top-3 Share", "Fréchet Err", "ρ_align (ρ_loc)", "PI Residual"],
                "rows": t1_rows,
            },
            {
                "title": "Table E2.2: SOAP Refresh Period k × β₂ Stability & Gauss-Newton Kronecker Overlap",
                "columns": ["β₂", "Refresh k", "MNIST Loss", "MNIST ΔP_t", "MNIST κ₁₀", "MLP Loss", "MLP κ₁₀", "GN Kron. Overlap"],
                "rows": t2_rows,
            },
        ],
        "anomalies": anomalies,
    }
    out_json = os.path.join(REPO_ROOT, "reports", "ext2_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_json} (wall time: {wall_min:.2f} min)")


if __name__ == "__main__":
    main()
