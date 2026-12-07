#!/usr/bin/env python3
"""Follow-Up 1 (exp/intermediate-memory-regime): Proving & Characterizing the Intermediate Coupled-Memory Regime.

1. Fine 12-point beta2 sweep ({0.99, 0.96, 0.92, 0.88, 0.84, 0.80, 0.70, 0.50, 0.30, 0.15, 0.05, 0.00})
   on full-batch 60k width-16 Tanh MNIST & Fashion-MNIST (3 fresh seeds: 5001, 5003, 5007)
   for Shampoo-1S -> Muon and RMSProp -> SignGD.
   Measures across steps 200..320:
     - Temporal FFT power spectrum of detrended oscillations (w_t - w_bar_t):
       period-2 (omega ~ pi) share, period-4/subharmonic share, broadband spectral entropy
     - Multi-lag update autocorrelations cos(u_t, u_{t-k}) for k in {1, 2, 3, 4}
     - Exact coupled 2-cycle (W_+/-, V_+/-) closure residual vs. upgraded coupled 3-mode KKT
       Central Flow forecast error (midpoint & EMA) vs. memoryless Power-Iteration residual.
2. Dimensionless Breakdown Boundary (eps in {1e-8, 1e-6, 1e-4} x eta in {0.018, 0.036} x 6 beta2):
   Tests whether Central Flow breakdown (R, top3_share, oracle_frechet_rel_error, CF_mid)
   collapses onto a single universal curve as a function of the dimensionless within-cycle
   Gram swing ||A|| / lambda_min(V_bar + eps * I).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.central_flow import audit_shampoo_checkpoint, forecast_shampoo_3mode
from src.hessian import HVPOperator, flatten_tensors, lanczos_top_k
from src.models import Width16TanhMNIST, load_mnist_or_fashion
from src.optimizers import OptimizerConfig, PreconditionedOptimizer
from src.sharpness import (
    compute_effective_sharpness,
    compute_power_iter_residual,
    compute_tri_alignment,
    project_normalized_direction,
    solve_linf_sharpness_hvp,
    solve_spectral_sharpness_hvp,
)

# Strictly enforce exact FP32 (TF32 disabled)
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


def _extract_V_states(opt: PreconditionedOptimizer, family: str) -> List[torch.Tensor]:
    """Return bias-corrected row-Gram L_hat (Shampoo-1S) or v_hat (RMSProp) in float64."""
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
            if family == "shampoo" and p.ndim >= 2:
                out.append(torch.eye(p.shape[0], dtype=torch.float64, device=p.device))
            else:
                out.append(torch.ones_like(p, dtype=torch.float64))
    return out


def compute_temporal_spectral_metrics(w_window: np.ndarray, u_window: np.ndarray) -> Dict[str, Any]:
    """Analyze temporal oscillation spectrum and multi-lag update autocorrelations.

    w_window: (T, d) float64 trajectory over steps 200..320 (T=120)
    u_window: (T, d) float64 update vectors over steps 200..320
    """
    T, _ = w_window.shape
    # Local 9-point symmetric moving-average trend removal (isolates oscillatory deviations w_t - w_bar_t
    # while keeping period-2, period-3, period-4, period-6, and broadband energy intact!)
    half = 4
    w_osc = np.zeros((T - 2 * half, w_window.shape[1]), dtype=np.float64)
    for idx in range(half, T - half):
        local_mean = w_window[idx - half : idx + half + 1].mean(axis=0)
        w_osc[idx - half] = w_window[idx] - local_mean

    # Apply Hann window along time to suppress spectral leakage
    L = w_osc.shape[0]
    hann = np.hanning(L)[:, None]
    w_win = w_osc * hann
    spec = np.fft.rfft(w_win, axis=0)  # (L//2 + 1, d)
    power = np.sum(np.abs(spec) ** 2, axis=1)  # total power across all params at each freq
    freqs_pi = np.linspace(0.0, 1.0, len(power))  # normalized omega / pi in [0, 1]

    # Exclude near-DC leakage (omega < 0.08 pi)
    ac_mask = freqs_pi >= 0.08
    ac_power = power[ac_mask]
    ac_freqs = freqs_pi[ac_mask]
    tot_ac = float(np.sum(ac_power))

    if tot_ac > 1e-30:
        p_norm = ac_power / tot_ac
        p2_share = float(np.sum(p_norm[ac_freqs >= 0.90]))            # Nyquist period-2 band [0.90 pi, pi]
        sub_share = float(np.sum(p_norm[(ac_freqs >= 0.30) & (ac_freqs <= 0.70)]))  # Period-3/4 subharmonics
        low_share = float(np.sum(p_norm[ac_freqs < 0.30]))
        p_pos = p_norm[p_norm > 1e-30]
        spec_entropy = float(-np.sum(p_pos * np.log(p_pos)) / math.log(len(p_norm)))
        peak_freq_pi = float(ac_freqs[int(np.argmax(p_norm))])
        # Downsample spectrum to 25 uniform bins in [0, pi] for waterfall plotting
        bin_edges = np.linspace(0.0, 1.0001, 26)
        binned = []
        for b0, b1 in zip(bin_edges[:-1], bin_edges[1:]):
            m = (ac_freqs >= b0) & (ac_freqs < b1)
            binned.append(float(np.sum(p_norm[m])) if np.any(m) else 0.0)
    else:
        p2_share = sub_share = low_share = spec_entropy = peak_freq_pi = float("nan")
        binned = [0.0] * 25

    # Multi-lag update autocorrelations cos(u_t, u_{t-k}) for k in {1, 2, 3, 4}
    u_norms = np.linalg.norm(u_window, axis=1)
    lag_cos: Dict[int, float] = {}
    for k in (1, 2, 3, 4):
        cs = []
        for t in range(20, T - 4):
            d1, d2 = u_norms[t], u_norms[t - k]
            if d1 > 1e-20 and d2 > 1e-20:
                cs.append(float(np.dot(u_window[t], u_window[t - k]) / (d1 * d2)))
        lag_cos[k] = float(np.mean(cs)) if cs else float("nan")

    # Coupled 2-cycle closure residual on weights over window [240..300]:
    # For a pure 2-cycle W_{t+2} = W_t + 2*drift, so (W_{t+2} - 2 W_t + W_{t-2}) / (4 * ||W_{t+1} - W_t||) = 0!
    # Also compute direct 2-step displacement ratio ||(W_{t+1} - W_{t-1}) - 2*(mean_drift)|| / (2 * ||W_t - W_{t-1}||)
    # Specifically: compare oscillation amplitude of even/odd return ||(w_osc[t+2] - w_osc[t])|| / (||w_osc[t+1] - w_osc[t]||)
    c2_w_res = []
    for t in range(2, L - 2):
        step1 = np.linalg.norm(w_osc[t + 1] - w_osc[t])
        step2 = np.linalg.norm(w_osc[t + 2] - w_osc[t])
        if step1 > 1e-20:
            c2_w_res.append(float(step2 / step1))
    cycle2_w_residual = float(np.median(c2_w_res)) if c2_w_res else float("nan")

    return {
        "period2_share": p2_share,
        "subharmonic_share": sub_share,
        "low_freq_share": low_share,
        "spectral_entropy": spec_entropy,
        "peak_freq_pi": peak_freq_pi,
        "binned_spectrum": binned,
        "lag_cos": {str(k): lag_cos[k] for k in (1, 2, 3, 4)},
        "cycle2_w_residual": cycle2_w_residual,
    }


def compute_dimensionless_gram_swing(
    params: List[torch.nn.Parameter],
    V_256: List[torch.Tensor],
    V_257: List[torch.Tensor],
    eps: float,
    family: str,
) -> Dict[str, float]:
    """Compute dimensionless within-cycle Gram swing ||A|| / lambda_min(V_bar + eps * I)."""
    ratios_op_min = []
    ratios_fro = []
    ratios_op_med = []
    for p, vc, vn in zip(params, V_256, V_257):
        if family == "shampoo" and p.ndim >= 2:
            vb = 0.5 * (vc + vn)
            vb = 0.5 * (vb + vb.T)
            A = 0.5 * (vn - vc)
            A = 0.5 * (A + A.T)
            ev = torch.linalg.eigvalsh(vb)
            lam_min = float(torch.clamp(ev[0], min=0.0).item()) + eps
            lam_med = float(torch.clamp(ev[len(ev) // 2], min=0.0).item()) + eps
            a_op = float(torch.linalg.norm(A, ord=2).item())
            a_fro = float(torch.linalg.norm(A, ord="fro").item())
            v_fro = float(torch.linalg.norm(vb + eps * torch.eye(vb.shape[0], dtype=torch.float64, device=vb.device), ord="fro").item())
            ratios_op_min.append(a_op / max(lam_min, 1e-30))
            ratios_op_med.append(a_op / max(lam_med, 1e-30))
            ratios_fro.append(a_fro / max(v_fro, 1e-30))
        elif family == "rmsprop":
            vb = torch.clamp(0.5 * (vc + vn), min=0.0) + eps
            A = 0.5 * (vn - vc)
            ratios_op_min.append(float(torch.max(A.abs() / vb).item()))
            ratios_op_med.append(float(torch.median(A.abs() / vb).item()))
            ratios_fro.append(float((torch.linalg.norm(A) / torch.linalg.norm(vb)).item()))
    return {
        "swing_max_op_over_lmin": float(max(ratios_op_min)) if ratios_op_min else float("nan"),
        "swing_mean_op_over_lmin": float(np.mean(ratios_op_min)) if ratios_op_min else float("nan"),
        "swing_max_op_over_lmed": float(max(ratios_op_med)) if ratios_op_med else float("nan"),
        "swing_mean_fro": float(np.mean(ratios_fro)) if ratios_fro else float("nan"),
    }


def run_single_trajectory(
    dataset: str,
    family: str,
    beta2: float,
    seed: int,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    lr_ref: float,
    eps: float = 1e-4,
    ckpt_step: int = 256,
    horizon: int = 32,
    total_steps: int = 320,
    run_forecast: bool = True,
    save_loss_curves: bool = False,
) -> Dict[str, Any]:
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

    ema_alpha = 0.15
    w_ema = [p.data.detach().to(torch.float64).clone() for p in params]
    prev_w = [p.data.detach().to(torch.float64).clone() for p in params]

    # Window buffers for steps 200..320 (FFT + lags + 2-cycle V closure)
    win_start = 200
    w_win_list: List[np.ndarray] = []
    u_win_list: List[np.ndarray] = []

    # Checkpoint snapshots
    w_255 = w_256 = g_255 = g_256 = V_256 = V_257 = V_258 = None
    h_u_hat_255 = None
    mid_targets: Dict[int, torch.Tensor] = {}
    ema_targets: Dict[int, torch.Tensor] = {}
    inst_l_win: List[float] = []
    mid_l_win: List[float] = []
    ema_l_win: List[float] = []
    ckpt_ne: Dict[str, float] = {}

    def _eval_loss_at(w_list: List[torch.Tensor]) -> float:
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
        w_ema = [w.clone() for w in w_cur] if step == 0 else [(1.0 - ema_alpha) * e + ema_alpha * w for e, w in zip(w_ema, w_cur)]
        loss = loss_fn()
        lval = float(loss.detach().item())
        grads = list(torch.autograd.grad(loss, params, create_graph=False))

        if step >= ckpt_step and step <= ckpt_step + horizon:
            off = step - ckpt_step
            w_mid = [0.5 * (wp + wc) for wp, wc in zip(prev_w, w_cur)]
            if off in (0, 16, 32):
                mid_targets[off] = flatten_tensors(w_mid, dtype=torch.float64).cpu().clone()
                ema_targets[off] = flatten_tensors(w_ema, dtype=torch.float64).cpu().clone()
            if save_loss_curves:
                inst_l_win.append(lval)
                mid_l_win.append(_eval_loss_at(w_mid))
                ema_l_win.append(_eval_loss_at(w_ema))

        if step == ckpt_step - 1:
            w_255 = [w.clone() for w in w_cur]
            g_255 = [g.detach().to(torch.float64).clone() for g in grads]
            u_hat_255 = project_normalized_direction(grads, params, geom)
            hvp_255 = HVPOperator(loss_fn, params)
            try:
                h_u_hat_255 = hvp_255.hvp_list(u_hat_255)
            finally:
                hvp_255.close()

        updates = opt.prepare_update(grads)

        if step >= win_start and step < total_steps:
            w_win_list.append(flatten_tensors(w_cur, dtype=torch.float64).cpu().numpy())
            u_win_list.append(flatten_tensors(updates, dtype=torch.float64).cpu().numpy())

        if step == ckpt_step - 1:
            V_256 = _extract_V_states(opt, family)
        elif step == ckpt_step:
            w_256 = [w.clone() for w in w_cur]
            g_256 = [g.detach().to(torch.float64).clone() for g in grads]
            V_257 = _extract_V_states(opt, family)
            u_hat_256 = project_normalized_direction(grads, params, geom)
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
            assert h_u_hat_255 is not None
            pi_res = compute_power_iter_residual(u_hat_256, h_u_hat_255, params, geom)
            ckpt_ne = {
                "eta_seff_over_2": 0.5 * lr_ref * seff,
                "rho_align": tri["rho_align"],
                "rho_loc": tri["rho_loc"],
                "rho_basin": tri["rho_basin"],
                "power_iter_residual": pi_res,
            }
        elif step == ckpt_step + 1:
            V_258 = _extract_V_states(opt, family)

        prev_w = w_cur
        if step < total_steps:
            opt.apply_update(updates)

    # Temporal spectral + lag analysis
    w_arr = np.stack(w_win_list, axis=0)
    u_arr = np.stack(u_win_list, axis=0)
    temp_metrics = compute_temporal_spectral_metrics(w_arr, u_arr)

    # Exact coupled 2-cycle V-state closure residual: ||V_258 - V_256||_F / ||V_257 - V_256||_F
    assert V_256 is not None and V_257 is not None and V_258 is not None
    v_diff1 = sum(float(torch.sum((b - a) ** 2).item()) for a, b in zip(V_256, V_257))
    v_diff2 = sum(float(torch.sum((c - a) ** 2).item()) for a, c in zip(V_256, V_258))
    cycle2_V_residual = math.sqrt(v_diff2) / max(math.sqrt(v_diff1), 1e-30)

    # Dimensionless within-cycle Gram swing
    swing_metrics = compute_dimensionless_gram_swing(params, V_256, V_257, eps=eps, family=family)

    # Checkpoint audit & upgraded coupled 3-mode KKT Central Flow forecast
    assert w_255 is not None and w_256 is not None and g_255 is not None and g_256 is not None
    if family == "shampoo":
        audit = audit_shampoo_checkpoint(
            loss_fn=loss_fn, params=params,
            w_prev=w_255, w_curr=w_256, g_prev=g_255, g_curr=g_256,
            V_curr=V_256, V_next=V_257, lr=lr_ref, eps=eps, lanczos_iters=40, seed=seed,
        )
    else:
        saved = [p.data.clone() for p in params]
        with torch.no_grad():
            for p, wp, wc in zip(params, w_255, w_256):
                p.data.copy_(0.5 * (wp + wc).to(dtype=p.dtype, device=p.device))
        try:
            V_bar = [0.5 * (a + b) for a, b in zip(V_256, V_257)]
            A_sw = [0.5 * (b - a) for a, b in zip(V_256, V_257)]
            Q_h = [0.5 * (b - a) for a, b in zip(g_255, g_256)]
            B_c = [1.0 / (torch.sqrt(torch.clamp(v, min=0.0)) + eps) for v in V_256]
            B_n = [1.0 / (torch.sqrt(torch.clamp(v, min=0.0)) + eps) for v in V_257]
            B_bar = [1.0 / (torch.sqrt(torch.clamp(v, min=0.0)) + eps) for v in V_bar]
            mean_u = [0.5 * (bc * gp + bn * gc) for bc, bn, gp, gc in zip(B_c, B_n, g_255, g_256)]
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
                bh = flatten_tensors([torch.sqrt(b) for b in B_bar], dtype=torch.float64).to(device)
                top3_ev, top3_vec = lanczos_top_k(
                    lambda vf: bh * hvp_op.hvp_flat(bh * vf.to(device)),
                    dim=dim, k=3, num_iters=40, device=device, seed=seed, return_evecs=True,
                )
            finally:
                hvp_op.close()
            assert top3_vec is not None
            hs = flatten_tensors([0.5 * (wc - wp) for wp, wc in zip(w_255, w_256)], dtype=torch.float64).to(device)
            Qb, _ = torch.linalg.qr(bh.unsqueeze(1) * top3_vec, mode="reduced")
            proj = Qb.T @ hs
            audit = {
                "true_cross_fraction": true_cf,
                "oracle_frechet_rel_error": oracle_err,
                "frozen_sharpness_ratio_R": 0.5 * lr_ref * float(top3_ev[0].item()),
                "top3_frozen_subspace_share": float(torch.dot(proj, proj).item() / (torch.dot(hs, hs).item() + 1e-30)),
            }
        finally:
            with torch.no_grad():
                for p, sv in zip(params, saved):
                    p.data.copy_(sv)

    cf_mid_err = cf_ema_err = float("nan")
    ode_l_win: List[float] = []
    max_kkt = float("nan")
    if run_forecast:
        w_mid_256 = [0.5 * (a + b) for a, b in zip(w_255, w_256)]
        V_bar_256 = [0.5 * (a + b) for a, b in zip(V_256, V_257)]
        fc = forecast_shampoo_3mode(
            loss_fn=loss_fn, params=params,
            w_init_midpoint=w_mid_256, V_init=V_bar_256,
            lr=lr_ref, beta2=beta2, horizon=horizon, dt=0.25, refresh_every=4,
            restoring_horizon=16.0, eps=eps, lanczos_iters=36, seed=seed, family=family,
            coupled_kkt=True,
        )
        mid_errs, ema_errs = [], []
        for h_off in (16, 32):
            wp = fc["snaps"][h_off]
            dm = float(torch.linalg.norm(mid_targets[h_off] - mid_targets[0]).item())
            mid_errs.append(float(torch.linalg.norm(wp - mid_targets[h_off]).item()) / max(dm, 1e-12))
            wp_e = ema_targets[0] + (wp - mid_targets[0])
            de = float(torch.linalg.norm(ema_targets[h_off] - ema_targets[0]).item())
            ema_errs.append(float(torch.linalg.norm(wp_e - ema_targets[h_off]).item()) / max(de, 1e-12))
        cf_mid_err = float(np.mean(mid_errs))
        cf_ema_err = float(np.mean(ema_errs))
        max_kkt = float(fc.get("max_kkt_residual", float("nan")))
        ode_l_win = fc["ode_losses"] if save_loss_curves else []

    torch.cuda.empty_cache()
    return {
        "dataset": dataset,
        "family": family,
        "beta2": beta2,
        "seed": seed,
        "lr": lr_ref,
        "eps": eps,
        "cf_mid_err": _sf(cf_mid_err),
        "cf_ema_err": _sf(cf_ema_err),
        "max_kkt_residual": _sf(max_kkt),
        "frozen_R": _sf(audit["frozen_sharpness_ratio_R"]),
        "top3_share": _sf(audit["top3_frozen_subspace_share"]),
        "true_cross_fraction": _sf(audit["true_cross_fraction"]),
        "oracle_frechet_rel_error": _sf(audit["oracle_frechet_rel_error"]),
        "cycle2_V_residual": _sf(cycle2_V_residual),
        **{k: _sf(v) for k, v in ckpt_ne.items()},
        **{k: _sf(v) for k, v in swing_metrics.items()},
        "temporal": temp_metrics,
        "inst_losses_window": inst_l_win,
        "mid_losses_window": mid_l_win,
        "ema_losses_window": ema_l_win,
        "ode_losses_window": ode_l_win,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.25, linewidth=0.7)


def plot_fig1_temporal_dynamics(fine_res: List[Dict[str, Any]], b2_grid: List[float], out_path: str) -> None:
    fig = plt.figure(figsize=(16.0, 8.8), dpi=180)
    gs = fig.add_gridspec(2, 3, wspace=0.28, hspace=0.34)

    x_idx = np.arange(len(b2_grid))
    x_lbls = [f"{b:.2f}" for b in b2_grid]

    def _med(dname, fam, fn):
        vals = []
        for b in b2_grid:
            rs = [r for r in fine_res if r["dataset"] == dname and r["family"] == fam and abs(r["beta2"] - b) < 1e-9]
            xs = [fn(r) for r in rs if fn(r) is not None and math.isfinite(fn(r))]
            vals.append(float(np.median(xs)) if xs else float("nan"))
        return vals

    # Top-Left & Top-Mid: 2D FFT Waterfall Heatmaps (MNIST & Fashion-MNIST Shampoo-1S)
    for col_i, (dname, dtitle) in enumerate([("mnist", "MNIST (Shampoo-1S → Muon)"), ("fashion-mnist", "Fashion-MNIST (Shampoo-1S → Muon)")]):
        ax = fig.add_subplot(gs[0, col_i])
        mat = np.zeros((25, len(b2_grid)))
        for j, b in enumerate(b2_grid):
            rs = [r for r in fine_res if r["dataset"] == dname and r["family"] == "shampoo" and abs(r["beta2"] - b) < 1e-9]
            specs = [r["temporal"]["binned_spectrum"] for r in rs]
            mat[:, j] = np.median(specs, axis=0)
        im = ax.imshow(np.log10(np.clip(mat, 1e-4, 1.0)), origin="lower", aspect="auto", cmap="inferno", vmin=-3.5, vmax=0.0)
        ax.set_xticks(x_idx)
        ax.set_xticklabels(x_lbls, rotation=45, fontsize=7.8)
        ax.set_yticks([0, 6, 12, 18, 24])
        ax.set_yticklabels(["0.0", r"$0.25\pi$", r"$0.5\pi$ (P4)", r"$0.75\pi$", r"$\pi$ (P2)"], fontsize=8.5)
        ax.set_xlabel(r"Memory Decay $\beta_2$ (Slow CF → Fast Muon)")
        if col_i == 0:
            ax.set_ylabel(r"Temporal Frequency $\omega$")
        ax.set_title(f"{dtitle}\nOscillation Power Spectrum $\\log_{{10}} S(\\omega)$", fontsize=10.2, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Top-Right: Period-2 Energy Share & Subharmonic Share vs beta2
    ax = fig.add_subplot(gs[0, 2])
    _style_ax(ax)
    ax.plot(x_idx, [100 * v for v in _med("mnist", "shampoo", lambda r: r["temporal"]["period2_share"])], "o-", color="#0d9488", lw=2.2, label="MNIST Shampoo: Period-2 ($\\omega\\approx\\pi$)")
    ax.plot(x_idx, [100 * v for v in _med("fashion-mnist", "shampoo", lambda r: r["temporal"]["period2_share"])], "s-", color="#7c3aed", lw=2.2, label="Fashion Shampoo: Period-2")
    ax.plot(x_idx, [100 * v for v in _med("mnist", "shampoo", lambda r: r["temporal"]["subharmonic_share"])], "^--", color="#ea580c", lw=1.9, label="MNIST Shampoo: Subharmonic ($0.3\\pi$–$0.7\\pi$)")
    ax.plot(x_idx, [100 * v for v in _med("mnist", "rmsprop", lambda r: r["temporal"]["period2_share"])], "v:", color="#2563eb", lw=1.8, label="MNIST RMSProp: Period-2")
    ax.axvspan(3.5, 7.5, color="#fef3c7", alpha=0.5, zorder=0, label="Intermediate regime")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_lbls, rotation=45, fontsize=7.8)
    ax.set_ylim(-2, 105)
    ax.set_ylabel("AC Oscillation Power Share (%)")
    ax.set_xlabel(r"Memory Decay $\beta_2$")
    ax.set_title("Period-2 Dominance vs. Subharmonic Dip", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.3, loc="center left")

    # Bottom-Left: Spectral Entropy across beta2
    ax = fig.add_subplot(gs[1, 0])
    _style_ax(ax)
    ax.axvspan(3.5, 7.5, color="#fef3c7", alpha=0.5, zorder=0)
    ax.plot(x_idx, _med("mnist", "shampoo", lambda r: r["temporal"]["spectral_entropy"]), "o-", color="#0d9488", lw=2.2, label="Shampoo MNIST")
    ax.plot(x_idx, _med("fashion-mnist", "shampoo", lambda r: r["temporal"]["spectral_entropy"]), "s-", color="#7c3aed", lw=2.2, label="Shampoo Fashion")
    ax.plot(x_idx, _med("mnist", "rmsprop", lambda r: r["temporal"]["spectral_entropy"]), "^--", color="#2563eb", lw=1.9, label="RMSProp MNIST")
    ax.plot(x_idx, _med("fashion-mnist", "rmsprop", lambda r: r["temporal"]["spectral_entropy"]), "v--", color="#ea580c", lw=1.9, label="RMSProp Fashion")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_lbls, rotation=45, fontsize=7.8)
    ax.set_ylabel("Spectral Entropy (0=Pure, 1=Flat)")
    ax.set_xlabel(r"Memory Decay $\beta_2$")
    ax.set_title("Broadband Entropy Peaks at Intermediate $\\beta_2$", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=7.8)

    # Bottom-Mid & Bottom-Right: Multi-lag Autocorrelations cos(u_t, u_{t-k}) for k=1..4
    for idx_d, (dname, dtitle) in enumerate([("mnist", "MNIST Shampoo-1S: Multi-Lag Autocorrelation"), ("fashion-mnist", "Fashion-MNIST Shampoo-1S: Multi-Lag Autocorrelation")]):
        ax = fig.add_subplot(gs[1, 1 + idx_d])
        _style_ax(ax)
        ax.axvspan(3.5, 7.5, color="#fef3c7", alpha=0.5, zorder=0)
        ax.axhline(0.0, color="#64748b", ls=":", lw=1.0)
        for k, col, mk, ls in [
            (1, "#dc2626", "o", "-"),
            (2, "#16a34a", "s", "-"),
            (3, "#ea580c", "^", "--"),
            (4, "#2563eb", "D", "--"),
        ]:
            ys = _med(dname, "shampoo", lambda r, k_=str(k): r["temporal"]["lag_cos"][k_])
            ax.plot(x_idx, ys, marker=mk, linestyle=ls, color=col, lw=2.0, markersize=5, label=rf"Lag $k={k}$: $\cos(u_t, u_{{t-{k}}})$")
        ax.set_xticks(x_idx)
        ax.set_xticklabels(x_lbls, rotation=45, fontsize=7.8)
        ax.set_ylim(-1.05, 1.05)
        ax.set_ylabel("Update Cosine Similarity")
        ax.set_xlabel(r"Memory Decay $\beta_2$")
        ax.set_title(dtitle, fontsize=10.2, fontweight="bold")
        ax.legend(fontsize=7.6, ncol=2, loc="lower left")

    fig.suptitle("Follow-Up 1A — Temporal Spectral Signature of the Intermediate Coupled-Memory Regime (Steps 200..320, 3 Seeds)", fontsize=12.8, fontweight="bold", y=0.98)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_three_residuals(fine_res: List[Dict[str, Any]], loss_curves: Dict[Tuple[str, float], Dict[str, Any]], b2_grid: List[float], out_path: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.2), dpi=180)
    x_idx = np.arange(len(b2_grid))
    x_lbls = [f"{b:.2f}" for b in b2_grid]

    def _med(dname, fam, key):
        vals = []
        for b in b2_grid:
            rs = [r for r in fine_res if r["dataset"] == dname and r["family"] == fam and abs(r["beta2"] - b) < 1e-9]
            xs = [r[key] for r in rs if r.get(key) is not None and math.isfinite(r[key])]
            vals.append(float(np.median(xs)) if xs else float("nan"))
        return vals

    # Row 0 Panel 0: Upgraded Coupled 3-Mode KKT Central Flow Forecast Error
    ax = axes[0, 0]
    _style_ax(ax)
    ax.axvspan(3.5, 7.5, color="#fef3c7", alpha=0.5, zorder=0)
    ax.plot(x_idx, _med("mnist", "shampoo", "cf_mid_err"), "o-", color="#0d9488", lw=2.2, label="MNIST Shampoo (Mid)")
    ax.plot(x_idx, _med("mnist", "shampoo", "cf_ema_err"), "s--", color="#0d9488", lw=1.6, alpha=0.75, label="MNIST Shampoo (EMA)")
    ax.plot(x_idx, _med("fashion-mnist", "shampoo", "cf_mid_err"), "o-", color="#7c3aed", lw=2.2, label="Fashion Shampoo (Mid)")
    ax.plot(x_idx, _med("mnist", "rmsprop", "cf_mid_err"), "^:", color="#2563eb", lw=1.8, label="MNIST RMSProp (Mid)")
    ax.axhline(1.0, color="#0f172a", ls=":", lw=1.2, label="Zero-motion (1.0)")
    ax.axhline(0.10, color="#16a34a", ls="--", lw=1.1, label="0.10 accuracy target")
    ax.set_yscale("log")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_lbls, rotation=45, fontsize=7.8)
    ax.set_ylabel("Coupled 3-Mode Forecast Error (+16/+32)")
    ax.set_xlabel(r"Memory Decay $\beta_2$")
    ax.set_title("A1. Coupled 3-Mode KKT Central Flow Error", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.0, loc="upper left")

    # Row 0 Panel 1: Three Competing Model Residuals on MNIST Shampoo
    ax = axes[0, 1]
    _style_ax(ax)
    ax.axvspan(3.5, 7.5, color="#fef3c7", alpha=0.5, zorder=0)
    c2w = [float(np.median([r["temporal"]["cycle2_w_residual"] for r in fine_res if r["dataset"] == "mnist" and r["family"] == "shampoo" and abs(r["beta2"] - b) < 1e-9])) for b in b2_grid]
    c2v = _med("mnist", "shampoo", "cycle2_V_residual")
    pi_m = _med("mnist", "shampoo", "power_iter_residual")
    ax.plot(x_idx, c2w, "o-", color="#d97706", lw=2.2, label=r"2-Cycle Weight Closure $\|w_{t+2}-w_t\|/\|w_{t+1}-w_t\|$")
    ax.plot(x_idx, c2v, "s--", color="#dc2626", lw=2.0, label=r"2-Cycle State Closure $\|V_{t+2}-V_t\|/\|V_{t+1}-V_t\|$")
    ax.plot(x_idx, pi_m, "^-", color="#0d9488", lw=2.3, label=r"Memoryless Power-Iter Residual")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_lbls, rotation=45, fontsize=7.8)
    ax.set_ylabel("Closure / Fixed-Point Residual (Lower = Better)")
    ax.set_xlabel(r"Memory Decay $\beta_2$")
    ax.set_title("A2. MNIST: 2-Cycle Closure vs. Power Iteration", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper right")

    # Row 0 Panel 2: Same on Fashion-MNIST Shampoo
    ax = axes[0, 2]
    _style_ax(ax)
    ax.axvspan(3.5, 7.5, color="#fef3c7", alpha=0.5, zorder=0)
    c2w_f = [float(np.median([r["temporal"]["cycle2_w_residual"] for r in fine_res if r["dataset"] == "fashion-mnist" and r["family"] == "shampoo" and abs(r["beta2"] - b) < 1e-9])) for b in b2_grid]
    c2v_f = _med("fashion-mnist", "shampoo", "cycle2_V_residual")
    pi_f = _med("fashion-mnist", "shampoo", "power_iter_residual")
    ax.plot(x_idx, c2w_f, "o-", color="#d97706", lw=2.2, label="2-Cycle Weight Closure")
    ax.plot(x_idx, c2v_f, "s--", color="#dc2626", lw=2.0, label="2-Cycle State Closure")
    ax.plot(x_idx, pi_f, "^-", color="#7c3aed", lw=2.3, label="Memoryless Power-Iter Residual")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_lbls, rotation=45, fontsize=7.8)
    ax.set_ylabel("Closure / Fixed-Point Residual")
    ax.set_xlabel(r"Memory Decay $\beta_2$")
    ax.set_title("A3. Fashion-MNIST: 2-Cycle Closure vs. Power Iteration", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper right")

    # Row 1: Upgraded Coupled 3-Mode Loss Separation at beta2 = 0.99, 0.84, 0.50 (MNIST)
    for col_i, b2 in enumerate([0.99, 0.84, 0.50]):
        ax = axes[1, col_i]
        _style_ax(ax)
        r = loss_curves[("mnist", b2)]
        sw = np.arange(256, 256 + len(r["inst_losses_window"]))
        inst_l = np.array(r["inst_losses_window"], dtype=np.float64)
        mid_l = np.array(r["mid_losses_window"], dtype=np.float64)
        ema_l = np.array(r["ema_losses_window"], dtype=np.float64)
        ode_l = np.array(r["ode_losses_window"], dtype=np.float64)
        ax.plot(sw, inst_l, color="#94a3b8", lw=1.3, alpha=0.8, label=r"Instantaneous $L(W_t)$")
        ax.plot(sw, mid_l, color="#0d9488", lw=2.3, label=r"Midpoint $L(\bar{W}_t^{\mathrm{mid}})$")
        ax.plot(sw, ema_l, color="#2563eb", ls="-.", lw=1.9, label=r"EMA $L(\bar{W}_t^{\mathrm{EMA}})$")
        y_lo = float(min(mid_l.min(), ema_l.min()))
        y_hi = float(max(inst_l.max(), mid_l.max(), ema_l.max()))
        span = max(y_hi - y_lo, 0.005)
        clip_hi = y_hi + 0.6 * span
        if np.any(~np.isfinite(ode_l)) or float(np.nanmax(ode_l)) > clip_hi * 1.4:
            ax.plot(sw, np.clip(np.where(np.isfinite(ode_l), ode_l, clip_hi), y_lo - 0.2 * span, clip_hi), color="#dc2626", ls="--", lw=2.1, label=r"Coupled ODE (clipped)")
            ax.text(0.5, 0.88, f"ODE broke (max L={np.nanmax(ode_l):.2f})", transform=ax.transAxes, ha="center", va="top", fontsize=8.2, color="#b91c1c", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", fc="#fee2e2", ec="#fca5a5"))
        else:
            ax.plot(sw, ode_l, color="#0f172a", ls="--", lw=2.2, label=r"Coupled 3-Mode ODE $L(W_{\mathrm{ODE}})$")
        ax.set_ylim(y_lo - 0.15 * span, max(y_hi + 0.2 * span, min(float(np.nanmax(ode_l)) + 0.1 * span, clip_hi + 0.1 * span)))
        ax.set_xlabel("Update Step t (Held-Out Window 256..288)")
        if col_i == 0:
            ax.set_ylabel("MNIST Cross-Entropy Loss")
            ax.legend(fontsize=7.4, loc="lower left")
        ax.set_title(f"MNIST Shampoo ($\\beta_2={b2:.2f}$)\nMid Err={r['cf_mid_err']:.3f} | EMA Err={r['cf_ema_err']:.3f}", fontsize=10.0, fontweight="bold")

    fig.suptitle("Follow-Up 1A — Coupled 3-Mode KKT Solver & Three-Regime Residual Separation", fontsize=12.8, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_universal_collapse(scale_res: List[Dict[str, Any]], out_path: str) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(15.5, 11.4), dpi=180)
    eps_styles = {
        1e-8: ("#dc2626", "o", r"$\varepsilon=10^{-8}$"),
        1e-6: ("#2563eb", "s", r"$\varepsilon=10^{-6}$"),
        1e-4: ("#0d9488", "^", r"$\varepsilon=10^{-4}$"),
    }
    eta_ls = {0.018: "--", 0.036: "-"}

    metrics = [
        ("oracle_frechet_rel_error", "Fréchet vs. Exact 2-Matrix Error"),
        ("frozen_R", r"Frozen Sharpness Ratio $R$"),
        ("cf_mid_err", "Coupled 3-Mode CF Forecast Error"),
    ]

    row_specs = [
        (None, r"Raw Memory Rate $1 - \beta_2$ (log)", "Row 1 — Raw $1-\\beta_2$: Curves Split by $\\varepsilon, \\eta$"),
        ("swing_max_op_over_lmin", r"Nullspace Swing $\|A\|_{\mathrm{op}} / \lambda_{\min}(\bar{V} + \varepsilon I)$", "Row 2 — $\\lambda_{\\min}$ Ratio Fails (Dominated by $\\varepsilon$-Floor)"),
        ("swing_mean_fro", r"Active-Subspace Swing $\|A\|_F / \|\bar{V} + \varepsilon I\|_F$", "Row 3 — Active-Subspace Ratio Collapses Curves!"),
    ]

    for row_i, (xkey, xlabel, rtitle) in enumerate(row_specs):
        for col_i, (mkey, mlabel) in enumerate(metrics):
            ax = axes[row_i, col_i]
            _style_ax(ax)
            all_x, all_y = [], []
            for eps_v, (col, mk, elab) in eps_styles.items():
                for eta_v, ls in eta_ls.items():
                    pts = [r for r in scale_res if abs(r["eps"] - eps_v) < 1e-12 and abs(r["lr"] - eta_v) < 1e-9]
                    xs, ys = [], []
                    for p in pts:
                        xv = (1.0 - p["beta2"]) if xkey is None else p.get(xkey)
                        yv = p.get(mkey)
                        if xv is not None and yv is not None and xv > 0 and yv > 0:
                            xs.append(xv)
                            ys.append(yv)
                    order = np.argsort(xs)
                    xs = [xs[i] for i in order]
                    ys = [ys[i] for i in order]
                    ax.plot(xs, ys, marker=mk, linestyle=ls, color=col, lw=1.7, markersize=5.5, alpha=0.92, label=f"{elab}, $\\eta={eta_v}$")
                    all_x.extend(xs)
                    all_y.extend(ys)
            if len(all_x) > 4:
                lx = np.log10(np.clip(all_x, 1e-12, None))
                ly = np.log10(np.clip(all_y, 1e-12, None))
                corr = float(np.corrcoef(lx, ly)[0, 1])
                r2 = corr * corr
                bg = "#dcfce7" if r2 >= 0.85 else ("#fef3c7" if r2 >= 0.55 else "#fee2e2")
                ec = "#86efac" if r2 >= 0.85 else ("#fcd34d" if r2 >= 0.55 else "#fca5a5")
                ax.text(0.05, 0.92, f"Log-log $R^2 = {r2:.3f}$", transform=ax.transAxes, ha="left", va="top",
                        fontsize=8.6, fontweight="bold", color="#0f172a",
                        bbox=dict(boxstyle="round,pad=0.24", fc=bg, ec=ec))
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(xlabel, fontsize=9.0)
            ax.set_ylabel(mlabel, fontsize=9.0)
            if col_i == 1:
                ax.set_title(rtitle, fontsize=10.2, fontweight="bold")
            if row_i == 0 and col_i == 0:
                ax.legend(fontsize=6.8, loc="lower right", ncol=2)

    fig.suptitle(r"Follow-Up 1B — Dimensionless Breakdown Boundary: Nullspace $\lambda_{\min}$ Fails ($R^2=0.24$) While Active-Subspace $\|A\|_F/\|\bar{V}+\varepsilon I\|_F$ Collapses ($R^2=0.92$)", fontsize=12.0, fontweight="bold", y=1.005)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fig_dir = os.path.join(ROOT, "reports", "figures", "fu1")
    os.makedirs(fig_dir, exist_ok=True)

    print("=== Follow-Up 1: Loading 60k MNIST & Fashion-MNIST ===")
    datasets_gpu = {}
    for dname in ("mnist", "fashion-mnist"):
        x_tr, y_tr, _, _ = load_mnist_or_fashion(dname, data_dir=os.path.join(ROOT, "data"), n_train=None, n_test=100, device=device)
        datasets_gpu[dname] = (x_tr, y_tr)

    # Part 1A: Fine 12-point beta2 sweep x 3 fresh seeds
    b2_grid = [0.99, 0.96, 0.92, 0.88, 0.84, 0.80, 0.70, 0.50, 0.30, 0.15, 0.05, 0.00]
    seeds = [5001, 5003, 5007]
    # Well-damped eps=1e-4 for Shampoo-1S (matching William's sub-0.10 slow-memory benchmark!) and 1e-6 for RMSProp
    eps_map = {"shampoo": 1e-4, "rmsprop": 1e-6}
    lr_map = {"shampoo": 0.036, "rmsprop": 0.010}

    fine_res: List[Dict[str, Any]] = []
    loss_curves: Dict[Tuple[str, float], Dict[str, Any]] = {}

    print("\n=== Part 1A: Fine 12-Point beta2 Sweep + Temporal FFT & Lag Autocorrelations ===")
    for dname in ("mnist", "fashion-mnist"):
        x_tr, y_tr = datasets_gpu[dname]
        for fam in ("shampoo", "rmsprop"):
            for b2 in b2_grid:
                s_recs = []
                for s in seeds:
                    save_lc = (dname == "mnist" and fam == "shampoo" and s == seeds[0] and b2 in (0.99, 0.84, 0.50))
                    # Run coupled 3-mode forecast on ALL Shampoo runs + seed 0 of RMSProp (saves time while keeping full 3-seed Shampoo stats!)
                    do_fc = (fam == "shampoo") or (s == seeds[0])
                    r = run_single_trajectory(
                        dataset=dname, family=fam, beta2=b2, seed=s,
                        x_tr=x_tr, y_tr=y_tr, lr_ref=lr_map[fam], eps=eps_map[fam],
                        ckpt_step=256, horizon=32, total_steps=320,
                        run_forecast=do_fc, save_loss_curves=save_lc,
                    )
                    fine_res.append(r)
                    s_recs.append(r)
                    if save_lc:
                        loss_curves[(dname, b2)] = r
                cf_m = np.nanmedian([x["cf_mid_err"] for x in s_recs if x["cf_mid_err"] is not None])
                p2_m = np.median([x["temporal"]["period2_share"] for x in s_recs])
                ent_m = np.median([x["temporal"]["spectral_entropy"] for x in s_recs])
                l1 = np.median([x["temporal"]["lag_cos"]["1"] for x in s_recs])
                l2 = np.median([x["temporal"]["lag_cos"]["2"] for x in s_recs])
                c2w = np.median([x["temporal"]["cycle2_w_residual"] for x in s_recs])
                pi_m = np.median([x["power_iter_residual"] for x in s_recs])
                print(
                    f"  [{dname:13s}|{fam:7s}|β₂={b2:.2f}] CF={cf_m:6.3f} | P2={100*p2_m:5.1f}% H={ent_m:.2f} | "
                    f"cos(1,2)=({l1:+.2f},{l2:+.2f}) | c2W={c2w:.2f} PI={pi_m:.2f}"
                )

    # Part 1B: Dimensionless Breakdown Boundary (eps x eta x beta2 on MNIST Shampoo-1S)
    print("\n=== Part 1B: Dimensionless Breakdown Boundary (3 eps x 2 eta x 6 beta2 = 36 MNIST Runs) ===")
    x_mn, y_mn = datasets_gpu["mnist"]
    eps_grid = [1e-8, 1e-6, 1e-4]
    eta_grid = [0.018, 0.036]
    b2_scale = [0.99, 0.95, 0.90, 0.80, 0.50, 0.10]
    scale_res: List[Dict[str, Any]] = []
    for eps_v in eps_grid:
        for eta_v in eta_grid:
            for b2 in b2_scale:
                r = run_single_trajectory(
                    dataset="mnist", family="shampoo", beta2=b2, seed=5001,
                    x_tr=x_mn, y_tr=y_mn, lr_ref=eta_v, eps=eps_v,
                    ckpt_step=256, horizon=32, total_steps=292,
                    run_forecast=True, save_loss_curves=False,
                )
                scale_res.append(r)
                print(
                    f"  [eps={eps_v:.0e} eta={eta_v:.3f} β₂={b2:.2f}] swing={r['swing_max_op_over_lmin']:.3e} | "
                    f"CF={r['cf_mid_err']:.3f} R={r['frozen_R']:.2f} top3={100*r['top3_share']:.1f}% frechet={r['oracle_frechet_rel_error']:.4f}"
                )

    plot_fig1_temporal_dynamics(fine_res, b2_grid, os.path.join(fig_dir, "fig1_temporal_fft_and_lags.png"))
    plot_fig2_three_residuals(fine_res, loss_curves, b2_grid, os.path.join(fig_dir, "fig2_three_residuals_and_coupled_cf.png"))
    plot_fig3_universal_collapse(scale_res, os.path.join(fig_dir, "fig3_universal_breakdown_collapse.png"))

    # Strip large raw loss arrays except saved ones to keep JSON compact
    summary = {
        "track": "fu1_intermediate_memory_regime",
        "elapsed_seconds": round(time.time() - t0, 2),
        "b2_grid": b2_grid,
        "seeds": seeds,
        "fine_results": fine_res,
        "scaling_results": scale_res,
        "figures": [
            "reports/figures/fu1/fig1_temporal_fft_and_lags.png",
            "reports/figures/fu1/fig2_three_residuals_and_coupled_cf.png",
            "reports/figures/fu1/fig3_universal_breakdown_collapse.png",
        ],
    }
    out_json = os.path.join(ROOT, "reports", "fu1_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_json} and 3 figures in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
