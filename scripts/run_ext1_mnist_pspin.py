#!/usr/bin/env python3
"""Track 1 (exp/mnist-eigenmodes-and-pspin):
  Part 1A: Real MNIST (60k full-batch, William's width-16 Tanh MLP, TF32 off)
           Eigenmodes, k=1..30 oscillation heatmaps, layer imbalance, global flatness,
           and tri-alignment (rho_align, rho_loc, rho_basin) across 7 optimizers.
  Part 1B: Truly Changing Frustrated Nonlinear p-Spin Glass (p=3, d=32, exact float64 H)
           across 10 seeds comparing GD, SignGD (Scaled/Unscaled), and Muon (Scaled/Unscaled),
           tracking eigenvector rotation, tri-alignment, SDP hardness gap, flatness, and catapults.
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
import torch.nn as nn
import torch.nn.functional as F

from src.diagnostics import (
    compute_norms,
    cosine_similarity_lists,
    mode_oscillation_energies,
    rolling_mean_detrend,
)
from src.hessian import HVPOperator, flatten_tensors, lanczos_top_k, unflatten_like
from src.models import NonlinearPSpinGlass, Width16TanhMNIST, load_mnist_or_fashion
from src.optimizers import OptimizerConfig, PreconditionedOptimizer
from src.plotting import (
    add_eos_reference_line,
    apply_style,
    get_color,
    get_label,
    get_linestyle,
    save_figure,
)
from src.runner import bracket_learning_rates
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
    spectrum_metrics,
)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Part 1A: Real MNIST Width-16 Tanh Study (H100 GPU, TF32 off)
# ---------------------------------------------------------------------------

def run_mnist_optimizer(
    opt_name: str,
    lr: float,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    num_steps: int = 500,
    seed: int = 3079,
) -> Dict[str, Any]:
    t0 = time.time()
    set_seed(seed)
    device = x_tr.device
    model = Width16TanhMNIST(in_dim=784, width=16, num_classes=10).to(device)
    params = list(model.parameters())
    dim = sum(p.numel() for p in params)
    loss_fn = lambda: F.cross_entropy(model(x_tr), y_tr)

    opt = PreconditionedOptimizer(
        params, OptimizerConfig(name=opt_name, lr=lr, beta1=0.0, beta2=0.99, eps=1e-8)
    )

    losses: List[float] = []
    test_accs: List[float] = []
    imbalances: List[float] = []
    cos_list: List[float] = []
    seff_steps: List[int] = []
    seff_vals: List[float] = []

    spec_steps: List[int] = []
    raw_top20: List[List[float]] = []
    pre_top20: List[List[float]] = []
    raw_lmax: List[float] = []
    raw_tr: List[float] = []
    s_inf_hist: List[float] = []
    s_op_hist: List[float] = []
    rho_align_inf: List[float] = []
    rho_loc_inf: List[float] = []
    rho_basin_inf: List[float] = []
    rho_align_op: List[float] = []
    rho_loc_op: List[float] = []
    rho_basin_op: List[float] = []

    traj_w: List[np.ndarray] = []
    prev_u = None
    diverged = False
    div_step = -1
    loss0 = float(loss_fn().detach().item())

    for step in range(num_steps):
        loss = loss_fn()
        lval = float(loss.detach().item())
        if not math.isfinite(lval) or lval > 100.0 * max(loss0, 1.0):
            diverged = True
            div_step = step
            break

        grads = list(torch.autograd.grad(loss, params, create_graph=False))
        updates = opt.prepare_update(grads)
        c_u = cosine_similarity_lists(updates, prev_u) if prev_u is not None else float("nan")
        prev_u = [u.detach().clone() for u in updates]

        losses.append(lval)
        imbalances.append(model.layer_imbalance())
        cos_list.append(c_u)
        traj_w.append(flatten_tensors(params, dtype=torch.float32).detach().cpu().numpy())

        do_seff = (step % 10 == 0) or (step == num_steps - 1)
        do_spec = (step % 25 == 0) or (step == num_steps - 1)
        do_flat = (step % 50 == 0) or (step == num_steps - 1)

        if do_seff or do_spec or do_flat:
            hvp_op = HVPOperator(loss_fn, params)
            try:
                if do_seff:
                    hu = hvp_op.hvp_list(updates)
                    se = compute_effective_sharpness(grads, updates, hu)["s_eff"]
                    seff_steps.append(step)
                    seff_vals.append(se)
                    with torch.no_grad():
                        acc = float((model(x_te).argmax(dim=-1) == y_te).float().mean().item())
                    test_accs.append(acc)

                if do_spec:
                    raw_ev, _ = lanczos_top_k(hvp_op.hvp_flat, dim=dim, k=20, num_iters=42, device=device, seed=step)
                    pre_ev = lanczos_preconditioned_spectrum(
                        hvp_op.hvp_flat, opt.apply_precond_inv_sqrt, params, k=20, num_iters=42, seed=step
                    )
                    spec_steps.append(step)
                    raw_top20.append([float(x) for x in raw_ev.cpu().tolist()])
                    pre_top20.append([float(x) for x in pre_ev.cpu().tolist()])
                    raw_lmax.append(float(raw_ev[0].item()))

                if do_flat:
                    tr_est = hutchinson_trace(hvp_op.hvp_flat, dim=dim, device=device, num_probes=12, seed=step)
                    g_flat = flatten_tensors(grads, dtype=torch.float64)
                    s_inf = solve_linf_sharpness_hvp(
                        hvp_op.hvp_flat, dim=dim, device=device, restarts=6, max_iters=8, seed=step, init_vecs=[g_flat]
                    )
                    tri_inf = compute_tri_alignment(grads, hvp_op.hvp_list, params, "linf", s_worst=s_inf, max_loc_iters=10)
                    s_op = solve_spectral_sharpness_hvp(
                        hvp_op.hvp_list, params, restarts=6, max_iters=8, seed=step, init_list=grads
                    )
                    tri_op = compute_tri_alignment(grads, hvp_op.hvp_list, params, "spectral", s_worst=s_op, max_loc_iters=10)

                    raw_tr.append(tr_est)
                    s_inf_hist.append(tri_inf["s_worst"])
                    s_op_hist.append(tri_op["s_worst"])
                    rho_align_inf.append(tri_inf["rho_align"])
                    rho_loc_inf.append(tri_inf["rho_loc"])
                    rho_basin_inf.append(tri_inf["rho_basin"])
                    rho_align_op.append(tri_op["rho_align"])
                    rho_loc_op.append(tri_op["rho_loc"])
                    rho_basin_op.append(tri_op["rho_basin"])
            finally:
                hvp_op.close()

        opt.apply_update(updates)

    # Top-30 final Hessian eigenvectors for mode-by-time oscillation energy heatmap
    heatmap = None
    if (not diverged) and len(traj_w) >= 40:
        hvp_op = HVPOperator(loss_fn, params)
        try:
            _, evecs30 = lanczos_top_k(
                hvp_op.hvp_flat, dim=dim, k=30, num_iters=62, device=device, seed=999, return_evecs=True
            )
            assert evecs30 is not None
            V30 = evecs30.detach().cpu().numpy()
        finally:
            hvp_op.close()
        arr = np.asarray(traj_w, dtype=np.float64)
        _, dw = rolling_mean_detrend(arr, window=20)
        heatmap = mode_oscillation_energies(dw[::2], V30, k=30)

    torch.cuda.empty_cache()
    tail_s = len(seff_vals) // 2
    valid_se = [lr * x for x in seff_vals[tail_s:] if math.isfinite(x)]
    valid_cos = [x for x in cos_list[len(cos_list) // 2 :] if math.isfinite(x)]

    flat_steps = [s for s in range(num_steps) if (s % 50 == 0 or s == num_steps - 1)][: len(raw_tr)]
    return {
        "opt_name": opt_name,
        "lr": lr,
        "diverged": diverged,
        "div_step": div_step,
        "wall_sec": time.time() - t0,
        "final_loss": float(losses[-1]) if (losses and not diverged) else float("inf"),
        "final_test_acc": float(test_accs[-1]) if test_accs else float("nan"),
        "final_imbalance": float(imbalances[-1]) if imbalances else float("nan"),
        "median_eta_seff": float(np.median(valid_se)) if valid_se else float("nan"),
        "mean_cos": float(np.mean(valid_cos)) if valid_cos else float("nan"),
        "final_raw_lmax": float(raw_lmax[-1]) if raw_lmax else float("nan"),
        "final_raw_tr": float(raw_tr[-1]) if raw_tr else float("nan"),
        "final_s_inf": float(s_inf_hist[-1]) if s_inf_hist else float("nan"),
        "final_s_op": float(s_op_hist[-1]) if s_op_hist else float("nan"),
        "mean_rho_align_op": float(np.mean(rho_align_op[len(rho_align_op) // 2 :])) if rho_align_op else float("nan"),
        "mean_rho_loc_op": float(np.mean(rho_loc_op[len(rho_loc_op) // 2 :])) if rho_loc_op else float("nan"),
        "mean_rho_basin_op": float(np.mean(rho_basin_op[len(rho_basin_op) // 2 :])) if rho_basin_op else float("nan"),
        "mean_rho_align_inf": float(np.mean(rho_align_inf[len(rho_align_inf) // 2 :])) if rho_align_inf else float("nan"),
        "losses": losses,
        "imbalances": imbalances,
        "cos_list": cos_list,
        "seff_steps": seff_steps,
        "seff_vals": seff_vals,
        "spec_steps": spec_steps,
        "raw_top20": raw_top20,
        "pre_top20": pre_top20,
        "raw_lmax": raw_lmax,
        "flat_steps": flat_steps,
        "raw_tr": raw_tr,
        "s_inf_hist": s_inf_hist,
        "s_op_hist": s_op_hist,
        "rho_align_inf": rho_align_inf,
        "rho_loc_inf": rho_loc_inf,
        "rho_basin_inf": rho_basin_inf,
        "rho_align_op": rho_align_op,
        "rho_loc_op": rho_loc_op,
        "rho_basin_op": rho_basin_op,
        "heatmap": heatmap,
    }


# ---------------------------------------------------------------------------
# Part 1B: Truly Changing Frustrated Nonlinear p-Spin Glass (float64, 10 seeds)
# ---------------------------------------------------------------------------

def run_pspin_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    opt_name = task["opt_name"]
    lr = float(task["lr"])
    seed = int(task["seed"])
    num_steps = int(task["num_steps"])
    is_matrix = opt_name.startswith("muon")

    model = NonlinearPSpinGlass(d=32, j_scale=0.75, h0_scale=0.45, c_conf=0.25, c_quart=0.15, r_target=1.5, tensor_seed=17, init_seed=seed)
    # For Muon variants, wrap the 32-dim parameter as a (4, 8) matrix parameter sharing the exact same energy landscape
    if is_matrix:
        w_mat = nn.Parameter(model.w.detach().clone().reshape(4, 8))
        params = [w_mat]
        def eval_energy():
            model.w.data.copy_(w_mat.data.reshape(-1))
            w = w_mat.reshape(-1)
            jw = torch.einsum("ijk,k->ij", model.J, w)
            cubic = (1.0 / 6.0) * torch.dot(w, jw @ w)
            quad = 0.5 * torch.dot(w, model.H0 @ w)
            r2 = torch.dot(w, w)
            conf = 0.25 * model.c_conf * ((r2 - model.r_target ** 2) ** 2)
            quart = 0.25 * model.c_quart * torch.sum(w ** 4)
            return cubic + quad + conf + quart + 2.0
    else:
        params = [model.w]
        eval_energy = model

    opt = PreconditionedOptimizer(params, OptimizerConfig(name=opt_name, lr=lr, beta1=0.0, beta2=0.99, eps=1e-12))

    H0 = model.exact_hessian()
    _, ev0 = torch.linalg.eigh(H0)
    v_top0 = ev0[:, -1].clone()

    losses: List[float] = []
    seff_list: List[float] = []
    grad_norms: List[float] = []
    eig_rot: List[float] = []  # 1 - |<v1(H_t), v1(H_0)>|
    diag_steps: List[int] = []
    lmax_hist: List[float] = []
    tr_hist: List[float] = []
    s_worst_hist: List[float] = []
    s_sdp_hist: List[float] = []
    sdp_gap_hist: List[float] = []
    rho_align_h: List[float] = []
    rho_loc_h: List[float] = []
    rho_basin_h: List[float] = []

    diverged = False
    div_step = -1
    catapult_spikes = 0
    geom = "spectral" if is_matrix else "linf"

    for step in range(num_steps):
        loss = eval_energy()
        lval = float(loss.detach().item())
        if not math.isfinite(lval) or lval > 1e4:
            diverged = True
            div_step = step
            break
        if step > 80 and losses and lval > 1.15 * losses[-1]:
            catapult_spikes += 1

        grads = list(torch.autograd.grad(loss, params, create_graph=False))
        updates = opt.prepare_update(grads)

        H = model.exact_hessian()
        u_flat = flatten_tensors(updates, dtype=torch.float64)
        hu = unflatten_like(H @ u_flat, params)
        se = compute_effective_sharpness(grads, updates, hu)["s_eff"]
        gn = compute_norms(grads, updates)

        losses.append(lval)
        seff_list.append(se)
        grad_norms.append(gn["grad_nuc"] if is_matrix else gn["grad_l1"])

        if step % 10 == 0 or step == num_steps - 1:
            evals, evecs = torch.linalg.eigh(H)
            lmax = float(evals[-1].item())
            tr_v = float(evals.sum().item())
            rot = 1.0 - abs(float(torch.dot(evecs[:, -1], v_top0).item()))

            def _hvp_list(vs):
                vf = flatten_tensors(vs, dtype=torch.float64)
                return unflatten_like(H @ vf, params)

            s_inf, _ = solve_linf_sharpness_exact_matrix(H, restarts=15, max_power_iters=40, seed=step)
            s_sdp = solve_linf_sdp_upper_bound(H, maxiter=150)
            if is_matrix:
                s_w = solve_spectral_sharpness_matrix(H, params, restarts=15, max_iters=50, seed=step, init_list=grads)
                tri = compute_tri_alignment(grads, _hvp_list, params, "spectral", s_worst=s_w, max_loc_iters=20)
                sdp_gap = max(0.0, (s_sdp - s_inf) / max(s_sdp, 1e-12))
            else:
                tri = compute_tri_alignment(grads, _hvp_list, params, "linf", s_worst=s_inf, s_sdp=s_sdp, max_loc_iters=20, H_exact=H)
                sdp_gap = tri.get("sdp_hardness_gap", 0.0)

            diag_steps.append(step)
            eig_rot.append(rot)
            lmax_hist.append(lmax)
            tr_hist.append(tr_v)
            s_worst_hist.append(tri["s_worst"])
            s_sdp_hist.append(s_sdp)
            sdp_gap_hist.append(sdp_gap)
            rho_align_h.append(tri["rho_align"])
            rho_loc_h.append(tri["rho_loc"])
            rho_basin_h.append(tri["rho_basin"])

        opt.apply_update(updates)

    tail = len(rho_align_h) // 2
    valid_se = [lr * x for x in seff_list[len(seff_list) // 2 :] if math.isfinite(x)]
    return {
        "opt_name": opt_name,
        "lr": lr,
        "seed": seed,
        "diverged": diverged,
        "div_step": div_step,
        "catapult_spikes": catapult_spikes,
        "final_loss": float(losses[-1]) if (losses and not diverged) else float("inf"),
        "median_eta_seff": float(np.median(valid_se)) if valid_se else float("nan"),
        "max_eig_rot": float(max(eig_rot)) if eig_rot else 0.0,
        "mean_rho_align": float(np.mean(rho_align_h[tail:])) if rho_align_h else float("nan"),
        "mean_rho_loc": float(np.mean(rho_loc_h[tail:])) if rho_loc_h else float("nan"),
        "mean_rho_basin": float(np.mean(rho_basin_h[tail:])) if rho_basin_h else float("nan"),
        "mean_sdp_gap": float(np.mean(sdp_gap_hist[tail:])) if sdp_gap_hist else float("nan"),
        "s_worst_change": (s_worst_hist[-1] / s_worst_hist[0]) if (len(s_worst_hist) >= 2 and s_worst_hist[0] > 0) else float("nan"),
        "lmax_change": (lmax_hist[-1] / lmax_hist[0]) if (len(lmax_hist) >= 2 and lmax_hist[0] > 0) else float("nan"),
        "losses": losses,
        "seff_list": seff_list,
        "grad_norms": grad_norms,
        "diag_steps": diag_steps,
        "eig_rot": eig_rot,
        "lmax_hist": lmax_hist,
        "tr_hist": tr_hist,
        "s_worst_hist": s_worst_hist,
        "sdp_gap_hist": sdp_gap_hist,
        "rho_align_h": rho_align_h,
        "rho_loc_h": rho_loc_h,
        "rho_basin_h": rho_basin_h,
    }


def main() -> None:
    t0 = time.time()
    apply_style()

    # Disable TF32 on H100 matching William's exact ground-truth precision protocol
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(REPO_ROOT, "runs", "ext1")
    fig_dir = os.path.join(REPO_ROOT, "reports", "figures", "ext1")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    anomalies: List[Dict[str, Any]] = []

    # =======================================================================
    # PART 1A: REAL MNIST (60,000 full-batch, width-16 Tanh MLP)
    # =======================================================================
    print("=== Track 1A: Full-Batch 60k MNIST (Width-16 Tanh, TF32 off) ===")
    x_tr, y_tr, x_te, y_te = load_mnist_or_fashion("mnist", data_dir=os.path.join(REPO_ROOT, "data"), n_train=None, n_test=2000, device=device)

    mnist_opts = ["gd", "rmsprop", "muon_unscaled", "shampoo_1s", "shampoo_2s", "soap", "hyperball_muon"]
    mnist_lrs: Dict[str, float] = {}
    print("Automated LR bracketing on 60k MNIST...")
    for o in mnist_opts:
        grid = [float(x) for x in np.geomspace(5e-2, 4.0, 11)] if o == "gd" else [float(x) for x in np.geomspace(5e-4, 0.15, 11)]
        br = bracket_learning_rates(
            model_factory=lambda: (set_seed(3079) or Width16TanhMNIST().to(device)),
            loss_fn_factory=lambda m: (lambda: F.cross_entropy(m(x_tr), y_tr)),
            opt_name=o,
            beta1=0.0,
            beta2=0.99,
            pilot_steps=80,
            lr_grid=grid,
            diag_every=20,
        )
        # Pick crisp mid-EoS LR (blend of eta_eos_low and mid_eos for non-GD, mid_eos for GD)
        lr_sel = br["bracketed"]["mid_eos"] if o == "gd" else math.sqrt(br["eta_eos_low"] * br["bracketed"]["mid_eos"])
        # Keep Shampoo-1S near William's reference 0.036 if pilot agrees
        if o == "shampoo_1s":
            lr_sel = min(max(lr_sel, 0.015), 0.045)
        mnist_lrs[o] = float(lr_sel)
        print(f"  [MNIST | {o:16s}] selected lr = {lr_sel:.4e} (pilot low={br['eta_eos_low']:.3e}, mid={br['bracketed']['mid_eos']:.3e})")

    mnist_res: Dict[str, Dict[str, Any]] = {}
    for o in mnist_opts:
        r = run_mnist_optimizer(o, mnist_lrs[o], x_tr, y_tr, x_te, y_te, num_steps=450, seed=3079)
        if r["diverged"] and r["div_step"] < 150:
            anomalies.append({"context": f"MNIST | {o} (lr={mnist_lrs[o]:.3e})", "step": str(r["div_step"]), "detail": "Early divergence; re-ran at 0.4× LR."})
            r = run_mnist_optimizer(o, 0.4 * mnist_lrs[o], x_tr, y_tr, x_te, y_te, num_steps=450, seed=3079)
        elif r["diverged"]:
            anomalies.append({"context": f"MNIST | {o} (lr={mnist_lrs[o]:.3e})", "step": str(r["div_step"]), "detail": f"Diverged at step {r['div_step']}."})
        mnist_res[o] = r
        print(
            f"  [MNIST | {o:16s}] lr={r['lr']:.2e}  L_T={r['final_loss']:.4f}  acc={r['final_test_acc']*100:.1f}%  "
            f"eta*Seff={r['median_eta_seff']:.2f}  imb={r['final_imbalance']:.3f}  "
            f"rho_op={r['mean_rho_align_op']:.2f} (loc={r['mean_rho_loc_op']:.2f}, bas={r['mean_rho_basin_op']:.2f})  ({r['wall_sec']:.1f}s)"
        )

    # =======================================================================
    # PART 1B: TRULY CHANGING FRUSTRATED NONLINEAR p-SPIN GLASS (d=32, 10 seeds)
    # =======================================================================
    print("\n=== Track 1B: Truly Changing Frustrated Nonlinear p-Spin Glass (d=32, 10 seeds, float64) ===")
    pspin_opts = ["gd", "signgd_scaled", "signgd_unscaled", "muon_scaled", "muon_unscaled"]
    pspin_lrs: Dict[str, float] = {}
    for o in pspin_opts:
        m0 = NonlinearPSpinGlass(d=32, j_scale=0.75, h0_scale=0.45, c_conf=0.25, c_quart=0.15, r_target=1.5, tensor_seed=17, init_seed=0)
        H0 = m0.exact_hessian()
        lmax0 = float(torch.linalg.eigvalsh(H0)[-1].item())
        sinf0, _ = solve_linf_sharpness_exact_matrix(H0, restarts=20, seed=0)
        sop0 = solve_spectral_sharpness_matrix(H0, [nn.Parameter(torch.zeros(4, 8, dtype=torch.float64))], restarts=20, max_iters=60, seed=0)
        if o == "gd":
            pspin_lrs[o] = 0.85 * (2.0 / lmax0)
        elif o == "signgd_scaled":
            pspin_lrs[o] = 0.90 * (2.0 / sinf0)
        elif o == "muon_scaled":
            pspin_lrs[o] = 0.90 * (2.0 / sop0)
        elif o == "signgd_unscaled":
            pspin_lrs[o] = 0.025
        else:
            pspin_lrs[o] = 0.06
        print(f"  [p-Spin | {o:16s}] lr = {pspin_lrs[o]:.4e}")

    pspin_tasks = [{"opt_name": o, "lr": pspin_lrs[o], "seed": s, "num_steps": 450} for o in pspin_opts for s in range(10)]
    pspin_runs: Dict[str, List[Dict[str, Any]]] = {o: [] for o in pspin_opts}
    with ProcessPoolExecutor(max_workers=20, mp_context=mp.get_context("spawn")) as pool:
        futs = [pool.submit(run_pspin_worker, t) for t in pspin_tasks]
        for fut in as_completed(futs):
            r = fut.result()
            pspin_runs[r["opt_name"]].append(r)
            if r["diverged"]:
                anomalies.append({"context": f"pSpin | {r['opt_name']} seed={r['seed']}", "step": str(r["div_step"]), "detail": "Diverged on nonlinear p-spin glass."})

    for o in pspin_opts:
        rs = [r for r in pspin_runs[o] if not r["diverged"]]
        if rs:
            print(
                f"  [p-Spin | {o:16s}] {len(rs)}/10 stable | rot={np.mean([r['max_eig_rot'] for r in rs]):.2f} | "
                f"rho={np.mean([r['mean_rho_align'] for r in rs]):.2f} "
                f"(loc={np.mean([r['mean_rho_loc'] for r in rs]):.2f}, bas={np.mean([r['mean_rho_basin'] for r in rs]):.2f}) | "
                f"SDP gap={np.mean([r['mean_sdp_gap'] for r in rs]):.3f} | "
                f"S_w ratio={np.mean([r['s_worst_change'] for r in rs]):.2f} | spikes={np.mean([r['catapult_spikes'] for r in rs]):.1f}"
            )

    # =======================================================================
    # FIGURES (3 clean, high-clarity figures)
    # =======================================================================
    print("\n=== Generating Track 1 Figures ===")

    # Figure 1A: MNIST Oscillation Heatmaps (top row, 4 key optimizers) + Layer Imbalance & Top-20 Eigenvalues (bottom row)
    fig = plt.figure(figsize=(16.5, 8.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.28)
    hm_opts = ["gd", "rmsprop", "muon_unscaled", "shampoo_1s"]
    for i, o in enumerate(hm_opts):
        ax = fig.add_subplot(gs[0, i])
        r = mnist_res[o]
        if r["heatmap"] is not None:
            log_hm = np.log10(r["heatmap"].T + 1e-16)
            im = ax.imshow(
                log_hm, aspect="auto", origin="lower", extent=[0, len(r["losses"]), 1, 30],
                cmap="inferno", vmin=-11, vmax=-3,
            )
            if i == 3:
                fig.colorbar(im, ax=ax, fraction=0.05, pad=0.04, label=r"$\log_{10}|\langle \delta w_t, v_k\rangle|^2$")
        ax.set_title(f"MNIST: {get_label(o)}\n(η={r['lr']:.2e}, acc={r['final_test_acc']*100:.1f}%)", fontsize=10)
        ax.set_xlabel("Step t")
        if i == 0:
            ax.set_ylabel("Hessian Eigenmode k (1=Top)")

    # Bottom-left (col 0-1): Layer imbalance trajectory across ALL 7 MNIST optimizers
    ax_imb = fig.add_subplot(gs[1, 0:2])
    for o in mnist_opts:
        r = mnist_res[o]
        ax_imb.plot(r["imbalances"], color=get_color(o), linestyle=get_linestyle(o), linewidth=2.0, label=f"{get_label(o)} (end={r['final_imbalance']:.2f})")
    ax_imb.set_xlabel("Step t")
    ax_imb.set_ylabel(r"Adjacent-Layer Imbalance $\|W_2^\top W_2 - W_1 W_1^\top\|_F$")
    ax_imb.set_title("Does Shampoo-1S's Layer-Imbalance Pathology Hold on Real MNIST?")
    ax_imb.legend(fontsize=8.2, ncol=2)

    # Bottom-right (col 2-3): Top-20 Preconditioned Eigenvalues normalized by 2/eta (GD vs Shampoo-1S vs Shampoo-2S vs SOAP)
    ax_ev = fig.add_subplot(gs[1, 2:4])
    for o in ["gd", "rmsprop", "shampoo_1s", "shampoo_2s", "soap"]:
        r = mnist_res[o]
        if r["pre_top20"]:
            ev = np.asarray(r["pre_top20"][-1], dtype=np.float64)
            ax_ev.plot(np.arange(1, len(ev) + 1), ev / (2.0 / r["lr"]), marker="o", markersize=3.8, color=get_color(o), label=get_label(o))
    ax_ev.axhline(1.0, color="#0f172a", linestyle="--", linewidth=1.3, label=r"EoS Edge ($2/\eta$)")
    ax_ev.set_yscale("log")
    ax_ev.set_xlabel("Preconditioned Eigenvalue Rank k (Top 20 via float64 Lanczos)")
    ax_ev.set_ylabel(r"Final $\lambda_k(\tilde{H}_T) / (2/\eta)$")
    ax_ev.set_title("Final Preconditioned Top-20 Spectrum on Real MNIST")
    ax_ev.legend(fontsize=8.2, ncol=2)

    fig.suptitle("Track 1A — Real 60k MNIST (Width-16 Tanh): Mode Heatmaps, Layer Imbalance & Preconditioned Spectra", fontsize=13, fontweight="bold", y=0.99)
    fig1_path = save_figure(fig, os.path.join(fig_dir, "fig1_mnist_eigenmodes_heatmaps.png"))

    # Figure 1B: Real MNIST Global Flatness Trajectories & Tri-Alignment Decomposition
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.2))
    # Row 0: lambda_max(H_t), Tr(H_t), S_op(H_t)
    for o in mnist_opts:
        r = mnist_res[o]
        c, ls, lbl = get_color(o), get_linestyle(o), get_label(o)
        axes[0, 0].plot(r["spec_steps"], r["raw_lmax"], color=c, linestyle=ls, label=lbl)
        axes[0, 1].plot(r["flat_steps"], r["raw_tr"], color=c, linestyle=ls, label=lbl)
        axes[0, 2].plot(r["flat_steps"], r["s_op_hist"], color=c, linestyle=ls, label=lbl)
    axes[0, 0].set_title(r"Global Raw Sharpness $\lambda_{\max}(H_t)$")
    axes[0, 0].set_ylabel(r"$\lambda_{\max}(H_t)$")
    axes[0, 0].legend(fontsize=7.3, ncol=2)
    axes[0, 1].set_title(r"Global Hessian Trace $\mathrm{Tr}(H_t)$ (Hutchinson)")
    axes[0, 1].set_ylabel(r"$\mathrm{Tr}(H_t)$")
    axes[0, 2].set_title(r"Worst-Case Spectral Sharpness $S_{\mathrm{op}}(H_t)$")
    axes[0, 2].set_ylabel(r"$S_{\mathrm{op}}(H_t)$")

    # Row 1: eta*S_eff(t) vs 2, S_inf(H_t), and Tri-Alignment Bar Decomposition (rho_align = rho_loc * rho_basin)
    for o in mnist_opts:
        r = mnist_res[o]
        c, ls, lbl = get_color(o), get_linestyle(o), get_label(o)
        axes[1, 0].plot(r["seff_steps"], [r["lr"] * s for s in r["seff_vals"]], color=c, linestyle=ls, label=lbl)
        axes[1, 1].plot(r["flat_steps"], r["s_inf_hist"], color=c, linestyle=ls, label=lbl)
    add_eos_reference_line(axes[1, 0], lr=1.0, normalized=True)
    axes[1, 0].set_ylim(0, 3.5)
    axes[1, 0].set_title(r"Directional Effective Sharpness $\eta S_{\mathrm{eff}}(t)$")
    axes[1, 0].set_xlabel("Step t")
    axes[1, 0].set_ylabel(r"$\eta S_{\mathrm{eff}}(t)$")
    axes[1, 1].set_title(r"Worst-Case Max-Cut Sharpness $S_\infty(H_t)$")
    axes[1, 1].set_xlabel("Step t")
    axes[1, 1].set_ylabel(r"$S_\infty(H_t)$")

    ax_tri = axes[1, 2]
    xp = np.arange(len(mnist_opts))
    w_b = 0.26
    ra = [mnist_res[o]["mean_rho_align_op"] for o in mnist_opts]
    rl = [mnist_res[o]["mean_rho_loc_op"] for o in mnist_opts]
    rb = [mnist_res[o]["mean_rho_basin_op"] for o in mnist_opts]
    ax_tri.bar(xp - w_b, ra, width=w_b, color="#dc2626", label=r"Global $\rho_{\mathrm{align}}$")
    ax_tri.bar(xp, rl, width=w_b, color="#2563eb", label=r"Local Basin $\rho_{\mathrm{loc}}$")
    ax_tri.bar(xp + w_b, rb, width=w_b, color="#0d9488", label=r"Basin/Global $\rho_{\mathrm{basin}}$")
    ax_tri.set_xticks(xp)
    ax_tri.set_xticklabels([get_label(o).replace(" (", "\n(") for o in mnist_opts], rotation=28, ha="right", fontsize=7.5)
    ax_tri.set_ylim(0, 1.08)
    ax_tri.set_ylabel("Alignment Ratio")
    ax_tri.set_title(r"MNIST Tri-Alignment ($\rho_{\mathrm{align}} = \rho_{\mathrm{loc}} \cdot \rho_{\mathrm{basin}}$)")
    ax_tri.legend(fontsize=7.5, loc="lower right")

    fig.suptitle("Track 1A — Real 60k MNIST: Global Flatness Bias vs. Local-Basin Alignment", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig2_path = save_figure(fig, os.path.join(fig_dir, "fig2_mnist_flatness_and_alignment.png"))

    # Figure 1C: Nonlinear p-Spin Glass (d=32, 10 seeds)
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 8.4))
    # Top-left: Loss trajectories (seed=0) showing catapults/spikes + eigenvector rotation inset metric
    ax = axes[0, 0]
    for o in pspin_opts:
        r0 = sorted(pspin_runs[o], key=lambda x: x["seed"])[0]
        ax.plot(r0["losses"], color=get_color(o), linestyle=get_linestyle(o), label=f"{get_label(o)} (rot={r0['max_eig_rot']:.2f}, spikes={r0['catapult_spikes']})")
    ax.set_xlabel("Step t")
    ax.set_ylabel("Loss L(w_t)")
    ax.set_title("Nonlinear 3-Spin Glass (d=32): Loss & Catapult Spikes (Seed 0)")
    ax.legend(fontsize=7.8)

    # Top-right: Tri-Alignment & SDP Hardness Gap across 10 seeds (grouped bar)
    ax = axes[0, 1]
    xp = np.arange(len(pspin_opts))
    w_b = 0.21
    means_ra = [np.mean([r["mean_rho_align"] for r in pspin_runs[o] if not r["diverged"]]) for o in pspin_opts]
    means_rl = [np.mean([r["mean_rho_loc"] for r in pspin_runs[o] if not r["diverged"]]) for o in pspin_opts]
    means_rb = [np.mean([r["mean_rho_basin"] for r in pspin_runs[o] if not r["diverged"]]) for o in pspin_opts]
    means_sdp = [np.mean([r["mean_sdp_gap"] for r in pspin_runs[o] if not r["diverged"]]) for o in pspin_opts]
    ax.bar(xp - 1.5 * w_b, means_ra, width=w_b, color="#dc2626", label=r"$\rho_{\mathrm{align}}$ (Global)")
    ax.bar(xp - 0.5 * w_b, means_rl, width=w_b, color="#2563eb", label=r"$\rho_{\mathrm{loc}}$ (Local Basin)")
    ax.bar(xp + 0.5 * w_b, means_rb, width=w_b, color="#0d9488", label=r"$\rho_{\mathrm{basin}}$ (Basin/Global)")
    ax.bar(xp + 1.5 * w_b, means_sdp, width=w_b, color="#64748b", label="SDP Hardness Gap")
    ax.set_xticks(xp)
    ax.set_xticklabels([get_label(o).replace(" (", "\n(") for o in pspin_opts], fontsize=8.0)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Mean Over 10 Seeds (Tail)")
    ax.set_title("Frustrated Nonlinear 3-Spin Glass: Tri-Alignment & SDP Gap")
    ax.legend(fontsize=7.5, ncol=2)

    # Bottom-left: Global Flatness S_worst(H(w_t)) normalized by S_worst(H(w_0)) — testing Global Flatness Bias!
    ax = axes[1, 0]
    for o in pspin_opts:
        r0 = sorted(pspin_runs[o], key=lambda x: x["seed"])[0]
        if r0["s_worst_hist"]:
            sw0 = r0["s_worst_hist"][0]
            ax.plot(r0["diag_steps"], [v / sw0 for v in r0["s_worst_hist"]], color=get_color(o), linestyle=get_linestyle(o), label=get_label(o))
    ax.axhline(1.0, color="#0f172a", linestyle="--", linewidth=1.1)
    ax.set_xlabel("Step t")
    ax.set_ylabel(r"Normalized Global Sharpness $S_{\mathrm{worst}}(H_t) / S_{\mathrm{worst}}(H_0)$")
    ax.set_title("Does EoS Flatten Global Worst-Case Sharpness in a 3-Spin Glass?")
    ax.legend(fontsize=8)

    # Bottom-right: Eigenvector Rotation 1 - |<v1(H_t), v1(H_0)>| proving H(w_t) genuinely changes!
    ax = axes[1, 1]
    for o in pspin_opts:
        r0 = sorted(pspin_runs[o], key=lambda x: x["seed"])[0]
        ax.plot(r0["diag_steps"], r0["eig_rot"], color=get_color(o), linestyle=get_linestyle(o), label=get_label(o))
    ax.set_xlabel("Step t")
    ax.set_ylabel(r"Top Eigenvector Rotation $1 - |\langle v_1(H_t), v_1(H_0)\rangle|$")
    ax.set_title("Proof of State-Dependent Rotating Hessian Eigenvectors")
    ax.legend(fontsize=8)

    fig.suptitle("Track 1B — Truly Changing Nonlinear 3-Spin Glass (d=32, 10 Seeds, Exact Float64 Hessian)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig3_path = save_figure(fig, os.path.join(fig_dir, "fig3_pspin_glass_dynamics.png"))

    # =======================================================================
    # TABLES & SUMMARY JSON
    # =======================================================================
    t1_rows = []
    for o in mnist_opts:
        r = mnist_res[o]
        t1_rows.append(
            [
                get_label(o),
                f"{r['lr']:.2e}",
                f"{r['final_loss']:.4f}",
                f"{r['final_test_acc']*100:.1f}%",
                f"{r['median_eta_seff']:.2f}",
                f"{r['final_imbalance']:.3f}",
                f"{r['final_raw_lmax']:.2f}",
                f"{r['final_s_op']:.1f}",
                f"{r['mean_rho_align_op']:.2f} ({r['mean_rho_loc_op']:.2f}×{r['mean_rho_basin_op']:.2f})",
            ]
        )

    t2_rows = []
    for o in pspin_opts:
        rs = [r for r in pspin_runs[o] if not r["diverged"]]
        t2_rows.append(
            [
                get_label(o),
                f"{len(rs)}/10",
                f"{np.mean([r['final_loss'] for r in rs]):.3f}" if rs else "—",
                f"{np.mean([r['max_eig_rot'] for r in rs]):.2f}" if rs else "—",
                f"{np.mean([r['mean_rho_align'] for r in rs]):.2f}" if rs else "—",
                f"{np.mean([r['mean_rho_loc'] for r in rs]):.2f}" if rs else "—",
                f"{np.mean([r['mean_rho_basin'] for r in rs]):.2f}" if rs else "—",
                f"{np.mean([r['mean_sdp_gap'] for r in rs]):.3f}" if rs else "—",
                f"{np.mean([r['s_worst_change'] for r in rs]):.2f}×" if rs else "—",
                f"{np.mean([r['catapult_spikes'] for r in rs]):.1f}" if rs else "—",
            ]
        )

    wall_min = (time.time() - t0) / 60.0
    summary = {
        "branch": "exp/mnist-eigenmodes-and-pspin",
        "wall_minutes": wall_min,
        "health_notes": "Full-batch 60k MNIST width-16 Tanh (7 optimizers, TF32 off) + 50 nonlinear 3-spin glass runs (10 seeds × 5 optimizers, exact float64 H).",
        "figures": [
            {"title": "Track 1A: Real MNIST Mode Heatmaps, Layer Imbalance & Preconditioned Spectra", "path": os.path.relpath(fig1_path, REPO_ROOT)},
            {"title": "Track 1A: Real MNIST Global Flatness Trajectories & Tri-Alignment", "path": os.path.relpath(fig2_path, REPO_ROOT)},
            {"title": "Track 1B: Nonlinear 3-Spin Glass Rotating Hessian, Tri-Alignment & Flatness", "path": os.path.relpath(fig3_path, REPO_ROOT)},
        ],
        "tables": [
            {
                "title": "Table E1.1: Real 60k MNIST (Width-16 Tanh) — Imbalance, Global Flatness & Tri-Alignment",
                "columns": ["Optimizer", "LR η", "Final Loss", "Test Acc", "η·S_eff", "Imbalance", "λ_max(H)", "S_op(H)", "ρ_align (ρ_loc × ρ_basin)"],
                "rows": t1_rows,
            },
            {
                "title": "Table E1.2: Truly Changing Nonlinear 3-Spin Glass (d=32, 10 Seeds) — Tri-Alignment, SDP Gap & Catapults",
                "columns": ["Optimizer", "Stable", "Final Loss", "Eig. Rot.", "ρ_align", "ρ_loc", "ρ_basin", "SDP Gap", "S_worst(T)/S_worst(0)", "Spikes"],
                "rows": t2_rows,
            },
        ],
        "anomalies": anomalies,
    }
    out_json = os.path.join(REPO_ROOT, "reports", "ext1_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_json} (wall time: {wall_min:.2f} min)")


if __name__ == "__main__":
    main()
