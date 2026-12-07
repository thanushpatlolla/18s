#!/usr/bin/env python3
"""Spectral-Space Max-Cut & Non-Abelian O(r) Orthogonal Spin Glasses (Exact float64).

Directly tests whether Muon (exact SVD polar factor) solves a literal Max-Cut problem
in spectral / orthogonal space — both with fixed and genuinely changing nonlinear Hessians:

  Model 1A: Exact Spectral-Space Max-Cut Spin Glass (m=20, W in R^{20x20}, d=400)
            Hidden random orthogonal bases (U_*, V_*), spectral diagonal s = diag(U_*^T W V_*),
            frustrated SK quadratic H_SK + nonlinear 3-spin tensor J^{(3)}_{ijk} s_i s_j s_k
            (so H(W_t) genuinely changes & rotates!).
            Theorem: At c_off=0, S_op(H(W)) == S_inf(H_s(W)) identically, and Muon's polar step
            U_* diag(sign(g_s)) V_*^T literally executes Sign Power Iteration / Max-Cut in
            singular-value space!
  Model 1B: Off-Diagonal Coupling & Basis-Mixing Dial (c_off in {0.0, 0.05, 0.20, 0.60, 1.50})
            Tests how adding off-diagonal curvature + nonlinear cross-coupling lets continuous
            orthogonal rotations escape discrete +-1 singular-value Max-Cut trapping.
  Model 2:  True Non-Abelian O(4)^K Orthogonal Synchronization Spin Glass (K=10 blocks of 4x4, d=160)
            No pinned basis! Frustrated random orthogonal couplings R_{ab} in O(4) + state-dependent
            nonlinear 3-body matrix interaction Tr(W_a^T W_b W_c) + confining quartic.
            Tests whether continuous non-Abelian O(4)^K spectral Max-Cut STILL exhibits
            frustrated local-basin trapping (rho_basin < 1) and 'many edges' across 15 seeds!
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.hessian import compute_exact_hessian, flatten_tensors
from src.models import make_spinglass_quadratic_H
from src.optimizers import OptimizerConfig, PreconditionedOptimizer, _exact_polar
from src.sharpness import (
    compute_effective_sharpness,
    compute_tri_alignment,
    solve_linf_sdp_upper_bound,
    solve_linf_sharpness_exact_matrix,
    solve_spectral_sharpness_hvp,
    solve_spectral_sharpness_matrix,
)


def _rand_orthogonal(m: int, rng: np.random.Generator) -> torch.Tensor:
    A = rng.standard_normal((m, m))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs[None, :]
    return torch.tensor(Q, dtype=torch.float64)


# ---------------------------------------------------------------------------
# Model 1: Exact Spectral-Space Max-Cut Spin Glass (Fixed & Nonlinear 3-Spin)
# ---------------------------------------------------------------------------

class SpectralMaxCutSpinGlass(nn.Module):
    """Matrix W in R^{m x m} with hidden orthogonal bases (U_*, V_*).

    Let Z = U_*^T W V_*, s = diag(Z) in R^m, Z_off = Z - diag(s).
    L(W) = 0.5 * s^T H_SK s
         + (gamma3 / 6) * sum_{i,j,k} J_{ijk} s_i s_j s_k      [nonlinear 3-spin -> changing H(W)!]
         + (c_conf / 4) * (||s||^2 - r^2)^2 + (c_q / 4) * sum s_i^4
         + 0.5 * c_off * ||Z_off||_F^2
         + (gamma_mix / 2) * sum_i s_i * ||(Z_off)_{i,:}||^2   [nonlinear basis-mixing when c_off > 0]
         + shift
    """

    def __init__(
        self,
        m: int = 20,
        gamma3: float = 0.65,
        c_off: float = 0.0,
        gamma_mix: float = 0.0,
        c_conf: float = 0.20,
        c_quart: float = 0.12,
        r_target: float = 1.4,
        problem_seed: int = 17,
        init_seed: int = 0,
    ):
        super().__init__()
        self.m = m
        self.gamma3 = gamma3
        self.c_off = c_off
        self.gamma_mix = gamma_mix
        self.c_conf = c_conf
        self.c_quart = c_quart
        self.r_target = r_target

        rng = np.random.default_rng(problem_seed)
        U_star = _rand_orthogonal(m, rng)
        V_star = _rand_orthogonal(m, rng)
        self.register_buffer("U_star", U_star)
        self.register_buffer("V_star", V_star)

        # Frustrated SK quadratic on spectral diagonal s in R^m
        H_sk = 0.55 * make_spinglass_quadratic_H(d=m, lambda_min=0.06, seed=problem_seed + 100)
        self.register_buffer("H_sk", H_sk)

        # Symmetric zero-diagonal random 3-spin tensor on s in R^m
        raw_J = rng.choice([-1.0, 1.0], size=(m, m, m))
        J_sym = (
            raw_J
            + raw_J.transpose(0, 2, 1)
            + raw_J.transpose(1, 0, 2)
            + raw_J.transpose(1, 2, 0)
            + raw_J.transpose(2, 0, 1)
            + raw_J.transpose(2, 1, 0)
        ) / 6.0
        for i in range(m):
            J_sym[i, i, :] = 0.0
            J_sym[i, :, i] = 0.0
            J_sym[:, i, i] = 0.0
        J_sym = gamma3 * J_sym / float(m)
        self.register_buffer("J3", torch.tensor(J_sym, dtype=torch.float64))

        # Initialize W0 as a GENERAL DENSE matrix in standard coordinates
        # (Wait: even from a dense random W0, at c_off=0 the gradient is purely U_* diag(g_s) V_*^T!)
        g = torch.Generator().manual_seed(init_seed)
        s0 = torch.randn(m, generator=g, dtype=torch.float64)
        s0 = s0 / torch.linalg.norm(s0) * (r_target * 0.9)
        if c_off > 0.0:
            Z0 = torch.diag(s0) + 0.15 * torch.randn(m, m, generator=g, dtype=torch.float64) / math.sqrt(m)
            Z0 = Z0 - torch.diag(torch.diag(Z0)) + torch.diag(s0)
        else:
            # Dense W0 whose rotated Z0 = diag(s0) + random off-diag (nullspace of L at c_off=0)
            Z0 = torch.diag(s0) + 0.15 * torch.randn(m, m, generator=g, dtype=torch.float64) / math.sqrt(m)
            Z0 = Z0 - torch.diag(torch.diag(Z0)) + torch.diag(s0)
        W0 = U_star @ Z0 @ V_star.T
        self.W = nn.Parameter(W0)

    def forward(self) -> torch.Tensor:
        Z = self.U_star.T @ self.W @ self.V_star
        s = torch.diag(Z)
        Z_off = Z - torch.diag(s)

        quad = 0.5 * torch.dot(s, self.H_sk @ s)
        if self.gamma3 != 0.0:
            js = torch.einsum("ijk,k->ij", self.J3, s)
            cubic = (1.0 / 6.0) * torch.dot(s, js @ s)
        else:
            cubic = torch.tensor(0.0, dtype=torch.float64, device=s.device)

        r2 = torch.dot(s, s)
        conf = 0.25 * self.c_conf * ((r2 - self.r_target ** 2) ** 2) + 0.25 * self.c_quart * torch.sum(s ** 4)
        off_quad = 0.5 * self.c_off * torch.sum(Z_off * Z_off)
        if self.gamma_mix != 0.0:
            row_e = torch.sum(Z_off * Z_off, dim=1)
            mix = 0.5 * self.gamma_mix * torch.dot(s, row_e)
        else:
            mix = torch.tensor(0.0, dtype=torch.float64, device=s.device)
        return quad + cubic + conf + off_quad + mix + 3.0

    @torch.no_grad()
    def spectral_diagonal_hessian(self) -> torch.Tensor:
        """Exact m x m Hessian H_s(W) = d^2 L / ds^2 in the rotated spectral diagonal subspace."""
        Z = self.U_star.T @ self.W.detach() @ self.V_star
        s = torch.diag(Z)
        eye = torch.eye(self.m, dtype=torch.float64, device=s.device)
        r2 = torch.dot(s, s)
        H_s = self.H_sk.clone()
        if self.gamma3 != 0.0:
            H_s = H_s + torch.einsum("ijk,k->ij", self.J3, s)
        H_s = H_s + self.c_conf * ((r2 - self.r_target ** 2) * eye + 2.0 * torch.outer(s, s))
        H_s = H_s + 3.0 * self.c_quart * torch.diag(s * s)
        return 0.5 * (H_s + H_s.T)

    @torch.no_grad()
    def fast_hvp(self, V: torch.Tensor) -> torch.Tensor:
        """Exact O(m^3) analytical Hessian-vector product H(W)[V] in float64."""
        Z = self.U_star.T @ self.W.detach() @ self.V_star
        s = torch.diag(Z)
        Z_off = Z - torch.diag(s)
        H_s = self.spectral_diagonal_hessian()

        dZ = self.U_star.T @ V.to(torch.float64) @ self.V_star
        ds = torch.diag(dZ)
        dZ_off = dZ - torch.diag(ds)

        out_s = H_s @ ds
        out_off = self.c_off * dZ_off
        if self.gamma_mix != 0.0:
            # d/ds_i (0.5 * g * s_i * ||Z_off[i]||^2) = 0.5 * g * ||Z_off[i]||^2
            # Cross terms: d^2/ds_i dZ_off[i,j] = g * Z_off[i,j]
            out_s = out_s + self.gamma_mix * torch.sum(Z_off * dZ_off, dim=1)
            out_off = out_off + self.gamma_mix * (s.unsqueeze(1) * dZ_off + ds.unsqueeze(1) * Z_off)
            out_off = out_off - torch.diag(torch.diag(out_off))

        out_Z = out_off + torch.diag(out_s)
        return self.U_star @ out_Z @ self.V_star.T


# ---------------------------------------------------------------------------
# Model 2: True Non-Abelian O(r)^K Orthogonal Synchronization Spin Glass
# ---------------------------------------------------------------------------

class NonAbelianOrthogonalSpinGlass(nn.Module):
    """K interacting r x r matrix spins W = (W_1, ..., W_K) in (R^{r x r})^K (no pinned basis!).

    L(W) = 0.5 * sum_{a, b} J_{ab} <W_a, R_{ab} W_b>     [frustrated O(r) synchronization spin glass]
         + (gamma3 / 6) * sum_{a,b,c} T_{abc} Tr(W_a^T W_b W_c)   [nonlinear 3-body -> changing H(W)!]
         + (c_conf / 4) * sum_a (||W_a||_F^2 - r_target^2)^2
         + (c_orth / 4) * sum_a ||W_a^T W_a - (r_target^2 / r) I||_F^2
         + shift
    """

    def __init__(
        self,
        K: int = 10,
        r: int = 4,
        gamma3: float = 0.25,
        c_conf: float = 0.25,
        c_orth: float = 0.08,
        r_target: float = 1.6,
        problem_seed: int = 29,
        init_seed: int = 0,
    ):
        super().__init__()
        self.K = K
        self.r = r
        self.gamma3 = gamma3
        self.c_conf = c_conf
        self.c_orth = c_orth
        self.r_target = r_target

        rng = np.random.default_rng(problem_seed)
        # Build frustrated symmetric orthogonal coupling blocks M_{ab} = J_{ab} R_{ab} with R_{ba} = R_{ab}^T
        # Store as (K, K, r, r)
        M = np.zeros((K, K, r, r), dtype=np.float64)
        for a in range(K):
            for b in range(a + 1, K):
                jab = float(rng.choice([-1.0, 1.0])) / math.sqrt(K)
                Rab = _rand_orthogonal(r, rng).numpy()
                M[a, b] = jab * Rab
                M[b, a] = jab * Rab.T
        # Compute minimum eigenvalue of the quadratic block operator and shift diagonal so quadratic is PSD
        # Build explicit (K*r*r, K*r*r) matrix to calibrate spectrum cleanly
        d_tot = K * r * r
        H_quad = np.zeros((d_tot, d_tot), dtype=np.float64)
        I_r = np.eye(r)
        for a in range(K):
            for b in range(K):
                if a == b:
                    continue
                # <W_a, M_{ab} W_b> = vec(W_a)^T (M_{ab} kron I_r) vec(W_b) (row-major!)
                blk = np.kron(M[a, b], I_r)
                H_quad[a * r * r : (a + 1) * r * r, b * r * r : (b + 1) * r * r] = blk
        evals_q = np.linalg.eigvalsh(0.5 * (H_quad + H_quad.T))
        shift_diag = max(0.0, -float(evals_q[0])) + 0.12
        for a in range(K):
            M[a, a] = shift_diag * I_r
        self.register_buffer("M", torch.tensor(M, dtype=torch.float64))

        # Sparse/scaled symmetric 3-body interaction tensor T_{abc} (a,b,c all distinct)
        T = np.zeros((K, K, K), dtype=np.float64)
        for a in range(K):
            for b in range(a + 1, K):
                for c in range(b + 1, K):
                    val = float(rng.choice([-1.0, 1.0])) * gamma3 / float(K)
                    for perm in [(a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)]:
                        T[perm] = val
        self.register_buffer("T3", torch.tensor(T, dtype=torch.float64))

        # Parameters: K separate r x r matrices (so Muon applies exact polar U V^T to each W_a!)
        g = torch.Generator().manual_seed(init_seed)
        blocks = []
        for _ in range(K):
            W0 = torch.randn(r, r, generator=g, dtype=torch.float64)
            W0 = W0 / torch.linalg.norm(W0) * (r_target * 0.9)
            blocks.append(nn.Parameter(W0))
        self.blocks = nn.ParameterList(blocks)

    def forward(self) -> torch.Tensor:
        W = torch.stack([p for p in self.blocks], dim=0)  # (K, r, r)
        # Quadratic: 0.5 * sum_{a,b} <W_a, M_{ab} W_b>
        MW = torch.einsum("abij,bjk->aik", self.M, W)
        quad = 0.5 * torch.sum(W * MW)

        # Nonlinear 3-body matrix interaction: (1/6) sum_{a,b,c} T_{abc} Tr(W_a^T W_b W_c)
        if self.gamma3 != 0.0:
            # P_{bc, ik} = sum_j W_b[i,j] W_c[j,k] -> Tr(W_a^T W_b W_c) = sum_{i,j,k} W_a[i,k] W_b[i,j] W_c[j,k]
            tr_abc = torch.einsum("aik,bij,cjk->abc", W, W, W)
            cubic = (1.0 / 6.0) * torch.sum(self.T3 * tr_abc)
        else:
            cubic = torch.tensor(0.0, dtype=torch.float64, device=W.device)

        # Confining quartic + mild orthogonality preference
        norms2 = torch.sum(W * W, dim=(1, 2))
        conf = 0.25 * self.c_conf * torch.sum((norms2 - self.r_target ** 2) ** 2)
        eye = torch.eye(self.r, dtype=torch.float64, device=W.device).unsqueeze(0)
        wt_w = torch.bmm(W.transpose(1, 2), W)
        orth = 0.25 * self.c_orth * torch.sum((wt_w - (self.r_target ** 2 / self.r) * eye) ** 2)
        return quad + cubic + conf + orth + 5.0


# ---------------------------------------------------------------------------
# Experiment Runners
# ---------------------------------------------------------------------------

def bracket_lr_exact(make_model, opt_name: str, lr_grid: List[float], pilot_steps: int = 80) -> float:
    best_lr = lr_grid[len(lr_grid) // 2]
    best_score = -1e9
    for lr in lr_grid:
        model = make_model(0)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = PreconditionedOptimizer(params, OptimizerConfig(name=opt_name, lr=lr, beta1=0.0, beta2=0.95))
        l0 = float(model().item())
        div = False
        es_vals = []
        lv = l0
        for step in range(pilot_steps):
            loss = model()
            lv = float(loss.item())
            if not math.isfinite(lv) or lv > l0 * 20.0 + 50.0:
                div = True
                break
            grads = list(torch.autograd.grad(loss, params, create_graph=False))
            u_list = opt.prepare_update(grads)
            if step in (pilot_steps // 2, pilot_steps - 1):
                if hasattr(model, "fast_hvp"):
                    hu = [model.fast_hvp(u_list[0])]
                else:
                    H = compute_exact_hessian(model, params)
                    uf = flatten_tensors(u_list, dtype=torch.float64)
                    huf = H @ uf
                    hu = []
                    off = 0
                    for p in params:
                        n = p.numel()
                        hu.append(huf[off : off + n].reshape(p.shape))
                        off += n
                se = compute_effective_sharpness(grads, u_list, hu)["s_eff"]
                if math.isfinite(se):
                    es_vals.append(lr * se)
            opt.apply_update(u_list)
        if div:
            continue
        med_es = float(np.median(es_vals)) if es_vals else 0.0
        drop = (l0 - lv) / max(abs(l0), 1e-8)
        eos_b = 2.5 if (1.4 <= med_es <= 2.35) else (0.8 if 0.8 <= med_es <= 2.8 else 0.0)
        score = eos_b - 0.8 * abs(med_es - 1.98) + 0.8 * min(max(drop, -1.0), 1.0)
        if score > best_score:
            best_score = score
            best_lr = lr
    return best_lr


def run_model1_spectral_maxcut() -> Dict[str, Any]:
    print("\n" + "=" * 76)
    print("MODEL 1: Exact Spectral-Space Max-Cut Spin Glass (m=20, d=400, float64)")
    print("=" * 76)
    t0 = time.time()

    m = 20
    seeds = list(range(15))
    steps = 300
    opts = ["gd", "signgd_unscaled", "muon_unscaled", "muon_scaled"]

    # First verify the EXACT THEOREM numerically at c_off = 0: S_op(H) == S_inf(H_s)!
    ref_m = SpectralMaxCutSpinGlass(m=m, gamma3=0.65, c_off=0.0, gamma_mix=0.0, init_seed=0)
    H_s0 = ref_m.spectral_diagonal_hessian()
    s_inf_spec, _ = solve_linf_sharpness_exact_matrix(H_s0, restarts=60, max_power_iters=40, seed=0)
    s_sdp_spec = solve_linf_sdp_upper_bound(H_s0, maxiter=250)
    s_op_full = solve_spectral_sharpness_hvp(
        hvp_list=lambda vs: [ref_m.fast_hvp(vs[0])],
        params=[ref_m.W],
        restarts=40,
        max_iters=35,
        seed=0,
    )
    theorem_rel_diff = abs(s_op_full - s_inf_spec) / max(s_inf_spec, 1e-12)
    print(
        f"  [THEOREM CHECK at c_off=0] S_op(H_full)={s_op_full:.6f} vs S_inf(H_spec)={s_inf_spec:.6f} "
        f"(rel diff={theorem_rel_diff:.2e}, S_SDP={s_sdp_spec:.6f}, SDP gap={(s_sdp_spec - s_inf_spec)/s_sdp_spec:.4f})"
    )

    # Part 1A: Exact Spectral Max-Cut (c_off=0): Fixed Quadratic (gamma3=0) vs Changing 3-Spin (gamma3=0.65)
    configs_1a = [
        ("fixed_quad", dict(m=m, gamma3=0.0, c_off=0.0, gamma_mix=0.0, c_conf=0.0, c_quart=0.0)),
        ("changing_3spin", dict(m=m, gamma3=0.65, c_off=0.0, gamma_mix=0.0, c_conf=0.20, c_quart=0.12)),
    ]
    lr_grids = {
        "gd": [0.05, 0.15, 0.3, 0.6, 1.0, 1.5],
        "signgd_unscaled": [1e-3, 3e-3, 8e-3, 2e-2, 4e-2],
        "muon_unscaled": [5e-3, 1.2e-2, 2.5e-2, 5e-2, 1e-1],
        "muon_scaled": [5e-3, 1.5e-2, 4e-2, 1e-1, 2e-1],
    }

    res_1a: Dict[str, Any] = {"theorem_check": {
        "S_op_full": s_op_full, "S_inf_spec": s_inf_spec, "S_sdp_spec": s_sdp_spec,
        "rel_diff": theorem_rel_diff, "sdp_gap": (s_sdp_spec - s_inf_spec) / s_sdp_spec,
    }}

    for cname, kw in configs_1a:
        res_1a[cname] = {}
        print(f"\n  --- Regime 1A: {cname} (15 seeds) ---")
        for opt_name in opts:
            lr = bracket_lr_exact(lambda s, kw_=kw: SpectralMaxCutSpinGlass(init_seed=s, **kw_), opt_name, lr_grids[opt_name])
            geom = "linf" if "signgd" in opt_name else "spectral"

            seed_rows = []
            for seed in seeds:
                model = SpectralMaxCutSpinGlass(init_seed=seed, **kw)
                params = [model.W]
                opt = PreconditionedOptimizer(params, OptimizerConfig(name=opt_name, lr=lr, beta1=0.0, beta2=0.95))

                # Initial top eigenvector of H_s to measure genuine Hessian eigenvector rotation!
                H_s_init = model.spectral_diagonal_hessian()
                _, evecs_init = torch.linalg.eigh(H_s_init)
                v1_init = evecs_init[:, -1]

                losses, es_tail = [], []
                for step in range(steps):
                    loss = model()
                    losses.append(float(loss.item()))
                    grads = list(torch.autograd.grad(loss, params, create_graph=False))
                    u_list = opt.prepare_update(grads)
                    if step >= steps - 20 and step % 5 == 0:
                        hu = [model.fast_hvp(u_list[0])]
                        se = compute_effective_sharpness(grads, u_list, hu)["s_eff"]
                        if math.isfinite(se):
                            es_tail.append(lr * se)
                    if step == steps - 1:
                        H_s_end = model.spectral_diagonal_hessian()
                        ev_end, evec_end = torch.linalg.eigh(H_s_end)
                        rot = 1.0 - abs(float(torch.dot(v1_init, evec_end[:, -1]).item()))
                        s_inf_s, _ = solve_linf_sharpness_exact_matrix(H_s_end, restarts=50, max_power_iters=35, seed=seed)
                        s_sdp_s = solve_linf_sdp_upper_bound(H_s_end, maxiter=180)
                        sdp_gap = max(0.0, (s_sdp_s - s_inf_s) / max(s_sdp_s, 1e-12))
                        if geom == "spectral":
                            # At c_off=0, S_op == S_inf(H_s) exactly! Still verify via hvp too.
                            s_worst = max(
                                s_inf_s,
                                solve_spectral_sharpness_hvp(
                                    lambda vs: [model.fast_hvp(vs[0])], params, restarts=16, max_iters=20, seed=seed
                                ),
                            )
                        else:
                            # Standard-basis SignGD worst-case sharpness S_inf(H_full)
                            def hf(vf):
                                return model.fast_hvp(vf.reshape(m, m)).reshape(-1)
                            from src.sharpness import solve_linf_sharpness_hvp
                            s_worst = solve_linf_sharpness_hvp(hf, m * m, torch.device("cpu"), restarts=16, max_iters=20, seed=seed)

                        tri = compute_tri_alignment(
                            grads=grads,
                            hvp_list=lambda vs: [model.fast_hvp(vs[0])],
                            params=params,
                            geometry=geom,
                            s_worst=s_worst,
                            max_loc_iters=25,
                        )
                        # Check Muon's polar factor singular-value alignment with U_*, V_*
                        pol, _ = _exact_polar(grads[0].detach().to(torch.float64))
                        Z_pol = model.U_star.T @ pol @ model.V_star
                        diag_energy = float(torch.sum(torch.diag(Z_pol) ** 2).item() / max(torch.sum(Z_pol * Z_pol).item(), 1e-12))

                        seed_rows.append({
                            "seed": seed,
                            "l0": losses[0],
                            "l_end": losses[-1],
                            "eta_seff": float(np.median(es_tail)) if es_tail else float("nan"),
                            "rot": rot,
                            "rho_align": tri["rho_align"],
                            "rho_loc": tri["rho_loc"],
                            "rho_basin": tri["rho_basin"],
                            "quad": tri["quad"],
                            "s_worst": tri["s_worst"],
                            "sdp_gap": sdp_gap,
                            "diag_polar_energy": diag_energy,
                        })
                    opt.apply_update(u_list)

            def _ms(k):
                arr = np.array([r[k] for r in seed_rows], dtype=np.float64)
                return float(arr.mean()), float(arr.std()), float(arr.min()), float(arr.max())

            ra_m, ra_s, ra_lo, ra_hi = _ms("rho_align")
            rl_m, rl_s, _, _ = _ms("rho_loc")
            rb_m, rb_s, rb_lo, rb_hi = _ms("rho_basin")
            q_m, q_s, _, _ = _ms("quad")
            rot_m, _, _, _ = _ms("rot")
            gap_m, _, _, _ = _ms("sdp_gap")
            es_m, es_s, _, _ = _ms("eta_seff")
            dp_m, _, _, _ = _ms("diag_polar_energy")

            res_1a[cname][opt_name] = {
                "lr": lr,
                "eta_seff_mean": es_m,
                "eta_seff_std": es_s,
                "rot_mean": rot_m,
                "sdp_gap_mean": gap_m,
                "rho_align_mean": ra_m,
                "rho_align_std": ra_s,
                "rho_align_range": [ra_lo, ra_hi],
                "rho_loc_mean": rl_m,
                "rho_loc_std": rl_s,
                "rho_basin_mean": rb_m,
                "rho_basin_std": rb_s,
                "rho_basin_range": [rb_lo, rb_hi],
                "quad_cv": q_s / max(abs(q_m), 1e-12),
                "diag_polar_energy": dp_m,
                "seed_rho_align": [r["rho_align"] for r in seed_rows],
                "seed_rho_basin": [r["rho_basin"] for r in seed_rows],
                "seed_quad": [r["quad"] for r in seed_rows],
            }
            print(
                f"    {opt_name:16s} lr={lr:.1e} | rot={rot_m:.2f} | etaS={es_m:.2f} | "
                f"rho_loc={rl_m:.3f} rho_basin={rb_m:.3f} [{rb_lo:.2f}..{rb_hi:.2f}] rho_align={ra_m:.3f} | "
                f"SDP_gap={gap_m:.3f} | quad_CV={q_s/max(abs(q_m),1e-12):.3f} | polar_diag={100*dp_m:.1f}%"
            )

    # Part 1B: Off-diagonal coupling + nonlinear basis-mixing dial for Muon (changing 3-spin Hessian!)
    c_off_grid = [0.0, 0.03, 0.10, 0.30, 0.80, 1.50]
    res_1b: Dict[str, Any] = {"c_off_grid": c_off_grid, "by_coff": {}}
    print("\n  --- Regime 1B: Off-Diagonal & Basis-Mixing Dial for Muon (10 seeds each) ---")
    for coff in c_off_grid:
        gmix = 0.25 * min(coff, 0.6)
        kw = dict(m=m, gamma3=0.65, c_off=coff, gamma_mix=gmix, c_conf=0.20, c_quart=0.12)
        lr = bracket_lr_exact(lambda s, kw_=kw: SpectralMaxCutSpinGlass(init_seed=s, **kw_), "muon_unscaled", [3e-3, 1e-2, 2.5e-2, 5e-2, 1e-1])
        rows = []
        for seed in range(10):
            model = SpectralMaxCutSpinGlass(init_seed=seed, **kw)
            params = [model.W]
            opt = PreconditionedOptimizer(params, OptimizerConfig(name="muon_unscaled", lr=lr, beta1=0.0, beta2=0.95))
            for step in range(260):
                loss = model()
                grads = list(torch.autograd.grad(loss, params, create_graph=False))
                u_list = opt.prepare_update(grads)
                if step == 259:
                    s_op = solve_spectral_sharpness_hvp(
                        lambda vs: [model.fast_hvp(vs[0])], params, restarts=20, max_iters=25, seed=seed
                    )
                    tri = compute_tri_alignment(
                        grads=grads, hvp_list=lambda vs: [model.fast_hvp(vs[0])], params=params, geometry="spectral", s_worst=s_op, max_loc_iters=25
                    )
                    pol, _ = _exact_polar(grads[0].detach().to(torch.float64))
                    Z_pol = model.U_star.T @ pol @ model.V_star
                    diag_e = float(torch.sum(torch.diag(Z_pol) ** 2).item() / max(torch.sum(Z_pol * Z_pol).item(), 1e-12))
                    rows.append({**tri, "diag_polar_energy": diag_e})
                opt.apply_update(u_list)
        rb = np.array([r["rho_basin"] for r in rows])
        rl = np.array([r["rho_loc"] for r in rows])
        ra = np.array([r["rho_align"] for r in rows])
        dp = np.array([r["diag_polar_energy"] for r in rows])
        q = np.array([r["quad"] for r in rows])
        res_1b["by_coff"][f"{coff:.2f}"] = {
            "lr": lr,
            "rho_loc_mean": float(rl.mean()),
            "rho_basin_mean": float(rb.mean()),
            "rho_basin_std": float(rb.std()),
            "rho_align_mean": float(ra.mean()),
            "diag_polar_energy": float(dp.mean()),
            "quad_cv": float(q.std() / max(abs(q.mean()), 1e-12)),
        }
        print(
            f"    c_off={coff:.2f} (mix={gmix:.2f}) | rho_loc={rl.mean():.3f} rho_basin={rb.mean():.3f}±{rb.std():.3f} "
            f"rho_align={ra.mean():.3f} | polar_diag={100*dp.mean():5.1f}% | quad_CV={q.std()/max(abs(q.mean()),1e-12):.3f}"
        )

    print(f"Model 1 completed in {time.time() - t0:.1f}s")
    return {"part_1a": res_1a, "part_1b": res_1b}


def run_model2_nonabelian_orth() -> Dict[str, Any]:
    print("\n" + "=" * 76)
    print("MODEL 2: True Non-Abelian O(4)^10 Orthogonal Synchronization Spin Glass (d=160, float64)")
    print("=" * 76)
    t0 = time.time()

    K, r = 10, 4
    seeds = list(range(12))
    steps = 260
    opts = ["gd", "signgd_unscaled", "muon_unscaled", "muon_scaled"]
    lr_grids = {
        "gd": [0.02, 0.06, 0.15, 0.35, 0.7],
        "signgd_unscaled": [1e-3, 3e-3, 8e-3, 2e-2, 4e-2],
        "muon_unscaled": [3e-3, 8e-3, 2e-2, 5e-2, 1e-1],
        "muon_scaled": [5e-3, 1.5e-2, 4e-2, 1e-1, 2e-1],
    }

    res2: Dict[str, Any] = {"K": K, "r": r, "d": K * r * r, "optimizers": {}}
    for opt_name in opts:
        lr = bracket_lr_exact(lambda s: NonAbelianOrthogonalSpinGlass(K=K, r=r, init_seed=s), opt_name, lr_grids[opt_name])
        geom = "linf" if "signgd" in opt_name else "spectral"
        rows = []
        for seed in seeds:
            model = NonAbelianOrthogonalSpinGlass(K=K, r=r, init_seed=seed)
            params = list(model.parameters())
            opt = PreconditionedOptimizer(params, OptimizerConfig(name=opt_name, lr=lr, beta1=0.0, beta2=0.95))

            H0 = compute_exact_hessian(model, params)
            _, ev0 = torch.linalg.eigh(H0)
            v1_0 = ev0[:, -1]

            es_tail = []
            for step in range(steps):
                loss = model()
                grads = list(torch.autograd.grad(loss, params, create_graph=False))
                u_list = opt.prepare_update(grads)
                if step == steps - 1:
                    H_end = compute_exact_hessian(model, params)
                    _, ev_e = torch.linalg.eigh(H_end)
                    rot = 1.0 - abs(float(torch.dot(v1_0, ev_e[:, -1]).item()))

                    def hvp_list(vecs):
                        vf = flatten_tensors(vecs, dtype=torch.float64)
                        hvf = H_end @ vf
                        out, off = [], 0
                        for p in params:
                            n = p.numel()
                            out.append(hvf[off : off + n].reshape(p.shape))
                            off += n
                        return out

                    hu = hvp_list(u_list)
                    se = compute_effective_sharpness(grads, u_list, hu)["s_eff"]
                    if geom == "linf":
                        s_worst, _ = solve_linf_sharpness_exact_matrix(H_end, restarts=40, max_power_iters=35, seed=seed)
                    else:
                        s_worst = solve_spectral_sharpness_matrix(H_end, params, restarts=35, max_iters=30, seed=seed)

                    tri = compute_tri_alignment(
                        grads=grads,
                        hvp_list=hvp_list,
                        params=params,
                        geometry=geom,
                        s_worst=s_worst,
                        max_loc_iters=30,
                        H_exact=H_end if geom == "linf" else None,
                    )
                    rows.append({
                        "seed": seed,
                        "loss_end": float(loss.item()),
                        "eta_seff": float(lr * se),
                        "rot": rot,
                        **tri,
                    })
                opt.apply_update(u_list)

        ra = np.array([x["rho_align"] for x in rows])
        rl = np.array([x["rho_loc"] for x in rows])
        rb = np.array([x["rho_basin"] for x in rows])
        q = np.array([x["quad"] for x in rows])
        rot = np.array([x["rot"] for x in rows])
        es = np.array([x["eta_seff"] for x in rows])
        res2["optimizers"][opt_name] = {
            "lr": lr,
            "rot_mean": float(rot.mean()),
            "eta_seff_mean": float(np.nanmedian(es)),
            "rho_loc_mean": float(rl.mean()),
            "rho_basin_mean": float(rb.mean()),
            "rho_basin_std": float(rb.std()),
            "rho_basin_range": [float(rb.min()), float(rb.max())],
            "rho_align_mean": float(ra.mean()),
            "rho_align_std": float(ra.std()),
            "quad_cv": float(q.std() / max(abs(q.mean()), 1e-12)),
            "seed_rho_basin": [float(v) for v in rb],
            "seed_rho_align": [float(v) for v in ra],
        }
        print(
            f"  {opt_name:16s} lr={lr:.1e} | rot={rot.mean():.2f} | etaS={np.nanmedian(es):.2f} | "
            f"rho_loc={rl.mean():.3f} rho_basin={rb.mean():.3f} [{rb.min():.2f}..{rb.max():.2f}] "
            f"rho_align={ra.mean():.3f} | quad_CV={q.std()/max(abs(q.mean()),1e-12):.3f}"
        )

    print(f"Model 2 completed in {time.time() - t0:.1f}s")
    return res2


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_spectral_maxcut_figure(m1: Dict[str, Any], m2: Dict[str, Any], out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=180)
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="--", alpha=0.25, linewidth=0.7)

    # Panel A: Exact Spectral-Space Max-Cut (Changing 3-Spin Hessian, 15 seeds)
    ax = axes[0]
    r1a = m1["part_1a"]["changing_3spin"]
    opts = ["gd", "signgd_unscaled", "muon_scaled", "muon_unscaled"]
    labels = ["GD", "SignGD\n(wrong basis)", "Muon\n(Scaled)", "Muon\n(Unscaled)"]
    x = np.arange(len(opts))
    w = 0.26
    rl = [r1a[o]["rho_loc_mean"] for o in opts]
    rb = [r1a[o]["rho_basin_mean"] for o in opts]
    ra = [r1a[o]["rho_align_mean"] for o in opts]
    ax.bar(x - w, rl, width=w, color="#1b9e77", label=r"$\rho_{\mathrm{loc}}$ (local basin)")
    ax.bar(x, rb, width=w, color="#d95f02", label=r"$\rho_{\mathrm{basin}}$ (basin / global)")
    ax.bar(x + w, ra, width=w, color="#2b8cbe", label=r"$\rho_{\mathrm{align}}$ (global)")
    # Overlay individual seed dots for Muon-Unscaled rho_basin to show 'many edges'!
    for idx_o, o in enumerate(opts):
        ys = r1a[o]["seed_rho_basin"]
        xs = np.full(len(ys), idx_o) + np.linspace(-0.07, 0.07, len(ys))
        ax.scatter(xs, ys, color="#111111", s=11, alpha=0.65, zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Alignment Ratio (15 seeds)", fontsize=9.5)
    ax.set_title("A. Spectral-Space Max-Cut (3-Spin, Changing H)\nMuon Locks Into Frustrated Local Basins", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower left", frameon=True)

    # Panel B: Off-diagonal coupling dial c_off (how continuous rotations escape discrete +-1 trapping)
    ax = axes[1]
    r1b = m1["part_1b"]
    coffs = r1b["c_off_grid"]
    r_loc = [r1b["by_coff"][f"{c:.2f}"]["rho_loc_mean"] for c in coffs]
    r_bas = [r1b["by_coff"][f"{c:.2f}"]["rho_basin_mean"] for c in coffs]
    r_bas_sd = [r1b["by_coff"][f"{c:.2f}"]["rho_basin_std"] for c in coffs]
    dp = [r1b["by_coff"][f"{c:.2f}"]["diag_polar_energy"] for c in coffs]
    ax.plot(coffs, r_loc, "o-", color="#1b9e77", lw=2.2, label=r"Muon $\rho_{\mathrm{loc}}$")
    ax.errorbar(coffs, r_bas, yerr=r_bas_sd, fmt="s-", color="#d95f02", lw=2.2, capsize=3, label=r"Muon $\rho_{\mathrm{basin}}$ (mean ± SD)")
    ax.plot(coffs, dp, "^--", color="#7570b3", lw=2.0, label="Polar energy in spectral diag.")
    ax.set_xlabel(r"Off-Diagonal Coupling $c_{\mathrm{off}}$ (0 = Exact Spectral Max-Cut)", fontsize=9.2)
    ax.set_ylabel("Ratio (0 to 1)", fontsize=9.5)
    ax.set_ylim(0, 1.08)
    ax.set_title("B. Continuous Escape via Off-Diagonal Coupling\nDiscrete ±1 Max-Cut → Continuous O(m)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower right", frameon=True)

    # Panel C: True Non-Abelian O(4)^10 Orthogonal Synchronization Spin Glass (No Pinned Basis!)
    ax = axes[2]
    r2 = m2["optimizers"]
    rl2 = [r2[o]["rho_loc_mean"] for o in opts]
    rb2 = [r2[o]["rho_basin_mean"] for o in opts]
    ra2 = [r2[o]["rho_align_mean"] for o in opts]
    ax.bar(x - w, rl2, width=w, color="#1b9e77", label=r"$\rho_{\mathrm{loc}}$")
    ax.bar(x, rb2, width=w, color="#d95f02", label=r"$\rho_{\mathrm{basin}}$")
    ax.bar(x + w, ra2, width=w, color="#2b8cbe", label=r"$\rho_{\mathrm{align}}$")
    for idx_o, o in enumerate(opts):
        ys = r2[o]["seed_rho_basin"]
        xs = np.full(len(ys), idx_o) + np.linspace(-0.07, 0.07, len(ys))
        ax.scatter(xs, ys, color="#111111", s=11, alpha=0.65, zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels(["GD", "SignGD", "Muon\n(Scaled)", "Muon\n(Unscaled)"], fontsize=8.8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Alignment Ratio (12 seeds)", fontsize=9.5)
    ax.set_title(r"C. Non-Abelian $O(4)^{10}$ Spin Glass (No Pinned Basis)" + "\nChanging 3-Body Nonlinear Hessian", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower left", frameon=True)

    fig.suptitle("Making Muon Solve Frustrated Max-Cut in Spectral & Orthogonal Space (Exact float64)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    fig_dir = os.path.join(ROOT, "reports", "figures", "ext5")
    os.makedirs(fig_dir, exist_ok=True)

    m1 = run_model1_spectral_maxcut()
    m2 = run_model2_nonabelian_orth()

    fig_path = os.path.join(fig_dir, "fig1_spectral_maxcut_spinglass.png")
    plot_spectral_maxcut_figure(m1, m2, fig_path)

    out = {
        "track": "ext5_spectral_maxcut_spinglass",
        "elapsed_seconds": round(time.time() - t0, 2),
        "model1_spectral_maxcut": m1,
        "model2_nonabelian_o4": m2,
        "figures": ["reports/figures/ext5/fig1_spectral_maxcut_spinglass.png"],
    }
    out_json = os.path.join(ROOT, "reports", "ext5_summary.json")
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_json} and {fig_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
