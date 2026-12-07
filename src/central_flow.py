"""Central Flow ODE solvers for GD, RMSProp, and One-Sided Shampoo (Left).

Implements the coupled Central Flow differential-algebraic system in float64:
  Smooth regime (lambda_max(H_tilde) < 2 / eta): sigma^2(t) = 0
  Edge regime   (lambda_max(H_tilde) >= 2 / eta):
      dW/dt = -eta P^{-1}(G) - 0.5 * eta * sigma^2 * P^{-1}(grad_W <U_max, H[U_max]>)
      dL/dt = alpha(t) * (G G^T + sigma^2 * (dG)(dG)^T - L)       [1-sided Shampoo]
      dv/dt = alpha(t) * (G^2   + sigma^2 * (dG)^2     - v)       [RMSProp]
where U_max = P^{-1/2}(V_max), dG = H[U_max], and sigma^2(t) enforces
d/dt lambda_max(H_tilde) = -gamma * (lambda_max(H_tilde) - 2 / eta).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import math
import numpy as np
from scipy.linalg import solve_sylvester
import torch

from .hessian import HVPOperator, compute_exact_hessian, flatten_tensors, lanczos_top_k, unflatten_like
from .optimizers import _sym_matrix_power, _to_2d


@dataclass
class CentralFlowResult:
    times: List[float] = field(default_factory=list)
    losses: List[float] = field(default_factory=list)
    lambda_max_precond: List[float] = field(default_factory=list)
    lambda_max_raw: List[float] = field(default_factory=list)
    sigma2: List[float] = field(default_factory=list)
    params_history: Dict[int, torch.Tensor] = field(default_factory=dict)
    stiff_events: List[Dict[str, object]] = field(default_factory=list)
    status: str = "ok"
    error_message: str = ""


def _build_precond_blocks(
    mode: str,
    params: Sequence[torch.Tensor],
    precond_state: List[Optional[torch.Tensor]],
    eps: float,
) -> List[Dict[str, torch.Tensor]]:
    """Build per-parameter P^{-1} and P^{-1/2} operators in float64."""
    ops = []
    for p, st in zip(params, precond_state):
        if mode == "gd":
            ops.append({"kind": "identity"})
        elif mode == "rmsprop":
            assert st is not None
            v_clamped = torch.clamp(st, min=0.0)
            inv = 1.0 / (torch.sqrt(v_clamped) + eps)
            ops.append({"kind": "diag", "inv": inv, "inv_sqrt": torch.sqrt(inv)})
        elif mode == "shampoo_1s_left":
            assert st is not None
            if p.ndim >= 2:
                L_sym = 0.5 * (st + st.T)
                L_inv = _sym_matrix_power(L_sym, -0.5, eps)
                L_inv_sqrt = _sym_matrix_power(L_sym, -0.25, eps)
                ops.append({"kind": "left", "L_inv": L_inv, "L_inv_sqrt": L_inv_sqrt})
            else:
                v_clamped = torch.clamp(st, min=0.0)
                inv = 1.0 / (torch.sqrt(v_clamped) + eps)
                ops.append({"kind": "diag", "inv": inv, "inv_sqrt": torch.sqrt(inv)})
        else:
            raise ValueError(f"Unsupported Central Flow mode: {mode}")
    return ops


def _apply_ops(
    ops: List[Dict[str, torch.Tensor]],
    vecs: Sequence[torch.Tensor],
    half: bool,
) -> List[torch.Tensor]:
    out = []
    for op, v in zip(ops, vecs):
        v64 = v.to(torch.float64)
        kind = op["kind"]
        if kind == "identity":
            out.append(v64)
        elif kind == "diag":
            d = op["inv_sqrt"] if half else op["inv"]
            out.append(v64 * d)
        elif kind == "left":
            mat, orig = _to_2d(v64)
            M = op["L_inv_sqrt"] if half else op["L_inv"]
            out.append((M @ mat).reshape(orig))
        else:
            raise ValueError(kind)
    return out


def _assemble_P_half_matrix(
    ops: List[Dict[str, torch.Tensor]],
    params: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Assemble full block-diagonal P^{-1/2} matrix in float64 efficiently."""
    blocks = []
    for op, p in zip(ops, params):
        n = p.numel()
        kind = op["kind"]
        if kind == "identity":
            blocks.append(torch.eye(n, dtype=torch.float64, device=p.device))
        elif kind == "diag":
            blocks.append(torch.diag(op["inv_sqrt"].reshape(-1)))
        elif kind == "left":
            mat, _ = _to_2d(p)
            m, k = mat.shape
            eye_k = torch.eye(k, dtype=torch.float64, device=p.device)
            blocks.append(torch.kron(op["L_inv_sqrt"], eye_k))
        else:
            raise ValueError(kind)
    return torch.block_diag(*blocks)


def _eval_loss_grad_hessian(
    loss_from_params: Callable[[List[torch.Tensor]], torch.Tensor],
    params: List[torch.Tensor],
    exact_hessian_fn: Optional[Callable[[List[torch.Tensor]], torch.Tensor]] = None,
) -> Tuple[float, List[torch.Tensor], torch.Tensor]:
    p_req = [p.detach().clone().to(torch.float64).requires_grad_(True) for p in params]
    loss = loss_from_params(p_req)
    grads = list(torch.autograd.grad(loss, p_req, create_graph=False))
    grads = [g.detach().to(torch.float64) for g in grads]
    if exact_hessian_fn is not None:
        H = exact_hessian_fn(params).detach().to(torch.float64)
    else:
        # Compute exact Hessian via autograd on fresh parameter copies
        p_h = [torch.nn.Parameter(p.detach().clone().to(torch.float64)) for p in params]
        H = compute_exact_hessian(lambda: loss_from_params(p_h), p_h)
    return float(loss.detach().item()), grads, H


def _grad_of_quad_form(
    loss_from_params: Callable[[List[torch.Tensor]], torch.Tensor],
    params: List[torch.Tensor],
    u_vecs: List[torch.Tensor],
) -> List[torch.Tensor]:
    """Exact third-order drift vector grad_W <U, H(W)[U]> with U held fixed/detached."""
    p_req = [p.detach().clone().to(torch.float64).requires_grad_(True) for p in params]
    u_det = [u.detach().to(torch.float64) for u in u_vecs]
    loss = loss_from_params(p_req)
    grads = torch.autograd.grad(loss, p_req, create_graph=True)
    g_dot_u = sum(torch.sum(g * u) for g, u in zip(grads, u_det))
    hu = torch.autograd.grad(g_dot_u, p_req, create_graph=True)
    u_h_u = sum(torch.sum(h * u) for h, u in zip(hu, u_det))
    drift = torch.autograd.grad(u_h_u, p_req, create_graph=False)
    return [d.detach().to(torch.float64) for d in drift]


def _top_eig_precond(
    H: torch.Tensor,
    ops: List[Dict[str, torch.Tensor]],
    params: Sequence[torch.Tensor],
    v_warm: Optional[torch.Tensor] = None,
) -> Tuple[float, torch.Tensor]:
    """Exact top eigenvalue and unit eigenvector of P^{-1/2} H P^{-1/2} in float64."""
    P_half = _assemble_P_half_matrix(ops, params)
    H_tilde = P_half @ H @ P_half
    H_tilde = 0.5 * (H_tilde + H_tilde.T)
    evals, evecs = torch.linalg.eigh(H_tilde)
    lam_max = float(evals[-1].item())
    v_max = evecs[:, -1]
    if v_warm is not None and float(torch.dot(v_max, v_warm).item()) < 0.0:
        v_max = -v_max
    return lam_max, v_max


def solve_central_flow(
    mode: str,
    init_params: List[torch.Tensor],
    loss_from_params: Callable[[List[torch.Tensor]], torch.Tensor],
    lr: float,
    total_steps: int,
    beta2: float = 0.99,
    dt: float = 0.25,
    eps: float = 1e-12,
    restoring_gamma: float = 0.5,
    fd_delta: float = 1e-6,
    bias_corrected_rate: bool = True,
    exact_hessian_fn: Optional[Callable[[List[torch.Tensor]], torch.Tensor]] = None,
    record_steps: Optional[Sequence[int]] = None,
    max_sigma2: float = 1e4,
) -> CentralFlowResult:
    """Integrate coupled Central Flow ODE via RK4 over [0, total_steps].

    Args:
        mode: 'gd', 'rmsprop', or 'shampoo_1s_left'.
        init_params: initial parameter tensors (float64).
        loss_from_params: functional loss(param_list) -> scalar tensor.
        lr: learning rate eta.
        total_steps: integer time horizon T matching discrete optimizer steps.
        beta2: second-moment EMA decay.
        dt: RK4 time step (must divide 1.0 evenly or <= 0.25).
        eps: preconditioner damping epsilon.
        restoring_gamma: Baumgarte stabilization gain preventing manifold drift.
        fd_delta: directional finite-difference step for d(lambda_max)/dt.
        bias_corrected_rate: if True, use alpha(t) = (1 - beta2) / (1 - beta2^(t+1)).
        exact_hessian_fn: optional fast analytical Hessian(params) -> (d, d) tensor.
        record_steps: integer steps at which to snapshot flattened parameters.
    """
    res = CentralFlowResult()
    W = [p.detach().clone().to(torch.float64) for p in init_params]
    record_set = set(record_steps) if record_steps is not None else set(range(0, total_steps + 1, max(1, total_steps // 100)))
    record_set.add(0)
    record_set.add(total_steps)

    # Initialize preconditioner state at t=0 matching bias-corrected discrete step 0
    loss0, g0, H0 = _eval_loss_grad_hessian(loss_from_params, W, exact_hessian_fn)
    P_state: List[Optional[torch.Tensor]] = []
    for p, g in zip(W, g0):
        if mode == "gd":
            P_state.append(None)
        elif mode == "rmsprop":
            P_state.append(g * g)
        elif mode == "shampoo_1s_left":
            if p.ndim >= 2:
                G2, _ = _to_2d(g)
                P_state.append(G2 @ G2.T)
            else:
                P_state.append(g * g)
        else:
            raise ValueError(f"Unsupported mode: {mode}")

    threshold = 2.0 / lr
    substeps_per_unit = max(1, int(round(1.0 / dt)))
    h = 1.0 / substeps_per_unit
    v_warm: Optional[torch.Tensor] = None

    def alpha_rate(t_val: float) -> float:
        if mode == "gd":
            return 0.0
        if beta2 <= 0.0:
            return 1.0
        if bias_corrected_rate:
            denom = max(1.0 - (beta2 ** (t_val + 1.0)), 1e-12)
            return (1.0 - beta2) / denom
        return 1.0 - beta2

    def eval_lambda_max_only(
        W_cur: List[torch.Tensor], P_cur: List[Optional[torch.Tensor]]
    ) -> float:
        ops_c = _build_precond_blocks(mode, W_cur, P_cur, eps)
        if exact_hessian_fn is not None:
            H_c = exact_hessian_fn(W_cur).detach().to(torch.float64)
        else:
            p_h = [torch.nn.Parameter(p.detach().clone().to(torch.float64)) for p in W_cur]
            H_c = compute_exact_hessian(lambda: loss_from_params(p_h), p_h)
        P_half = _assemble_P_half_matrix(ops_c, W_cur)
        H_tilde = P_half @ H_c @ P_half
        H_tilde = 0.5 * (H_tilde + H_tilde.T)
        return float(torch.linalg.eigvalsh(H_tilde)[-1].item())

    def compute_rhs(
        t_val: float,
        W_cur: List[torch.Tensor],
        P_cur: List[Optional[torch.Tensor]],
        log_diag: bool = False,
    ) -> Tuple[List[torch.Tensor], List[Optional[torch.Tensor]], Dict[str, float]]:
        nonlocal v_warm
        loss_val, grads, H = _eval_loss_grad_hessian(loss_from_params, W_cur, exact_hessian_fn)
        ops = _build_precond_blocks(mode, W_cur, P_cur, eps)
        lam_pre, v_max = _top_eig_precond(H, ops, W_cur, v_warm=v_warm)
        v_warm = v_max.detach()

        lam_raw = float(torch.linalg.eigvalsh(H)[-1].item()) if log_diag else 0.0
        a_rate = alpha_rate(t_val)

        # Smooth drift F0
        p_inv_g = _apply_ops(ops, grads, half=False)
        F0_W = [-lr * ug for ug in p_inv_g]
        F0_P: List[Optional[torch.Tensor]] = []
        for p, g, st in zip(W_cur, grads, P_cur):
            if mode == "gd":
                F0_P.append(None)
            elif mode == "rmsprop":
                assert st is not None
                F0_P.append(a_rate * (g * g - st))
            elif mode == "shampoo_1s_left":
                assert st is not None
                if p.ndim >= 2:
                    G2, _ = _to_2d(g)
                    F0_P.append(a_rate * (G2 @ G2.T - st))
                else:
                    F0_P.append(a_rate * (g * g - st))

        sigma2_val = 0.0
        # Edge regime check
        if lam_pre >= threshold - 1e-9:
            v_list = unflatten_like(v_max, W_cur)
            u_max_list = _apply_ops(ops, v_list, half=True)
            u_max_flat = flatten_tensors(u_max_list, dtype=torch.float64)
            dg_flat = H @ u_max_flat
            dg_list = unflatten_like(dg_flat, W_cur)

            # Third-order drift vector grad_W <U_max, H[U_max]>
            drift_vec = _grad_of_quad_form(loss_from_params, W_cur, u_max_list)
            p_inv_drift = _apply_ops(ops, drift_vec, half=False)
            F1_W = [-0.5 * lr * d for d in p_inv_drift]
            F1_P: List[Optional[torch.Tensor]] = []
            for p, dg, st in zip(W_cur, dg_list, P_cur):
                if mode == "gd":
                    F1_P.append(None)
                elif mode == "rmsprop":
                    F1_P.append(a_rate * (dg * dg))
                elif mode == "shampoo_1s_left":
                    if p.ndim >= 2:
                        dG2, _ = _to_2d(dg)
                        F1_P.append(a_rate * (dG2 @ dG2.T))
                    else:
                        F1_P.append(a_rate * (dg * dg))

            # Directional finite differences for d(lambda_max)/dt = a + b * sigma^2
            def _dir_deriv(dW, dP) -> float:
                norm_d = math.sqrt(
                    sum(float(torch.sum(x * x).item()) for x in dW)
                    + sum(float(torch.sum(x * x).item()) for x in dP if x is not None)
                )
                if norm_d < 1e-18:
                    return 0.0
                step = fd_delta / max(norm_d, 1.0)
                W_p = [w + step * dw for w, dw in zip(W_cur, dW)]
                W_m = [w - step * dw for w, dw in zip(W_cur, dW)]
                P_p = [
                    (s + step * ds if (s is not None and ds is not None) else None)
                    for s, ds in zip(P_cur, dP)
                ]
                P_m = [
                    (s - step * ds if (s is not None and ds is not None) else None)
                    for s, ds in zip(P_cur, dP)
                ]
                lp = eval_lambda_max_only(W_p, P_p)
                lm = eval_lambda_max_only(W_m, P_m)
                return (lp - lm) / (2.0 * step)

            a_val = _dir_deriv(F0_W, F0_P)
            b_val = _dir_deriv(F1_W, F1_P)
            target_rate = -restoring_gamma * (lam_pre - threshold)
            if b_val < -1e-12:
                raw_s2 = (target_rate - a_val) / b_val
                if raw_s2 > max_sigma2:
                    res.stiff_events.append(
                        {
                            "t": float(t_val),
                            "reason": "sigma2_clamped",
                            "raw_sigma2": float(raw_s2),
                            "a": float(a_val),
                            "b": float(b_val),
                            "lam_pre": float(lam_pre),
                        }
                    )
                    sigma2_val = max_sigma2
                else:
                    sigma2_val = max(0.0, raw_s2)
            else:
                if a_val > 1e-8 and lam_pre > threshold * 1.02:
                    res.stiff_events.append(
                        {
                            "t": float(t_val),
                            "reason": "non_negative_b_at_edge",
                            "a": float(a_val),
                            "b": float(b_val),
                            "lam_pre": float(lam_pre),
                        }
                    )
                sigma2_val = 0.0

            dW = [f0 + sigma2_val * f1 for f0, f1 in zip(F0_W, F1_W)]
            dP = [
                (f0 + sigma2_val * f1 if (f0 is not None and f1 is not None) else None)
                for f0, f1 in zip(F0_P, F1_P)
            ]
        else:
            dW = F0_W
            dP = F0_P

        diag = {
            "loss": loss_val,
            "lam_pre": lam_pre,
            "lam_raw": lam_raw,
            "sigma2": sigma2_val,
        }
        return dW, dP, diag

    def _add_state(W_a, P_a, dW, dP, scale: float):
        W_out = [w + scale * dw for w, dw in zip(W_a, dW)]
        P_out = [
            (s + scale * ds if (s is not None and ds is not None) else None)
            for s, ds in zip(P_a, dP)
        ]
        # Keep symmetric PSD structure for matrix preconditioners
        if mode == "shampoo_1s_left":
            P_clean = []
            for p, s in zip(W_out, P_out):
                if s is None:
                    P_clean.append(None)
                elif p.ndim >= 2:
                    P_clean.append(0.5 * (s + s.T))
                else:
                    P_clean.append(torch.clamp(s, min=0.0))
            P_out = P_clean
        elif mode == "rmsprop":
            P_out = [torch.clamp(s, min=0.0) if s is not None else None for s in P_out]
        return W_out, P_out

    try:
        for step in range(total_steps + 1):
            # Log at integer step
            _, _, diag0 = compute_rhs(float(step), W, P_state, log_diag=True)
            if not math.isfinite(diag0["loss"]) or not math.isfinite(diag0["lam_pre"]):
                res.status = "diverged"
                res.error_message = f"Non-finite state at step {step}"
                break
            res.times.append(float(step))
            res.losses.append(diag0["loss"])
            res.lambda_max_precond.append(diag0["lam_pre"])
            res.lambda_max_raw.append(diag0["lam_raw"])
            res.sigma2.append(diag0["sigma2"])
            if step in record_set:
                res.params_history[step] = flatten_tensors(W, dtype=torch.float64).cpu().clone()

            if step == total_steps:
                break

            # Advance from step to step + 1 via RK4 substeps
            for sub in range(substeps_per_unit):
                t_cur = float(step) + sub * h
                k1_W, k1_P, _ = compute_rhs(t_cur, W, P_state, log_diag=False)
                W2, P2 = _add_state(W, P_state, k1_W, k1_P, 0.5 * h)
                k2_W, k2_P, _ = compute_rhs(t_cur + 0.5 * h, W2, P2, log_diag=False)
                W3, P3 = _add_state(W, P_state, k2_W, k2_P, 0.5 * h)
                k3_W, k3_P, _ = compute_rhs(t_cur + 0.5 * h, W3, P3, log_diag=False)
                W4, P4 = _add_state(W, P_state, k3_W, k3_P, h)
                k4_W, k4_P, _ = compute_rhs(t_cur + h, W4, P4, log_diag=False)

                W = [
                    w + (h / 6.0) * (a + 2.0 * b + 2.0 * c + d)
                    for w, a, b, c, d in zip(W, k1_W, k2_W, k3_W, k4_W)
                ]
                P_new: List[Optional[torch.Tensor]] = []
                for p, s, a, b, c, d in zip(W, P_state, k1_P, k2_P, k3_P, k4_P):
                    if s is None:
                        P_new.append(None)
                    else:
                        sn = s + (h / 6.0) * (a + 2.0 * b + 2.0 * c + d)
                        if mode == "shampoo_1s_left" and p.ndim >= 2:
                            sn = 0.5 * (sn + sn.T)
                        elif mode in ("rmsprop", "shampoo_1s_left"):
                            sn = torch.clamp(sn, min=0.0)
                        P_new.append(sn)
                P_state = P_new

                w_norm = float(torch.linalg.norm(flatten_tensors(W, dtype=torch.float64)).item())
                if not math.isfinite(w_norm) or w_norm > 1e6:
                    res.status = "diverged"
                    res.error_message = f"Blowup at t={t_cur:.3f}, ||W||={w_norm:.3e}"
                    return res
    except Exception as exc:
        res.status = "error"
        res.error_message = f"{type(exc).__name__}: {exc}"

    return res


# ---------------------------------------------------------------------------
# William's Ground-Truth Checkpoint Audit & 3-Mode Central Flow Forecast
# ---------------------------------------------------------------------------

def frechet_inv_sqrt(V_bar: torch.Tensor, A: torch.Tensor, eps: float) -> torch.Tensor:
    """Exact Fréchet derivative DB(V_bar)[A] for B(V) = (V + eps*I)^{-1/2} in float64.

    Solves Sylvester equation S X + X S = A for S = (V_bar + eps*I)^{1/2},
    returning DB(V_bar)[A] = -S^{-1} X S^{-1} (preserving matrix factor order).
    """
    V64 = 0.5 * (V_bar.detach().to(torch.float64).cpu() + V_bar.detach().to(torch.float64).cpu().T)
    A64 = 0.5 * (A.detach().to(torch.float64).cpu() + A.detach().to(torch.float64).cpu().T)
    evals, evecs = torch.linalg.eigh(V64)
    evals = torch.clamp(evals, min=0.0) + eps
    S = (evecs * evals.sqrt().unsqueeze(0)) @ evecs.T
    S_inv = (evecs * evals.pow(-0.5).unsqueeze(0)) @ evecs.T
    X_np = solve_sylvester(S.numpy(), S.numpy(), A64.numpy())
    X = torch.tensor(X_np, dtype=torch.float64)
    DB = -(S_inv @ X @ S_inv)
    return 0.5 * (DB + DB.T).to(device=V_bar.device)


def _apply_shampoo1s_B_power(
    params: Sequence[torch.nn.Parameter],
    V_states: Sequence[torch.Tensor],
    vecs: Sequence[torch.Tensor],
    power: float,
    eps: float,
) -> List[torch.Tensor]:
    """Apply B(V)^power = (V + eps*I)^{-power/2} (left-side for >=2D, diag for 1D) in float64."""
    out = []
    for p, V, v in zip(params, V_states, vecs):
        v64 = v.to(torch.float64)
        if p.ndim >= 2:
            M = _sym_matrix_power(V, -0.5 * power, eps).to(device=v64.device)
            mat, orig = _to_2d(v64)
            out.append((M @ mat).reshape(orig))
        else:
            vc = torch.clamp(V.to(dtype=torch.float64, device=v64.device), min=0.0)
            # RMSProp-like 1D fallback: B = 1/(sqrt(v) + eps)
            scale = (1.0 / (torch.sqrt(vc) + eps)).pow(power)
            out.append(v64 * scale)
    return out


def audit_shampoo_checkpoint(
    loss_fn: Callable[[], torch.Tensor],
    params: Sequence[torch.nn.Parameter],
    w_prev: Sequence[torch.Tensor],
    w_curr: Sequence[torch.Tensor],
    g_prev: Sequence[torch.Tensor],
    g_curr: Sequence[torch.Tensor],
    V_curr: Sequence[torch.Tensor],
    V_next: Sequence[torch.Tensor],
    lr: float,
    eps: float = 1e-8,
    lanczos_iters: int = 32,
    seed: int = 0,
) -> Dict[str, Any]:
    """William's exact checkpoint audit on pair (w_prev, w_curr) with applied states (V_curr, V_next).

    Evaluated at midpoint w_bar = 0.5*(w_prev + w_curr) and mean state V_bar = 0.5*(V_curr + V_next).
    Computes:
      - true_cross_fraction: ||0.5*(B(V_next)-B(V_curr)) Q|| / ||mean_update||
      - oracle_frechet_rel_error: ||DB(V_bar)[A] Q - exact_cross|| / ||exact_cross||
      - frozen_sharpness_ratio R = (eta / 2) * lambda_max(B^{1/2} H B^{1/2})
      - top3_frozen_subspace_share: squared share of half-step (w_curr - w_prev)/2 in top-3 frozen modes
      - top3_evals, top3_evecs (for reuse in 3-mode forecast)
    """
    params = list(params)
    device = params[0].device
    dim = sum(p.numel() for p in params)

    # Save current weights and load midpoint w_bar
    saved = [p.data.clone() for p in params]
    with torch.no_grad():
        for p, wp, wc in zip(params, w_prev, w_curr):
            p.data.copy_(0.5 * (wp + wc).to(dtype=p.dtype, device=p.device))

    try:
        V_bar = [0.5 * (vc.to(torch.float64) + vn.to(torch.float64)) for vc, vn in zip(V_curr, V_next)]
        A_swing = [0.5 * (vn.to(torch.float64) - vc.to(torch.float64)) for vc, vn in zip(V_curr, V_next)]
        G_mean = [0.5 * (gp.to(torch.float64) + gc.to(torch.float64)) for gp, gc in zip(g_prev, g_curr)]
        Q_half = [0.5 * (gc.to(torch.float64) - gp.to(torch.float64)) for gp, gc in zip(g_prev, g_curr)]

        # Realized multipliers B(V_curr), B(V_next)
        u_prev_real = _apply_shampoo1s_B_power(params, V_curr, g_prev, power=1.0, eps=eps)
        u_curr_real = _apply_shampoo1s_B_power(params, V_next, g_curr, power=1.0, eps=eps)
        mean_update = [0.5 * (a + b) for a, b in zip(u_prev_real, u_curr_real)]

        # Exact two-matrix cross term: 0.5 * (B(V_next) - B(V_curr)) Q
        b_next_q = _apply_shampoo1s_B_power(params, V_next, Q_half, power=1.0, eps=eps)
        b_curr_q = _apply_shampoo1s_B_power(params, V_curr, Q_half, power=1.0, eps=eps)
        exact_cross = [0.5 * (bn - bc) for bn, bc in zip(b_next_q, b_curr_q)]

        # Fréchet derivative approximation: DB(V_bar)[A_swing] Q
        frechet_cross = []
        for p, vb, av, qv in zip(params, V_bar, A_swing, Q_half):
            if p.ndim >= 2:
                DB = frechet_inv_sqrt(vb, av, eps=eps).to(device=qv.device)
                q2d, orig = _to_2d(qv)
                frechet_cross.append((DB @ q2d).reshape(orig))
            else:
                vc = torch.clamp(vb, min=0.0)
                s = torch.sqrt(vc)
                # d/dv (1 / (sqrt(v) + eps)) = -1 / (2 * sqrt(v) * (sqrt(v) + eps)^2)
                deriv = -1.0 / (2.0 * torch.clamp(s, min=1e-12) * ((s + eps) ** 2))
                frechet_cross.append((deriv * av) * qv)

        mu_f = flatten_tensors(mean_update, dtype=torch.float64)
        ec_f = flatten_tensors(exact_cross, dtype=torch.float64)
        fc_f = flatten_tensors(frechet_cross, dtype=torch.float64)

        ec_norm = float(torch.linalg.norm(ec_f).item())
        mu_norm = float(torch.linalg.norm(mu_f).item())
        true_cross_fraction = ec_norm / (mu_norm + 1e-30)
        oracle_frechet_rel_error = float(torch.linalg.norm(fc_f - ec_f).item() / (ec_norm + 1e-30))

        # Top-3 frozen eigenvectors of B(V_bar)^{1/2} H(w_bar) B(V_bar)^{1/2} via float64 Lanczos
        hvp_op = HVPOperator(loss_fn, params)
        try:
            def precond_matvec(v_flat: torch.Tensor) -> torch.Tensor:
                vl = unflatten_like(v_flat.to(device), params)
                b_half_v = _apply_shampoo1s_B_power(params, V_bar, vl, power=0.5, eps=eps)
                hbv = hvp_op.hvp_list(b_half_v)
                out = _apply_shampoo1s_B_power(params, V_bar, hbv, power=0.5, eps=eps)
                return flatten_tensors(out, dtype=torch.float64).to(device)

            top3_evals, top3_evecs = lanczos_top_k(
                precond_matvec,
                dim=dim,
                k=3,
                num_iters=min(dim, lanczos_iters),
                device=device,
                seed=seed,
                return_evecs=True,
            )
        finally:
            hvp_op.close()

        lam_max_frozen = float(top3_evals[0].item())
        frozen_R = 0.5 * lr * lam_max_frozen

        # Map half-step delta = 0.5*(w_curr - w_prev) into preconditioned coordinates B^{-1/2} delta
        # Wait: in parameter space, frozen eigenvectors of B H are U_i = B^{1/2} v_i, and
        # in whitened coordinates z = B^{-1/2} delta, v_i are orthonormal! Also check raw parameter-space
        # orthonormalized span of U_i = B^{1/2} v_i (matching William's "squared half-step share in predicted 3-mode subspace").
        half_step = [0.5 * (wc.to(torch.float64) - wp.to(torch.float64)) for wp, wc in zip(w_prev, w_curr)]
        hs_flat = flatten_tensors(half_step, dtype=torch.float64).to(device)
        hs_norm2 = float(torch.dot(hs_flat, hs_flat).item())

        # Build parameter-space oscillation basis U_i = B^{1/2} v_i and orthonormalize via QR
        U_cols = []
        assert top3_evecs is not None
        for j in range(top3_evecs.shape[1]):
            vj_l = unflatten_like(top3_evecs[:, j], params)
            uj_l = _apply_shampoo1s_B_power(params, V_bar, vj_l, power=0.5, eps=eps)
            U_cols.append(flatten_tensors(uj_l, dtype=torch.float64).to(device))
        U_mat = torch.stack(U_cols, dim=1)  # (dim, 3)
        Q_basis, _ = torch.linalg.qr(U_mat, mode="reduced")
        proj = Q_basis.T @ hs_flat
        top3_share = float(torch.dot(proj, proj).item() / (hs_norm2 + 1e-30))

        return {
            "true_cross_fraction": true_cross_fraction,
            "oracle_frechet_rel_error": oracle_frechet_rel_error,
            "frozen_sharpness_ratio_R": frozen_R,
            "lam_max_frozen": lam_max_frozen,
            "top3_frozen_subspace_share": top3_share,
            "top3_evals": [float(x) for x in top3_evals.cpu().tolist()],
            "top3_evecs_cpu": top3_evecs.cpu(),
            "midpoint_loss": float(loss_fn().detach().item()),
        }
    finally:
        with torch.no_grad():
            for p, sv in zip(params, saved):
                p.data.copy_(sv)


def _apply_family_B_power(
    params: Sequence[torch.nn.Parameter],
    V_states: Sequence[torch.Tensor],
    vecs: Sequence[torch.Tensor],
    power: float,
    eps: float,
    family: str = "shampoo",
) -> List[torch.Tensor]:
    """Apply B(V)^power for one-sided Shampoo (left matrix inv-sqrt on >=2D) or RMSProp (diag)."""
    out = []
    for p, V, v in zip(params, V_states, vecs):
        v64 = v.to(torch.float64)
        if family == "shampoo" and p.ndim >= 2:
            M = _sym_matrix_power(V, -0.5 * power, eps).to(device=v64.device)
            mat, orig = _to_2d(v64)
            out.append((M @ mat).reshape(orig))
        else:
            vc = torch.clamp(V.to(dtype=torch.float64, device=v64.device), min=0.0)
            scale = (1.0 / (torch.sqrt(vc) + eps)).pow(power)
            out.append(v64 * scale)
    return out


def solve_coupled_lcp_kkt(M: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, float]:
    """Solve the coupled k x k Central Flow Linear Complementarity (KKT) system (k <= 4):

        sigma >= 0,   M @ sigma + c <= 0,   sigma_i * (M @ sigma + c)_i = 0.

    Here M_{ij} = d(lambda_i)/d(sigma_j^2) (stabilizing, typically M_{ii} < 0)
    and c_i = a_i + gamma * (lambda_i - 2/eta) is the unperturbed sharpness velocity
    plus restoring target. Enumerates all 2^k active subsets exactly in float64.
    Returns (sigma_best, scaled_kkt_residual).
    """
    k = len(c)
    if k == 0:
        return np.zeros(0, dtype=np.float64), 0.0
    scale = max(float(np.max(np.abs(c))), 1.0)
    best_sigma = np.zeros(k, dtype=np.float64)
    best_kkt = float("inf")

    for mask in range(1 << k):
        active = [i for i in range(k) if (mask & (1 << i))]
        sig = np.zeros(k, dtype=np.float64)
        if active:
            M_sub = M[np.ix_(active, active)]
            c_sub = c[active]
            try:
                sol = np.linalg.solve(M_sub, -c_sub)
            except np.linalg.LinAlgError:
                sol, *_ = np.linalg.lstsq(M_sub - 1e-12 * np.eye(len(active)), -c_sub, rcond=None)
            if not np.all(np.isfinite(sol)):
                continue
            sig[active] = np.maximum(sol, 0.0)
        res_vec = M @ sig + c  # want <= 0
        # Exact KKT complementarity residual: min(sig, -res_vec) == 0, sig >= 0, -res_vec >= 0
        primal_viol = float(np.max(np.maximum(0.0, -sig)))
        dual_viol = float(np.max(np.maximum(0.0, res_vec)))
        comp_viol = float(np.max(np.abs(np.minimum(sig, -res_vec))))
        kkt = (primal_viol + dual_viol + comp_viol) / scale
        if kkt < best_kkt:
            best_kkt = kkt
            best_sigma = sig

    return best_sigma, best_kkt


def forecast_shampoo_3mode(
    loss_fn: Callable[[], torch.Tensor],
    params: Sequence[torch.nn.Parameter],
    w_init_midpoint: Sequence[torch.Tensor],
    V_init: Sequence[torch.Tensor],
    lr: float,
    beta2: float,
    horizon: int = 32,
    dt: float = 0.25,
    refresh_every: int = 4,
    restoring_horizon: float = 16.0,
    eps: float = 1e-8,
    lanczos_iters: int = 36,
    seed: int = 0,
    family: str = "shampoo",
    coupled_kkt: bool = True,
) -> Dict[str, Any]:
    """William's autonomous 3-mode Central Flow checkpoint forecast (Shampoo-1S or RMSProp).

    Starts from midpoint w_init_midpoint and state V_init, integrates forward `horizon`
    steps with step `dt` (default 0.25), refreshing the top-3 frozen eigenmodes of
    B^{1/2} H B^{1/2} every `refresh_every` steps and solving the coupled 3x3 nonnegative
    KKT complementarity system (M sigma + a + gamma (lam - 2/eta) <= 0, sigma >= 0)
    to hold all active modes near lambda_j <= 2/lr with restoring rate 1/restoring_horizon.
    Computes third-order drift grad_W <U_j, H(W) U_j> via first-order central difference of HVPs
    (H(W+dU)[U] - H(W-dU)[U])/(2d), avoiding float32 O(1/d^2) catastrophic cancellation.
    """
    params = list(params)
    device = params[0].device
    dim = sum(p.numel() for p in params)
    saved = [p.data.clone() for p in params]

    W = [w.detach().to(dtype=torch.float64, device=device).clone() for w in w_init_midpoint]
    V = [v.detach().to(dtype=torch.float64, device=device).clone() for v in V_init]
    threshold = 2.0 / lr
    substeps = max(1, int(round(1.0 / dt)))
    h = 1.0 / substeps
    gamma = 1.0 / max(restoring_horizon, 1.0)

    def _load_W(W_cur):
        with torch.no_grad():
            for p, wc in zip(params, W_cur):
                p.data.copy_(wc.to(dtype=p.dtype, device=p.device))

    def _eval_loss_grad(W_cur):
        _load_W(W_cur)
        loss = loss_fn()
        grads = list(torch.autograd.grad(loss, params, create_graph=False))
        return float(loss.detach().item()), [g.detach().to(torch.float64) for g in grads]

    def _eval_hvp_at(W_cur, vec_list):
        _load_W(W_cur)
        hvp_op = HVPOperator(loss_fn, params)
        try:
            return hvp_op.hvp_list(vec_list)
        finally:
            hvp_op.close()

    def _refresh_3modes(W_cur, V_cur, step_seed: int):
        _load_W(W_cur)
        hvp_op = HVPOperator(loss_fn, params)
        try:
            def precond_mv(vf: torch.Tensor) -> torch.Tensor:
                vl = unflatten_like(vf.to(device), params)
                bv = _apply_family_B_power(params, V_cur, vl, power=0.5, eps=eps, family=family)
                hbv = hvp_op.hvp_list(bv)
                out = _apply_family_B_power(params, V_cur, hbv, power=0.5, eps=eps, family=family)
                return flatten_tensors(out, dtype=torch.float64).to(device)

            evals, evecs = lanczos_top_k(
                precond_mv, dim=dim, k=3, num_iters=min(dim, lanczos_iters), device=device, seed=step_seed, return_evecs=True
            )
            modes = []
            assert evecs is not None
            for j in range(evecs.shape[1]):
                lam_j = float(evals[j].item())
                vj_l = unflatten_like(evecs[:, j], params)
                uj_l = _apply_family_B_power(params, V_cur, vj_l, power=0.5, eps=eps, family=family)
                dg_l = hvp_op.hvp_list(uj_l)
                modes.append({"lam": lam_j, "u": uj_l, "dg": dg_l, "v": evecs[:, j].detach().clone()})
        finally:
            hvp_op.close()

        for m in modes:
            u_norm = float(torch.linalg.norm(flatten_tensors(m["u"], dtype=torch.float64)).item())
            step_fd = 2e-3 / max(u_norm, 1.0)
            Wp = [w + step_fd * u for w, u in zip(W_cur, m["u"])]
            Wm = [w - step_fd * u for w, u in zip(W_cur, m["u"])]
            hp = _eval_hvp_at(Wp, m["u"])
            hm = _eval_hvp_at(Wm, m["u"])
            m["drift"] = [(a - b) / (2.0 * step_fd) for a, b in zip(hp, hm)]
        return modes

    snaps: Dict[int, torch.Tensor] = {}
    ode_losses: List[float] = []
    lam_max_hist: List[float] = []
    sigma2_sum_hist: List[float] = []
    kkt_hist: List[float] = []
    diverged = False

    try:
        modes = _refresh_3modes(W, V, seed)
        cur_lams = [m["lam"] for m in modes]
        for step in range(horizon + 1):
            lval, _ = _eval_loss_grad(W)
            if not math.isfinite(lval) or lval > 1e3:
                diverged = True
            snaps[step] = flatten_tensors(W, dtype=torch.float64).cpu().clone()
            ode_losses.append(lval)
            lam_max_hist.append(modes[0]["lam"])
            if step == horizon:
                break

            if diverged:
                continue

            if step > 0 and (step % max(1, refresh_every) == 0):
                modes = _refresh_3modes(W, V, seed + step)
                cur_lams = [m["lam"] for m in modes]

            step_s2_acc = 0.0
            for _ in range(substeps):
                _, g1 = _eval_loss_grad(W)
                b_g = _apply_family_B_power(params, V, g1, power=1.0, eps=eps, family=family)
                bg_norm = float(torch.linalg.norm(flatten_tensors(b_g, dtype=torch.float64)).item())
                dV_base = []
                for p, g, v_cur in zip(params, g1, V):
                    if family == "shampoo" and p.ndim >= 2:
                        g2, _ = _to_2d(g)
                        dV_base.append((1.0 - beta2) * (g2 @ g2.T - v_cur))
                    else:
                        dV_base.append((1.0 - beta2) * (g * g - v_cur))

                # Identify candidate active modes near or above threshold 2/lr
                cand_idx = [j_m for j_m, lm in enumerate(cur_lams) if lm > 0.99 * threshold]
                k_act = len(cand_idx)
                sigma2s = [0.0 for _ in modes]

                if k_act > 0:
                    # Precompute B * drift_i, dV_j, and unperturbed a_i for active modes
                    b_drifts = {}
                    dV_modes = {}
                    a_vec = np.zeros(k_act, dtype=np.float64)
                    c_vec = np.zeros(k_act, dtype=np.float64)
                    delta_fd = 1e-4
                    Va = [
                        0.5 * ((v + delta_fd * dv) + (v + delta_fd * dv).T) if (family == "shampoo" and p.ndim >= 2) else torch.clamp(v + delta_fd * dv, min=0.0)
                        for p, v, dv in zip(params, V, dV_base)
                    ]
                    for loc_i, j_m in enumerate(cand_idx):
                        m = modes[j_m]
                        a_W = -lr * sum(float(torch.sum(dr * bg).item()) for dr, bg in zip(m["drift"], b_g))
                        vj_l = unflatten_like(m["v"], params)
                        ua_l = _apply_family_B_power(params, Va, vj_l, power=0.5, eps=eps, family=family)
                        a_V = 2.0 * sum(float(torch.sum((ua - u) * dg).item()) for ua, u, dg in zip(ua_l, m["u"], m["dg"])) / delta_fd
                        a_vec[loc_i] = a_W + a_V
                        c_vec[loc_i] = a_vec[loc_i] + gamma * (cur_lams[j_m] - threshold)
                        b_drifts[loc_i] = _apply_family_B_power(params, V, m["drift"], power=1.0, eps=eps, family=family)
                        dVj = []
                        for p, dg in zip(params, m["dg"]):
                            if family == "shampoo" and p.ndim >= 2:
                                d2, _ = _to_2d(dg)
                                dVj.append((1.0 - beta2) * (d2 @ d2.T))
                            else:
                                dVj.append((1.0 - beta2) * (dg * dg))
                        dV_modes[loc_i] = dVj

                    # Build full coupled k_act x k_act sensitivity matrix M_{ij} = d(lam_i)/d(sigma_j^2)
                    M_mat = np.zeros((k_act, k_act), dtype=np.float64)
                    for loc_j, j_m in enumerate(cand_idx):
                        Vp_j = [v + delta_fd * dv for v, dv in zip(V, dV_modes[loc_j])]
                        for loc_i, i_m in enumerate(cand_idx):
                            if not coupled_kkt and loc_i != loc_j:
                                continue
                            mi = modes[i_m]
                            m_W = -0.5 * lr * sum(float(torch.sum(dr * bd).item()) for dr, bd in zip(mi["drift"], b_drifts[loc_j]))
                            vi_l = unflatten_like(mi["v"], params)
                            up_l = _apply_family_B_power(params, Vp_j, vi_l, power=0.5, eps=eps, family=family)
                            m_V = 2.0 * sum(float(torch.sum((up - u) * dg).item()) for up, u, dg in zip(up_l, mi["u"], mi["dg"])) / delta_fd
                            M_mat[loc_i, loc_j] = m_W + m_V

                    if coupled_kkt:
                        sig_act, kkt_res = solve_coupled_lcp_kkt(M_mat, c_vec)
                        kkt_hist.append(kkt_res)
                    else:
                        sig_act = np.zeros(k_act, dtype=np.float64)
                        for loc_i in range(k_act):
                            if M_mat[loc_i, loc_i] < -1e-12:
                                sig_act[loc_i] = max(0.0, -c_vec[loc_i] / M_mat[loc_i, loc_i])

                    # Trust-region cap per active mode + dynamic curvature update
                    for loc_i, i_m in enumerate(cand_idx):
                        bdr_norm = float(torch.linalg.norm(flatten_tensors(b_drifts[loc_i], dtype=torch.float64)).item())
                        s2_cap = (4.0 * max(bg_norm, 1e-6)) / max(bdr_norm, 1e-12)
                        sig_act[loc_i] = float(min(max(sig_act[loc_i], 0.0), s2_cap, 1.0))
                        sigma2s[i_m] = sig_act[loc_i]

                    dlam_act = a_vec + M_mat @ sig_act
                    for loc_i, i_m in enumerate(cand_idx):
                        cur_lams[i_m] = max(0.0, cur_lams[i_m] + h * float(dlam_act[loc_i]))

                step_s2_acc += float(sum(sigma2s)) / substeps

                dW1_raw = [g.clone() for g in g1]
                for s2, m in zip(sigma2s, modes):
                    if s2 > 0.0:
                        dW1_raw = [a + 0.5 * s2 * d for a, d in zip(dW1_raw, m["drift"])]
                u1 = _apply_family_B_power(params, V, dW1_raw, power=1.0, eps=eps, family=family)
                dW1 = [-lr * u for u in u1]
                dV1 = []
                for idx_p, (p, g, v_cur) in enumerate(zip(params, g1, V)):
                    if family == "shampoo" and p.ndim >= 2:
                        g2, _ = _to_2d(g)
                        target = g2 @ g2.T
                        for s2, m in zip(sigma2s, modes):
                            if s2 > 0.0:
                                dg2, _ = _to_2d(m["dg"][idx_p])
                                target = target + s2 * (dg2 @ dg2.T)
                        dV1.append((1.0 - beta2) * (target - v_cur))
                    else:
                        target = g * g
                        for s2, m in zip(sigma2s, modes):
                            if s2 > 0.0:
                                target = target + s2 * (m["dg"][idx_p] ** 2)
                        dV1.append((1.0 - beta2) * (target - v_cur))

                W_mid = [w + 0.5 * h * dw for w, dw in zip(W, dW1)]
                V_mid = [
                    0.5 * ((v + 0.5 * h * dv) + (v + 0.5 * h * dv).T) if (family == "shampoo" and p.ndim >= 2) else torch.clamp(v + 0.5 * h * dv, min=0.0)
                    for p, v, dv in zip(params, V, dV1)
                ]
                _, g2 = _eval_loss_grad(W_mid)
                dW2_raw = [g.clone() for g in g2]
                for s2, m in zip(sigma2s, modes):
                    if s2 > 0.0:
                        dW2_raw = [a + 0.5 * s2 * d for a, d in zip(dW2_raw, m["drift"])]
                u2 = _apply_family_B_power(params, V_mid, dW2_raw, power=1.0, eps=eps, family=family)
                dW2 = [-lr * u for u in u2]
                dV2 = []
                for idx_p, (p, g, v_cur) in enumerate(zip(params, g2, V_mid)):
                    if family == "shampoo" and p.ndim >= 2:
                        g2d, _ = _to_2d(g)
                        target = g2d @ g2d.T
                        for s2, m in zip(sigma2s, modes):
                            if s2 > 0.0:
                                dg2, _ = _to_2d(m["dg"][idx_p])
                                target = target + s2 * (dg2 @ dg2.T)
                        dV2.append((1.0 - beta2) * (target - v_cur))
                    else:
                        target = g * g
                        for s2, m in zip(sigma2s, modes):
                            if s2 > 0.0:
                                target = target + s2 * (m["dg"][idx_p] ** 2)
                        dV2.append((1.0 - beta2) * (target - v_cur))

                W = [w + h * dw for w, dw in zip(W, dW2)]
                V = [
                    0.5 * ((v + h * dv) + (v + h * dv).T) if (family == "shampoo" and p.ndim >= 2) else torch.clamp(v + h * dv, min=0.0)
                    for p, v, dv in zip(params, V, dV2)
                ]
            sigma2_sum_hist.append(step_s2_acc)
    finally:
        with torch.no_grad():
            for p, sv in zip(params, saved):
                p.data.copy_(sv)

    return {
        "snaps": snaps,
        "ode_losses": ode_losses,
        "lam_max_hist": lam_max_hist,
        "sigma2_sum_hist": sigma2_sum_hist,
        "max_kkt_residual": float(max(kkt_hist)) if kkt_hist else 0.0,
        "diverged": diverged,
    }
