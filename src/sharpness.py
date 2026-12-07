"""Effective sharpness, preconditioned spectra, and worst-case Max-Cut/spectral solvers."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple
import math
import numpy as np
from scipy.optimize import minimize
import torch

from .hessian import flatten_tensors, unflatten_like, lanczos_top_k
from .optimizers import _exact_polar, _to_2d


def compute_effective_sharpness(
    grads: Sequence[torch.Tensor],
    updates: Sequence[torch.Tensor],
    hu_vecs: Sequence[torch.Tensor],
) -> Dict[str, float]:
    """Compute universal directional effective sharpness S_eff = (u^T H u) / <g, u>."""
    g = flatten_tensors(grads, dtype=torch.float64)
    u = flatten_tensors(updates, dtype=torch.float64)
    hu = flatten_tensors(hu_vecs, dtype=torch.float64)
    gu = float(torch.dot(g, u).item())
    uhu = float(torch.dot(u, hu).item())
    u_norm2 = float(torch.dot(u, u).item())
    rayleigh = uhu / u_norm2 if u_norm2 > 1e-30 else float("nan")
    if abs(gu) > 1e-30:
        s_eff = uhu / gu
    else:
        s_eff = float("nan")
    return {
        "s_eff": s_eff,
        "uHu": uhu,
        "g_dot_u": gu,
        "rayleigh_u": rayleigh,
    }


def spectrum_metrics(evals: torch.Tensor) -> Dict[str, object]:
    """Compute top eigenvalues, condition ratios kappa_5 / kappa_10, and effective rank."""
    ev = evals.detach().to(torch.float64).cpu()
    # Ensure descending order
    ev, _ = torch.sort(ev, descending=True)
    n = ev.numel()
    lam1 = float(ev[0].item()) if n > 0 else float("nan")

    def _kappa(k: int) -> float:
        if n < k:
            return float("nan")
        lk = float(ev[k - 1].item())
        if lk <= 1e-15:
            return float("inf")
        return lam1 / lk

    abs_ev = ev.abs()
    total = float(abs_ev.sum().item())
    if total > 1e-30:
        p = abs_ev / total
        p_pos = p[p > 1e-30]
        entropy = -float(torch.sum(p_pos * torch.log(p_pos)).item())
        eff_rank = float(math.exp(entropy))
    else:
        eff_rank = 0.0

    return {
        "lambda_max": lam1,
        "kappa_5": _kappa(5),
        "kappa_10": _kappa(10),
        "effective_rank": eff_rank,
        "trace_top": float(ev.sum().item()),
        "top_evals": [float(x) for x in ev[:20].tolist()],
    }


def exact_preconditioned_spectrum(
    H: torch.Tensor,
    apply_p_inv_sqrt: Callable[[List[torch.Tensor]], List[torch.Tensor]],
    params: Sequence[torch.nn.Parameter],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build exact P^{-1/2} H P^{-1/2} in float64 and return (evals_desc, evecs_desc)."""
    d = H.shape[0]
    device = H.device
    # Apply P^{-1/2} to each standard basis vector to assemble P^{-1/2} explicitly
    P_half = torch.zeros((d, d), dtype=torch.float64, device=device)
    eye = torch.eye(d, dtype=torch.float64, device=device)
    for i in range(d):
        v_list = unflatten_like(eye[i], params)
        pv = apply_p_inv_sqrt(v_list)
        P_half[:, i] = flatten_tensors(pv, dtype=torch.float64).to(device)
    P_half = 0.5 * (P_half + P_half.T)
    H_tilde = P_half @ H.to(torch.float64) @ P_half
    H_tilde = 0.5 * (H_tilde + H_tilde.T)
    evals, evecs = torch.linalg.eigh(H_tilde.cpu())
    evals = torch.flip(evals, dims=[0])
    evecs = torch.flip(evecs, dims=[1])
    return evals, evecs


def lanczos_preconditioned_spectrum(
    hvp_flat: Callable[[torch.Tensor], torch.Tensor],
    apply_p_inv_sqrt: Callable[[List[torch.Tensor]], List[torch.Tensor]],
    params: Sequence[torch.nn.Parameter],
    k: int = 20,
    num_iters: Optional[int] = None,
    seed: int = 0,
) -> torch.Tensor:
    """Matrix-free Lanczos top-k eigenvalues of P^{-1/2} H P^{-1/2}."""
    dim = sum(p.numel() for p in params)
    device = params[0].device

    def matvec(v: torch.Tensor) -> torch.Tensor:
        v_list = unflatten_like(v.to(device), params)
        pv = flatten_tensors(apply_p_inv_sqrt(v_list), dtype=torch.float64).to(device)
        hpv = hvp_flat(pv)
        hpv_list = unflatten_like(hpv.to(device), params)
        out = flatten_tensors(apply_p_inv_sqrt(hpv_list), dtype=torch.float64).to(device)
        return out

    evals, _ = lanczos_top_k(matvec, dim=dim, k=k, num_iters=num_iters, device=device, seed=seed)
    return evals


# ---------------------------------------------------------------------------
# Worst-case non-Euclidean sharpness solvers
# ---------------------------------------------------------------------------

def solve_linf_sharpness_exact_matrix(
    H: torch.Tensor,
    restarts: int = 20,
    max_power_iters: int = 50,
    seed: int = 0,
) -> Tuple[float, torch.Tensor]:
    """Approximate sup_{v in {+-1}^d} v^T H v via Sign Power Iteration + 1-bit greedy search."""
    H64 = 0.5 * (H.detach().to(torch.float64).cpu() + H.detach().to(torch.float64).cpu().T)
    d = H64.shape[0]
    rng = np.random.default_rng(seed)
    H_np = H64.numpy()
    diag_H = np.diag(H_np)

    best_val = -float("inf")
    best_v = np.ones(d, dtype=np.float64)

    # Include top eigenvector sign as restart 0
    evals, evecs = np.linalg.eigh(H_np)
    top_v = np.sign(evecs[:, -1])
    top_v[top_v == 0] = 1.0

    for r in range(restarts):
        if r == 0:
            v = top_v.copy()
        else:
            v = rng.choice([-1.0, 1.0], size=d)

        # Sign Power Iteration
        for _ in range(max_power_iters):
            Hv = H_np @ v
            v_new = np.where(Hv >= 0.0, 1.0, -1.0)
            if np.array_equal(v_new, v):
                break
            v = v_new

        # Greedy 1-bit flip local search to strict local optimum
        Hv = H_np @ v
        val = float(v @ Hv)
        for _ in range(4 * d):
            # Flipping bit i changes objective by: delta_i = -4 * v_i * (Hv_i - H_ii * v_i)
            deltas = -4.0 * v * (Hv - diag_H * v)
            best_i = int(np.argmax(deltas))
            if deltas[best_i] <= 1e-12:
                break
            v[best_i] = -v[best_i]
            Hv = Hv + 2.0 * v[best_i] * H_np[:, best_i]
            val += float(deltas[best_i])

        if val > best_val:
            best_val = val
            best_v = v.copy()

    return best_val, torch.tensor(best_v, dtype=torch.float64)


def solve_linf_sdp_upper_bound(H: torch.Tensor, maxiter: int = 300) -> float:
    """Rigorous spectral/SDP dual upper bound: min_{diag D, Tr(D)=0} d * lambda_max(H + D).

    Valid upper bound for any D with Tr(D)=0 because v^T H v = v^T (H + D) v <= d * lambda_max(H + D)
    for all v in {+-1}^d. Equals the exact Goemans-Williamson SDP optimum at convergence.
    """
    H_np = 0.5 * (H.detach().to(torch.float64).cpu().numpy() + H.detach().to(torch.float64).cpu().numpy().T)
    d = H_np.shape[0]

    # Use smooth log-sum-exp approximation for smooth L-BFGS-B optimization, then evaluate exact
    # d * lambda_max(H + D) on the final zero-trace diagonal D!
    def _zero_trace(x: np.ndarray) -> np.ndarray:
        return x - np.mean(x)

    best_exact = float(d * np.linalg.eigvalsh(H_np)[-1])
    x_cur = np.zeros(d, dtype=np.float64)

    # Continuation in temperature beta for tight smooth approximation of max eigenvalue
    for beta in (5.0, 25.0, 120.0):
        def obj_and_grad(x: np.ndarray):
            D = _zero_trace(x)
            M = H_np + np.diag(D)
            evals, evecs = np.linalg.eigh(M)
            lam_max = evals[-1]
            shifted = beta * (evals - lam_max)
            w = np.exp(shifted)
            Z = np.sum(w)
            val = d * (lam_max + np.log(Z) / beta)
            probs = w / Z
            # d(val)/d(D_i) = d * sum_k probs_k * evecs[i, k]^2
            grad_D = d * ((evecs ** 2) @ probs)
            grad_x = grad_D - np.mean(grad_D)
            return float(val), grad_x

        res = minimize(
            obj_and_grad,
            x_cur,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": maxiter // 3, "ftol": 1e-12},
        )
        x_cur = _zero_trace(res.x)
        exact_val = float(d * np.linalg.eigvalsh(H_np + np.diag(x_cur))[-1])
        if exact_val < best_exact:
            best_exact = exact_val

    return best_exact


def solve_linf_sharpness_hvp(
    hvp_flat: Callable[[torch.Tensor], torch.Tensor],
    dim: int,
    device: torch.device,
    restarts: int = 20,
    max_iters: int = 12,
    seed: int = 0,
    init_vecs: Optional[List[torch.Tensor]] = None,
) -> float:
    """Matrix-free Sign Power Iteration for sup_{v in {+-1}^d} v^T H v."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    best_val = -float("inf")

    for r in range(restarts):
        if init_vecs is not None and r < len(init_vecs):
            base = init_vecs[r].to(device=device, dtype=torch.float64)
            v = torch.where(base >= 0, torch.ones_like(base), -torch.ones_like(base))
        else:
            base = torch.randn(dim, generator=g, dtype=torch.float64).to(device)
            v = torch.where(base >= 0, torch.ones_like(base), -torch.ones_like(base))
        for _ in range(max_iters):
            hv = hvp_flat(v)
            val = float(torch.dot(v, hv).item())
            if val > best_val:
                best_val = val
            v_new = torch.where(hv >= 0.0, torch.ones_like(hv), -torch.ones_like(hv))
            if torch.equal(v_new, v):
                break
            v = v_new
        hv = hvp_flat(v)
        val = float(torch.dot(v, hv).item())
        if val > best_val:
            best_val = val

    return best_val


def solve_spectral_sharpness_hvp(
    hvp_list: Callable[[Sequence[torch.Tensor]], List[torch.Tensor]],
    params: Sequence[torch.nn.Parameter],
    restarts: int = 20,
    max_iters: int = 15,
    seed: int = 0,
    init_list: Optional[List[torch.Tensor]] = None,
) -> float:
    """Spectral Power Iteration for sup_{||V_l||_op <= 1} <V, H[V]> (exact SVD polar step).

    For 1D parameters, uses sign (l_inf unit ball); for >=2D parameters, uses exact polar U V^T.
    """
    device = params[0].device
    g = torch.Generator(device="cpu").manual_seed(seed)
    best_val = -float("inf")

    def _project(vecs: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        out = []
        for p, v in zip(params, vecs):
            v64 = v.to(torch.float64)
            if p.ndim >= 2:
                mat, orig = _to_2d(v64)
                pol, _ = _exact_polar(mat)
                out.append(pol.reshape(orig))
            else:
                out.append(torch.where(v64 >= 0.0, torch.ones_like(v64), -torch.ones_like(v64)))
        return out

    for r in range(restarts):
        if r == 0 and init_list is not None:
            V = _project([t.to(device=device, dtype=torch.float64) for t in init_list])
        else:
            raw = [
                torch.randn(p.shape, generator=g, dtype=torch.float64).to(device)
                for p in params
            ]
            V = _project(raw)

        prev_val = -float("inf")
        for _ in range(max_iters):
            HV = hvp_list(V)
            val = sum(float(torch.sum(v * hv).item()) for v, hv in zip(V, HV))
            if val > best_val:
                best_val = val
            if abs(val - prev_val) <= 1e-7 * (abs(val) + 1e-12):
                break
            prev_val = val
            V = _project(HV)

        HV = hvp_list(V)
        val = sum(float(torch.sum(v * hv).item()) for v, hv in zip(V, HV))
        if val > best_val:
            best_val = val

    return best_val


def solve_spectral_sharpness_matrix(
    H: torch.Tensor,
    params: Sequence[torch.nn.Parameter],
    restarts: int = 20,
    max_iters: int = 25,
    seed: int = 0,
    init_list: Optional[List[torch.Tensor]] = None,
) -> float:
    """Fast Spectral Power Iteration when explicit Hessian H is available."""
    H64 = 0.5 * (H.detach().to(torch.float64) + H.detach().to(torch.float64).T)
    device = H64.device

    def hvp_list(vecs: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        v_flat = flatten_tensors(vecs, dtype=torch.float64).to(device)
        hv_flat = H64 @ v_flat
        out = []
        offset = 0
        for p in params:
            n = p.numel()
            out.append(hv_flat[offset : offset + n].reshape(p.shape))
            offset += n
        return out

    return solve_spectral_sharpness_hvp(
        hvp_list=hvp_list,
        params=params,
        restarts=restarts,
        max_iters=max_iters,
        seed=seed,
        init_list=init_list,
    )


def compute_alignment_ratio(
    grads: Sequence[torch.Tensor],
    hvp_list: Callable[[Sequence[torch.Tensor]], List[torch.Tensor]],
    params: Sequence[torch.nn.Parameter],
    geometry: str,
    s_worst: float,
) -> Tuple[float, float]:
    """Compute alignment ratio rho_align = (u_hat^T H u_hat) / S_worst.

    geometry in {'linf', 'spectral'}. Returns (rho_align, u_hat_H_u_hat).
    """
    u_hat = project_normalized_direction(grads, params, geometry)
    hu = hvp_list(u_hat)
    quad = sum(float(torch.sum(u * h).item()) for u, h in zip(u_hat, hu))
    rho = quad / s_worst if s_worst > 1e-30 else float("nan")
    return rho, quad


def project_normalized_direction(
    vecs: Sequence[torch.Tensor],
    params: Sequence[torch.nn.Parameter],
    geometry: str,
) -> List[torch.Tensor]:
    """Project vectors onto the non-Euclidean unit boundary (sign for linf, polar for spectral)."""
    u_hat: List[torch.Tensor] = []
    for p, v in zip(params, vecs):
        v64 = v.detach().to(torch.float64)
        if geometry == "linf" or p.ndim < 2:
            u_hat.append(torch.where(v64 >= 0.0, torch.ones_like(v64), -torch.ones_like(v64)))
        elif geometry == "spectral":
            mat, orig = _to_2d(v64)
            pol, _ = _exact_polar(mat)
            u_hat.append(pol.reshape(orig))
        else:
            raise ValueError(f"Unknown geometry: {geometry}")
    return u_hat


def solve_local_basin_sharpness(
    u_hat: Sequence[torch.Tensor],
    hvp_list: Callable[[Sequence[torch.Tensor]], List[torch.Tensor]],
    params: Sequence[torch.nn.Parameter],
    geometry: str,
    max_iters: int = 20,
    H_exact: Optional[torch.Tensor] = None,
) -> float:
    """Compute S_loc(H, u_hat) by running Sign/Spectral Power Iteration starting ONLY from u_hat."""
    V = [u.detach().to(torch.float64).clone() for u in u_hat]
    best_val = -float("inf")

    if geometry == "linf" and H_exact is not None:
        H_np = 0.5 * (H_exact.detach().to(torch.float64).cpu().numpy() + H_exact.detach().to(torch.float64).cpu().numpy().T)
        v = flatten_tensors(V, dtype=torch.float64).cpu().numpy()
        v = np.where(v >= 0.0, 1.0, -1.0)
        for _ in range(max_iters):
            Hv = H_np @ v
            val = float(v @ Hv)
            if val > best_val:
                best_val = val
            v_new = np.where(Hv >= 0.0, 1.0, -1.0)
            if np.array_equal(v_new, v):
                break
            v = v_new
        val = float(v @ (H_np @ v))
        return max(best_val, val)

    prev_val = -float("inf")
    for _ in range(max_iters):
        HV = hvp_list(V)
        val = sum(float(torch.sum(v * hv).item()) for v, hv in zip(V, HV))
        if val > best_val:
            best_val = val
        if abs(val - prev_val) <= 1e-8 * (abs(val) + 1e-12):
            break
        prev_val = val
        V_new = project_normalized_direction(HV, params, geometry)
        if geometry == "linf" and all(torch.equal(a, b) for a, b in zip(V_new, V)):
            break
        V = V_new

    HV = hvp_list(V)
    val = sum(float(torch.sum(v * hv).item()) for v, hv in zip(V, HV))
    return max(best_val, val)


def compute_tri_alignment(
    grads: Sequence[torch.Tensor],
    hvp_list: Callable[[Sequence[torch.Tensor]], List[torch.Tensor]],
    params: Sequence[torch.nn.Parameter],
    geometry: str,
    s_worst: float,
    s_sdp: Optional[float] = None,
    max_loc_iters: int = 20,
    H_exact: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Compute all three alignment metrics + optional SDP hardness gap.

    Returns:
      - quad: u_hat^T H u_hat
      - s_worst: global worst-case sharpness S_worst(H)
      - s_loc: local basin sharpness S_loc(H, u_hat)
      - rho_align = quad / s_worst  (exact product rho_loc * rho_basin)
      - rho_loc = quad / s_loc
      - rho_basin = s_loc / s_worst
      - sdp_hardness_gap = (s_sdp - s_worst) / s_sdp (if s_sdp provided)
    """
    u_hat = project_normalized_direction(grads, params, geometry)
    hu = hvp_list(u_hat)
    quad = sum(float(torch.sum(u * h).item()) for u, h in zip(u_hat, hu))
    s_loc = solve_local_basin_sharpness(
        u_hat=u_hat,
        hvp_list=hvp_list,
        params=params,
        geometry=geometry,
        max_iters=max_loc_iters,
        H_exact=H_exact,
    )
    # Guarantee s_loc >= quad and s_worst >= s_loc numerically
    s_loc_eff = max(s_loc, quad)
    s_worst_eff = max(s_worst, s_loc_eff)

    rho_align = quad / s_worst_eff if s_worst_eff > 1e-30 else float("nan")
    rho_loc = quad / s_loc_eff if s_loc_eff > 1e-30 else float("nan")
    rho_basin = s_loc_eff / s_worst_eff if s_worst_eff > 1e-30 else float("nan")
    out = {
        "quad": quad,
        "s_worst": s_worst_eff,
        "s_loc": s_loc_eff,
        "rho_align": rho_align,
        "rho_loc": rho_loc,
        "rho_basin": rho_basin,
    }
    if s_sdp is not None and math.isfinite(s_sdp) and s_sdp > 1e-30:
        out["s_sdp"] = s_sdp
        out["sdp_hardness_gap"] = max(0.0, (s_sdp - s_worst_eff) / s_sdp)
    return out


def compute_power_iter_residual(
    u_hat_next: Sequence[torch.Tensor],
    h_u_hat_curr: Sequence[torch.Tensor],
    params: Sequence[torch.nn.Parameter],
    geometry: str,
) -> float:
    """Dimensionless Sign/Spectral Power Iteration fixed-point residual:
       ||u_hat_{t+1} + proj(H_t[u_hat_t])||_2 / ||u_hat_{t+1}||_2.
    Near 0 when consecutive steps obey period-2 nonlinear power iteration u_{t+1} = -proj(H_t u_t).
    """
    proj_hu = project_normalized_direction(h_u_hat_curr, params, geometry)
    u_next_f = flatten_tensors(u_hat_next, dtype=torch.float64)
    p_hu_f = flatten_tensors(proj_hu, dtype=torch.float64)
    denom = float(torch.linalg.norm(u_next_f).item())
    if denom < 1e-30:
        return float("nan")
    return float(torch.linalg.norm(u_next_f + p_hu_f).item() / denom)


def hutchinson_trace(
    hvp_flat: Callable[[torch.Tensor], torch.Tensor],
    dim: int,
    device: torch.device,
    num_probes: int = 16,
    seed: int = 0,
) -> float:
    """Unbiased Rademacher Hutchinson estimator for Tr(H) in float64."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    acc = 0.0
    for _ in range(num_probes):
        r = torch.randn(dim, generator=g, dtype=torch.float64).to(device)
        z = torch.where(r >= 0.0, torch.ones_like(r), -torch.ones_like(r))
        hz = hvp_flat(z)
        acc += float(torch.dot(z, hz).item())
    return acc / float(max(num_probes, 1))
