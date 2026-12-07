"""Unit tests for Extension Sprint core upgrades on main."""

import math
import torch
import pytest

from src.central_flow import frechet_inv_sqrt
from src.hessian import HVPOperator, compute_exact_hessian, flatten_tensors, unflatten_like
from src.models import (
    AblationICLTransformer,
    NonlinearPSpinGlass,
    Width16TanhMNIST,
    make_spinglass_quadratic_H,
)
from src.optimizers import _sym_matrix_power
from src.sharpness import (
    compute_power_iter_residual,
    compute_tri_alignment,
    hutchinson_trace,
    project_normalized_direction,
    solve_linf_sdp_upper_bound,
    solve_linf_sharpness_exact_matrix,
    solve_spectral_sharpness_matrix,
)


def test_tri_alignment_factorization_linf_and_spectral():
    # Verify exact factorization rho_align == rho_loc * rho_basin
    d = 16
    H = make_spinglass_quadratic_H(d=d, lambda_min=0.05, seed=9)
    p = torch.nn.Parameter(torch.randn(4, 4, dtype=torch.float64))
    torch.manual_seed(5)
    g = torch.randn(4, 4, dtype=torch.float64)

    def hvp_list(vs):
        vf = flatten_tensors(vs, dtype=torch.float64)
        return unflatten_like(H @ vf, [p])

    s_inf, _ = solve_linf_sharpness_exact_matrix(H, restarts=20, seed=0)
    s_sdp = solve_linf_sdp_upper_bound(H)
    res_inf = compute_tri_alignment([g], hvp_list, [p], "linf", s_worst=s_inf, s_sdp=s_sdp, H_exact=H)
    assert abs(res_inf["rho_align"] - res_inf["rho_loc"] * res_inf["rho_basin"]) < 1e-12
    assert 0.0 <= res_inf["rho_align"] <= 1.0 + 1e-12
    assert 0.0 <= res_inf["rho_loc"] <= 1.0 + 1e-12
    assert 0.0 <= res_inf["rho_basin"] <= 1.0 + 1e-12
    assert res_inf["sdp_hardness_gap"] >= 0.0

    s_op = solve_spectral_sharpness_matrix(H, [p], restarts=20, max_iters=60, seed=0)
    res_op = compute_tri_alignment([g], hvp_list, [p], "spectral", s_worst=s_op)
    assert abs(res_op["rho_align"] - res_op["rho_loc"] * res_op["rho_basin"]) < 1e-12
    assert 0.0 <= res_op["rho_align"] <= 1.0 + 1e-12


def test_frechet_inv_sqrt_matches_finite_difference_and_basis_invariance():
    torch.manual_seed(42)
    M = torch.randn(8, 8, dtype=torch.float64)
    V = M @ M.T + 0.1 * torch.eye(8, dtype=torch.float64)
    B_raw = torch.randn(8, 8, dtype=torch.float64)
    A = 0.5 * (B_raw + B_raw.T) * 0.05
    eps = 1e-4

    DB = frechet_inv_sqrt(V, A, eps=eps)
    delta = 1e-5
    Bp = _sym_matrix_power(V + delta * A, -0.5, eps)
    Bm = _sym_matrix_power(V - delta * A, -0.5, eps)
    DB_fd = (Bp - Bm) / (2.0 * delta)
    rel_err = torch.linalg.norm(DB - DB_fd, ord="fro") / torch.linalg.norm(DB_fd, ord="fro")
    assert rel_err < 1e-8

    # Orthogonal change-of-basis invariance: DB(Q V Q^T)[Q A Q^T] == Q DB(V)[A] Q^T
    Q, _ = torch.linalg.qr(torch.randn(8, 8, dtype=torch.float64))
    DB_rot = frechet_inv_sqrt(Q @ V @ Q.T, Q @ A @ Q.T, eps=eps)
    err_rot = torch.linalg.norm(DB_rot - Q @ DB @ Q.T, ord="fro") / torch.linalg.norm(DB, ord="fro")
    assert err_rot < 1e-10


def test_nonlinear_pspin_glass_exact_hessian_and_eigenvector_rotation():
    model = NonlinearPSpinGlass(d=16, tensor_seed=17, init_seed=0)
    params = list(model.parameters())
    H_auto = compute_exact_hessian(model, params)
    H_anal = model.exact_hessian()
    assert torch.max(torch.abs(H_auto - H_anal)).item() < 1e-11

    _, ev0 = torch.linalg.eigh(H_anal)
    top0 = ev0[:, -1]
    # Move parameters and verify Hessian eigenvectors genuinely rotate
    with torch.no_grad():
        model.w.add_(torch.randn_like(model.w) * 0.5)
    H_anal2 = model.exact_hessian()
    _, ev1 = torch.linalg.eigh(H_anal2)
    top1 = ev1[:, -1]
    overlap = abs(float(torch.dot(top0, top1).item()))
    assert overlap < 0.99, f"Expected rotating eigenvectors, got overlap {overlap}"


@pytest.mark.parametrize(
    "norm_type,use_res,bundled",
    [
        ("pre", True, True),
        ("post", True, True),
        ("none", True, True),
        ("pre", False, True),
        ("pre", True, False),
    ],
)
def test_ablation_transformer_supports_double_backward_hvp(norm_type, use_res, bundled):
    torch.manual_seed(0)
    m = AblationICLTransformer(
        d_x=4, seq_len=9, d_model=16, n_heads=2, n_layers=2, mlp_mult=1,
        norm_type=norm_type, use_residual=use_res, bundled_qkv=bundled,
    )
    x = torch.randn(8, 9, 5)
    y = torch.randn(8)
    loss_fn = lambda: 0.5 * torch.mean((m(x) - y) ** 2)
    params = list(m.parameters())
    op = HVPOperator(loss_fn, params)
    try:
        v = torch.randn(op.dim, dtype=torch.float64)
        hv = op.hvp_flat(v)
        assert torch.all(torch.isfinite(hv))
        tr = hutchinson_trace(op.hvp_flat, op.dim, device=x.device, num_probes=4, seed=0)
        assert math.isfinite(tr)
    finally:
        op.close()


def test_power_iter_residual_zero_at_exact_fixed_point():
    H = make_spinglass_quadratic_H(d=16, lambda_min=0.05, seed=3)
    p = torch.nn.Parameter(torch.randn(16, dtype=torch.float64))
    u = torch.ones(16, dtype=torch.float64)
    hu = [H @ u]
    u_next = [-x for x in project_normalized_direction(hu, [p], "linf")]
    res = compute_power_iter_residual(u_next, hu, [p], "linf")
    assert res < 1e-12


def test_coupled_lcp_kkt_solver():
    import numpy as np
    from src.central_flow import solve_coupled_lcp_kkt

    # Coupled 3x3 negative-definite sensitivity matrix M with 2 active and 1 inactive mode
    M = np.array([
        [-4.0, -1.2, -0.5],
        [-1.2, -3.5, -0.4],
        [-0.5, -0.4, -2.0],
    ], dtype=np.float64)
    c = np.array([2.5, 1.8, -0.3], dtype=np.float64)
    sig, kkt = solve_coupled_lcp_kkt(M, c)
    assert kkt < 1e-12
    assert np.all(sig >= -1e-12)
    assert np.all(M @ sig + c <= 1e-12)
    assert sig[0] > 0.0 and sig[1] > 0.0 and sig[2] == 0.0

