"""Re-audit ext5's actual m=20 Hessian. Model reproduced from run_ext5_spectral_maxcut."""

from spin import *
from torch import nn
import math, multiprocessing as mp


def make_spinglass_quadratic_H(d, lambda_min, seed):
    # Match original torch eigvalsh rounding.
    A = np.triu(np.random.default_rng(seed).choice([-1.0, 1.0], (d, d)), 1)
    a = torch.tensor(A + A.T) / math.sqrt(d)
    return (lambda_min - torch.linalg.eigvalsh(-a)[0]) * torch.eye(d) - a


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
        H_sk = 0.55 * make_spinglass_quadratic_H(
            d=m, lambda_min=0.06, seed=problem_seed + 100
        )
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
            Z0 = torch.diag(s0) + 0.15 * torch.randn(
                m, m, generator=g, dtype=torch.float64
            ) / math.sqrt(m)
            Z0 = Z0 - torch.diag(torch.diag(Z0)) + torch.diag(s0)
        else:
            # Dense W0 whose rotated Z0 = diag(s0) + random off-diag (nullspace of L at c_off=0)
            Z0 = torch.diag(s0) + 0.15 * torch.randn(
                m, m, generator=g, dtype=torch.float64
            ) / math.sqrt(m)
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
        conf = 0.25 * self.c_conf * (
            (r2 - self.r_target**2) ** 2
        ) + 0.25 * self.c_quart * torch.sum(s**4)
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
        H_s = H_s + self.c_conf * (
            (r2 - self.r_target**2) * eye + 2.0 * torch.outer(s, s)
        )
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
            out_off = out_off + self.gamma_mix * (
                s.unsqueeze(1) * dZ_off + ds.unsqueeze(1) * Z_off
            )
            out_off = out_off - torch.diag(torch.diag(out_off))

        out_Z = out_off + torch.diag(out_s)
        return self.U_star @ out_Z @ self.V_star.T


def one(job):
    c, lr, i = job
    gmix = 0.25 * min(c, 0.6)
    m = SpectralMaxCutSpinGlass(c_off=c, gamma_mix=gmix, init_seed=i)
    for t in range(260):
        g = torch.autograd.grad(m(), m.W)[0]
        u, s, v = torch.linalg.svd(g, full_matrices=False)
        dr = (u * (s > 20 * torch.finfo(s.dtype).eps * s[0])) @ v
        if t < 259:
            m.W.data.sub_(dr, alpha=lr)
    with torch.no_grad():
        Z = m.U_star.T @ m.W @ m.V_star
        A = m.spectral_diagonal_hessian().numpy()
        H = np.diag(np.repeat(c + gmix * Z.diagonal().numpy(), 20))
        H[::21, ::21] = A
        for j in range(20):
            for k in range(20):
                if j != k:
                    H[21 * j, 20 * j + k] = H[20 * j + k, 21 * j] = (
                        gmix * Z[j, k].item()
                    )
        q = (m.U_star.T @ g @ m.V_star).flatten().numpy()
        v = (m.U_star.T @ dr @ m.V_star).flatten().numpy()
        diag = enum(A)[0]
        B = audit(H, q, [(20, 20)], i)
        L = max(diag, B["L"], v @ H @ v)
        assert L <= B["U"]
        probe = torch.ones_like(Z)
        hv = m.U_star.T @ m.fast_hvp(m.U_star @ probe @ m.V_star.T) @ m.V_star
        return dict(
            c=c,
            lr=lr,
            i=i,
            diag=diag,
            actual=v @ H @ v,
            diagonalMass=(v[::21] @ v[::21]) / 20,
            hErr=np.linalg.norm(hv.numpy().ravel() - H @ probe.numpy().ravel()),
            L=L,
            upper=B["U"],
            bound=B,
        )


if __name__ == "__main__":
    with mp.Pool(8) as p:
        data = p.map(
            one,
            [
                (c, lr, s)
                for c, lr in zip(
                    [0.0, 0.03, 0.1, 0.3, 0.8, 1.5],
                    [0.025, 0.05, 0.05, 0.025, 0.05, 0.025],
                )
                for s in range(10)
            ],
        )
    with open("results/unlock.json", "w") as f:
        json.dump(data, f, allow_nan=False)
