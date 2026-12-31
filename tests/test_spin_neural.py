import torch
from torch.nn import functional as F

from experiments.spin_selection.neural.probe import Classifier, initialize, replicas


def test_gradient_and_hvp_against_autograd():
    rng = torch.Generator().manual_seed(35)
    x = torch.randn(11, 7, dtype=torch.float64, generator=rng)
    y = torch.randint(10, (11,), generator=rng)
    model = Classifier(x, y, width=5)
    w = torch.cat([initialize(7, rng, width=5) for _ in range(3)])
    delta = torch.randn(w.shape, dtype=w.dtype, generator=rng)
    grad, hvp = model.linearize(w)

    def independent(a):
        w1, b1, w2, b2, w3, b3 = a.split((35, 5, 25, 5, 50, 10))
        u = F.linear(x, w1.view(5, 7), b1).tanh()
        v = F.linear(u, w2.view(5, 5), b2).tanh()
        return F.cross_entropy(F.linear(v, w3.view(10, 5), b3), y)

    for i in range(3):
        a = w[i].clone().requires_grad_()
        expected = torch.autograd.grad(independent(a), a)[0]
        torch.testing.assert_close(model.grad(w)[i], expected)
        torch.testing.assert_close(grad[i], expected)
        ref = torch.autograd.functional.hvp(independent, a, delta[i])[1]
        torch.testing.assert_close(hvp(delta)[i], ref)
    _, shared = model.linearize(w[:1])
    torch.testing.assert_close(shared(delta), model.linearize(w[:1].expand_as(w))[1](delta))


def test_equal_length_moves_and_lattice():
    rng = torch.Generator().manual_seed(177)
    base, half, one, one_half, two, sphere = replicas(150, 4, rng)
    torch.testing.assert_close((one-base).norm(dim=1), (sphere-base).norm(dim=1))
    torch.testing.assert_close(two-base, 2*(one-base))
    torch.testing.assert_close(one_half-half, one-base)
    torch.testing.assert_close((one-base).abs(), torch.ones_like(base))


def test_rank_projection_includes_negative_eigenvalues():
    from experiments.spin_selection.neural.probe import ritz_basis, truncate
    rng = torch.Generator().manual_seed(70)
    a = torch.randn((20, 20), generator=rng, dtype=torch.float64)
    h = a + a.T
    true = torch.linalg.eigvalsh(h)
    v, basis, residual = ritz_basis(lambda x: x @ h, a)
    torch.testing.assert_close(v, true[true.abs().argsort(descending=True)])
    assert residual.max() < 1e-11
    g = a[:1]
    torch.testing.assert_close(truncate(g, v, basis)(a), g + a @ h)


def test_transfer_metrics_and_reversal():
    import json
    import numpy as np
    from experiments.spin_selection.neural.probe import summary, trial
    rng = np.random.default_rng(8)
    data = (rng.normal(size=(12, 5)), rng.integers(10, size=12),
            rng.normal(size=(12, 5)), rng.integers(10, size=12))
    for extra in (dict(transfer=True), dict(ranks=True)):
        rows = trial(data, "synthetic", 4, "cpu", n=2, steps=5, points=(3,), **extra)
        json.dumps(list(summary(rows)), allow_nan=False)
        for row in rows:
            assert abs(row["signed_one"]) <= row["one"] + 1e-10
            assert 0 <= row["cycle"] <= row["reversal"] <= 1
            assert np.isclose(row["advantage"], row["one"]-row["sphere"])
            if row["method"] == "live":
                assert row["one_error"] == 0 and row["live_agreement"] == 1
