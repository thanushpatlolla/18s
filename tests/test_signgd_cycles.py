"""Independent checks on SignGD cycle diagnostics."""

import numpy as np
import torch

from experiments.signgd_cycles.audit import census, measure, observe, problems, signs, starts
from src.models import VectorQuadratic
from src.optimizers import OptimizerConfig, PreconditionedOptimizer


def test_exact_graph_scores_and_cycles():
    states = signs(10)
    assert len(np.unique(states, axis=0)) == 512
    for family, h in list(problems(10, 8))[1:]:
        i, j = np.triu_indices(10, 1)
        cut = (states[:, i] != states[:, j]) @ (-h[i, j])
        score = ((states @ h) * states).sum(axis=1)
        np.testing.assert_allclose(score, 4 * cut, atol=1e-12)
        top, fraction, weakest = census(h, states)
        assert np.min(weakest + 0.05) > 0
        np.testing.assert_allclose(top, 4 * max(cut))
        assert bool(np.isclose(top, 2 * h.trace())) == (family == "Bipartite")
        local = np.ones(len(states), dtype=bool)
        for k in range(10):
            other = states.copy()
            other[:, k] *= -1
            local &= ((other @ h) * other).sum(axis=1) <= score + 1e-10
        assert local.mean() == fraction


def test_reversal_and_local_optimum_are_distinct():
    # The two-vertex example oscillates on a cut of weight zero.
    h = np.array([[2., -1.], [-1., 2.]])
    w = np.array([[0.6, 0.5], [0.5, -0.5], [3., 3.]])
    _, cycles, local, _ = observe(h, w, lr=1., steps=0)
    assert cycles.tolist() == [True, True, False]
    assert local.tolist() == [False, True, False]


def test_paper_seed_reproduction_and_optimizer_parity():
    name, h0 = next(problems(18, 17))
    initial = starts(18, 0)
    result = list(measure(name, h0, census(h0, signs(18)), initial, .04, 250))
    np.testing.assert_allclose([r["excess"] for r in result],
                               [.643636363636, .517575757576, .316363636364])
    assert [round(r["cycle_improvable"] * 15) for r in result] == [13, 15, 15]
    for _, h0 in problems(18, 17):
        h = h0 + .05 * np.eye(18)
        model = VectorQuadratic(torch.from_numpy(h), seed=0)
        opt = PreconditionedOptimizer([model.w], OptimizerConfig(
            name="signgd_unscaled", lr=.04, beta1=0.))
        for _ in range(250):
            opt.step(list(torch.autograd.grad(model(), [model.w])))
        reference = torch.sign(torch.autograd.grad(model(), [model.w])[0])
        got, *_ = observe(h, initial, .04, 250)
        np.testing.assert_array_equal(got[0], reference.numpy())
