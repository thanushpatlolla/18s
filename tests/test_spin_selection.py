import numpy as np
import pytest

from experiments.spin_selection import scan, study


def test_loss_gradient_and_teacher_hessian():
    h, grad = study.network(17)
    rng = np.random.default_rng([17, 1])
    x = rng.normal(size=(64, 5))
    teacher = rng.normal(size=(3, 6)) / np.sqrt(5)
    u = rng.normal(size=(2, 18)) * .1

    def prediction(delta):
        w = teacher + delta.reshape(3, 6)
        return np.tanh(x @ w[:, :5].T) @ w[:, 5]

    e = 1e-5 * np.eye(18)
    j = np.stack([(prediction(v) - prediction(-v)) / 2e-5 for v in e])
    factor = 18 / np.sum(j**2)
    np.testing.assert_allclose(h, factor * j @ j.T, atol=1e-8)

    def loss(v):
        return .5 * factor * np.sum((prediction(v) - prediction(0*v))**2)

    fd = [[(loss(v + d) - loss(v - d)) / 2e-5 for d in e] for v in u]
    np.testing.assert_allclose(grad(u), fd, atol=1e-8)
    np.testing.assert_allclose((grad(e) - grad(-e)) / 2e-5, h, atol=1e-8)


def test_early_stopping_and_cross_energy():
    rng = np.random.default_rng(78)
    h = next(study.matrices(25))[1] + .05 * np.eye(18)
    start = rng.normal(size=(40, 18))
    eta = .2
    s, locked = study.evolve(lambda w: w @ h, start, eta, 250)
    assert locked.all()
    w = start.copy()
    energy = np.full(len(w), np.inf)
    for _ in range(250):
        g = w @ h
        w -= eta * np.sign(g)
        new = (g * w).sum(axis=1)
        assert (new <= energy + 1e-12).all()
        energy = new
    assert (study.overlap(s, np.sign(w @ h)) == 1).all()
    last, locked = study.evolve(lambda x: x, start, eta, 0)
    assert not locked.any()
    np.testing.assert_array_equal(last, np.sign(start))
    with pytest.raises(ValueError):
        study.evolve(lambda x: x, np.zeros((1, 3)), eta, 2)


def test_phase_and_equal_perturbation_lengths():
    rng = np.random.default_rng(5)
    a, b = rng.normal(size=(2, 128, 18))
    eta = .1
    s = rng.choice([-1., 1.], 18)
    starts = study.intervention(a, b, eta, s, -s, s)
    np.testing.assert_allclose(np.rint(starts[1] / (2*eta)), np.rint(a / (2*eta)))
    delta = (starts[2] - a) / (2*eta)
    np.testing.assert_allclose(delta, np.rint(delta), atol=1e-12)
    grid = np.arange(0, 4.01, .5)
    replicas = scan.perturbations(a, rng, eta, grid).reshape(2, len(grid), *a.shape)
    norms = np.linalg.norm(replicas - a, axis=-1)
    np.testing.assert_allclose(norms[0], norms[1], atol=1e-12)
    diag = rng.uniform(.1, 3, 18)
    signs, locked = study.evolve(lambda w: w * diag, replicas[0].reshape(-1, 18), eta, 100)
    assert locked.all()
    phase = np.sign(a - 2*eta*np.rint(a/(2*eta)))
    assert (study.overlap(signs.reshape(len(grid), *a.shape)[::2], phase) == 1).all()
    warm = scan.warmup(np.diag(diag), a, eta, np.zeros(3))
    assert np.allclose((warm-a)/(2*eta), np.rint((warm-a)/(2*eta)))


def test_single_edge_rule():
    rng = np.random.default_rng(92)
    modes = rng.uniform(-5, 5, (500, 2))
    w = modes @ np.array([[1, 1], [1, -1]])
    distances = np.abs(modes - np.rint(modes))
    for ridge in (.05, .5, 2.):
        h = np.array([[1+ridge, -1], [-1, 1+ridge]])
        s, locked = study.evolve(lambda x: x @ h, w, 1., 100)
        assert locked.all()
        np.testing.assert_array_equal(s[:, 0] == s[:, 1],
                                      ridge * distances[:, 0] > (2+ridge) * distances[:, 1])


def test_exact_graph_and_flip_score():
    h = list(study.matrices(7, 10))[1][1]
    states = study.cube(10)
    assert len(np.unique(states, axis=0)) == 512
    off = h - np.diag(h.diagonal())
    fields = states * (states @ off)
    q = fields.sum(1)
    np.testing.assert_allclose(q.max(), h.trace())
    for i in range(10):
        flipped = states.copy()
        flipped[:, i] *= -1
        np.testing.assert_allclose(((flipped @ off)*flipped).sum(1) - q,
                                   -4*fields[:, i], atol=1e-12)


def test_paired_estimates_and_schedule_control():
    from experiments.spin_selection.quality import run

    rows = run(dims=(10,), n=4, seeds=3)
    for fixed, jitter, change in (rows[:3], rows[3:]):
        assert fixed["normalization"] == "exact"
        assert np.isclose(jitter["mean"] - fixed["mean"], change["mean"])
    scans = scan.run(dims=(10,), n=4, seeds=3)
    for r in scans:
        if r["amplitude"] == 0:
            assert r["mean"] == (0 if r["direction"] == "difference" else 1)
