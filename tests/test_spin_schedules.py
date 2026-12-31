import numpy as np

from experiments.spin_selection.schedules import matched, swap
from experiments.spin_selection.study import evolve, matrices, overlap


def test_order_and_moment_matches():
    arms = dict(matched.prefixes(np.random.default_rng(57)))
    for label in ("integer", "fraction"):
        q = arms[label + "_shuffled"]
        np.testing.assert_array_equal(np.sort(q), arms[label + "_ascending"])
        np.testing.assert_array_equal(np.sort(q)[::-1], arms[label + "_descending"])
        np.testing.assert_allclose([q.sum(), q @ q], [36, 60])
    for angle in (.02, .1):
        q = arms[f"angle_{angle}"]
        np.testing.assert_allclose([q.sum(), q @ q], [36, 60])
    np.testing.assert_array_equal(arms["ramp_down"][::-1], arms["ramp_up"])


def test_integer_relative_residues():
    h = next(matrices(12, 10))[1] + 2*np.eye(10)
    rng = np.random.default_rng(13)
    q = dict(matched.prefixes(rng))
    a = rng.normal(size=(32, 10))
    signs = rng.choice([-1., 1.], a.shape)
    starts = np.vstack((a, a + signs))
    integer, fraction = matched.prefix_update(
        h, starts, 1., np.array([q["integer_shuffled"], q["fraction_shuffled"]]))
    for index, w in enumerate((integer, fraction)):
        diff = (w[32:] - w[:32] - signs) / 2
        assert np.allclose(diff, np.rint(diff)) == (index == 0)


def test_swap_energy_for_subsets_and_best_response():
    h = next(matrices(712, 12))[1] + 2*np.eye(12)
    rng = np.random.default_rng(9)
    for _ in range(100):
        eta = .17
        a = rng.normal(size=12)
        s = np.sign(h @ a)
        b = a - eta*s
        t = rng.choice([-1., 1.], 12)
        ap = np.where(t == s, a, b)
        bp = np.where(t == s, b, a)
        np.testing.assert_allclose(ap @ h @ bp - a @ h @ b,
                                   -eta**2/4 * (t @ h @ t - s @ h @ s), atol=1e-12)
        assert ap @ h @ (ap - eta*np.sign(h @ ap)) <= ap @ h @ bp + 1e-12


def test_vectorized_swapping_against_direct_restarts():
    h = next(matrices(7, 10))[1] + .05*np.eye(10)
    eta = .4
    starts = np.random.default_rng(3).normal(size=(50, 10))
    initial, final, _, _, counts = swap.settle(h, starts, eta)
    baseline, locked = evolve(lambda x: x @ h, starts, eta, 500)
    assert locked.all() and (overlap(initial, baseline) == 1).all()
    assert counts.max() > 1
    for x, result, count in zip(starts, final, counts):
        w = x.copy()
        for num in range(count + 1):
            for _ in range(500):
                s = np.sign(h @ w)
                other = w - eta*s
                if np.array_equal(np.sign(h @ other), -s):
                    break
                w = other
            else:
                raise AssertionError("Unresolved cycle")
            # The batched implementation tests at the second endpoint.
            neighbors = s - 2*np.diag(s)
            gains = ((neighbors @ h) * neighbors).sum(1) - s @ h @ s
            if num == count:
                assert np.max(gains) < 1e-10
                assert overlap(s, result) == 1
            else:
                assert gains.max() > 1e-10
                i = np.argmax(gains > gains.max() - 1e-10)
                other[i] = w[i]
                w = other


def test_greedy_control_and_summary():
    rows = list(swap.run(dims=(10,), n=5, seeds=4))
    for r in rows:
        if r["metric"] in ("swap", "greedy"):
            assert r["mean"] <= 1 + 1e-10
    h = next(matrices(8, 10))[1]
    off = h - np.diag(h.diagonal())
    s = np.random.default_rng(6).choice([-1., 1.], (20, 10))
    end = swap.greedy(off, s)
    assert (end * (end @ off) >= -1e-10).all()
    assert ((end * (end @ off)).sum(1) >= (s * (s @ off)).sum(1) - 1e-10).all()


def test_budget_accounting():
    from experiments.spin_selection.schedules import budget

    off = np.array([[0., -1.], [-1., 0.]])
    start = np.ones((3, 2))
    score, cost = budget.polish(off, start, np.array([2, 5, 6]), fee=4)
    np.testing.assert_array_equal(score, [-2., -2., 2.])
    np.testing.assert_array_equal(cost, [2, 2, 6])
    # A fresh start must fund both the trajectory and a new field.
    h = off + 2*np.eye(2)
    best, count = budget.restart(h, off, start, np.array([3, 3, 3]), np.array([3, 4, 5]),
                                 1., np.random.default_rng(8), fee=1)
    np.testing.assert_array_equal(count, [0, 1, 1])
    np.testing.assert_array_equal(best, [-np.inf, -2., 2.])


def test_budget_control_matches_original_before_restarts():
    from experiments.spin_selection.schedules import budget

    h = next(matrices(12, 18))[1] + .05*np.eye(18)
    off = h - np.diag(h.diagonal())
    start = np.random.default_rng(12).normal(size=(36, 18))
    first, _, calls, _, _ = swap.settle(h, start, .4)
    reference, ref_calls = budget.cycles(h, start, .4)
    np.testing.assert_array_equal(first, reference)
    np.testing.assert_array_equal(calls, ref_calls)
    score, cost = budget.polish(off, first, np.full(36, 1000), 1)
    direct = swap.greedy(off, first)
    np.testing.assert_allclose(score, (direct * (direct @ off)).sum(1), atol=1e-10)
    assert (cost >= 18).all()
    rows = list(budget.run(dims=(10,), n=4, seeds=3))
    assert all(r["mean"] <= 1 + 1e-10 for r in rows if r["metric"] in ("swap", "greedy"))
