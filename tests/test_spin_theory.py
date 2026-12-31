import numpy as np
import pytest

from experiments.spin_selection.study import cube, evolve, matrices, overlap
from experiments.spin_selection.theory.response import parity_data, reduced, sample


def test_block_response_on_uniform_starts():
    j = next(matrices(43, 16))[1]
    np.fill_diagonal(j, 0.)
    lam = 3.01 * np.abs(j).sum(1).max()
    x = np.random.default_rng(23).uniform(-1, 1, (3000, len(j)))
    direct, locked = evolve(lambda w: lam * w + w @ j, x, 1., 100)
    assert locked.all()
    assert (overlap(direct, reduced(x, j, lam)) == 1).all()
    with pytest.raises(ValueError):
        reduced(x + 2, j, lam)


def test_equation_is_equivalent_to_endpoint_reversal():
    j = next(matrices(35, 8))[1]
    np.fill_diagonal(j, 0.)
    lam = 3.01 * np.abs(j).sum(1).max()
    signs = np.vstack([cube(len(j)), -cube(len(j))])
    for x in np.random.default_rng(36).uniform(-7, 7, (20, len(j))):
        tau, field = parity_data(x, j, lam)
        z = x - np.rint(x)
        cross = j * (tau[:, None] != tau[None, :])
        fixed = (np.sign(field + signs @ cross) == signs).all(1)
        even = z + signs * (tau < 0)
        odd = even - signs
        forward = (np.sign(lam * even + even @ j) == signs).all(1)
        backward = (np.sign(lam * odd + odd @ j) == -signs).all(1)
        assert fixed.any()
        np.testing.assert_array_equal(fixed, forward & backward)


def test_bistable_pair_can_select_both_cuts():
    # Only vertices 0 and 1 interact. Their parity blocks are opposite.
    x = np.array([[.04, -.975, .3, .33]])
    y = x - np.sign(x)
    j = np.zeros((4, 4))
    for coupling, expected in ((1., 0.), (-1., 1.)):
        j[0, 1] = j[1, 0] = coupling
        full, locked = evolve(lambda w: 8 * w + w @ j, np.vstack([x, y]), 1., 50)
        assert locked.all()
        assert overlap(full[0], full[1]) == expected


def test_theory_data_pipeline():
    result = np.array(list(sample(123, 8, 20, [16., 32.])))
    assert result.shape == (2, 7)
    assert np.isfinite(result).all()
    assert (result[:, 4] == 1.).all()
