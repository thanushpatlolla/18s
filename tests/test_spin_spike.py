import numpy as np

from experiments.spin_selection.theory.spike import continuum, even_sign


def test_even_orientation_and_dense_equivalence():
    rng = np.random.default_rng(27)
    for lam in (.05, .5, 1., 2.):
        x = rng.uniform(-2, 2, (100, 32))
        u = rng.normal(size=32)
        u /= np.sqrt(np.mean(u**2))
        h = lam * np.eye(32) + np.outer(u, u) / 32
        sign = even_sign(x, u, lam)
        for _ in range(200):
            x -= np.sign(x @ h)
        np.testing.assert_array_equal(sign, np.sign(x @ h))
        np.testing.assert_array_equal(-sign, np.sign((x - sign) @ h))


def test_continuum_scalar_equation():
    # Independent integration of the Gaussian stationary response.
    u = np.linspace(-9, 9, 20001)
    p = np.exp(-u**2 / 2)
    p /= p.sum()
    for lam in (.05, .5, .9):
        spike, phase = continuum("gaussian", lam)
        h = spike * np.sqrt(2 / np.pi) / lam
        response = np.clip(h*u, -1., 1.)
        np.testing.assert_allclose(p @ (response*u), lam*h, atol=2e-6)
        np.testing.assert_allclose(1 - p @ np.abs(response), phase, atol=2e-6)
