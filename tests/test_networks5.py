"""Five-puncture network pipeline: sampling, network shapes, loss at the exact solution."""
import numpy as np
import jax
import jax.numpy as jnp

from sftnn import general as G
from sftnn import quintic as Q
from sftnn.network import init_params, accessory_nn, accessory_nn_vec
from sftnn.indicator import init_params as ind_init, features, logit
from sftnn.sampling import cauchy5, density5, in_domain5, sample_moduli5, CENTER5, SCALE5, R5
from sftnn.strebel import FAST


def test_cauchy5_radial_law_and_density():
    """|xi_k - c| has CDF r^2 / (s^2 + r^2); density5 is normalised (radial integral)."""
    rng = np.random.default_rng(0)
    z = cauchy5(200_000, rng)
    for r in (0.5, 1.0, 3.4):
        p = r**2 / (SCALE5**2 + r**2)
        frac = np.mean(np.abs(z[:, 0] - CENTER5) <= r)
        assert abs(frac - p) < 4 * np.sqrt(p * (1 - p) / len(z))
    # one factor: p_1(c + r) = density5(c + r, c) / p_1(c) with p_1(c) = 1 / (pi s^2), and
    # int_0^oo 2 pi r p_1 dr = 1 (tail beyond r = 2000: s^2 / (s^2 + 2000^2) = 2.5e-7)
    r = np.linspace(0, 2000, 2_000_001)
    p1 = density5(np.stack([CENTER5 + r, np.full_like(r, CENTER5)], 1)) * np.pi * SCALE5**2
    assert abs(np.trapezoid(2 * np.pi * r * p1, r) - 1) < 1e-5


def test_sample_moduli5_in_domain():
    x = sample_moduli5(5000, seed=3)
    assert x.shape == (5000, 2) and in_domain5(x).all()
    assert np.abs(x - 0.5).max() <= R5


def test_accessory_nn_vec():
    p2 = init_params(jax.random.PRNGKey(1), d_in=2, d_out=2)
    xi = jnp.asarray(sample_moduli5(7, seed=4))
    assert accessory_nn_vec(p2, xi).shape == (7, 2)
    p1 = init_params(jax.random.PRNGKey(2))
    x1 = jnp.array([0.3 + 0.2j, -0.5 + 1.1j])
    np.testing.assert_allclose(accessory_nn_vec(p1, x1[:, None])[:, 0], accessory_nn(p1, x1), rtol=1e-14)


def test_indicator_features_four_inputs():
    xi = jnp.array([[0.1 + 0.2j, 0.3 + 0.4j]])
    np.testing.assert_array_equal(features(xi, 4), [[0.1, 0.2, 0.3, 0.4]])
    params = ind_init(jax.random.PRNGKey(0), d_in=4)
    assert logit(params, xi).shape == (1,)
    p2 = ind_init(jax.random.PRNGKey(0))
    assert logit(p2, jnp.array([0.5 + 0.5j, 0.2j])).shape == (2,)     # n = 4 unchanged


def test_training_loss_vanishes_at_the_solution():
    xi = np.array([0.3 + 0.8j, -0.4 + 1.1j])
    A, r = Q.solve(xi)
    assert r < 1e-13
    p = G.punctures(jnp.asarray(xi))
    assert float(G.strebel_loss(jnp.asarray(A), p, FAST)) < 1e-20
    assert float(G.strebel_loss(jnp.asarray(A) + 1e-3, p, FAST)) > 1e-9


def test_label_polish():
    """make_indicator_data5.polish: a row above the tolerance gets more Gauss-Newton steps and
    meets it; a row below is left exactly as it was."""
    import make_indicator_data5 as M
    x = Q.SEED_XI + np.array([0.04 + 0.02j, -0.03 + 0.05j])
    A_star, r = Q.solve(x)
    assert r < M.TOL
    xi = np.stack([x, x])
    A = np.stack([A_star, A_star + 1e-4 * (1 - 1j)])
    A2, res2, bad, changed = M.polish(xi, A, np.array([r, 1.0]))
    assert list(bad) == [1] and list(changed) == [1]
    assert np.array_equal(A2[0], A[0]) and res2[0] == r
    assert res2[1] < M.TOL and np.max(np.abs(A2[1] - A_star)) < 1e-10
