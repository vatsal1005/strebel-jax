"""Checks of the Strebel loss: analytic checkpoints, an independent mpmath quadrature, gradients."""
import mpmath as mp
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from sftnn import strebel

c = jnp.complex128


def test_exact_point_all_lengths_real_and_equal():
    # Tetrahedral point: the critical graph is K4 with the rotation group transitive on its six
    # edges; four ring domains of circumference 2 pi give 6 l = 4 pi, so |l| = 2 pi / 3.
    l = np.asarray(strebel.all_lengths(c(2 + 2j / np.sqrt(3)), c(np.exp(1j * np.pi / 3))))
    assert np.max(np.abs(l.imag)) < 1e-13
    np.testing.assert_allclose(np.abs(l.real), 2 * np.pi / 3, rtol=0, atol=1e-12)


@pytest.mark.parametrize("xi", [0.2, 0.5, 0.7, 0.93])
def test_real_segment_a_equals_4xi(xi):
    # a = 4 xi on 0 < xi < 1 (eq. 2.16). phi has two double zeros there; the companion
    # eigenvalues split them by ~1e-8 (sqrt of machine eps); the graded rule resolves that.
    l = np.asarray(strebel.all_lengths(c(4 * xi), c(xi)))
    assert np.max(np.abs(l.imag)) < 1e-10


@pytest.mark.parametrize("xi,a", [(-0.5, 0.0), (-1.3, 0.0), (1.7, 4.0), (2.4, 4.0)])
def test_real_axis_outside(xi, a):
    l = np.asarray(strebel.all_lengths(c(a), c(xi)))
    assert np.max(np.abs(l.imag)) < 1e-10


def test_loss_is_positive_off_solution():
    xi, a = c(np.exp(1j * np.pi / 3)), 2 + 2j / np.sqrt(3)
    assert float(strebel.strebel_loss(c(a), xi)) < 1e-28
    for da in [1e-3, 1e-3j, -1e-2, 0.1 + 0.1j]:
        assert float(strebel.strebel_loss(c(a + da), xi)) > 1e-10


def _mp_length(zi, zj, a, xi, pieces=40):
    """Independent reference: tanh-sinh quadrature of sqrt(phi) on the straight segment, with
    the branch continued piece by piece (no factorisation, no pole subtraction)."""
    mp.mp.dps = 30
    zi, zj, a, xi = map(mp.mpc, (zi, zj, a, xi))
    P = lambda z: -z**4 + a*z**3 + (2*xi - (1+xi)*a)*z**2 + a*xi*z - xi**2
    phi = lambda z: P(z) / (z**2 * (z-1)**2 * (z-xi)**2)
    m, h = (zi + zj) / 2, (zj - zi) / 2
    total, prev, sign = mp.mpc(0), None, 1
    edges = np.linspace(-1, 1, pieces + 1)
    for t0, t1 in zip(edges[:-1], edges[1:]):
        tm = (t0 + t1) / 2
        pm = phi(m + h * tm)
        root = lambda t: mp.sqrt(pm) * mp.sqrt(phi(m + h * t) / pm)
        if prev is not None and abs(sign * root(t0) - prev) > abs(-sign * root(t0) - prev):
            sign = -sign
        total += sign * h * mp.quad(root, [t0, t1])
        prev = sign * root(t1)
    return complex(total)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_against_mpmath(seed):
    rng = np.random.default_rng(seed)
    xi = complex(rng.uniform(-1, 2), rng.uniform(0.3, 1.5))
    a = complex(rng.uniform(0, 4), rng.uniform(-1, 1.5))
    z = np.asarray(strebel.zeros(c(a), c(xi)))
    l = np.asarray(strebel.all_lengths(c(a), c(xi)))
    checked = 0
    for n, (i, j, k, q) in enumerate(strebel.PAIRS):
        far = [abs(p - (z[i] + z[j]) / 2) for p in (0, 1, xi, z[k], z[q])]
        seg = lambda p: abs(z[i] + np.clip(np.real((p - z[i]) * np.conj(z[j] - z[i])) / abs(z[j] - z[i])**2, 0, 1)
                            * (z[j] - z[i]) - p)
        if min(seg(p) for p in (0, 1, xi, z[k], z[q])) < 0.15:
            continue
        ref = _mp_length(z[i], z[j], a, xi)
        assert min(abs(l[n] - ref), abs(l[n] + ref)) < 1e-12 * max(1, abs(ref))
        checked += 1
    assert checked >= 2


def test_autodiff_matches_finite_differences():
    xi = c(0.3 + 0.8j)
    f = lambda x: strebel.strebel_loss(x[0] + 1j * x[1], xi)
    x0 = jnp.array([1.4, 1.0])
    g = np.asarray(jax.grad(f)(x0))
    eps = 1e-6
    fd = np.array([(f(x0 + eps * e) - f(x0 - eps * e)) / (2 * eps) for e in np.eye(2)])
    np.testing.assert_allclose(g, fd, rtol=1e-6)


def test_merging_zeros_no_false_solution():
    # At xi = 0.5 + 0.005i the zeros come in two nearly merged pairs. a = 2 + 0.020127i makes
    # the two short pairs real but not the four cross pairs; an earlier pair-dropping rule
    # (Bernstein-ellipse distance) discarded all four and accepted this point as Strebel.
    xi, bad = c(0.5 + 0.005j), c(2 + 0.02012689154859333j)
    for rule in (strebel.FULL, strebel.FAST):
        assert float(strebel.strebel_loss(bad, xi, rule)) > 1e-6


def test_retained_pairs_connect_all_zeros():
    # Pairs with w > 0 must connect the four zeros (otherwise L_w could vanish off-solution).
    rng = np.random.default_rng(0)
    for _ in range(400):
        xi = complex(rng.uniform(-1.5, 2.5), rng.uniform(-2, 2))
        a = complex(rng.uniform(-1, 5), rng.uniform(-2, 2))
        z = strebel.zeros(c(a), c(xi))
        for rule in (strebel.FULL, strebel.FAST):
            w = np.asarray(strebel.pair_weights(z, rule))
            parent = list(range(4))
            def find(u):
                while parent[u] != u:
                    u = parent[u]
                return u
            for (i, j, _, _), wij in zip(strebel.PAIRS, w):
                if wij > 0:
                    parent[find(i)] = find(j)
            assert len({find(u) for u in range(4)}) == 1, (xi, a, w)
