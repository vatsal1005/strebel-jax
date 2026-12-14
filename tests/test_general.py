"""The general-n differential: agreement with the n = 4 code, normalisation, exact Strebel
differentials at the symmetric configurations for n = 4, ..., 8, and a six-puncture surface
that passes the edge test of the paper but lies outside the vertex region."""
import numpy as np
import pytest
import jax.numpy as jnp
import mpmath as mp

from sftnn import general as G
from sftnn import strebel as S
from sftnn.ground_truth import a_star
from sftnn.radii import log_radii_jit

RNG = np.random.default_rng(7)


@pytest.mark.parametrize("seed", range(3))
def test_n4_numerator_and_lengths(seed):
    # n = 4 with A = (a_0): P equals sftnn.strebel's with a = a_0 + 1 + xi, and every complex
    # length agrees with the n = 4 routine, sign included
    rng = np.random.default_rng(seed)
    xi = complex(*rng.normal(size=2))
    a = 2 * complex(*rng.normal(size=2))
    p = G.punctures(xi)
    A = jnp.array([a - 1 - xi])
    c4 = np.asarray(S.numerator_coeffs(jnp.complex128(a), jnp.complex128(xi)))
    assert np.max(np.abs(np.asarray(G.numerator_coeffs(A, p)) - c4)) < 1e-13
    z = np.asarray(G.zeros(A, p))
    I, J, K = G.pair_table(4)
    for i, j, k in zip(I, J, K):
        lg = complex(G.complex_length(z[i], z[j], jnp.asarray(z[k]), p))
        l4 = complex(S.complex_length(z[i], z[j], z[k[0]], z[k[1]], jnp.complex128(xi)))
        assert abs(lg - l4) < 1e-13


@pytest.mark.parametrize("n", [5, 6, 7])
def test_normalisation(n):
    # phi = P/q^2 ~ -1/(z - p)^2 at every finite puncture and ~ -1/z^2 at infinity
    xi = RNG.normal(size=n - 3) + 1j * RNG.normal(size=n - 3)
    A = RNG.normal(size=n - 3) + 1j * RNG.normal(size=n - 3)
    p = G.punctures(xi)
    c = np.asarray(G.numerator_coeffs(jnp.asarray(A), p))
    assert len(c) == 2 * n - 3 and abs(c[0] + 1) < 1e-14
    qp = np.asarray(G.dq(p))
    scale = np.abs(qp) ** 2
    assert np.max(np.abs(np.polyval(c, np.asarray(p)) + qp ** 2) / scale) < 1e-12
    # and the parametrisation inverts
    A2, rem, lead = G.accessory_from_numerator(c, p)
    assert np.max(np.abs(A2 - A)) < 1e-12 and np.max(np.abs(rem)) < 1e-12


def test_n4_strebel_point():
    # the n = 4 solution is a zero of the general loss
    xi = 0.3 + 0.8j
    a, r = a_star(xi)
    assert float(G.strebel_loss(jnp.array([a - 1 - xi]), G.punctures(xi))) < 1e-27


def _logrho0_symmetric(m):
    # punctures at 0, infinity and the m-th roots of unity: under t = z^m,
    # log rho_0 = (1/m) log v + (1/m) int_0^v [sqrt(s^2 - (m^2 - 2) s + 1)/(1 + s) - 1] ds/s,
    # with -v = (-(m^2 - 2) + m sqrt(m^2 - 4))/2 the inner zero of t^2 + (m^2 - 2) t + 1
    mp.mp.dps = 30
    v = -(-(m * m - 2) + m * mp.sqrt(m * m - 4)) / 2

    def f(w):                                   # s = v (1 - w^2) removes the endpoint root
        s = v * (1 - w * w)
        return (mp.sqrt(max(s * s - (m * m - 2) * s + 1, 0)) / (1 + s) - 1) / s * 2 * v * w
    return float(mp.log(v) / m + mp.quad(f, [0, 1]) / m)


@pytest.mark.parametrize("n", [4, 5, 6, 7, 8])
def test_symmetric_points(n):
    # P = -(z^{2m} + (m^2 - 2) z^m + 1) at xi_k = e^{2 pi i k/m} is Strebel, and it is A = 0
    xi, P = G.symmetric_point(n)
    p = G.punctures(xi)
    A, rem, lead = G.accessory_from_numerator(P, p)
    assert np.max(np.abs(A)) < 1e-13 and np.max(np.abs(rem)) < 1e-13 and abs(lead + 1) < 1e-15
    A = jnp.asarray(A)
    r, w = G.weighted_residuals(A, p)
    assert np.max(np.abs(np.asarray(r))) < 1e-13
    # every well-resolved pair is real; the radii: rho_0 = rho_oo (z -> 1/z), the m finite
    # punctures on the unit circle share one radius (rotation), rho_0 has the closed form
    lr = np.asarray(G.log_radii(A, p))
    assert abs(lr[0] - _logrho0_symmetric(n - 2)) < 2e-14
    assert abs(lr[-1] - lr[0]) < 1e-14 and np.ptp(lr[1:-1]) < 1e-14


def test_radii_n4():
    xi = -0.2 + 1.5j
    a, r = a_star(xi)
    lg = np.asarray(G.log_radii(jnp.array([a - 1 - xi]), G.punctures(xi)))
    assert np.max(np.abs(lg - np.asarray(log_radii_jit(a, xi)))) < 1e-14
    # n = 4 symmetric point xi = -1: rho = (1/2, 1, 1, 1/2), mu = 16
    xi, P = G.symmetric_point(4)
    A, _, _ = G.accessory_from_numerator(P, G.punctures(xi))
    assert abs(float(G.integrand(jnp.asarray(A), G.punctures(xi))) - 16) < 1e-12


@pytest.mark.parametrize("n", [5, 6, 7, 8])
def test_symmetric_points_mu_closed_form(n):
    # With s = -t on the negative axis, int R/(s(1+s)) ds, R = sqrt(s^2 - (m^2 - 2)s + 1), is
    # elementary, and so is the analogous limit at t = 1 (where rho_1 = rho_{t=1}/m):
    #   rho_0 = rho_oo = ((m-2)/(m+2))^(1/2) (4/(m^2-4))^(1/m),
    #   rho_1 = ... = rho_{w^k} = ((m-2)/(m+2))^(1/m) 4/sqrt(m^2-4),
    # so mu = rho_0^-4 rho_1^-2m = ((m+2)/(m-2))^4 ((m^2-4)/4)^(4/m) ((m^2-4)/16)^m:
    # 5^(25/3)/2^(44/3) (n = 5), 3^9/2^8 (n = 6), 2^12 (n = 8)
    m = n - 2
    xi, P = G.symmetric_point(n)
    p = G.punctures(xi)
    A, _, _ = G.accessory_from_numerator(P, p)
    lr = np.asarray(G.log_radii(jnp.asarray(A), p))
    r0 = 0.5 * np.log((m - 2) / (m + 2)) + np.log(4 / (m * m - 4)) / m
    r1 = np.log((m - 2) / (m + 2)) / m + np.log(4 / np.sqrt(m * m - 4))
    assert abs(lr[0] - r0) < 2e-14 and abs(lr[1] - r1) < 2e-14
    mu = ((m + 2) / (m - 2)) ** 4 * ((m * m - 4) / 4) ** (4 / m) * ((m * m - 4) / 16) ** m
    assert abs(float(G.integrand(jnp.asarray(A), p)) / mu - 1) < 1e-13
    if n == 5:
        assert abs(mu - 5 ** (25 / 3) / 2 ** (44 / 3)) < 1e-12


def test_n6_edge_test_is_not_enough():
    # punctures r w^k and e^{i pi/3} w^k / r (k = 0, 1, 2), continued from the octahedron
    # (n6_family.py): the critical graph is the cube, with six edges of length a and six of
    # pi - a. The curve around the three punctures r w^k (the hexagon of short edges) has length
    # 6 (pi - a) < 2 pi, so the surface is outside V_{0,6}, although every edge is shorter than pi
    from sftnn import quintic as Q
    from sftnn.graph import faces, girth
    w = np.exp(2j * np.pi / 3)

    def moduli(r):
        u = r * w ** np.arange(3)
        v = np.exp(1j * np.pi / 3) * w ** np.arange(3) / r
        m = lambda z: (z - u[0]) / (z - v[1]) * (u[1] - v[1]) / (u[1] - u[0])
        return np.array([m(u[2]), m(v[0]), m(v[2])])

    r_oct = np.tan(np.arccos(1 / np.sqrt(3)) / 2)
    assert np.max(np.abs(np.sort_complex(np.round(moduli(r_oct), 12)) - np.sort_complex(np.array([-1, -1j, 1j])))) < 1e-12
    A, res = Q.solve(moduli(0.3), np.zeros(3, complex), moduli(r_oct), n_steps=12, iters=5)
    assert res < 1e-13
    Z, edges = Q.critical_graph(A, moduli(0.3))
    L = np.sort([e[4] for e in edges])
    fc = faces(edges)
    assert len(Z) == 8 and len(edges) == 12 and sorted(len(f) for f in fc) == [4] * 6
    assert max(abs(sum(e[4] for e in (edges[i] for i in f)) - 2 * np.pi) for f in fc) < 1e-12
    a = L[6:].mean()
    assert np.ptp(L[:6]) < 1e-12 and np.ptp(L[6:]) < 1e-12 and abs(L[:6].mean() - (np.pi - a)) < 1e-12
    assert 2 * np.pi / 3 < a < np.pi                       # every edge < pi: the edge test accepts
    g = girth(8, [(m, e, l) for m, _, e, _, l in edges])
    assert abs(g - 6 * (np.pi - a)) < 1e-12 and g < 2 * np.pi - 0.5
    assert Q.theta(A, moduli(0.3))[0] == 0
