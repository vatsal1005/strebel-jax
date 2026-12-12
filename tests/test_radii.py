"""Mapping radii: published values, closed forms, symmetries, and an independent mpmath check."""
import numpy as np
import pytest
import jax.numpy as jnp
import mpmath as mp

from sftnn.ground_truth import a_star
from sftnn.radii import log_radii_jit, log_radius_with_zero, _resolution
from sftnn.strebel import zeros


def rho(xi):
    a, r = a_star(xi)
    assert r < 1e-13
    return np.exp(np.array(log_radii_jit(a, xi)))


def test_moeller_values():
    # Moeller, hep-th/0408067: at xi = -0.2 + 1.5i, (rho_0, rho_1, rho_xi, rho_oo) =
    # (0.69819, 0.88628, 1.34118, 0.46138), quoted to five decimals.
    assert np.max(np.abs(rho(-0.2 + 1.5j) - [0.69819, 0.88628, 1.34118, 0.46138])) < 5e-6


def test_closed_forms():
    # xi = -1 (a = 0): phi = -(z^2 + 1)^2 / (z (z^2 - 1))^2 integrates in elementary terms,
    # sqrt(phi) = i/z - i/(z - 1) - i/(z + 1), giving rho = (1/2, 1, 1, 1/2).
    assert np.allclose(np.exp(np.array(log_radii_jit(0j, -1 + 0j))), [0.5, 1, 1, 0.5], atol=1e-14)
    # tetrahedral point: all four radii equal sqrt(3) / 2^(4/3). For rho_oo by hand: in the frame
    # {oo, 1, w, w^2} (w = e^{2 pi i/3}) the Z_3 symmetry and the normalisation fix
    # phi = -z (z^3 + 8) / (z^3 - 1)^2; through the zero z = -2 the limit is
    # log rho_oo = -log 2 + (1/3) int_0^1 (sqrt(1 - t)/(1 + t/8) - 1) dt/t = -(4/3) log 2,
    # and the affine map z -> (z - 1)/(w - 1) to {0, 1, e^{i pi/3}, oo} multiplies rho_oo by |w - 1| = sqrt(3).
    r = np.exp(np.array(log_radii_jit(2 + 2j / np.sqrt(3), np.exp(1j * np.pi / 3))))
    assert np.max(np.abs(r - np.sqrt(3) * 2 ** (-4 / 3))) < 1e-14


@pytest.mark.parametrize("xi", [0.3 + 0.8j, 1.4 + 0.5j, -0.6 + 0.2j, -0.2 + 1.5j])
def test_symmetries(xi):
    # z -> 1 - z: rho_0 <-> rho_1, rho_xi and rho_oo fixed (|d(1-z)/dz| = 1; at infinity
    # u -> u/(u - 1) has |derivative| 1 at u = 0).
    # z -> 1/z: rho_0 <-> rho_oo, rho_1 fixed, rho_xi(xi) = |xi|^2 rho_xi(1/xi).
    # Each modulus is reached by its own continuation path, so these test the solver too.
    r = rho(xi)
    r1 = rho(1 - xi)
    ri = rho(1 / xi)
    rc = rho(np.conj(xi))
    assert np.allclose(r1, [r[1], r[0], r[2], r[3]], rtol=1e-12)
    assert np.allclose(ri, [r[3], r[1], r[2] / abs(xi) ** 2, r[0]], rtol=1e-12)
    assert np.allclose(rc, r, rtol=1e-12)


@pytest.mark.parametrize("xi", [1.7 + 1.9j, 0.3 + 0.8j, -0.9 + 0.1j])
def test_independent_of_zero(xi):
    # Im of the integral does not depend on which zero it runs to (all periods are real at the
    # Strebel point). Check every zero whose path the quadrature resolves (a path that grazes
    # another zero or puncture is not resolved, and log_radii never picks it).
    a, _ = a_star(xi)
    z = zeros(jnp.complex128(a), jnp.complex128(xi))
    P = [0j, 1 + 0j, xi]
    for k in range(3):
        others = jnp.array([P[j] for j in range(3) if j != k])
        vals = []
        for c in range(4):
            rest = jnp.concatenate([jnp.array([z[m] for m in range(4) if m != c]), others])
            if float(_resolution(P[k], z[c], rest)) > 0.3:
                vals.append(float(log_radius_with_zero(k, a, xi, c)))
        assert len(vals) >= 2 and np.ptp(vals) < 1e-13


def _mp_log_rho(p, others, zs, c, eps):
    """Direct definition: Im int_{p+eps}^{z_c} sqrt(phi) + log eps, no pole subtraction."""
    zc = zs[c]
    qp = lambda z: mp.fprod([z - o for o in others])
    sqrtP = lambda z: 1j * qp(p) * mp.fprod([mp.sqrt((z - zm) / (p - zm)) for zm in zs])
    d = zc - p
    f = lambda s: sqrtP(p + d * s) / (qp(p + d * s) * s)
    s0 = eps / abs(d)
    return mp.im(mp.quad(f, [s0, s0 * 1e10, 1e-10, 1e-5, 0.1, 0.5, 0.9, 1])) + mp.log(eps)


def test_mpmath_direct_limit():
    # 30-digit evaluation of the defining limit (eq. 2.23 of arXiv:2211.09129) with
    # eps = 1e-30, by tanh-sinh quadrature, independent of the subtraction and the Gauss rule.
    xi = 0.961 - 1.513j
    a, _ = a_star(xi)
    with mp.workdps(30):
        xm, am = mp.mpc(xi), mp.mpc(a)
        zs = mp.polyroots([-xm**2, am * xm, 2 * xm - (1 + xm) * am, am, -1], maxsteps=200, extraprec=200, asc=True)
        P = [mp.mpc(0), mp.mpc(1), xm]
        ref = []
        for k in range(3):
            vals = [float(_mp_log_rho(P[k], [P[j] for j in range(3) if j != k], zs, c, mp.mpf("1e-30")))
                    for c in range(4)]
            ref.append(np.median(vals))
        vals = [float(_mp_log_rho(mp.mpc(0), [mp.mpc(1), 1 / xm], [1 / z for z in zs], c, mp.mpf("1e-30")))
                for c in range(4)]
        ref.append(np.median(vals))
    assert np.max(np.abs(np.array(log_radii_jit(a, xi)) - ref)) < 1e-13
