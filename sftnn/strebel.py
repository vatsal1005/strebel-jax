"""Strebel condition for the four-punctured sphere, evaluated to machine precision.

Punctures at {0, 1, xi, oo}. The quadratic differential (Erbin et al., eq. 2.10) is

    phi(z) = P(z) / q(z)^2,   q(z) = z (z - 1)(z - xi),
    P(z)   = -z^4 + a z^3 + (2 xi - (1 + xi) a) z^2 + a xi z - xi^2,

normalised so that phi ~ -1/(z - p)^2 at every puncture p (residue of sqrt(phi) = +-i).
phi is Strebel iff every complex length l_ij = int_{z_i}^{z_j} sqrt(phi) dz between its
zeros is real, so L(a; xi) = mean_{i<j} (Im l_ij)^2 vanishes exactly at a = a*(xi).

Quadrature (see README, "Numerics"): on the straight path z(t) = m + h t, t in [-1, 1],
with m = (z_i + z_j)/2 and h = (z_j - z_i)/2,

    P(z(t)) = h^2 (1 - t^2) (z - z_k)(z - z_l),

so  l_ij = h^2 int_{-1}^{1} sqrt(1 - t^2) g(t) dt,   g = sqrt(z - z_k) sqrt(z - z_l) / q(z).

The endpoint branch points are absorbed into the weight sqrt(1 - t^2) and g is analytic on
[-1, 1] apart from simple poles of 1/q. Those are subtracted with their exact residues and
added back in closed form,

    int_{-1}^{1} sqrt(1 - t^2) / (t - tau) dt = -pi (tau - sqrt(tau - 1) sqrt(tau + 1)),

which handles paths that run through a puncture (principal value; the ambiguity is
+-2 pi i Res = real, so Im l is unaffected). The remainder is integrated with composite
Gauss-Legendre in th = arccos t, on panels graded toward both endpoints (graded_rule), and
pairs whose segment passes through an unresolved third zero are down-weighted (pair_weights).
"""
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp


def numerator_coeffs(a, xi):
    """Coefficients of P(z), highest degree first."""
    return jnp.stack([-jnp.ones_like(a), a, 2 * xi - (1 + xi) * a, a * xi, -xi**2])


def zeros(a, xi):
    """The four zeros of P (= of phi), as eigenvalues of the companion matrix.

    jnp.linalg.eigvals is differentiable for simple eigenvalues, so gradients flow
    from the zeros back to a (and to the network that produced a).
    """
    c = numerator_coeffs(a, xi)
    first_row = -c[1:] / c[0]
    C = jnp.zeros((4, 4), dtype=c.dtype).at[0, :].set(first_row)
    C = C.at[jnp.arange(1, 4), jnp.arange(0, 3)].set(1.0)
    return jnp.linalg.eigvals(C)


class Rule(NamedTuple):
    t: np.ndarray      # nodes
    tp: np.ndarray     # 1 + t
    tm: np.ndarray     # 1 - t
    w: np.ndarray      # weights, including sin^2
    levels: int
    n_mid: int


def graded_rule(levels=18, n_gl=16, n_mid=4):
    """Quadrature for int_{-1}^{1} sqrt(1 - t^2) f(t) dt = int_0^pi sin^2(th) f(cos th) dth.

    Composite Gauss-Legendre in th on panels graded geometrically (ratio 2) toward both
    endpoints th = 0, pi, plus n_mid uniform panels in between. Returns (t, 1 + t, 1 - t, w),
    with 1 +- t computed as 2 cos^2(th/2), 2 sin^2(th/2) so that they keep full relative
    precision at the endpoints.
    """
    edge = (np.pi / 4) * 0.5 ** np.arange(levels + 1)[::-1]           # pi/4 * 2^-levels ... pi/4
    mid = np.linspace(np.pi / 4, 3 * np.pi / 4, n_mid + 1)
    br = np.unique(np.concatenate([[0.0], edge, mid, np.pi - edge, [np.pi]]))
    x, v = np.polynomial.legendre.leggauss(n_gl)
    a, b = br[:-1, None], br[1:, None]
    th = ((a + b) / 2 + (b - a) / 2 * x).ravel()
    wt = ((b - a) / 2 * v).ravel()
    return Rule(np.cos(th), 2 * np.cos(th / 2) ** 2, 2 * np.sin(th / 2) ** 2, wt * np.sin(th) ** 2, levels, n_mid)


FULL = graded_rule(18, 16, 4)   # 672 nodes: ground truth, evaluation, tests
FAST = graded_rule(10, 8, 2)    # 192 nodes: training


def _sqrt_along(c, h):
    """Branch of t -> sqrt(c + h t) that is analytic along t in [-1, 1].

    The segment c + h[-1, 1] misses 0, so all its points lie in the open half plane
    Re(w / u) > 0 with u the bisector of its endpoint directions; the principal root of
    w/u is analytic there. The returned function takes w = c + h t itself.
    """
    e1, e2 = c - h, c + h
    u = e1 / jnp.abs(e1) + e2 / jnp.abs(e2)
    u = u / jnp.abs(u)
    su = jnp.sqrt(u)
    return lambda w: su * jnp.sqrt(w / u)


def complex_length(zi, zj, zk, zl, xi, rule=FULL):
    """l_ij = int_{z_i}^{z_j} sqrt(phi) dz along the straight segment (defined up to sign)."""
    t, tp, tm, w = rule.t, rule.tp, rule.tm, rule.w
    m, h = (zi + zj) / 2, (zj - zi) / 2
    left = t < 0
    sk, sl = _sqrt_along(m - zk, h), _sqrt_along(m - zl, h)

    def d(p):
        """z(t) - p at the nodes, measured from the nearer endpoint (no cancellation)."""
        return jnp.where(left, (zi - p) + h * tp, (zj - p) - h * tm)

    q = d(0.0) * d(1.0) * d(xi)
    g = sk(d(zk)) * sl(d(zl)) / q

    def dq(z):
        return 3 * z**2 - 2 * (1 + xi) * z + xi

    punct = jnp.stack([jnp.zeros_like(xi), jnp.ones_like(xi), xi])
    tau = (punct - m) / h                                    # poles of g in the t-plane
    R = sk(punct - zk) * sl(punct - zl) / (dq(punct) * h)    # residues of g there
    sub = jnp.sum(R[:, None] * h / jnp.stack([d(0.0), d(1.0), d(xi)]), axis=0)   # sum_p R_p / (t - tau_p)
    smooth = jnp.sum(w * (g - sub))
    J = -jnp.pi * (tau - jnp.sqrt(tau - 1) * jnp.sqrt(tau + 1))
    return h**2 * (smooth + jnp.sum(R * J))


PAIRS = [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2), (1, 2, 0, 3), (1, 3, 0, 2), (2, 3, 0, 1)]
X0, X1 = 0.5, 1.0     # pair-weight ramp in panel resolution, see pair_weights


def all_lengths(a, xi, rule=FULL):
    """The six complex lengths l_ij, i < j."""
    z = zeros(a, xi)
    return jnp.stack([complex_length(z[i], z[j], z[k], z[l], xi, rule) for i, j, k, l in PAIRS])


def _panel_width(th, rule):
    """Width of the panel of `rule` containing the real angle th (to within a factor 2)."""
    e = jnp.minimum(th, np.pi - th)
    return jnp.where(e < np.pi / 4, jnp.maximum(e, np.pi / 4 * 0.5 ** rule.levels), np.pi / (2 * rule.n_mid))


def resolution(t0, rule=FULL):
    """x = |Im th0| / (width of the panel at Re th0), th0 = arccos(t0).

    An n-point Gauss panel resolves a branch point at relative distance x to
    ~(2x + sqrt(4x^2 + 1))^(-2n): 8e-7 (n = 8) and 6e-13 (n = 16) at x = 0.5;
    1e-10 (n = 8) and 1e-20 (n = 16) at x = 1.
    """
    th = -1j * jnp.log(t0 + 1j * jnp.sqrt(1 - t0) * jnp.sqrt(1 + t0))
    return jnp.abs(th.imag) / _panel_width(jnp.clip(th.real, 0.0, np.pi), rule)


def pair_weights(z, rule=FULL, x0=X0, x1=X1):
    """Weight w_ij in [0, 1]: 0 if a third zero is unresolved by the quadrature on
    [z_i, z_j] (resolution < x0), 1 if both are well resolved (> x1), C^1 smoothstep between.

    Only zeros near the interior of the segment can be unresolved (graded panels resolve
    zeros near the endpoints). For such z_k, continuation through z_k gives
    l_ij in {+-l_ik +- l_kj} with both sub-pairs strictly shorter, so by induction on length
    the retained pairs always connect all four zeros, and their reality implies that of all
    six lengths: no information is lost.
    """
    ws = []
    for i, j, k, l in PAIRS:
        m, h = (z[i] + z[j]) / 2, (z[j] - z[i]) / 2
        x = jnp.minimum(resolution((z[k] - m) / h, rule), resolution((z[l] - m) / h, rule))
        u = jnp.clip((x - x0) / (x1 - x0), 0.0, 1.0)
        ws.append(u * u * (3 - 2 * u))
    return jnp.stack(ws)


def weighted_residuals(a, xi, rule=FULL):
    """w_ij Im l_ij, and the weights."""
    z = zeros(a, xi)
    w = pair_weights(z, rule)
    l = jnp.stack([complex_length(z[i], z[j], z[k], z[l_], xi, rule) for i, j, k, l_ in PAIRS])
    return w * jnp.imag(l), w


def strebel_loss(a, xi, rule=FULL):
    """Weighted Strebel loss  L = sum_ij w_ij^2 (Im l_ij)^2 / sum_ij w_ij^2.

    With all w_ij = 1 this is eq. (2.9) of arXiv:2211.09129 (mean over the six pairs).
    """
    r, w = weighted_residuals(a, xi, rule)
    return jnp.sum(r**2) / jnp.sum(w**2)


def strebel_loss_unweighted(a, xi, rule=FULL):
    """Eq. (2.9) as written: mean over all six pairs of (Im l_ij)^2."""
    return jnp.mean(jnp.imag(all_lengths(a, xi, rule)) ** 2)
