"""Strebel differentials on the n-punctured sphere (genus 0) for any n >= 4.

Punctures at p = (0, 1, xi_1, ..., xi_{n-3}) and at infinity, q(z) = prod_j (z - p_j). The
quadratic differential phi = P(z)/q(z)^2 with phi ~ -1/(z - p)^2 at every puncture (residues
of sqrt(phi) are +-i: ring domains of circumference 2 pi) is

    P(z) = q(z) (A(z) - z^{n-3}) + L(z),     L(z) = -sum_j q'(p_j) q(z)/(z - p_j),

with A(z) = a_0 + a_1 z + ... + a_{n-4} z^{n-4}: n - 3 complex accessory parameters.
Indeed deg P = 2n - 4 with leading coefficient -1 (phi ~ -1/z^2 at infinity), and
L(p_j) = -q'(p_j)^2 = P(p_j), so phi ~ -1/(z - p_j)^2 at each finite puncture; L is the
Lagrange interpolant of these values, and any P with both properties has this form.
For n = 4 this is sftnn.strebel's P with a = a_0 + 1 + xi.

phi is Strebel iff every period of sqrt(phi) is real, i.e. iff every complex length
l_ij = int_{z_i}^{z_j} sqrt(phi) dz between its 2n - 4 zeros is real: 2(n - 3) independent
real conditions for the 2(n - 3) real unknowns. The lengths are computed exactly as in
sftnn.strebel (README, section 3): on the segment z = m + h t,

    P(z(t)) = h^2 (1 - t^2) prod_{k != i, j} (z - z_k),

the endpoint branch points go into the weight sqrt(1 - t^2), the other square roots are
continued by the bisector trick, the poles of 1/q are subtracted and added back in closed
form, and the graded Gauss rule integrates the rest. Pairs whose segment runs through an
unresolved third zero are down-weighted as before; the induction-on-length argument for
connectivity holds for any number of zeros.
"""
from itertools import combinations

import numpy as np
import jax
import jax.numpy as jnp

from .strebel import FULL, FAST, resolution, X0, X1


# --- the differential ---------------------------------------------------------------------

def _poly_from_roots(r):
    """Coefficients (highest degree first) of prod_k (z - r_k)."""
    c = jnp.ones(1, dtype=jnp.complex128)
    for k in range(r.shape[0]):
        c = jnp.convolve(c, jnp.stack([jnp.ones((), jnp.complex128), -r[k]]))
    return c


def punctures(xi):
    """Finite punctures (0, 1, xi_1, ..., xi_{n-3}) from the moduli xi = (xi_1, ..., xi_{n-3})."""
    xi = jnp.atleast_1d(jnp.asarray(xi, dtype=jnp.complex128))
    return jnp.concatenate([jnp.array([0.0, 1.0], dtype=jnp.complex128), xi])


def dq(p):
    """q'(p_j) = prod_{k != j} (p_j - p_k)."""
    d = p[:, None] - p[None, :]
    return jnp.prod(jnp.where(jnp.eye(p.shape[0], dtype=bool), 1.0, d), axis=1)


def numerator_coeffs(A, p):
    """Coefficients of P (highest degree first, length 2n - 3) for accessory parameters
    A = (a_0, ..., a_{n-4}) and finite punctures p."""
    nf = p.shape[0]                                  # n - 1
    q = _poly_from_roots(p)                          # degree n - 1
    Am = jnp.concatenate([-jnp.ones(1, jnp.complex128), jnp.asarray(A, jnp.complex128)[::-1]])
    L = jnp.zeros(nf, dtype=jnp.complex128)          # degree n - 2
    qp = dq(p)
    for j in range(nf):
        qj = _poly_from_roots(jnp.concatenate([p[:j], p[j + 1:]]))
        L = L - qp[j] * qj
    P = jnp.convolve(q, Am)                          # degree 2n - 4
    return P.at[-nf:].add(L)


def zeros(A, p):
    """The 2n - 4 zeros of P, as eigenvalues of the companion matrix (differentiable for
    simple zeros)."""
    c = numerator_coeffs(A, p)
    D = c.shape[0] - 1
    C = jnp.zeros((D, D), dtype=jnp.complex128).at[0, :].set(-c[1:] / c[0])
    C = C.at[jnp.arange(1, D), jnp.arange(0, D - 1)].set(1.0)
    return jnp.linalg.eigvals(C)


def accessory_from_numerator(P, p):
    """Inverse of numerator_coeffs: A from the coefficients of a correctly normalised P, and
    the remainder of (P - L) / q, which must vanish."""
    nf = p.shape[0]
    q = np.asarray(_poly_from_roots(p))
    L = np.zeros(nf, dtype=complex)
    qp = np.asarray(dq(p))
    for j in range(nf):
        L -= qp[j] * np.asarray(_poly_from_roots(jnp.concatenate([p[:j], p[j + 1:]])))
    PL = np.array(P, dtype=complex)
    PL[-nf:] -= L
    quot, rem = np.polydiv(PL, q)
    return quot[1:][::-1], rem, quot[0]              # A (low to high), remainder, lead (= -1)


# --- complex lengths ---------------------------------------------------------------------

def pair_table(D):
    """All pairs (i, j), i < j, of D zeros, with the indices of the other D - 2 zeros."""
    P = list(combinations(range(D), 2))
    I = np.array([i for i, _ in P])
    J = np.array([j for _, j in P])
    K = np.array([[k for k in range(D) if k not in (i, j)] for i, j in P])
    return I, J, K


def complex_length(zi, zj, zo, p, rule=FULL):
    """l_ij = int_{z_i}^{z_j} sqrt(phi) dz on the straight segment (up to sign); zo are the
    other zeros, p the finite punctures."""
    return complex_length_tracked(zi, zj, zo, p, None, rule)[0]


def complex_length_tracked(zi, zj, zo, p, su_ref=None, rule=FULL):
    """complex_length, with the overall sign followed by continuity.

    The branch of sqrt(z - z_k) along the segment is sqrt(u_k) sqrt((z - z_k)/u_k), u_k the
    bisector direction (below). The second factor is continuous in the parameters as long as
    z_k stays off the segment; the principal sqrt(u_k) flips sign when u_k crosses the negative
    axis, and with it the sign of l. Given the roots su_ref used at a nearby parameter, the root
    of u_k closest to su_ref is taken instead, so l is continuous. Returns (l, roots used).
    """
    t, tp, tm, w = rule.t, rule.tp, rule.tm, rule.w
    m, h = (zi + zj) / 2, (zj - zi) / 2
    left = t < 0

    def d(s):
        """z(t) - s at the nodes for each s (shape (len(s), N)), from the nearer endpoint."""
        s = s[:, None]
        return jnp.where(left, (zi - s) + h * tp, (zj - s) - h * tm)

    # branch of sqrt(z - z_k) analytic along the segment: sqrt(u) sqrt((z - z_k)/u) with u the
    # unit bisector of the endpoint directions (the segment lies in Re((z - z_k)/u) > 0)
    e1, e2 = zi - zo, zj - zo
    u = e1 / jnp.abs(e1) + e2 / jnp.abs(e2)
    u = u / jnp.abs(u)
    su0 = jnp.sqrt(u)
    if su_ref is not None:
        su0 = jnp.where(jnp.real(su0 * jnp.conj(su_ref)) < 0, -su0, su0)
    u, su = u[:, None], su0[:, None]
    sq = lambda W: su * jnp.sqrt(W / u)                # W shape (len(zo), ...)

    dz = d(zo)                                         # (D - 2, N)
    dp = d(p)                                          # (n - 1, N)
    g = jnp.prod(sq(dz), axis=0) / jnp.prod(dp, axis=0)
    # residues of g at the poles t = tau_j = (p_j - m)/h
    W = p[None, :] - zo[:, None]                       # (D - 2, n - 1)
    R = jnp.prod(su * jnp.sqrt(W / u), axis=0) / (dq(p) * h)
    sub = jnp.sum(R[:, None] * h / dp, axis=0)        # sum_j R_j / (t - tau_j)
    smooth = jnp.sum(w * (g - sub))
    tau = (p - m) / h
    Jt = -jnp.pi * (tau - jnp.sqrt(tau - 1) * jnp.sqrt(tau + 1))
    return h**2 * (smooth + jnp.sum(R * Jt)), su0


def lengths_of_zeros(z, p, rule=FULL):
    """All C(2n-4, 2) complex lengths between the zeros z, in the order of pair_table."""
    I, J, K = pair_table(z.shape[0])
    return jax.vmap(lambda i, j, k: complex_length(z[i], z[j], z[k], p, rule))(I, J, K)


def all_lengths(A, p, rule=FULL):
    """All C(2n-4, 2) complex lengths, in the order of pair_table."""
    return lengths_of_zeros(zeros(A, p), p, rule)


def segment_weight(zi, zj, zo, rule=FULL, x0=X0, x1=X1):
    """C^1 weight in [0, 1] of the segment z_i z_j: 0 if one of the other zeros zo is
    unresolved by the rule on it (sftnn.strebel.pair_weights)."""
    m, h = (zi + zj) / 2, (zj - zi) / 2
    x = jnp.min(jax.vmap(lambda zk: resolution((zk - m) / h, rule))(zo))
    u = jnp.clip((x - x0) / (x1 - x0), 0.0, 1.0)
    return u * u * (3 - 2 * u)


def pair_weights(z, rule=FULL, x0=X0, x1=X1):
    """C^1 weight in [0, 1] per pair: 0 if another zero is unresolved on its segment."""
    I, J, K = pair_table(z.shape[0])
    return jax.vmap(lambda i, j, k: segment_weight(z[i], z[j], z[k], rule, x0, x1))(I, J, K)


def weighted_residuals_of_zeros(z, p, rule=FULL):
    """w_ij Im l_ij for all pairs of the zeros z, and the weights."""
    return pair_weights(z, rule) * jnp.imag(lengths_of_zeros(z, p, rule)), pair_weights(z, rule)


def weighted_residuals(A, p, rule=FULL):
    """w_ij Im l_ij for all pairs, and the weights."""
    return weighted_residuals_of_zeros(zeros(A, p), p, rule)


def strebel_loss(A, p, rule=FULL):
    """Weighted Strebel loss sum w^2 (Im l)^2 / sum w^2 (mean of (Im l)^2 when all w = 1)."""
    r, w = weighted_residuals(A, p, rule)
    return jnp.sum(r**2) / jnp.sum(w**2)


# --- exact solutions at symmetric configurations ---------------------------------------------

def symmetric_point(n):
    """Moduli xi_k = w^k (w = e^{2 pi i/m}, m = n - 2): punctures at 0, infinity and the m-th
    roots of unity, and the exact Strebel numerator there,

        P = -(z^{2m} + (m^2 - 2) z^m + 1).

    Under t = z^m, phi dz^2 = -(t^2 + (m^2 - 2) t + 1)/(m^2 t^2 (t - 1)^2) dt^2: on the
    three-punctured t-sphere the differential with these leading coefficients is unique, hence
    Strebel, and its pull-back by the m-fold cover is Strebel with all circumferences 2 pi.
    """
    m = n - 2
    xi = np.exp(2j * np.pi * np.arange(1, m) / m)
    P = np.zeros(2 * m + 1, dtype=complex)
    P[0], P[m], P[2 * m] = -1, -(m * m - 2), -1
    return xi, P


# --- mapping radii ---------------------------------------------------------------------------

def _log_radius_via(p, others_p, zc, zrest):
    """log rho_p through the zero zc (sftnn.radii, any number of zeros and punctures)."""
    from .radii import U, S, W
    alpha = (zc - p) / (p - zrest)
    beta = (zc - p) / (p - others_p)
    s = S[:, None]
    logH = (0.5 * jnp.log1p(-S) + 0.5 * jnp.sum(jnp.log1p(s * alpha), axis=1)
            - jnp.sum(jnp.log1p(s * beta), axis=1))
    integrand = jnp.expm1(logH) * U / S
    return jnp.log(jnp.abs(zc - p)) + jnp.imag(2j * jnp.sum(W * integrand))


def log_radius(p, others_p, z):
    """log rho at the finite puncture p (other finite punctures others_p, zeros z), through
    the zero whose segment from p the quadrature resolves best (sftnn.radii._resolution)."""
    from .radii import _resolution
    D = z.shape[0]
    rest = np.array([[m for m in range(D) if m != c] for c in range(D)])
    zr = z[rest]                                                     # (D, D - 1)
    score = jax.vmap(lambda zc, r: _resolution(p, zc, jnp.concatenate([r, others_p])))(z, zr)
    c = jnp.argmax(score)
    return _log_radius_via(p, others_p, z[c], zr[c])


def log_radii(A, p):
    """log rho at the finite punctures p = (0, 1, xi_1, ...) and at infinity (last entry).

    Infinity: in u = 1/z the differential keeps its form, with zeros 1/z_k, finite punctures
    (0, 1/p_1, ..., 1/p_{n-2}) and the normalisation -1/u^2 at u = 0 (P(0) = -prod p_j^2
    makes the constant prod z_k / prod p_j^2 equal to 1).
    """
    z = zeros(A, p)
    nf = p.shape[0]
    out = [log_radius(p[k], jnp.concatenate([p[:k], p[k + 1:]]), z) for k in range(nf)]
    out.append(log_radius(jnp.zeros((), jnp.complex128), 1 / p[1:], 1 / z))
    return jnp.stack(out)


def integrand(A, p):
    """mu = prod over all n punctures of rho^-2."""
    return jnp.exp(-2 * jnp.sum(log_radii(A, p)))
