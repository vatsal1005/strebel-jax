"""Mapping radii of the four punctures at the Strebel point.

Around each puncture p the Strebel differential defines a local coordinate w_p, with
|w_p| = 1 on the critical graph and w_p ~ c_p (z - p) at p; the mapping radius is
rho_p = 1/|c_p|. Erbin et al. (arXiv:2211.09129, eq. 2.23) write it as

    log rho_p = lim_{eps -> 0} ( Im int_{p + eps}^{z_c} sqrt(phi) dz + log|eps| ),

where z_c is any zero of phi and sqrt(phi) is the branch with residue +i at p (the other
branch makes the two logarithms add instead of cancel). At the Strebel point every period of
sqrt(phi) is real, so Im of the integral depends neither on the path nor on the zero.

Evaluation. On the straight path z = p + (z_c - p) s, subtract the pole:

    log rho_p = log|z_c - p| + Im I_p,     I_p = int_0^1 (G(s) - i) ds / s,

with G = (z - p) sqrt(phi) = sqrt(P(z)) / q_p(z), q_p = q / (z - p). Since P(p) = -q_p(p)^2,
the residue condition fixes sqrt(P(p)) = i q_p(p), and continuation along the path gives

    G = i H,   H = sqrt(1 - s) prod_{m != c} sqrt(1 + s alpha_m) / prod_{k != p} (1 + s beta_k),

alpha_m = (z_c - p)/(p - z_m), beta_k = (z_c - p)/(p - p_k) over the other finite punctures.
The principal roots are continuous on s in [0, 1] unless a zero lies on the segment itself.
H - 1 = expm1(log H) is formed from log1p terms, so the subtraction near s = 0 loses no
digits. Substituting s = 1 - u^2 removes the square-root endpoint at the zero, leaving

    I_p = 2i int_0^1 (H - 1) u / (1 - u^2) du,

an analytic integrand, integrated by composite Gauss-Legendre on panels graded toward both
ends. The zero z_c is the one whose path the rule resolves best (_resolution): the
answer does not depend on it, but the quadrature error does.

The puncture at infinity uses the coordinate 1/z. Under z -> 1/z the configuration
{0, 1, xi, oo} with parameter a maps to {oo, 1, 1/xi, 0} with parameter a/xi (this is the
symmetry a(1/xi) = a(xi)/xi), so rho_oo(xi, a) = rho_0(1/xi, a/xi).
"""
import numpy as np
import jax
import jax.numpy as jnp

from .strebel import zeros


LEVELS, N_GL, N_MID = 12, 16, 4


def _u_rule(levels=LEVELS, n_gl=N_GL, n_mid=N_MID):
    """Composite Gauss-Legendre on [0, 1], panels graded (ratio 2) toward both ends."""
    edge = 0.25 * 0.5 ** np.arange(levels + 1)[::-1]
    mid = np.linspace(0.25, 0.75, n_mid + 1)
    br = np.unique(np.concatenate([[0.0], edge, mid, 1 - edge, [1.0]]))
    x, v = np.polynomial.legendre.leggauss(n_gl)
    a, b = br[:-1, None], br[1:, None]
    u = ((a + b) / 2 + (b - a) / 2 * x).ravel()
    w = ((b - a) / 2 * v).ravel()
    # s = 1 - u^2 = (1 - u)(1 + u), with 1 - u exact from the panel geometry
    one_minus_u = ((b - a) / 2 * (-x) + (1 - (a + b) / 2)).ravel()
    return u, one_minus_u * (1 + u), w


U, S, W = _u_rule()


def _resolution(p, zc, others):
    """How well the u-rule resolves the singular points `others` on the path p -> zc.

    A singular point at s_k = (zeta - p)/(zc - p) sits at u_k = sqrt(1 - s_k). Returns
    min_k dist(u_k, [0, 1]) / (width of the graded panel nearest to u_k). A 16-point panel
    integrates a function analytic at relative distance x to ~(2x + sqrt(4x^2 + 1))^-32,
    i.e. 6e-13 at x = 0.5 and 1e-20 at x = 1.
    """
    s = (others - p) / (zc - p)
    u = jnp.sqrt(1 - s)
    ur = jnp.clip(jnp.real(u), 0.0, 1.0)
    dist = jnp.abs(u - ur)
    e = jnp.minimum(ur, 1 - ur)
    width = jnp.where(e < 0.25, jnp.maximum(e, 0.25 * 0.5 ** LEVELS), 0.5 / N_MID)
    return jnp.min(dist / width)


def log_radius_finite(k, z, punct):
    """log rho of the finite puncture punct[k], given the four zeros z of phi.

    punct = (0, 1, xi). Returns (log rho, index of the zero used).
    """
    p = punct[k]
    others_p = jnp.stack([punct[j] for j in range(3) if j != k])
    # pick the zero whose segment from p is clearest of the other singular points
    scores = []
    for c in range(4):
        rest = jnp.concatenate([jnp.stack([z[m] for m in range(4) if m != c]), others_p])
        scores.append(_resolution(p, z[c], rest))
    c = jnp.argmax(jnp.stack(scores))
    return _log_radius_via(p, others_p, z, c), c


def _log_radius_via(p, others_p, z, c):
    zc = z[c]
    zm = jnp.stack([jnp.where(c <= m, z[m + 1], z[m]) for m in range(3)])   # zeros != c
    alpha = (zc - p) / (p - zm)
    beta = (zc - p) / (p - others_p)
    s = S[:, None]
    logH = (0.5 * jnp.log1p(-S) + 0.5 * jnp.sum(jnp.log1p(s * alpha), axis=1)
            - jnp.sum(jnp.log1p(s * beta), axis=1))
    integrand = jnp.expm1(logH) * U / S
    I = 2j * jnp.sum(W * integrand)
    return jnp.log(jnp.abs(zc - p)) + jnp.imag(I)


def log_radius_with_zero(k, a, xi, c):
    """log rho_k computed through a chosen zero c (for consistency checks)."""
    z = zeros(a, xi)
    punct = (jnp.zeros_like(xi), jnp.ones_like(xi), xi)
    others_p = jnp.stack([punct[j] for j in range(3) if j != k])
    return _log_radius_via(punct[k], others_p, z, c)


def log_radii(a, xi):
    """(log rho_0, log rho_1, log rho_xi, log rho_oo) at modulus xi with parameter a."""
    xi = jnp.asarray(xi, dtype=jnp.complex128)
    a = jnp.asarray(a, dtype=jnp.complex128)
    z = zeros(a, xi)
    punct = (jnp.zeros_like(xi), jnp.ones_like(xi), xi)
    l0 = log_radius_finite(0, z, punct)[0]
    l1 = log_radius_finite(1, z, punct)[0]
    lx = log_radius_finite(2, z, punct)[0]
    # infinity: rho_oo(xi, a) = rho_0(1/xi, a/xi); the zeros map to 1/z
    xi_i = 1 / xi
    punct_i = (jnp.zeros_like(xi), jnp.ones_like(xi), xi_i)
    linf = log_radius_finite(0, 1 / z, punct_i)[0]
    return jnp.stack([l0, l1, lx, linf])


log_radii_jit = jax.jit(log_radii)


def integrand(a, xi):
    """mu = (rho_0 rho_1 rho_xi rho_oo)^-2, the v4 integrand (Moeller; Erbin et al. eq. 3.11)."""
    return jnp.exp(-2 * jnp.sum(log_radii(a, xi)))
