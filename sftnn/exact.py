"""Exact (conventional-solver) quantities for many moduli at once.

For each modulus: a*(xi) by Gauss-Newton from an initial guess (the trained accessory network),
the traced critical graph, its edge lengths, the girth, the vertex-region label Theta and the
integrand mu = (rho_0 rho_1 rho_xi rho_oo)^-2. Used for the indicator network's training
data and for v4 on the paper's grid with exact ingredients.
"""
import numpy as np
import jax
import jax.numpy as jnp

from .solver import solve_batch
from .ground_truth import a_star
from .strebel import zeros
from .graph import trace_graph, edges_from_trace, girth, GIRTH_TOL
from .radii import log_radii

_zeros_batch = jax.jit(jax.vmap(zeros))
_trace_batch = jax.jit(jax.vmap(trace_graph))
_log_radii_batch = jax.jit(jax.vmap(log_radii))


def solve_many(xi, a_init, chunk=2000):
    """a*(xi) for an array of moduli; falls back to continuation where Newton fails."""
    xi = np.asarray(xi, dtype=complex)
    a = np.empty_like(xi)
    res = np.empty(xi.shape)
    for s in range(0, len(xi), chunk):
        a[s:s + chunk], res[s:s + chunk] = solve_batch(xi[s:s + chunk], a_init[s:s + chunk])
    bad = np.flatnonzero(~(res < 1e-12))
    for i in bad:
        a[i], res[i] = a_star(xi[i])
    return a, res, len(bad)


def graph_data(a, xi, chunk=1000):
    """Edge lengths (sorted, 6 per modulus), girth and Theta from the traced critical graph."""
    xi = np.asarray(xi, dtype=complex)
    n = len(xi)
    L = np.empty((n, 6))
    g = np.empty(n)
    for s in range(0, n, chunk):
        aa = jnp.asarray(a[s:s + chunk])
        xx = jnp.asarray(xi[s:s + chunk])
        Z = _zeros_batch(aa, xx)
        punct = jnp.stack([jnp.zeros_like(xx), jnp.ones_like(xx), xx], axis=1)
        end, karr, F, _ = _trace_batch(Z, punct)
        end, karr, F = np.asarray(end), np.asarray(karr), np.asarray(F)
        for i in range(len(xx)):
            edges = edges_from_trace(end[i], karr[i], F[i])
            L[s + i] = np.sort([e[4] for e in edges])
            g[s + i] = girth(4, [(m, e, l) for m, _, e, _, l in edges])
    theta = (g >= 2 * np.pi - GIRTH_TOL).astype(np.int8)
    return L, g, theta


def mu_many(a, xi, chunk=4000):
    """mu = (rho_0 rho_1 rho_xi rho_oo)^-2 for arrays of (a, xi)."""
    out = [np.zeros(0)]
    for s in range(0, len(xi), chunk):
        lr = _log_radii_batch(jnp.asarray(a[s:s + chunk]), jnp.asarray(xi[s:s + chunk], dtype=jnp.complex128))
        out.append(np.exp(-2 * np.asarray(lr).sum(axis=1)))
    return np.concatenate(out)
