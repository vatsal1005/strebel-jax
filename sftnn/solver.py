"""Conventional (non-ML) solver for the accessory parameter a*(xi), used as ground truth.

The six residuals r_ij(a) = w_ij Im l_ij(a; xi) vanish at the Strebel point. Writing a = x + i y,
we solve r(x, y) = 0 (6 equations, 2 unknowns, consistent) by Gauss-Newton, with the Jacobian
from forward-mode autodiff, and reach arbitrary xi by continuation from the exact point
xi0 = exp(i pi/3), a0 = 2 + 2i/sqrt(3).
"""
import numpy as np
import jax
import jax.numpy as jnp

from .strebel import weighted_residuals

XI0 = np.exp(1j * np.pi / 3)
A0 = 2 + 2j / np.sqrt(3)


def _residuals(x, xi):
    return weighted_residuals(x[0] + 1j * x[1], xi)[0]


_res = jax.jit(_residuals)
_jac = jax.jit(jax.jacfwd(_residuals))


def solve_a(xi, a_init, tol=1e-13, max_iter=30):
    """Gauss-Newton for a*(xi) from a_init. Returns (a*, max |Im l| at a*)."""
    xi = jnp.asarray(xi, dtype=jnp.complex128)
    x = jnp.array([np.real(a_init), np.imag(a_init)], dtype=jnp.float64)
    for _ in range(max_iter):
        r = _res(x, xi)
        if float(jnp.max(jnp.abs(r))) < tol:
            break
        Jm = _jac(x, xi)
        dx, *_ = jnp.linalg.lstsq(Jm, -r)
        x = x + dx
    r = _res(x, xi)
    return complex(x[0] + 1j * x[1]), float(jnp.max(jnp.abs(r)))


def continue_a(xi, n_steps=24, xi_start=XI0, a_start=A0):
    """a*(xi) by continuation along the straight path xi_start -> xi."""
    a = a_start
    for s in np.linspace(0, 1, n_steps + 1)[1:]:
        a, res = solve_a(xi_start + s * (xi - xi_start), a)
    return a, res


def _gn_steps(x, xi, iters):
    def step(_, x):
        r = _residuals(x, xi)
        Jm = jax.jacfwd(_residuals)(x, xi)
        dx, *_ = jnp.linalg.lstsq(Jm, -r)
        return x + dx
    x = jax.lax.fori_loop(0, iters, step, x)
    return x, jnp.max(jnp.abs(_residuals(x, xi)))


_gn_batch = jax.jit(jax.vmap(_gn_steps, in_axes=(0, 0, None)), static_argnums=2)


def solve_batch(xi, a_init, iters=8):
    """Gauss-Newton for many moduli at once, from initial guesses a_init (e.g. the network).

    Returns (a*, max |w Im l| at a*) per modulus; callers must check the residuals.
    """
    xi = jnp.asarray(xi, dtype=jnp.complex128)
    x = jnp.stack([jnp.real(a_init), jnp.imag(a_init)], axis=1).astype(jnp.float64)
    x, res = _gn_batch(x, xi, iters)
    return np.asarray(x[:, 0] + 1j * x[:, 1]), np.asarray(res)
