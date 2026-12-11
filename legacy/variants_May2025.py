"""Earlier variants that were commented out in accessory_nn_May2025.py, restored verbatim.

Only the leading '# ' was stripped and one jax.debug.print line removed. Source lines:
  phi_true                   <- lines 144-145 (the quadratic differential with true double poles)
  trapz, compute_complex_length_naive <- lines 257-272 (straight-line trapezoid, 1000 points)
They are used by tests/test_error_hierarchy.py; nothing else in the repo depends on them.
"""
import jax
import jax.numpy as jnp


def phi_true(z, a, xi):
    return (-z**4 + a*z**3 + (2*xi - (1+xi)*a)*z**2 + a*xi*z - xi**2) / (z**2 * (z-1)**2 * (z-xi)**2)


def trapz(y, x):
    # Compute the differences between consecutive x values.
    dx = jnp.diff(x)
    # Apply the trapezoidal rule: sum over dx * average of adjacent y's.
    integral = jnp.sum(dx * (y[:-1] + y[1:]) / 2)
    return jnp.nan_to_num(integral, nan=0.0, posinf=1e6, neginf=-1e6)


def compute_complex_length_naive(z_i, z_j, a, xi, phi, continuous_sqrt, num_points=1000, dtype=None):
    """Lines 264-272, with phi and continuous_sqrt passed in and the grid dtype selectable."""
    t = jnp.linspace(-1.0, 1.0, num_points, dtype=dtype)
    z_t = (z_i + z_j)/2 + (z_j - z_i)/2 * t
    phi_vals = jax.vmap(lambda z: phi(z, a, xi))(z_t)
    sqrt_phi = continuous_sqrt(phi_vals)
    integral = trapz(sqrt_phi, t)  # Use the custom trapz function here.
    integral = jnp.nan_to_num(integral, nan=0.0, posinf=1e6, neginf=-1e6)
    return (z_j - z_i)/2 * integral
