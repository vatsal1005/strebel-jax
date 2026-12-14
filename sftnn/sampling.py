"""Moduli sampling (Appendix B): uniform on the disk |xi - 1/2| <= 2 with the disks
|xi| < 0.2 and |xi - 1| < 0.2 removed."""
import numpy as np


def sample_moduli(n, seed=0, center=0.5, radius=2.0, hole=0.2):
    rng = np.random.default_rng(seed)
    out = np.empty(0, dtype=np.complex128)
    while out.size < n:
        m = 2 * (n - out.size) + 16
        r = radius * np.sqrt(rng.uniform(size=m))
        th = rng.uniform(0, 2 * np.pi, size=m)
        z = center + r * np.exp(1j * th)
        z = z[(np.abs(z) >= hole) & (np.abs(z - 1) >= hole)]
        out = np.concatenate([out, z])
    return out[:n]


# --- five punctures --------------------------------------------------------------------------
# Moduli (xi_1, xi_2) with punctures 0, 1, xi_1, xi_2, oo. Mapping the prism cell's quadrature
# nodes through all 120 relabellings (v5_region.py) puts the vertex region inside
# |xi_k - 1/2| <= 3.09, |xi_k| and |xi_k - 1| >= 0.288, |xi_1 - xi_2| >= 0.177; the domain D
# below keeps a margin on each.
CENTER5, SCALE5 = 0.5, 1.0
R5, HOLE5, GAP5 = 3.4, 0.2, 0.12


def in_domain5(xi, center=CENTER5, R=R5, hole=HOLE5, gap=GAP5):
    """Mask of moduli in D = {|xi_k - 1/2| <= R, |xi_k| >= hole, |xi_k - 1| >= hole,
    |xi_1 - xi_2| >= gap}; xi has shape (..., 2)."""
    xi = np.asarray(xi)
    return (np.all(np.abs(xi - center) <= R, axis=-1) & np.all(np.abs(xi) >= hole, axis=-1)
            & np.all(np.abs(xi - 1) >= hole, axis=-1) & (np.abs(xi[..., 0] - xi[..., 1]) >= gap))


def cauchy5(n, rng, center=CENTER5, scale=SCALE5):
    """n independent pairs, each xi_k with density s^2 / (pi (s^2 + |z - c|^2)^2) on C
    (|z - c| = s sqrt(u / (1 - u)) for uniform u, uniform angle)."""
    u = rng.uniform(size=(n, 2))
    r = scale * np.sqrt(u / (1 - u))
    th = rng.uniform(0, 2 * np.pi, size=(n, 2))
    return center + r * np.exp(1j * th)


def density5(xi, center=CENTER5, scale=SCALE5):
    """Density of cauchy5 with respect to d^2 xi_1 d^2 xi_2 (normalised on C^2)."""
    d = scale**2 / (np.pi * (scale**2 + np.abs(np.asarray(xi) - center) ** 2) ** 2)
    return np.prod(d, axis=-1)


def sample_moduli5(n, seed=0):
    """n moduli from cauchy5 restricted to D (rejection), shape (n, 2)."""
    rng = np.random.default_rng(seed)
    out = np.empty((0, 2), dtype=np.complex128)
    while len(out) < n:
        z = cauchy5(2 * (n - len(out)) + 16, rng)
        out = np.concatenate([out, z[in_domain5(z)]])
    return out[:n]
