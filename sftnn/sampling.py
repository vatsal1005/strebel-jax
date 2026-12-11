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
