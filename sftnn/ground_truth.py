"""Ground-truth a*(xi) on arbitrary moduli, from the conventional solver.

Im xi < 0 is reduced to Im xi > 0 by a(conj xi) = conj a(xi). The continuation path runs
xi0 -> (Re xi + 1.2i) -> xi, i.e. it descends vertically onto the target and stays away
from the punctures 0 and 1 until the last leg.
"""
import numpy as np

from .solver import solve_a, XI0, A0


def a_star(xi, n_steps=24):
    xi = complex(xi)
    if xi.imag < 0:
        a, r = a_star(np.conj(xi), n_steps)
        return np.conj(a), r
    a, mid = A0, complex(xi.real, max(1.2, xi.imag))
    for s in np.linspace(0, 1, n_steps + 1)[1:]:
        a, r = solve_a(XI0 + s * (mid - XI0), a)
    for s in np.linspace(0, 1, n_steps + 1)[1:]:
        a, r = solve_a(mid + s * (xi - mid), a)
    return a, r
