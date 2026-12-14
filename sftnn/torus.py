"""The Strebel differential of a once-punctured torus (genus 1, one puncture).

On C/(Z + tau Z) with the puncture at 0, every quadratic differential with a double pole of
circumference 2 pi there and no other pole is

    phi = -(wp(z) + c) dz^2 = -(wp(z) - wp(z0)) dz^2,      c = -wp(z0),

one complex accessory parameter (3g - 3 + n = 1), with simple zeros at +-z0 (unless z0 is a
half-period). The analogue of the genus-0 Strebel conditions is that every period of sqrt(phi) on
its double cover is real; here that is two real conditions on z0: the integrals
l_w = int_{z0}^{-z0+w} sqrt(phi) dz along straight segments, w = 1, tau, are real. With each
oriented so that Re l_w > 0, l_1 + l_tau + l_{1+tau} = pi identically near the Strebel point
(the cycles differ by the loop around the puncture, whose period is real), so Im l_{1+tau} = 0
follows.

At the Strebel point the critical graph has 2 zeros, 3 edges and 1 face of perimeter 2 pi, so it
is a theta graph with l_1 + l_2 + l_3 = pi (or, when the zeros merge into a double zero at a
half-period, a figure eight with two loops summing to pi). Its three cycles are non-separating,
and the shortest has length <= 2 pi / 3. For tau in the standard fundamental domain and z0 near
the centre of the period parallelogram the three segments above are its edges (they are positive
and sum to pi); elsewhere a segment can belong to another homotopy class, whose integral is then
a sum of edge lengths.

wp is evaluated with Jacobi theta functions (DLMF 23.6.2), z reduced to the period parallelogram
centred at 0 first. Pure numpy, complex128.
"""
import numpy as np

N_THETA = 30


def _thetas(v, q):
    n = np.arange(N_THETA).reshape((-1,) + (1,) * np.ndim(v))
    v = np.asarray(v, dtype=complex)[None]
    t1 = 2 * np.sum((-1.0) ** n * q ** ((n + 0.5) ** 2) * np.sin((2 * n + 1) * v), axis=0)
    t2 = 2 * np.sum(q ** ((n + 0.5) ** 2) * np.cos((2 * n + 1) * v), axis=0)
    m = n[1:]
    t3 = 1 + 2 * np.sum(q ** (m ** 2) * np.cos(2 * m * v), axis=0)
    t4 = 1 + 2 * np.sum((-1.0) ** m * q ** (m ** 2) * np.cos(2 * m * v), axis=0)
    return t1, t2, t3, t4


def reduce(z, tau):
    """z modulo Z + tau Z, in the parallelogram {s + t tau: |s|, |t| <= 1/2}."""
    z = np.asarray(z, dtype=complex)
    t = np.round(z.imag / tau.imag)
    z = z - t * tau
    return z - np.round(z.real)


def wp(z, tau):
    """Weierstrass p-function of the lattice Z + tau Z (Im tau > 0)."""
    tau = complex(tau)
    q = np.exp(1j * np.pi * tau)
    _, t20, t30, _ = _thetas(0.0, q)
    t1, _, _, t4 = _thetas(np.pi * reduce(z, tau), q)
    return (np.pi * t20 * t30 * t4 / t1) ** 2 - np.pi ** 2 / 3 * (t20 ** 4 + t30 ** 4)


# Gauss-Legendre in theta on [0, pi], z = z0 + (z1 - z0)(1 - cos theta)/2: the square-root zeros
# at both ends of a zero-to-zero segment become smooth in theta.
_X, _W = np.polynomial.legendre.leggauss(200)
_TH, _WT = np.pi * (_X + 1) / 2, _W * np.pi / 2


def segment(z0, z1, tau):
    """int_{z0}^{z1} sqrt(phi) dz on the straight segment, phi = -(wp(z) - wp(z0)) dz^2, for
    z1 a zero of phi; the branch is continued along the segment and oriented so that
    Re > 0 at the start (the sign of a length is a convention)."""
    tau = complex(tau)
    z = z0 + (z1 - z0) * (1 - np.cos(_TH)) / 2
    dz = (z1 - z0) * np.sin(_TH) / 2
    s = np.sqrt(-(wp(z, tau) - wp(z0, tau)) + 0j) * dz
    for k in range(1, len(s)):
        if (s[k] * np.conj(s[k - 1])).real < 0:
            s[k:] = -s[k:]
    total = np.sum(_WT * s)
    return total if total.real >= 0 else -total


def lengths(z0, tau):
    """(l_1, l_tau, l_{1+tau}): the segments from z0 to -z0 + w."""
    return np.array([segment(z0, -z0 + w, tau) for w in (1.0, tau, 1.0 + tau)])


def accessory(z0, tau):
    """c = -wp(z0)."""
    return -complex(np.squeeze(wp(z0, tau)))


def solve(tau, z0, iters=40, tol=1e-13, h=1e-7):
    """Newton on Im l_1 = Im l_tau = 0 in z0 (finite-difference Jacobian). Returns z0 and the
    three lengths."""
    tau = complex(tau)

    def f(z):
        L = lengths(z, tau)
        return np.array([L[0].imag, L[1].imag])

    for _ in range(iters):
        r = f(z0)
        if np.max(np.abs(r)) < tol:
            break
        J = np.stack([(f(z0 + h) - r) / h, (f(z0 + 1j * h) - r) / h], axis=1)
        d = np.linalg.solve(J, -r)
        z0 = z0 + d[0] + 1j * d[1]
    return z0, lengths(z0, tau)
