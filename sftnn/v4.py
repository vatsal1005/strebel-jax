"""Ground-truth four-tachyon contact term

    v4 = (2/pi) int_{V_{0,4}} d^2 xi (rho_0 rho_1 rho_xi rho_oo)^-2

(Moeller, hep-th/0408067; Erbin et al. eq. 3.11), with every ingredient from the conventional
solver: a*(xi) by Newton, rho_i from radii.py, the vertex region from the traced graph.

Reduction to a fundamental domain. The moduli xi, 1 - xi, 1/xi, ... and their conjugates (a
group of order 12) describe the same four-punctured sphere with relabelled punctures; the
measure d^2 xi prod rho_i^-2 is invariant (tests/test_v4.py) and so is the vertex region.
A fundamental domain is

    A = {xi : Im xi > 0, Re xi >= 1/2, |xi| <= 1},

the region between the vertical line through xi0 = e^{i pi/3} and the unit circle, above the
real segment [1/2, 1]. So v4 = (24/pi) int_{A cap V} mu d^2 xi, as in Moeller.

Shape of A cap V. Its boundary is: the segment Re xi = 1/2 from xi0 down to 1/2 (inside V all
the way: the two long edges are equal there), the boundary of V (max edge = pi) from the cusp
at xi = 1/2 up to the point M where it meets the unit circle, and the arc of the unit circle
from M back to xi0. The cusp is narrow: its half-width at height y is ~ y / log(1/y).

Two quadratures with different coordinates and different boundary searches:
  polar   rays from xi0, theta in [-90, -30] degrees, split at the ray through M;
  slices  horizontal lines y in (0, sqrt(3)/2), split at y = Im M.
Both use composite Gauss-Legendre with panels graded geometrically toward the cusp, and in
the radial (or horizontal) direction toward the boundary. Their agreement, and refinement of
each, measure the quadrature error.
"""
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import brentq

from .solver import solve_a, XI0, A0
from .graph import edges_n4
from .radii import log_radii

_log_radii_batch = jax.jit(jax.vmap(log_radii))


def gl(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (a + b) / 2 + (b - a) / 2 * x, (b - a) / 2 * w


def graded(a, b, levels, n, toward="a", n_uniform=1):
    """Composite Gauss rule on [a, b], panels halving geometrically toward one end."""
    L = b - a
    if toward == "a":
        br = np.concatenate([[0.0], 0.5 ** np.arange(levels, 0, -1), np.linspace(0.5, 1, n_uniform + 1)[1:]])
    else:
        br = np.concatenate([np.linspace(0, 0.5, n_uniform + 1), 1 - 0.5 ** np.arange(2, levels + 1), [1.0]])
    br = np.unique(br)
    xs, ws = [], []
    for lo, hi in zip(br[:-1], br[1:]):
        x, w = gl(a + L * lo, a + L * hi, n)
        xs.append(x); ws.append(w)
    return np.concatenate(xs), np.concatenate(ws)


class Path:
    """Moduli visited in order, each solved by Newton from the previous solution.

    Steps are at most max_jump long and, toward the real axis (where a* has y log y
    behaviour and the zeros merge in pairs), at most half the current height.
    """

    def __init__(self, xi=XI0, a=A0):
        self.xi, self.a = complex(xi), complex(a)

    def solve(self, xi, max_jump=0.05):
        xi = complex(xi)
        if xi.imag < 0:                       # a(conj xi) = conj a(xi); the path stays in Im > 0
            return np.conj(self.solve(np.conj(xi), max_jump))
        if xi.imag == 0:
            raise ValueError("xi on the real axis")
        a, start = self.a, self.xi
        pts = []
        while True:
            d = xi - start
            step = min(max_jump, 0.5 * min(start.imag, xi.imag) + 0.5 * abs(start.imag - xi.imag))
            if abs(d) <= step:
                pts.append(xi)
                break
            start = start + d * step / abs(d)
            pts.append(start)
            if len(pts) > 100_000:
                raise RuntimeError("continuation path too long")
        for p in pts:
            a, res = solve_a(p, a)
        if res > 1e-11:
            raise RuntimeError(f"Newton did not converge at xi = {xi}: residual {res}")
        self.xi, self.a = xi, a
        return a


def max_edge(path, xi):
    a = path.solve(xi)
    return edges_n4(a, xi)[0].max()


def boundary_on_curve(curve, ts, xtol=1e-13, extra=3, keep_away=0.05):
    """First crossing of the boundary of V along curve(t), t running through the grid ts.

    curve(ts[0]) must be inside V. The grid is scanned in order up to the first point outside
    V (plus `extra` points beyond it, skipping points within keep_away of a puncture); the
    crossing is then refined by Brent's method. Returns (t, n_sign_changes over the scanned
    points), which is 1 when the curve leaves V once and stays out.
    """
    path = Path()
    g = lambda t: max_edge(path, curve(t)) - np.pi
    vals, k = [], None
    for i, t in enumerate(ts):
        z = curve(t)
        if min(abs(z), abs(z - 1)) < keep_away:
            break
        vals.append(g(t))
        if vals[-1] > 0 and k is None:
            k = i
        if k is not None and i >= k + extra:
            break
    assert vals[0] < 0, curve(ts[0])
    assert k is not None, "no point outside V on the grid"
    n_cross = int(np.sum(np.sign(vals[1:]) != np.sign(vals[:-1])))
    path = Path()
    path.solve(curve(ts[k - 1]))
    t = brentq(g, ts[k - 1], ts[k], xtol=xtol, rtol=1e-15)
    return t, n_cross


def corner_M():
    """The point M where the boundary of V meets the unit circle (between xi0 and 1)."""
    phi, n = boundary_on_curve(lambda p: np.exp(1j * p), np.linspace(np.pi / 3, 0.1, 30))
    assert n == 1
    return np.exp(1j * phi)


def mu_along(points):
    """mu at a sequence of moduli visited in order (warm-started Newton)."""
    path = Path()
    a = np.array([path.solve(x) for x in points])
    lr = _log_radii_batch(jnp.asarray(a), jnp.asarray(points, dtype=jnp.complex128))
    return np.exp(-2 * np.asarray(lr).sum(axis=1))


def integral_polar(levels_t=10, n_t=8, levels_r=10, n_r=8, verbose=False, boundary=None):
    """int_{A cap V} mu d^2 xi on rays from xi0. Returns (integral, max crossings per ray).

    If `boundary` is a list, the boundary points found on the rays are appended to it.
    """
    M = corner_M()
    th_M = np.angle(M - XI0)
    # theta in (-pi/2, th_M): rays end on the boundary of V; graded toward the cusp at -pi/2
    t1, w1 = graded(-np.pi / 2, th_M, levels_t, n_t, toward="a", n_uniform=2)
    # theta in (th_M, -pi/6): rays end on the unit circle, r = -2 cos(theta - pi/3)
    t2, w2 = graded(th_M, -np.pi / 6, 2, n_t, toward="a", n_uniform=2)
    total, worst = 0.0, 0
    nodes = [(t, w, False) for t, w in zip(t1, w1)] + [(t, w, True) for t, w in zip(t2, w2)]
    for th, wt, use_circle in nodes:
        e = np.exp(1j * th)
        r_circ = -2 * np.cos(th - np.pi / 3)
        if use_circle:
            R = r_circ
        else:
            # scan the ray down to 1e-8 above the real axis, or to the unit circle
            r_axis = (np.sqrt(3) / 2) / abs(np.sin(th))
            heights = np.sqrt(3) / 2 * np.geomspace(1, 1e-8, 33)
            ts = np.minimum((np.sqrt(3) / 2 - heights) / abs(np.sin(th)), r_circ)
            ts = np.unique(ts)
            R, n = boundary_on_curve(lambda r: XI0 + r * e, ts)
            worst = max(worst, n)
            if boundary is not None:
                boundary.append(XI0 + R * e)
        r, wr = graded(0.0, R, levels_r, n_r, toward="b", n_uniform=2)
        f = mu_along(XI0 + r * e)
        inner = np.sum(wr * r * f)
        total += wt * inner
        if verbose:
            print(f"theta={np.degrees(th):12.8f} R={R:.14f} inner={inner:.14f}", flush=True)
    return total, worst


def integral_slices(levels_y=10, n_y=8, levels_x=10, n_x=8, verbose=False):
    """int_{A cap V} mu d^2 xi on horizontal lines. Returns (integral, max crossings per line)."""
    M = corner_M()
    yM = M.imag
    y1, w1 = graded(0.0, yM, levels_y, n_y, toward="a", n_uniform=2)
    y2, w2 = graded(yM, np.sqrt(3) / 2, 2, n_y, toward="b", n_uniform=2)
    total, worst = 0.0, 0
    nodes = [(y, w, False) for y, w in zip(y1, w1)] + [(y, w, True) for y, w in zip(y2, w2)]
    for y, wt, use_circle in nodes:
        x_circ = np.sqrt(1 - y * y)
        if use_circle:
            X = x_circ
        else:
            # scan toward the circle; below M every point between the cusp (half-width < 0.42 y)
            # and the circle is outside V, so stop at 0.5 + 2y or 0.9, away from the puncture 1.
            # Offsets grow geometrically from 1e-3 y: near the axis Newton must move in steps
            # comparable to the height.
            x_out = min(x_circ, max(0.5 + 2 * y, 0.9))
            ts = np.concatenate([[0.5], 0.5 + y * np.geomspace(1e-3, (x_out - 0.5) / y, 50)])
            X, n = boundary_on_curve(lambda x: x + 1j * y, ts)
            worst = max(worst, n)
        x, wx = graded(0.5, X, levels_x, n_x, toward="b", n_uniform=2)
        f = mu_along(x + 1j * y)
        inner = np.sum(wx * f)
        total += wt * inner
        if verbose:
            print(f"y={y:.8e} X={X:.14f} inner={inner:.14f}", flush=True)
    return total, worst


def v4_from(integral_A):
    return 24 / np.pi * integral_A
