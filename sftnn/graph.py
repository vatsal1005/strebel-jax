"""Critical graph of a Strebel differential and the vertex region.

The horizontal trajectories leaving the zeros of phi form the critical graph. At the Strebel
point it is a compact metric graph: every critical trajectory ends at a zero, and its
phi-length int |sqrt(phi) dz| is finite. Cutting the sphere along it leaves one flat
semi-infinite cylinder of circumference 2 pi per puncture.

Vertex region. Erbin et al. (Sec. 3.2, following Moeller) put xi in V_{0,n} iff every
non-contractible closed curve has phi-length >= 2 pi. Any closed curve can be pushed onto the
critical graph without getting longer (inside a flat cylinder the boundary arc is the
shortest path between two boundary points in its homotopy class), and the punctured sphere
retracts onto the graph. So the shortest non-contractible curve is the shortest cycle of the
graph (its weighted girth), and

    Theta(xi) = 1  iff  girth >= 2 pi.

The faces themselves are cycles of length exactly 2 pi, so only cycles around two or more
punctures can violate the bound. The girth is computed with Dijkstra's algorithm: for each
edge (u, v) of length L, the shortest u-v path avoiding that edge, plus L.

Tracing. From a simple zero z_m the trajectories leave along the three directions where
phi(z) dz^2 > 0, i.e. arg(z - z_m) = (2 pi k - arg phi'(z_m)) / 3. We follow
dz/dt = conj(s)/|s|, s = sqrt(phi) continued along the path, by RK4 with steps of 1/20 of the
distance to the nearest zero or puncture, accumulating F = int sqrt(phi) dz on each chord
(Simpson) and projecting back onto Im F = 0 after every step, so the path cannot drift off its
level set. A trajectory ends when it comes within 1e-2 of the local scale of a zero.
This gives the graph (which zeros each edge joins, and along which of their three
directions) and edge lengths to ~1e-7; accurate lengths come from straight-segment integrals
where those are homotopic to the edges (see edges_n4).
"""
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp

from .strebel import zeros, all_lengths, PAIRS

KAPPA = 0.05        # step / distance to nearest singular point
R_END = 1e-2        # start/stop radius, in units of the distance to the nearest other singularity
MAX_STEPS = 6000


def _sqrt_phi(z, Z, punct):
    """Principal sqrt(phi) with phi = -prod(z - Z) / prod(z - punct)^2."""
    return jnp.sqrt(-jnp.prod(z - Z)) / jnp.prod(z - punct)


def _directions(Z, punct):
    """Unit vectors of the three critical directions at each zero, shape (len(Z), 3)."""
    def one(m):
        # phi'(z_m) = -prod_{j != m}(z_m - z_j) / prod(z_m - punct)^2
        zm = Z[m]
        others = jnp.where(jnp.arange(Z.shape[0]) == m, 1.0 + 0j, zm - Z)
        dphi = -jnp.prod(others) / jnp.prod(zm - punct) ** 2
        k = jnp.arange(3)
        return jnp.exp(1j * (2 * jnp.pi * k - jnp.angle(dphi)) / 3)
    return jax.vmap(one)(jnp.arange(Z.shape[0]))


def _local_scale(Z, punct):
    """Distance from each zero to its nearest other zero or puncture."""
    S = jnp.concatenate([Z, punct])
    d = jnp.abs(Z[:, None] - S[None, :])
    d = jnp.where(d == 0, jnp.inf, d)
    return jnp.min(d, axis=1)


_GV, _GW = np.polynomial.legendre.leggauss(8)
_GV, _GW = (_GV + 1) / 2, _GW / 2                       # 8-point Gauss-Legendre on [0, 1]


def _from_zero(z0, z1, s1, Z, punct):
    """int_{z0}^{z1} sqrt(phi) dz for a zero z0, with the branch equal to s1 at z1.

    z = z0 + (z1 - z0) v^2 removes the square-root endpoint; the integrand is then analytic in
    v as long as z1 is much closer to z0 than any other singular point.
    """
    zz = z0 + (z1 - z0) * _GV**2
    ss = jax.vmap(lambda w: _sqrt_phi(w, Z, punct))(zz)
    ss = jnp.where(jnp.real(ss * jnp.conj(s1)) < 0, -ss, ss)
    return jnp.sum(_GW * ss * 2 * (z1 - z0) * _GV)


def _chord(za, zb, sa, Z, punct):
    """int_{za}^{zb} sqrt(phi) dz on the straight chord (8-point Gauss), branch continued from sa."""
    zz = za + (zb - za) * _GV

    def step(s_prev, w):
        s = _sqrt_phi(w, Z, punct)
        s = jnp.where(jnp.real(s * jnp.conj(s_prev)) < 0, -s, s)
        return s, s

    _, ss = jax.lax.scan(step, sa, zz)
    return jnp.sum(_GW * ss) * (zb - za)


def _trace_one(m0, k0, Z, punct, dirs, scale, kappa=KAPPA, r_end=R_END):
    """Trace the trajectory leaving zero m0 along direction k0.

    Returns (end zero, arrival direction index at it, phi-length, steps used). The length is
    the integral of sqrt(phi) along the chords of the traced path (8-point Gauss per chord,
    exact start and end pieces), so it is accurate to rounding even though the path itself is
    only followed to ~1e-7: the integral depends on the path only through its homotopy class.
    """
    nz = Z.shape[0]
    S = jnp.concatenate([Z, punct])
    d0 = dirs[m0, k0]
    r0 = r_end * scale[m0]
    z = Z[m0] + r0 * d0
    s = _sqrt_phi(z, Z, punct)
    s = jnp.where(jnp.real(s * d0) < 0, -s, s)           # orient: s dz > 0 along d0
    F = _from_zero(Z[m0], z, s, Z, punct)                 # int_{z_m0}^{z} sqrt(phi)
    F0 = jnp.abs(F)

    def dirf(zz, s_ref):
        ss = _sqrt_phi(zz, Z, punct)
        ss = jnp.where(jnp.real(ss * jnp.conj(s_ref)) < 0, -ss, ss)
        return jnp.conj(ss) / jnp.abs(ss), ss

    def cond(st):
        z, s, F, n, done, end, karr = st
        return (~done) & (n < MAX_STEPS)

    def body(st):
        z, s, F, n, done, end, karr = st
        dist = jnp.min(jnp.abs(z - S))
        h = kappa * dist
        k1, s1 = dirf(z, s)
        k2, s2 = dirf(z + 0.5 * h * k1, s1)
        k3, s3 = dirf(z + 0.5 * h * k2, s2)
        k4, s4 = dirf(z + h * k3, s3)
        zn = z + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        Fn = F + _chord(z, zn, s, Z, punct)
        _, sn = dirf(zn, s4)
        # step back toward the level set Im F = 0; F follows exactly (chord integral), so the
        # projection only steers the path and never biases the length
        dz = -1j * jnp.imag(Fn) / sn
        Fn = Fn + _chord(zn, zn + dz, sn, Z, punct)
        zn = zn + dz
        sn = dirf(zn, sn)[1]
        # arrival test
        away = jnp.real(Fn) > 4 * F0          # left the start zone (needed only for loops)
        near = (jnp.abs(zn - Z) < r_end * scale) & ((jnp.arange(nz) != m0) | away)
        hit = jnp.any(near)
        e = jnp.argmax(near)
        rem = -_from_zero(Z[e], zn, sn, Z, punct)          # int_{zn}^{z_e} sqrt(phi)
        ang = jnp.abs(jnp.angle((zn - Z[e]) / dirs[e]))      # which critical ray it came in on
        ka = jnp.argmin(ang)
        Fn = jnp.where(hit, Fn + rem, Fn)
        return zn, sn, Fn, n + 1, hit, jnp.where(hit, e, end), jnp.where(hit, ka, karr)

    st = (z, s, F, 0, False, -1, -1)
    z, s, F, n, done, end, karr = jax.lax.while_loop(cond, body, st)
    return end, karr, F, n


@partial(jax.jit, static_argnames=("kappa", "r_end"))
def trace_graph(Z, punct, kappa=KAPPA, r_end=R_END):
    """Trace all 3 len(Z) critical trajectories.

    Returns arrays of shape (len(Z), 3): end zero, arrival direction, complex length
    F = int sqrt(phi) dz along the trajectory (real at the Strebel point), steps.
    """
    dirs = _directions(Z, punct)
    scale = _local_scale(Z, punct)
    m = jnp.repeat(jnp.arange(Z.shape[0]), 3)
    k = jnp.tile(jnp.arange(3), Z.shape[0])
    one = partial(_trace_one, kappa=kappa, r_end=r_end)
    end, karr, F, n = jax.vmap(one, in_axes=(0, 0, None, None, None, None))(m, k, Z, punct, dirs, scale)
    shp = (Z.shape[0], 3)
    return end.reshape(shp), karr.reshape(shp), F.reshape(shp), n.reshape(shp)


def edges_from_trace(end, karr, F, tol=1e-9):
    """Pair the half-edges into edges: [(m, k, m', k', length)], checking consistency.

    Each edge is traced from both ends; the two tracings must arrive at each other's
    departure direction, agree in length to `tol` and have Im F = 0 to `tol` (both hold to
    ~1e-13 at an accurate Strebel point). Raises ValueError otherwise.
    """
    end, karr, F = np.asarray(end), np.asarray(karr), np.asarray(F)
    L = F.real
    nz = end.shape[0]
    edges, seen = [], set()
    for m in range(nz):
        for k in range(3):
            if (m, k) in seen:
                continue
            e, ka = int(end[m, k]), int(karr[m, k])
            if e < 0:
                raise ValueError(f"trajectory ({m},{k}) did not end at a zero")
            if (int(end[e, ka]), int(karr[e, ka])) != (m, k):
                raise ValueError(f"trajectory ({m},{k}) -> ({e},{ka}) is not traced back")
            if abs(L[m, k] - L[e, ka]) > tol * max(1.0, L[m, k]):
                raise ValueError(f"edge ({m},{k})-({e},{ka}): lengths {L[m, k]} vs {L[e, ka]}")
            if max(abs(F[m, k].imag), abs(F[e, ka].imag)) > tol:
                raise ValueError(f"edge ({m},{k})-({e},{ka}) is not horizontal: Im F = {F[m, k].imag}")
            seen.add((m, k)); seen.add((e, ka))
            edges.append((m, k, e, ka, 0.5 * (L[m, k] + L[e, ka])))
    return edges


def faces(edges):
    """Boundary cycles of the ribbon graph, as lists of edge indices.

    The three directions at a zero are numbered counter-clockwise, so arriving at a vertex on
    direction k and leaving on k + 1 (mod 3) keeps the face on the same side.
    """
    other = {}
    for idx, (m, k, e, ka, _) in enumerate(edges):
        other[(m, k)] = (e, ka, idx)
        other[(e, ka)] = (m, k, idx)
    unused, out = set(other), []
    while unused:
        h0 = min(unused)
        h, cyc = h0, []
        while True:
            unused.discard(h)
            e, ka, idx = other[h]
            cyc.append(idx)
            h = (e, (ka + 1) % 3)
            if h == h0:
                break
        out.append(cyc)
    return out


def girth(n_vertices, edges):
    """Weighted girth (length of the shortest cycle) of a multigraph, by Dijkstra.

    edges: list of (u, v, length); loops and parallel edges allowed.
    """
    best = np.inf
    for idx, (u, v, w) in enumerate(edges):
        if u == v:
            best = min(best, w)
            continue
        dist = np.full(n_vertices, np.inf)
        dist[u] = 0.0
        done = np.zeros(n_vertices, bool)
        for _ in range(n_vertices):
            cand = np.where(done, np.inf, dist)
            x = int(np.argmin(cand))
            if not np.isfinite(cand[x]):
                break
            done[x] = True
            for j, (a, b, ww) in enumerate(edges):
                if j == idx or a == b:
                    continue
                if a == x and dist[x] + ww < dist[b]:
                    dist[b] = dist[x] + ww
                if b == x and dist[x] + ww < dist[a]:
                    dist[a] = dist[x] + ww
        best = min(best, dist[v] + w)
    return best


def critical_graph(a, xi):
    """Traced critical graph of the four-punctured sphere at (a, xi): (zeros, edges)."""
    Z = zeros(jnp.complex128(a), jnp.complex128(xi))
    punct = jnp.array([0.0, 1.0, xi], dtype=jnp.complex128)
    end, karr, F, n = trace_graph(Z, punct)
    return np.asarray(Z), edges_from_trace(end, karr, F)


def edges_n4(a, xi):
    """The K4 edge lengths: (x, y, w) for the pairs {01, 23}, {02, 13}, {03, 12}.

    Opposite edges of the tetrahedron have equal length and x + y + w = 2 pi (each face is a
    triangle of perimeter 2 pi). Raises ValueError if the graph is not K4.
    """
    Z, edges = critical_graph(a, xi)
    L = {(min(m, e), max(m, e)): l for m, _, e, _, l in edges}
    if sorted(L) != [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]:
        raise ValueError(f"critical graph is not K4: {sorted(L)}")
    pairs = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
    return np.array([0.5 * (L[p] + L[q]) for p, q in pairs]), L


GIRTH_TOL = 1e-9    # faces have length exactly 2 pi; traced lengths are accurate to ~1e-13


def theta(a, xi, tol=GIRTH_TOL):
    """Vertex-region indicator: 1 iff every cycle of the critical graph has length >= 2 pi."""
    Z, edges = critical_graph(a, xi)
    g = girth(len(Z), [(m, e, L) for m, _, e, _, L in edges])
    return int(g >= 2 * np.pi - tol), g
