"""Five punctures: the Strebel solver, and the prism cell in edge-length coordinates.

Frame: punctures 0, 1, xi_1, xi_2, oo; accessory parameters A = (a_0, a_1) (sftnn.general).

Solver. Gauss-Newton on the 15 weighted residuals w_ij Im l_ij over the four real unknowns
(Re a_0, Im a_0, Re a_1, Im a_1), with continuation from the exact symmetric point
xi = (w, w^2), w = e^{2 pi i/3}, A = 0 (sftnn.general.symmetric_point).

Prism cell. Inside the vertex region the critical graph is always a triangular prism: Euler's
formula for a trivalent graph with five faces gives 6 vertices and 9 edges, the only simple
planar cubic graph on 6 vertices is the prism, and a face bounded by one or two edges forces an
edge of length >= pi on a curve around two faces (Moeller, hep-th/0609209, finds the same).
Label its zeros u_1, u_2, u_3 (one triangle, counter-clockwise) and v_1, v_2, v_3 (the other),
with vertical edges f_a = u_a v_a, and triangle edges e_a opposite u_a, e_{a+3} opposite v_a:

    e_1 = u_2 u_3, e_2 = u_3 u_1, e_3 = u_1 u_2,  e_4 = v_2 v_3, e_5 = v_3 v_1, e_6 = v_1 v_2.

The quadrilateral face Q_a is bounded by e_a, e_{a+3} and the two verticals other than f_a.
Each face has perimeter 2 pi, so with alpha_a = pi - l(e_a), beta_a = pi - l(e_{a+3}),

    sum_a alpha_a = sum_a beta_a = pi,     l(f_a) = pi - alpha_a - beta_a,

and (alpha_1, alpha_2, beta_1, beta_2) are coordinates on the cell. A closed curve around two
faces has length 4 pi - 2 x (shared edge x), so the vertex region within the cell is
l(e_a) <= pi (the curves around Q_a and a triangle; around two quadrilaterals it holds since
the verticals sum to pi); with positivity of the verticals it is the polytope

    P = {alpha, beta >= 0, sum alpha = sum beta = pi, alpha_a + beta_a <= pi}.

At the symmetric point the triangles are the faces of 0 and oo (zeros z^3 = (-7 +- 3 sqrt 5)/2;
u_a on the inner circle, v_a on the outer one, on the rays e^{i pi (2a + 1)/3} rotated so that
Q_1, Q_2, Q_3 hold the punctures 1, xi_1 = w, xi_2 = w^2), and all alpha = beta = pi/3.

Every point of P is reached by continuation from there: the labelled zeros are followed by
Newton polishing on P(z) (no eigenvalue ordering), and the equations are the 15 weighted
Strebel residuals and the nine weighted edge-length residuals

    w_e * wrap(s_e Re l_e - L_e),     wrap(x) = x - 2 pi round(x / 2 pi),

where l_e is the straight-segment length between the edge's zeros, s_e = +-1 its orientation
(fixed at the symmetric point) and w_e the segment weight of sftnn.general. The segment may run
on the other side of a puncture than the edge does, which changes Re l_e by 2 pi; wrap removes
that. The implicit function theorem gives d(xi)/d(alpha_1, alpha_2, beta_1, beta_2) from the
same Jacobian.
"""
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp

from . import general as G
from .graph import trace_graph, edges_from_trace, faces, girth, GIRTH_TOL
from .strebel import graded_rule

W3 = np.exp(2j * np.pi / 3)
SEED_XI = np.array([W3, W3 ** 2])
SEED_A = np.zeros(2, dtype=complex)


# --- the Strebel solver --------------------------------------------------------------------

def _unpack(x):
    """x = (Re xi_1, Im xi_1, Re xi_2, Im xi_2, Re a_0, Im a_0, Re a_1, Im a_1)."""
    return x[0:4:2] + 1j * x[1:4:2], x[4::2] + 1j * x[5::2]


def _res_A(y, xi):
    return G.weighted_residuals(y[0::2] + 1j * y[1::2], G.punctures(xi))[0]


def _gn(y, xi, iters):
    def step(_, y):
        return y + _lsq(jax.jacfwd(_res_A)(y, xi), -_res_A(y, xi))
    y = jax.lax.fori_loop(0, iters, step, y)
    return y, jnp.max(jnp.abs(_res_A(y, xi)))


@partial(jax.jit, static_argnums=(3, 4))
def _continue(xi, xi0, y0, n_steps, iters):
    def body(y, s):
        y, r = _gn(y, xi0 + s * (xi - xi0), iters)
        return y, r
    y, r = jax.lax.scan(body, y0, jnp.linspace(0.0, 1.0, n_steps + 1)[1:])
    return y, r[-1]


def solve(xi, A_init=None, xi_init=None, n_steps=12, iters=4):
    """A*(xi) by continuation from (xi_init, A_init) (default: the symmetric point).

    Returns (A*, max |w Im l|). vmap-able in xi through solve_many."""
    xi = jnp.asarray(xi, dtype=jnp.complex128)
    xi0 = jnp.asarray(SEED_XI if xi_init is None else xi_init, dtype=jnp.complex128)
    A0 = jnp.asarray(SEED_A if A_init is None else A_init, dtype=jnp.complex128)
    y0 = jnp.stack([A0.real, A0.imag], axis=1).ravel()
    y, r = _continue(xi, xi0, y0, n_steps, iters)
    return np.asarray(y[0::2] + 1j * y[1::2]), float(r)


@partial(jax.jit, static_argnums=(3, 4))
def _continue_many(xi, xi0, y0, n_steps, iters):
    return jax.vmap(lambda a, b, c: _continue(a, b, c, n_steps, iters))(xi, xi0, y0)


def solve_many(xi, A_init, xi_init, n_steps=6, iters=4):
    """Batched continuation: row k goes from (xi_init[k], A_init[k]) to xi[k]."""
    xi = jnp.asarray(xi, dtype=jnp.complex128)
    A0 = jnp.asarray(A_init, dtype=jnp.complex128)
    y0 = jnp.stack([A0.real, A0.imag], axis=-1).reshape(len(A0), -1)
    y, r = _continue_many(xi, jnp.asarray(xi_init, dtype=jnp.complex128), y0, n_steps, iters)
    y = np.asarray(y)
    return y[:, 0::2] + 1j * y[:, 1::2], np.asarray(r)


# --- critical graph and vertex region ---------------------------------------------------------

def critical_graph(A, xi):
    """Traced critical graph at (A, xi): (zeros, edges [(m, k, m', k', length)])."""
    p = G.punctures(xi)
    Z = G.zeros(jnp.asarray(A, dtype=jnp.complex128), p)
    end, karr, F, _ = trace_graph(Z, p)
    return np.asarray(Z), edges_from_trace(end, karr, F)


def theta(A, xi, tol=GIRTH_TOL):
    """Vertex-region indicator (girth >= 2 pi, sftnn.graph) and the girth."""
    Z, edges = critical_graph(A, xi)
    g = girth(len(Z), [(m, e, L) for m, _, e, _, L in edges])
    return int(g >= 2 * np.pi - tol), g


def prism_lengths(Z, edges):
    """If the graph is a prism: (triangle 1 zero indices, triangle 2 zero indices, the 9 edge
    lengths keyed by zero pairs). Raises ValueError otherwise."""
    fc = faces(edges)
    tri = [f for f in fc if len(f) == 3]
    if sorted(len(f) for f in fc) != [3, 3, 4, 4, 4]:
        raise ValueError(f"not a prism: face sizes {sorted(len(f) for f in fc)}")
    verts = [sorted({edges[i][0] for i in f} | {edges[i][2] for i in f}) for f in tri]
    L = {(min(m, e), max(m, e)): l for m, _, e, _, l in edges}
    return verts[0], verts[1], L


# --- the prism cell in edge-length coordinates ---------------------------------------------

# zeros in label order (u_1, u_2, u_3, v_1, v_2, v_3) -> indices 0..5
EDGES = np.array([(1, 2), (2, 0), (0, 1), (4, 5), (5, 3), (3, 4), (0, 3), (1, 4), (2, 5)])
# all nine lengths from (alpha_1, alpha_2, beta_1, beta_2): L = M t + c
_M = np.zeros((9, 4))
_c = np.zeros(9)
for a in range(3):
    # l(e_a) = pi - alpha_a, alpha_3 = pi - alpha_1 - alpha_2 (and the same for beta)
    if a < 2:
        _M[a, a] = -1; _M[3 + a, 2 + a] = -1; _c[a] = _c[3 + a] = np.pi
    else:
        _M[2, :2] = 1; _M[5, 2:] = 1; _c[2] = _c[5] = 0.0
# l(f_a) = pi - alpha_a - beta_a
_M[6] = [-1, 0, -1, 0]; _c[6] = np.pi
_M[7] = [0, -1, 0, -1]; _c[7] = np.pi
_M[8] = [1, 1, 1, 1]; _c[8] = -np.pi
M_LEN, C_LEN = jnp.asarray(_M), jnp.asarray(_c)
T_SEED = np.full(4, np.pi / 3)


def lengths_from_t(t):
    """The nine edge lengths (e_1..e_6, f_1..f_3) at t = (alpha_1, alpha_2, beta_1, beta_2)."""
    return M_LEN @ t + C_LEN


def seed_zeros():
    """The six zeros at the symmetric point, in label order (u_1, u_2, u_3, v_1, v_2, v_3)."""
    ang = np.exp(1j * np.pi * np.array([1.0, 5 / 3, 1 / 3]))      # u_1, u_2, u_3 (ccw around 0)
    r_in = ((7 - 3 * np.sqrt(5)) / 2) ** (1 / 3)
    r_out = ((7 + 3 * np.sqrt(5)) / 2) ** (1 / 3)
    return np.concatenate([r_in * ang, r_out * ang])


def _polish(c, z, iters=6):
    dc = jnp.polyder(c)
    return jax.lax.fori_loop(0, iters, lambda _, z: z - jnp.polyval(c, z) / jnp.polyval(dc, z), z)


CELL_RULE = graded_rule(18, 16, 16)     # finer middle panels than FULL: resolves zeros that
                                        # come close to the long chords of the cell's corners
PATH_RULE = graded_rule(12, 12, 8)      # 384 nodes: for the continuation steps only
_OTHERS = np.array([[k for k in range(6) if k not in e] for e in EDGES])


def _edge_terms(z, p, su_ref, rule=CELL_RULE):
    """Complex lengths, segment weights and tracked branch roots (sftnn.general.
    complex_length_tracked) of the nine edge segments, for labelled zeros z.

    The triangle around 0 and the verticals use chords in z; the triangle around infinity uses
    chords in u = 1/z, where it is the triangle around u = 0 (sftnn.general.log_radii: the
    differential keeps its normalised form, with zeros 1/z_k and finite punctures 0, 1/p_j).
    """
    pinv = jnp.concatenate([jnp.zeros(1, jnp.complex128), 1 / p[1:]])
    zinv = 1 / z

    def one(e, o, inv, sr):
        zz, pp = jax.lax.cond(inv, lambda: (zinv, pinv), lambda: (z, p))
        l, su = G.complex_length_tracked(zz[e[0]], zz[e[1]], zz[o], pp, sr, rule)
        return l, G.segment_weight(zz[e[0]], zz[e[1]], zz[o], rule), su
    inv = jnp.array([False, False, False, True, True, True, False, False, False])
    return jax.vmap(one)(EDGES, _OTHERS, inv, su_ref)


def _seed_roots():
    """Principal branch roots at the symmetric point (the reference for continuation)."""
    z = jnp.asarray(seed_zeros())
    return _edge_terms(z, G.punctures(SEED_XI), jnp.ones((9, 4), jnp.complex128))[2]


def _wrap(x):
    return x - 2 * jnp.pi * jnp.round(x / (2 * jnp.pi))


def _cell_residuals(x, zprev, t, signs, su_ref, fine=True):
    """The 18 cell equations: w_e Im l_e = 0 (the nine edge cycles span the homology of the
    double cover, so these are the Strebel conditions) and w_e wrap(s_e Re l_e - L_e(t)) = 0."""
    xi, A = _unpack(x)
    p = G.punctures(xi)
    z = _polish(G.numerator_coeffs(A, p), zprev)
    l, w, _ = _edge_terms(z, p, su_ref, CELL_RULE if fine else PATH_RULE)
    return jnp.concatenate([w * jnp.imag(l), w * _wrap(signs * jnp.real(l) - lengths_from_t(t))])


def edge_signs():
    """Orientation s_e of each edge chord at the symmetric point, in the branch of
    _seed_roots: s_e Re l_e = 2pi/3 (triangles) or pi/3 (verticals), mod 2 pi."""
    z = jnp.asarray(seed_zeros())
    l, _, _ = _edge_terms(z, G.punctures(SEED_XI), _seed_roots())
    target = np.asarray(lengths_from_t(jnp.asarray(T_SEED)))
    re = np.asarray(jnp.real(l))
    plus = np.abs(_wrap(re - target)) < 1e-9
    minus = np.abs(_wrap(-re - target)) < 1e-9
    assert np.all(plus ^ minus), (re, target)
    return np.where(plus, 1.0, -1.0)


_CACHE = {}


def _signs():
    if "signs" not in _CACHE:
        _CACHE["signs"] = jnp.asarray(edge_signs())
        _CACHE["roots"] = _seed_roots()
    return _CACHE["signs"], _CACHE["roots"]


def _zeros_at(x, zprev, iters=6):
    xi, A = _unpack(x)
    return _polish(G.numerator_coeffs(A, G.punctures(xi)), zprev, iters)


def _roots_at(x, z, su_ref):
    xi, _ = _unpack(x)
    return _edge_terms(z, G.punctures(xi), su_ref, PATH_RULE)[2]      # roots do not depend on the rule


def _lsq(J, b):
    """Least squares by Householder QR (one matrix at a time, so a failed row in a batch
    cannot contaminate the others)."""
    Qm, R = jnp.linalg.qr(J)
    return jax.scipy.linalg.solve_triangular(R, Qm.T @ b)


def _corrector(x, z, t, signs, su, iters, fine=True):
    """Gauss-Newton on the cell equations, re-polishing the labelled zeros and re-tracking
    the branch roots after each step."""
    def gn(_, carry):
        x, z, su = carry
        J = jax.jacfwd(_cell_residuals)(x, z, t, signs, su, fine)
        x = x + _lsq(J, -_cell_residuals(x, z, t, signs, su, fine))
        z = _zeros_at(x, z)
        return x, z, _roots_at(x, z, su)
    return jax.lax.fori_loop(0, iters, gn, (x, z, su))


def _tangent(x, z, t, signs, su, fine=True):
    """d x / d t at a solution, by the implicit function theorem: J dx = -(dR/dt) dt."""
    J = jax.jacfwd(_cell_residuals)(x, z, t, signs, su, fine)
    Rt = jax.jacfwd(_cell_residuals, argnums=2)(x, z, t, signs, su, fine)
    return _lsq(J, -Rt)


def _labels_kept(z, zref):
    """True if every polished zero is nearer to its own reference position than to any other."""
    d = jnp.abs(z[:, None] - zref[None, :])
    return jnp.all(jnp.argmin(d, axis=1) == jnp.arange(z.shape[0]))


def _try_step(x, z, su, t_from, t_to, signs, iters, tol):
    """One predictor-corrector step; returns the new state and whether it is accepted."""
    dx = _tangent(x, z, t_from, signs, su, False) @ (t_to - t_from)
    zl, dz = jax.jvp(lambda xx: _zeros_at(xx, z), (x,), (dx,))
    zpred = zl + dz
    xn = x + dx
    zn = _zeros_at(xn, zpred, iters=10)
    ok = _labels_kept(zn, zpred)
    sun = _roots_at(xn, zn, su)
    xn, zn, sun = _corrector(xn, zn, t_to, signs, sun, iters, False)
    r = jnp.max(jnp.abs(_cell_residuals(xn, zn, t_to, signs, sun, False)))
    ok = ok & _labels_kept(zn, zpred) & (r < tol) & jnp.all(jnp.isfinite(xn))
    return xn, zn, sun, ok


def _path(t_start, t_end, s):
    """Straight path in the cell (a convex polytope, so the path stays inside it)."""
    return t_start + s * (t_end - t_start)


@partial(jax.jit, static_argnums=(6, 7))
def _solve_from(t, x0, z0, su0, t0, signs, iters=3, max_tries=200, tol=1e-9):
    """Adaptive predictor-corrector continuation from a solved point (x0, z0, su0) at t0 to t.

    Steps that fail (corrector residual above tol, zeros changing labels, non-finite values)
    are halved; accepted steps grow by 1.5. Returns (x, z, su, finished, tries)."""
    def cond(st):
        x, z, su, s, ds, done, k = st
        return (~done) & (k < max_tries)

    def body(st):
        x, z, su, s, ds, done, k = st
        s1 = jnp.minimum(s + ds, 1.0)
        tf, tt = _path(t0, t, s), _path(t0, t, s1)
        xn, zn, sun, ok = _try_step(x, z, su, tf, tt, signs, iters, tol)
        x = jnp.where(ok, xn, x)
        z = jnp.where(ok, zn, z)
        su = jnp.where(ok, sun, su)
        s = jnp.where(ok, s1, s)
        ds = jnp.where(ok, jnp.minimum(1.5 * ds, 0.25), 0.5 * ds)
        done = ok & (s1 >= 1.0)
        return x, z, su, s, ds, done, k + 1
    st = (x0, z0, su0, jnp.zeros(()), jnp.full((), 0.125), jnp.zeros((), bool), 0)
    x, z, su, s, ds, done, k = jax.lax.while_loop(cond, body, st)
    x, z, su = _corrector(x, z, t, signs, su, 2, True)
    return x, z, su, done, k


@jax.jit
def _finish(t, x, z, su, signs):
    """Residual, mu, |det d xi / d t| and the smallest chord weight at a solved point."""
    r = _cell_residuals(x, z, t, signs, su)
    dxdt = _tangent(x, z, t, signs, su)
    xi, A = _unpack(x)
    mu = G.integrand(A, G.punctures(xi))
    jac = jnp.abs(jnp.linalg.det(dxdt[:4]))
    _, w, _ = _edge_terms(z, G.punctures(xi), su)
    return jnp.max(jnp.abs(r)), mu, jac, jnp.min(w)


def _sweep(Tseq, x0, z0, su0, t0, signs):
    """Solve at the targets Tseq[0], Tseq[1], ... in turn, each from the previous solution."""
    def step(carry, t):
        x, z, su, tp, ok = carry
        x, z, su, done, k = _solve_from(t, x, z, su, tp, signs)
        ok = ok & done
        return (x, z, su, t, ok), (x, z, su, ok, k)
    _, out = jax.lax.scan(step, (x0, z0, su0, t0, jnp.ones((), bool)), Tseq)
    return out


_sweep_many = jax.jit(jax.vmap(_sweep, in_axes=(0, 0, 0, 0, 0, None)))


def sweep(Tseq, start, chunk=256):
    """Batched sweeps: row k solves at Tseq[k, 0], Tseq[k, 1], ... in turn, starting from the
    solved state start = (x0, z0, su0, t0) (rows). A row whose step fails is marked not ok
    from there on. Returns x, z, su (shape (rows, steps, ...)), ok, tries."""
    signs, _ = _signs()
    Tseq = np.asarray(Tseq, dtype=float)
    out = {k: [] for k in ("x", "z", "su", "ok", "tries")}
    for s in range(0, len(Tseq), chunk):
        sl = slice(s, s + chunk)
        res = _sweep_many(jnp.asarray(Tseq[sl]), *(jnp.asarray(np.asarray(a)[sl]) for a in start), signs)
        for key, v in zip(out, res):
            out[key].append(np.asarray(v))
    return {k: np.concatenate(v) for k, v in out.items()}


def finish(T, x, z, su, chunk=1024):
    """Residual, mu, |det d xi / d t| and the smallest chord weight at solved points."""
    signs, _ = _signs()
    out = {k: [] for k in ("res", "mu", "jac", "wmin")}
    for s in range(0, len(T), chunk):
        sl = slice(s, s + chunk)
        res = _finish_many(jnp.asarray(T[sl]), jnp.asarray(x[sl]), jnp.asarray(z[sl]), jnp.asarray(su[sl]), signs)
        for key, v in zip(out, res):
            out[key].append(np.asarray(v))
    return {k: np.concatenate(v) for k, v in out.items()}


X_SEED = np.array([W3.real, W3.imag, W3.real, -W3.imag, 0, 0, 0, 0], dtype=float)


def seed_state():
    """(x, z, su, t) at the symmetric point."""
    signs, su0 = _signs()
    return (jnp.asarray(X_SEED), jnp.asarray(seed_zeros()), su0, jnp.asarray(T_SEED))


_solve_from_many = jax.jit(jax.vmap(_solve_from, in_axes=(0, 0, 0, 0, 0, None)), static_argnums=())
_finish_many = jax.jit(jax.vmap(_finish, in_axes=(0, 0, 0, 0, None)))


def cell_solve(T, start=None, chunk=256):
    """Solve the cell at the rows of T (alpha_1, alpha_2, beta_1, beta_2), each by adaptive
    continuation from start = (x0, z0, su0, t0) (rows, or a single state; default the
    symmetric point). Returns a dict of arrays: x, z, su, done, tries, res, mu, jac, wmin,
    and xi, A."""
    signs, _ = _signs()
    T = np.atleast_2d(np.asarray(T, dtype=float))
    n = len(T)
    if start is None:
        start = seed_state()
    start = [np.asarray(a) for a in start]
    start = [a if a.ndim == b else np.broadcast_to(a, (n,) + a.shape)
             for a, b in zip(start, (2, 2, 3, 2))]
    out = {k: [] for k in ("x", "z", "su", "done", "tries", "res", "mu", "jac", "wmin")}
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        x, z, su, done, k = _solve_from_many(jnp.asarray(T[sl]), *(jnp.asarray(a[sl]) for a in start), signs)
        r, mu, jac, wmin = _finish_many(jnp.asarray(T[sl]), x, z, su, signs)
        for key, v in zip(out, (x, z, su, done, k, r, mu, jac, wmin)):
            out[key].append(np.asarray(v))
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["xi"] = out["x"][:, 0:4:2] + 1j * out["x"][:, 1:4:2]
    out["A"] = out["x"][:, 4::2] + 1j * out["x"][:, 5::2]
    return out


def cell_point(t, start=None):
    """cell_solve at a single point; returns a dict of scalars/arrays."""
    r = cell_solve(np.asarray(t)[None], start)
    return {k: v[0] for k, v in r.items()}
