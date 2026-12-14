"""Six punctures: a symmetric family through the octahedron, on which the edge test of the paper
("every edge of the critical graph is at most pi", valid for n = 4, 5) and the girth test of
sftnn/graph.py disagree.

The punctures are r w^k and e^{i pi/3} w^k / r (k = 0, 1, 2; w = e^{2 pi i/3}), moved to the frame
{0, 1, xi_1, xi_2, xi_3, oo}. The set is invariant under z -> w z and z -> e^{i pi/3}/z, and at
r = r_oct = tan(theta_0/2), cos theta_0 = 1/sqrt(3), it is a regular octahedron, where the
Strebel differential is known exactly (A = 0, section 11). From there the solver continues in r.

Along the family the critical graph is the cube. Its zeros include 0 and oo (the fixed points of
z -> w z): the three edges at each of them have one length a, the six others pi - a (each face is
a square of perimeter 2 pi). The curve around the three punctures r w^k runs along the hexagon of
the six short edges and has length 6 (pi - a). For a > 2 pi/3 the surface is therefore outside
V_{0,6}, although every edge is shorter than pi.

    python n6_family.py      # ~1 min
Results: runs/n6/family.json
"""
import json
import os

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)

from sftnn import quintic as Q
from sftnn.graph import faces, girth

OUT = "runs/n6"
W = np.exp(2j * np.pi / 3)
R_OCT = np.tan(np.arccos(1 / np.sqrt(3)) / 2)


def moduli(r):
    """(xi_1, xi_2, xi_3) of the family at r: u_0 -> 0, u_1 -> 1, v_1 (antipode of u_0) -> oo."""
    u = r * W ** np.arange(3)
    v = np.exp(1j * np.pi / 3) * W ** np.arange(3) / r
    m = lambda z: (z - u[0]) / (z - v[1]) * (u[1] - v[1]) / (u[1] - u[0])
    return np.array([m(u[2]), m(v[0]), m(v[2])])


def solve(r, A_from=None, r_from=R_OCT, n_steps=12):
    """Strebel accessory parameters at r, by continuation from (r_from, A_from) (default: the
    octahedron, A = 0), and the residual. Single-point solver: at exactly symmetric points
    the batched one (solve_many) can return NaN."""
    A0 = np.zeros(3, complex) if A_from is None else np.asarray(A_from)
    return Q.solve(moduli(r), A0, moduli(r_from), n_steps=n_steps, iters=5)


def graph_data(A, r):
    """Cube check, edge lengths, face perimeters and girth of the traced critical graph."""
    Z, edges = Q.critical_graph(A, moduli(r))
    L = np.array([e[4] for e in edges])
    fc = faces(edges)
    perim = np.array([L[f].sum() for f in fc])
    g = girth(len(Z), [(m, e, l) for m, _, e, _, l in edges])
    Ls = np.sort(L)
    return dict(r=r, n_zeros=len(Z), n_edges=len(edges), face_sizes=sorted(len(f) for f in fc),
                perimeter_error=float(np.max(np.abs(perim - 2 * np.pi))),
                a=float(Ls[6:].mean()), short=float(Ls[:6].mean()), spread=float(max(np.ptp(Ls[:6]), np.ptp(Ls[6:]))),
                max_edge=float(L.max()), girth=float(g),
                edge_test=bool(L.max() <= np.pi), girth_test=bool(g >= 2 * np.pi - 1e-9))


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, sols = [], {}
    A, r_prev = None, R_OCT
    for r in [R_OCT, 0.45, 0.40, 0.35, 0.30, 0.27]:
        if r == R_OCT:
            A, res = np.zeros(3, complex), 0.0          # exact; the loss is 0/0 exactly there
        else:
            A, res = solve(r, A, r_prev)
        sols[r] = A
        d = graph_data(A, r)
        d["residual"] = res
        rows.append(d)
        r_prev = r
        print(f"r={r:.4f} residual={res:.1e} cube={d['face_sizes'] == [4] * 6} a/pi={d['a'] / np.pi:.4f} "
              f"short/pi={d['short'] / np.pi:.4f} girth/pi={d['girth'] / np.pi:.4f} "
              f"edge test={d['edge_test']} girth test={d['girth_test']}", flush=True)
    # where the family leaves V_{0,6}: a(r) = 2 pi / 3, by the secant method on the solved branch
    (r0, a0), (r1, a1) = [(d["r"], d["a"]) for d in rows[2:4]]
    A1 = sols[r1]
    for _ in range(8):
        r2 = r1 + (2 * np.pi / 3 - a1) * (r1 - r0) / (a1 - a0)
        A2, res = solve(r2, A1, r1, n_steps=4)
        a2 = graph_data(A2, r2)["a"]
        r0, a0, r1, a1, A1 = r1, a1, r2, a2, A2
        if abs(a2 - 2 * np.pi / 3) < 1e-12:
            break
    boundary = dict(r=r1, a_minus_2pi_over_3=a1 - 2 * np.pi / 3, residual=res)
    print(f"boundary of V_06 on the family: r* = {r1:.10f} (a - 2 pi/3 = {a1 - 2 * np.pi / 3:.1e})")
    with open(f"{OUT}/family.json", "w") as fh:
        json.dump(dict(r_oct=R_OCT, rows=rows, boundary=boundary), fh, indent=1)


if __name__ == "__main__":
    main()
