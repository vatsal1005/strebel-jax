"""Five punctures: the solver, relabelling symmetries, the prism cell and its integrand."""
import numpy as np
import pytest
import jax.numpy as jnp

from sftnn import general as G
from sftnn import quintic as Q

PI = np.pi


def test_symmetric_point():
    A, r = Q.solve(Q.SEED_XI, n_steps=1)
    assert r < 1e-13 and np.max(np.abs(A)) < 1e-13
    th, g = Q.theta(A, Q.SEED_XI)
    assert th == 1 and abs(g - 2 * PI) < 1e-9          # the faces are the shortest cycles
    Z, edges = Q.critical_graph(A, Q.SEED_XI)
    L = np.sort([e[4] for e in edges])
    assert np.allclose(L, [PI / 3] * 3 + [2 * PI / 3] * 6, atol=1e-12)


@pytest.fixture(scope="module")
def cell_sample():
    # a point of the cell away from its symmetric centre, and its images
    t = np.array([0.4221, 1.4665, 0.8589, 0.4244])
    a = np.array([t[0], t[1], PI - t[0] - t[1]])
    b = np.array([t[2], t[3], PI - t[2] - t[3]])
    imgs = [t, [a[1], a[2], b[1], b[2]], [b[0], b[1], a[0], a[1]], [a[1], a[0], b[1], b[0]]]
    return t, Q.cell_solve(np.array(imgs))


def test_cell_point_is_the_prescribed_prism(cell_sample):
    # the traced critical graph is the prism with exactly the prescribed nine edge lengths
    t, R = cell_sample
    assert R["done"][0] and R["res"][0] < 1e-13
    Z, edges = Q.critical_graph(R["A"][0], R["xi"][0])
    lab = [int(np.argmin(np.abs(R["z"][0] - zz))) for zz in Z]
    traced = {tuple(sorted((lab[m], lab[e]))): L for m, _, e, _, L in edges}
    target = np.asarray(Q.lengths_from_t(jnp.asarray(t)))
    assert sorted(traced) == sorted(tuple(sorted(p)) for p in Q.EDGES.tolist())
    assert max(abs(traced[tuple(sorted(p))] - L) for p, L in zip(Q.EDGES.tolist(), target)) < 1e-10
    assert Q.theta(R["A"][0], R["xi"][0])[0] == 1


def test_cell_symmetries(cell_sample):
    # simultaneous permutations of the three quadrilaterals and the exchange of the two
    # triangles are relabellings (with conjugation for odd permutations), under which
    # mu d^4 xi is invariant: f = mu |det d xi/d t| takes the same value
    _, R = cell_sample
    f = R["mu"] * R["jac"]
    assert np.max(np.abs(f / f[0] - 1)) < 1e-10


def test_outside_the_vertex_region():
    # l(e_1) = pi + 0.2 > pi: the curve around the triangle and Q_1 has length 2 pi - 0.4
    t = np.array([-0.2, 1.2, 1.0, 1.0])
    R = Q.cell_point(t)
    assert R["done"] and R["res"] < 1e-13
    th, g = Q.theta(R["A"], R["xi"])
    assert th == 0 and abs(g - (2 * PI - 0.4)) < 1e-9


def _relabelled(A, xi, kind):
    """The Strebel differential after z -> 1 - z or z -> 1/z, in the parametrisation of the
    new frame, and the new moduli."""
    p = G.punctures(xi)
    c = np.asarray(G.numerator_coeffs(jnp.asarray(A), p))
    z = np.roots(c)
    if kind == "1-z":
        xi2, z2 = 1 - xi, 1 - z
    else:
        xi2, z2 = 1 / xi, 1 / z
    P2 = -np.poly(z2)
    p2 = G.punctures(xi2)
    A2, rem, lead = G.accessory_from_numerator(P2, p2)
    return A2, xi2, rem


@pytest.mark.parametrize("kind", ["1-z", "1/z"])
def test_relabelling(kind):
    xi = np.array([0.4 + 1.1j, -0.7 - 0.6j])
    A, r = Q.solve(xi)
    assert r < 1e-13
    A2, xi2, rem = _relabelled(A, xi, kind)
    assert np.max(np.abs(rem)) < 1e-10
    p, p2 = G.punctures(xi), G.punctures(xi2)
    assert float(G.strebel_loss(jnp.asarray(A2), p2)) < 1e-24
    # Newton in the new frame returns to it from a perturbed start (the Strebel point is unique)
    A3, r3 = Q.solve(xi2, A_init=A2 + 0.05, xi_init=xi2, n_steps=1, iters=8)
    assert r3 < 1e-13 and np.max(np.abs(A3 - A2)) < 1e-10
    # mu d^4 xi is invariant: z -> 1 - z has |Jacobian| 1, z -> 1/z gives |xi_1 xi_2|^-4
    mu, mu2 = float(G.integrand(jnp.asarray(A), p)), float(G.integrand(jnp.asarray(A2), p2))
    factor = 1.0 if kind == "1-z" else np.prod(np.abs(xi)) ** 4
    assert abs(mu2 / (mu * factor) - 1) < 1e-12


def test_z5_corner_limit():
    # at the corner alpha = pi e_1, beta = pi e_2 the six zeros merge into two triple zeros: the
    # punctures are a regular pentagon, xi -> ((3 - sqrt5)/2, (1 - sqrt5)/2), and mu tends to
    # its closed form (rho = 4/5 for phi = -25 z^3 dz^2/(z^5 - 1)^2, moved to this frame)
    t_corner = np.array([PI, 0, 0, PI])
    R = Q.cell_point(Q.T_SEED + (1 - 1e-6) * (t_corner - Q.T_SEED))
    assert R["done"] and R["res"] < 1e-10
    assert np.max(np.abs(R["xi"] - [(3 - 5 ** 0.5) / 2, (1 - 5 ** 0.5) / 2])) < 1e-4
    # closed form: images of the 5th roots of unity under the Moebius map to this frame
    w5 = np.exp(2j * PI * np.arange(5) / 5)
    a, b = (3 - 5 ** 0.5) / 2, (1 - 5 ** 0.5) / 2

    def to_std(p0, p1, p2):
        return np.array([[p1 - p2, -p0 * (p1 - p2)], [p1 - p0, -p2 * (p1 - p0)]])
    Mm = np.linalg.inv(to_std(b, 0, a)) @ to_std(*w5[:3])
    det = np.linalg.det(Mm)
    mu = 1.0
    for k in range(5):
        if k == 4:                                   # mapped to infinity: coordinate 1/z
            d = abs(det / (Mm[0, 0] * w5[k] + Mm[0, 1]) ** 2)
        else:
            d = abs(det / (Mm[1, 0] * w5[k] + Mm[1, 1]) ** 2)
        mu *= (0.8 * d) ** -2
    assert abs(mu - 2205.4035111795) < 1e-6
    assert abs(R["mu"] / mu - 1) < 2e-5               # mu - mu_corner ~ d^(4/5)
