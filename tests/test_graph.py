"""Critical graph and vertex region of the four-punctured sphere."""
import numpy as np
import pytest
import jax.numpy as jnp

from sftnn.ground_truth import a_star
from sftnn.graph import critical_graph, edges_n4, faces, girth, theta
from sftnn.strebel import all_lengths, PAIRS

RNG = np.random.default_rng(11)
RANDOM_XI = 0.5 + 2 * np.sqrt(RNG.uniform(0.01, 1, 12)) * np.exp(2j * np.pi * RNG.uniform(0, 1, 12))


def test_tetrahedral_point():
    # At xi = e^{i pi/3} the graph is the regular tetrahedron: six edges of length 2 pi/3.
    xi = np.exp(1j * np.pi / 3)
    Z, edges = critical_graph(2 + 2j / np.sqrt(3), xi)
    assert len(edges) == 6
    assert np.allclose([e[4] for e in edges], 2 * np.pi / 3, atol=1e-13)


@pytest.mark.parametrize("xi", RANDOM_XI)
def test_graph_is_k4_with_faces_of_length_2pi(xi):
    # With four equal perimeters the only trivalent ribbon graph is the tetrahedron K4: its four
    # triangular faces (one per puncture) have perimeter 2 pi, so opposite edges are equal and
    # x + y + w = 2 pi.
    a, r = a_star(xi)
    assert r < 1e-13
    Z, edges = critical_graph(a, xi)
    fs = faces(edges)
    assert sorted(len(f) for f in fs) == [3, 3, 3, 3]
    for f in fs:
        assert abs(sum(edges[i][4] for i in f) - 2 * np.pi) < 1e-12
    xyz, L = edges_n4(a, xi)
    assert abs(xyz.sum() - 2 * np.pi) < 1e-12
    for p, q in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
        assert abs(L[p] - L[q]) < 1e-12


def test_traced_lengths_match_homotopic_segments():
    # Where the straight segment between two zeros is homotopic to their edge, the two
    # integrals agree to rounding: the traced length is exact, not just its path.
    a, _ = a_star(-0.2 + 1.5j)
    Z, edges = critical_graph(a, -0.2 + 1.5j)
    L = {(min(m, e), max(m, e)): x for m, _, e, _, x in edges}
    seg = np.abs(np.array(all_lengths(jnp.complex128(a), jnp.complex128(-0.2 + 1.5j))))
    diffs = [abs(L[(i, j)] - s) for (i, j, _, _), s in zip(PAIRS, seg)]
    close = [d for d in diffs if d < 1e-6]
    assert len(close) >= 3 and max(close) < 1e-13


@pytest.mark.parametrize("xi", RANDOM_XI[:6])
def test_girth_criterion_equals_edges_below_pi(xi):
    # For n = 4 the vertex region {girth >= 2 pi} is {all edges <= pi} (the shortest cycle
    # through two faces has length 4 pi - 2 x).
    a, _ = a_star(xi)
    t, g = theta(a, xi)
    xyz, _ = edges_n4(a, xi)
    assert t == int(xyz.max() <= np.pi)
    assert abs(g - min(2 * np.pi, 4 * np.pi - 2 * xyz.max())) < 1e-12


def test_girth_toy_graphs():
    # triangle with a pendant path, a loop, and parallel edges
    assert girth(4, [(0, 1, 1.0), (1, 2, 2.0), (2, 0, 3.0), (2, 3, 0.1)]) == 6.0
    assert girth(2, [(0, 1, 1.0), (1, 1, 0.5)]) == 0.5
    assert girth(2, [(0, 1, 1.0), (0, 1, 2.5)]) == 3.5
    assert girth(3, [(0, 1, 1.0), (1, 2, 1.0)]) == np.inf


@pytest.mark.parametrize("xi", [0.3 + 0.8j, 1.4 + 0.5j, -0.6 + 0.2j])
def test_edge_lengths_invariant_under_symmetries(xi):
    # The moduli xi, 1 - xi, 1/xi, conj(xi) describe the same surface, so the multiset of edge
    # lengths, and hence Theta, agree.
    base = np.sort(edges_n4(a_star(xi)[0], xi)[0])
    for x2 in (1 - xi, 1 / xi, np.conj(xi)):
        assert np.allclose(np.sort(edges_n4(a_star(x2)[0], x2)[0]), base, atol=1e-12)


def test_line_re_half_inside_down_to_axis():
    # On Re xi = 1/2 the two long edges are equal by symmetry, (2 pi - w)/2 < pi: the vertical
    # line through e^{i pi/3} lies in the vertex region all the way to its cusp at xi = 1/2.
    for y in (0.5, 1e-2, 1e-4):
        a, _ = a_star(0.5 + 1j * y)
        xyz, _ = edges_n4(a, 0.5 + 1j * y)
        assert np.isclose(np.sort(xyz)[1], np.sort(xyz)[2], atol=1e-12) and xyz.max() < np.pi
