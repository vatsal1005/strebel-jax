"""The v4 integrand, the shape of the vertex region, and a coarse v4."""
import numpy as np
import pytest

from sftnn.v4 import Path, corner_M, mu_along, integral_polar, v4_from
from sftnn.graph import edges_n4

V4_GROUND_TRUTH = 72.39027540508      # runs/v4: polar 72.39027540507, slices 72.39027540509


@pytest.mark.parametrize("xi", [0.3 + 0.8j, 1.4 + 0.5j, -0.6 + 0.2j, 0.62 + 0.4j])
def test_measure_is_invariant(xi):
    # mu(xi) d^2 xi is invariant under the relabelling group, e.g. mu(1/xi) = |xi|^4 mu(xi),
    # mu(1 - xi) = mu(xi), mu(conj xi) = mu(xi): this is what lets v4 be computed on 1/12 of V.
    m = mu_along(np.array([xi]))[0]
    assert np.isclose(mu_along(np.array([1 / xi]))[0], abs(xi) ** 4 * m, rtol=1e-12)
    assert np.isclose(mu_along(np.array([1 - xi]))[0], m, rtol=1e-12)
    assert np.isclose(mu_along(np.array([np.conj(xi)]))[0], m, rtol=1e-12)
    assert np.isclose(mu_along(np.array([1 / (1 - xi)]))[0], abs(1 - xi) ** 4 * m, rtol=1e-12)


def test_boundary_points_in_closed_form():
    # Where the boundary of V crosses the symmetry curves |xi| = 1 and Re xi = 1/2, the edge
    # lengths are (pi/2, pi/2, pi). Numerically these points are (23 + 10 sqrt(2) i)/27 and
    # 1/2 + 5 sqrt(2) i/4 (identified to 14 digits; the second is the image of the first under
    # xi -> 1/(1 - xi)).
    M = (23 + 10 * np.sqrt(2) * 1j) / 27
    assert abs(corner_M() - M) < 1e-12
    for xi in (M, 0.5 + 5 * np.sqrt(2) / 4 * 1j, 1 / (1 - M)):
        a = Path().solve(xi)
        assert np.allclose(np.sort(edges_n4(a, xi)[0]), [np.pi / 2, np.pi / 2, np.pi], atol=1e-12)


def test_cusp_at_one_half():
    # The vertex region reaches the real axis at xi = 1/2 in a cusp of half-width ~ y/log(1/y):
    # mu -> (1/2 * 1/2 * 1/4 * 1)^-2 = 256 there.
    assert abs(mu_along(np.array([0.5 + 1e-6j]))[0] - 256) < 1e-6
    for y, inside, outside in ((1e-2, 0.0018, 0.0020), (1e-4, 1.1e-5, 1.25e-5)):
        p = Path()
        assert edges_n4(p.solve(0.5 + inside + 1j * y), 0.5 + inside + 1j * y)[0].max() < np.pi
        assert edges_n4(p.solve(0.5 + outside + 1j * y), 0.5 + outside + 1j * y)[0].max() > np.pi


def test_coarse_v4():
    # A coarse version of the ground-truth quadrature (the full one takes ~8 min).
    I, crossings = integral_polar(levels_t=4, n_t=4, levels_r=4, n_r=4)
    assert crossings == 1
    assert abs(v4_from(I) - V4_GROUND_TRUTH) < 2e-3
