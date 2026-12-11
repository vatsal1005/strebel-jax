"""The conventional solver recovers the paper's exact values and the symmetries of a(xi)."""
import numpy as np
import pytest

from sftnn.solver import solve_a, XI0, A0
from sftnn.ground_truth import a_star


def test_newton_recovers_exact_point():
    a, res = solve_a(XI0, A0 + 0.3 - 0.2j)
    assert abs(a - (2 + 2j / np.sqrt(3))) < 1e-12 and res < 1e-13


def test_paper_value():
    # Table 3 of arXiv:2211.09129: xi = -0.2 + 1.5i, a = 1.12245 + 1.2394i ("exact").
    a, res = a_star(-0.2 + 1.5j)
    assert res < 1e-13
    assert abs(a.real - 1.12245) < 1e-5 and abs(a.imag - 1.2394) < 1e-4


@pytest.mark.parametrize("xi", [0.3 + 0.8j, 1.4 + 0.5j, -0.6 + 0.2j, 0.74 + 0.14j])
def test_symmetries(xi):
    # a(conj xi) = conj a(xi);  a(1 - xi) = 4 - a(xi);  a(1/xi) = a(xi)/xi.
    # a_star reaches each modulus by its own continuation path, so these are not identities
    # of the code.
    a, r = a_star(xi)
    assert r < 1e-13
    assert abs(a_star(np.conj(xi))[0] - np.conj(a)) < 1e-12
    assert abs(a_star(1 - xi)[0] - (4 - a)) < 1e-11
    assert abs(a_star(1 / xi)[0] - a / xi) < 1e-11


def test_line_re_xi_half():
    # On Re xi = 1/2, 1 - xi = conj(xi), so the two symmetries force Re a* = 2. The slope
    # Im a*/Im xi steepens toward the real segment, where phi acquires two double zeros
    # (quoted in the README).
    r = {}
    for y in (0.2, 1e-3):
        a, res = a_star(0.5 + 1j * y)
        assert res < 1e-13 and abs(a.real - 2) < 1e-12
        r[y] = a.imag / y
    assert abs(r[0.2] - 2.338) < 1e-3 and abs(r[1e-3] - 3.273) < 1e-3
