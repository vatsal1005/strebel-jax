"""Genus one: the Strebel differential of the once-punctured torus (sftnn/torus.py)."""
import math

import numpy as np

from sftnn import torus as T

HEX = complex(np.exp(1j * np.pi / 3))


def test_wp():
    # periodicity, the double pole, g2 of the square lattice, and the zeros of wp at the
    # square and hexagonal lattices
    for tau in (1j, HEX, 0.3 + 1.2j):
        z = 0.23 + 0.17j
        assert abs(T.wp(z + 1, tau) - T.wp(z, tau)) < 1e-12 and abs(T.wp(z + tau, tau) - T.wp(z, tau)) < 1e-12
    g2 = math.gamma(0.25) ** 8 / (16 * math.pi ** 2)          # lattice Z + iZ
    z = 1e-2
    assert abs((T.wp(z, 1j) - z ** -2) / z ** 2 - g2 / 20) < 1e-3 * g2 / 20
    assert abs(T.wp((1 + 1j) / 2, 1j)) < 1e-12 and abs(T.wp((1 + HEX) / 3, HEX)) < 1e-12


def test_sum_of_the_three_segments_is_pi():
    rng = np.random.default_rng(1)
    for tau in (HEX, 0.3 + 1.2j):
        for _ in range(3):
            z0 = 0.33 * (1 + tau) + 0.1 * (rng.normal() + 1j * rng.normal())
            assert abs(np.sum(T.lengths(z0, tau)) - np.pi) < 1e-12


def test_symmetric_tori():
    # hexagonal: c = 0, zeros at the centres of the two triangles, three edges of pi/3
    L = T.lengths((1 + HEX) / 3, HEX)
    assert np.max(np.abs(L - np.pi / 3)) < 1e-12
    # rectangular: a double zero at the half-period (1 + tau)/2, two loops summing to pi
    for t, l1 in ((1.0, np.pi / 2), (1.5, None)):
        tau = 1j * t
        z0, L = T.solve(tau, (1 + tau) / 2 + 0.01)
        assert abs(z0 - (1 + tau) / 2) < 1e-6 and np.max(np.abs(L.imag)) < 1e-12
        assert abs(L[0] + L[1] - np.pi) < 1e-12 and abs(L[2]) < 1e-6
        if l1 is not None:
            assert abs(L[0] - l1) < 1e-12


def test_generic_torus_and_modular_covariance():
    tau = 0.3 + 1.2j
    z0, L = T.solve(tau, 0.48 + 0.43j)
    assert np.max(np.abs(L.imag)) < 1e-12 and np.all(L.real > 0) and abs(np.sum(L.real) - np.pi) < 1e-12
    assert min(L[0] + L[1], L[1] + L[2], L[0] + L[2]).real <= 2 * np.pi / 3     # the shortest cycle
    c = T.accessory(z0, tau)
    # the Strebel differential is intrinsic: tau -> tau + 1 keeps c, tau -> -1/tau (z -> z/tau)
    # maps it to c tau^2
    z1, _ = T.solve(tau + 1, z0)
    assert abs(T.accessory(z1, tau + 1) - c) < 1e-10
    tp = -1 / tau
    z2, L2 = T.solve(tp, T.reduce(z0 / tau, tp))
    assert np.max(np.abs(L2.imag)) < 1e-12 and abs(T.accessory(z2, tp) - c * tau ** 2) < 1e-10
