"""Regression test for the diagnosis of the May 2025 code.

At the exact Strebel point xi = exp(i pi/3), a = 2 + 2i/sqrt(3) every Im l_ij must vanish.
We measure E = mean |Im l_ij| over the three zero pairs whose straight segment avoids the
punctures (the other three run exactly through 0, 1 or xi). Each defect of the original code
sets a floor about three or more orders above the next:

  (1) pole subtraction as written (residues from the full numerator)  E ~ 1e1
  (2) eps = 1e-3 softening of the double poles                         E ~ 1e-3  (same in float64)
  (3) float32, otherwise the earlier naive integrator                  E ~ 1e-7
  (4) float64, naive 1000-point trapezoid                              E ~ 1e-11 (falls as 1/N)
  (5) this repo's integrator, all six pairs incl. through punctures   max ~ 1e-15
"""
import importlib.util
import os

import numpy as np
import jax.numpy as jnp
import pytest

from sftnn import strebel

HERE = os.path.dirname(os.path.abspath(__file__))
LEGACY = os.path.join(HERE, "..", "legacy")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(LEGACY, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


L = _load("accessory_nn_May2025")
V = _load("variants_May2025")

XI = np.exp(1j * np.pi / 3)
A = 2 + 2j / np.sqrt(3)
PUNCT = np.array([0, 1, XI])


def _dist_to_segment(p, u, v):
    t = np.clip(np.real((p - u) * np.conj(v - u)) / abs(v - u) ** 2, 0, 1)
    return abs(u + t * (v - u) - p)


def _clean_pairs(z):
    z = np.asarray(z, dtype=complex)
    out = [(i, j) for i in range(4) for j in range(i + 1, 4)
           if min(_dist_to_segment(p, z[i], z[j]) for p in PUNCT) > 0.1]
    assert len(out) == 3
    return out


def _E(length_fn, z):
    return np.mean([abs(float(jnp.imag(length_fn(z[i], z[j])))) for i, j in _clean_pairs(z)])


@pytest.fixture(scope="module")
def z64():
    return strebel.zeros(jnp.complex128(A), jnp.complex128(XI))


@pytest.fixture(scope="module")
def z32():
    return L.compute_zeros(jnp.complex64(A), jnp.complex64(XI))  # original code path, complex64


def test_tier1_original_pole_subtraction(z64):
    a, xi = jnp.complex128(A), jnp.complex128(XI)
    E = _E(lambda zi, zj: L.compute_complex_length(zi, zj, a, xi, z64), z64)
    assert 1.0 < E < 100.0, E


@pytest.mark.parametrize("prec", ["32", "64"])
def test_tier2_eps_softening(prec, z32, z64):
    if prec == "32":
        z, a, xi, dt = z32, jnp.complex64(A), jnp.complex64(XI), jnp.float32
    else:
        z, a, xi, dt = z64, jnp.complex128(A), jnp.complex128(XI), jnp.float64
    E = _E(lambda zi, zj: V.compute_complex_length_naive(zi, zj, a, xi, L.phi, L.continuous_sqrt, dtype=dt), z)
    assert 1e-3 < E < 1e-2, E


def test_tier3_float32(z32):
    a, xi = jnp.complex64(A), jnp.complex64(XI)
    E = _E(lambda zi, zj: V.compute_complex_length_naive(zi, zj, a, xi, V.phi_true, L.continuous_sqrt,
                                                         dtype=jnp.float32), z32)
    assert 3e-8 < E < 1e-6, E


def test_tier4_float64_naive(z64):
    a, xi = jnp.complex128(A), jnp.complex128(XI)
    E = _E(lambda zi, zj: V.compute_complex_length_naive(zi, zj, a, xi, V.phi_true, L.continuous_sqrt,
                                                         dtype=jnp.float64), z64)
    assert 1e-12 < E < 1e-9, E


def test_tier5_this_repo_all_pairs():
    l = strebel.all_lengths(jnp.complex128(A), jnp.complex128(XI))
    assert float(jnp.max(jnp.abs(jnp.imag(l)))) < 1e-13
