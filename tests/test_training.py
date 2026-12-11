"""The ML layer: two problems in the May 2025 training loop, and a sanity check of ours."""
import importlib.util
import os

import numpy as np
import jax
import jax.numpy as jnp
import optax
import pytest

from sftnn.network import init_params, accessory_nn
from train import batch_loss

HERE = os.path.dirname(os.path.abspath(__file__))


def _legacy():
    spec = importlib.util.spec_from_file_location("legacy", os.path.join(HERE, "..", "legacy", "accessory_nn_May2025.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_complex_gradients_need_conjugation():
    # For real f(z), jax.grad returns df/dx - i df/dy = conj of the steepest-ascent direction.
    # Feeding it to optax unconjugated (as train_step in the May 2025 code does) ascends in
    # every imaginary part.
    c = 1 + 2j
    f = lambda z: jnp.abs(z - c) ** 2
    assert complex(jax.grad(f)(jnp.complex128(0))) == -2 + 4j
    for conj, ok in [(False, False), (True, True)]:
        opt, z = optax.adam(0.05), jnp.complex128(0)
        s = opt.init(z)
        for _ in range(300):
            g = jax.grad(f)(z)
            u, s = opt.update(jnp.conj(g) if conj else g, s, z)
            z = optax.apply_updates(z, u)
        assert (abs(complex(z) - c) < 1e-3) == ok


def test_legacy_schedule_counts_steps():
    # create_learning_rate_schedule(4e-4, 20, 0.94, 5) is evaluated per optimizer step, as the
    # labels of the paper's Table 5 suggest ("warm-up steps", "decay period steps"). With 1e5
    # samples at batch 32 (3125 steps/epoch) the learning rate is ~1e-17 x base after one epoch.
    L = _legacy()
    sched = L.create_learning_rate_schedule(4e-4, 20, 0.94, 5)
    assert float(sched(3125)) / 4e-4 < 1e-15
    assert float(sched(580)) / 4e-4 < 1e-3


def test_our_training_step_reduces_loss():
    xi = jnp.asarray(np.exp(1j * np.linspace(0.3, 2.8, 16)) * 1.1)
    p = init_params(jax.random.PRNGKey(0), hidden=(32, 32))
    opt = optax.adam(1e-3)
    s = opt.init(p)
    step = jax.jit(lambda p, s: _step(p, s, xi, opt))
    l0 = float(batch_loss(p, xi))
    for _ in range(100):
        p, s = step(p, s)
    assert float(batch_loss(p, xi)) < 0.1 * l0


def _step(p, s, xi, opt):
    g = jax.grad(batch_loss)(p, xi)
    u, s = opt.update(jax.tree.map(jnp.conj, g), s, p)
    return optax.apply_updates(p, u), s


def test_resume_is_bitwise_identical(tmp_path):
    # An interrupted and resumed run must reproduce an uninterrupted one exactly.
    import train
    common = ["--n-train", "256", "--n-val", "128", "--batch", "128", "--warmup", "1", "--period", "1"]
    full = train.main(common + ["--epochs", "3", "--out", str(tmp_path / "a")])
    train.main(common + ["--epochs", "2", "--out", str(tmp_path / "b")])
    with pytest.raises(SystemExit):   # arguments must match the checkpoint's
        train.main(common + ["--epochs", "3", "--seed", "1", "--out", str(tmp_path / "b"), "--resume"])
    resumed = train.main(common + ["--epochs", "3", "--out", str(tmp_path / "b"), "--resume"])
    for la, lb in zip(full, resumed):
        assert np.array_equal(np.asarray(la["W"]), np.asarray(lb["W"]))
        assert np.array_equal(np.asarray(la["b"]), np.asarray(lb["b"]))
