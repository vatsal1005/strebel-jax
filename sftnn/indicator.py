"""Indicator network Theta_NN(xi) for the vertex region (Erbin et al., Sec. 3.2, App. B).

Real-valued fully connected network on (Re xi, Im xi), hidden layers [512, 32, 8, 8] with
ELU(alpha = 0.25), one output logit; Theta_NN = H(sigmoid(logit) - 1/2) = H(logit). Trained by
binary cross-entropy on labels from the traced critical graph (sftnn/exact.py). For five
punctures the input is (Re xi_1, Im xi_1, Re xi_2, Im xi_2) (d_in = 4; xi of shape (..., 2)).
"""
import jax
import jax.numpy as jnp

HIDDEN = (512, 32, 8, 8)
ALPHA = 0.25


def init_params(key, hidden=HIDDEN, d_in=2):
    """Glorot-normal weights (variance 2/(fan_in + fan_out)), zero biases."""
    sizes = (d_in,) + tuple(hidden) + (1,)
    params = []
    for din, dout in zip(sizes[:-1], sizes[1:]):
        key, k = jax.random.split(key)
        W = jnp.sqrt(2.0 / (din + dout)) * jax.random.normal(k, (din, dout), jnp.float64)
        params.append({"W": W, "b": jnp.zeros((dout,), jnp.float64)})
    return params


def features(xi, d_in=2):
    """(Re xi, Im xi) for one modulus (xi of shape (...,)); for d_in = 2m, xi has shape
    (..., m) and the features are (Re xi_1, Im xi_1, ..., Re xi_m, Im xi_m)."""
    x = jnp.stack([jnp.real(xi), jnp.imag(xi)], axis=-1)
    return x if d_in == 2 else x.reshape(x.shape[:-2] + (d_in,))


def logit(params, xi):
    x = features(xi, params[0]["W"].shape[0])
    for layer in params[:-1]:
        x = jax.nn.elu(x @ layer["W"] + layer["b"], ALPHA)
    return (x @ params[-1]["W"] + params[-1]["b"])[..., 0]


def bce(params, xi, y):
    """Mean binary cross-entropy, -[y log s + (1 - y) log(1 - s)], s = sigmoid(logit)."""
    z = logit(params, xi)
    return jnp.mean(jax.nn.softplus(z) - y * z)


def theta_nn(params, xi):
    return (logit(params, xi) > 0).astype(jnp.int8)
