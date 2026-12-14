"""Complex-valued accessory-parameter network a = NN(xi) (Erbin et al., Sec. 3).

Architecture: complex dense layers [1 -> 512 -> 128 -> 1028 -> 1] with the split activation
CELU(u) = ELU(Re u) + i ELU(Im u)  (eqs. 3.2-3.3). For n punctures the same layers map the
n - 3 moduli to the n - 3 accessory parameters (d_in = d_out = n - 3; accessory_nn_vec).
"""
import jax
import jax.numpy as jnp

HIDDEN = (512, 128, 1028)


def init_params(key, hidden=HIDDEN, dtype=jnp.complex128, d_in=1, d_out=1):
    """Complex Glorot-style init: Re and Im each N(0, 1/(2 fan_in)), so E|W|^2 = 1/fan_in."""
    sizes = (d_in,) + tuple(hidden) + (d_out,)
    params = []
    for din, dout in zip(sizes[:-1], sizes[1:]):
        key, kr, ki = jax.random.split(key, 3)
        rdt = jnp.finfo(dtype).dtype
        s = jnp.sqrt(1.0 / (2 * din)).astype(rdt)
        W = s * (jax.random.normal(kr, (din, dout), rdt) + 1j * jax.random.normal(ki, (din, dout), rdt))
        params.append({"W": W.astype(dtype), "b": jnp.zeros((dout,), dtype)})
    return params


def celu(u, alpha=1.0):
    return jax.nn.elu(u.real, alpha) + 1j * jax.nn.elu(u.imag, alpha)


def accessory_nn(params, xi, alpha=1.0):
    """xi: complex array of shape (...,). Returns a(xi) of the same shape."""
    x = xi[..., None]
    for layer in params[:-1]:
        x = celu(x @ layer["W"] + layer["b"], alpha)
    out = x @ params[-1]["W"] + params[-1]["b"]
    return out[..., 0]


def accessory_nn_vec(params, xi, alpha=1.0):
    """xi: complex array of shape (..., d_in). Returns the accessory parameters, (..., d_out)."""
    x = xi
    for layer in params[:-1]:
        x = celu(x @ layer["W"] + layer["b"], alpha)
    return x @ params[-1]["W"] + params[-1]["b"]
