"""Labelled moduli for the indicator network: Theta from the traced critical graph.

    python make_indicator_data.py      # ~17 min on 4 CPU cores

Moduli are sampled as for the accessory network (disk |xi - 1/2| <= 2 minus |xi|, |xi - 1| < 0.2):
1e5 training, 1e4 validation and 1e4 test points (seeds 10, 11, 12). For each, a*(xi) is
polished by Gauss-Newton from the trained accessory network's guess, the critical graph is
traced, and Theta = [girth >= 2 pi]. Writes data/indicator.npz.
"""
import time
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from sftnn.sampling import sample_moduli
from sftnn.network import accessory_nn
from sftnn.exact import solve_many, graph_data
from train import load_params


def label(xi, net):
    a0 = np.asarray(jax.jit(jax.vmap(lambda x: accessory_nn(net, x)))(jnp.asarray(xi)))
    a, res, n_fallback = solve_many(xi, a0)
    L, g, theta = graph_data(a, xi)
    assert np.all(np.abs(L.sum(axis=1) - 4 * np.pi) < 1e-11), "edge lengths must sum to 4 pi"
    return a, res, g, theta, n_fallback


def main():
    net = load_params("runs/main/best_params.npz")
    out = {}
    for name, n, seed in (("train", 100_000, 10), ("val", 10_000, 11), ("test", 10_000, 12)):
        t = time.time()
        xi = sample_moduli(n, seed=seed)
        a, res, g, theta, nf = label(xi, net)
        out[f"xi_{name}"], out[f"theta_{name}"], out[f"girth_{name}"] = xi, theta, g.astype(np.float32)
        print(f"{name}: {n} moduli, Theta=1 fraction {theta.mean():.4f}, max residual {res.max():.1e}, "
              f"continuation fallbacks {nf}, {time.time() - t:.0f} s", flush=True)
    np.savez_compressed("data/indicator.npz", **out)


if __name__ == "__main__":
    main()
