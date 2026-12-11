"""Figure for the README: training curve, test-loss distribution, |a_NN - a*| over the moduli plane.

    python make_figure.py --run runs/main --gt data/ground_truth.npz --out figs/results.png
"""
import argparse, json, os
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sftnn.network import accessory_nn
from sftnn.strebel import strebel_loss
from sftnn.sampling import sample_moduli
from train import load_params

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="runs/main")
ap.add_argument("--gt", default="data/ground_truth.npz")
ap.add_argument("--out", default="figs/results.png")
args = ap.parse_args()

log = json.load(open(os.path.join(args.run, "log.json")))
p = load_params(os.path.join(args.run, "best_params.npz"))
nn = jax.jit(lambda x: accessory_nn(p, x))
test = jnp.asarray(sample_moduli(10_000, seed=12345))
lt = np.asarray(jax.jit(jax.vmap(strebel_loss))(nn(test), test))
gt = np.load(args.gt)
err = np.abs(np.asarray(nn(jnp.asarray(gt["xi"]))) - gt["a"])

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
e = [r["epoch"] for r in log]
ax[0].semilogy(e, [r["train"] for r in log], label="train (mean)")
ax[0].semilogy(e, [r["val_mean"] for r in log], label="val (mean)")
ax[0].semilogy(e, [r["val_median"] for r in log], label="val (median)")
ax[0].set_xlabel("epoch"); ax[0].set_title("Strebel loss"); ax[0].legend()
ax[1].hist(np.log10(lt), bins=60, color="C2")
ax[1].set_xlabel(r"$\log_{10}\mathcal{L}_w$"); ax[1].set_title(r"test loss, $10^4$ moduli")
sc = ax[2].scatter(gt["xi"].real, gt["xi"].imag, c=np.log10(err), s=14, cmap="viridis")
for c0 in (0, 1):
    ax[2].add_patch(plt.Circle((c0, 0), 0.2, fill=False, ls="--", color="gray"))
ax[2].set_aspect("equal"); ax[2].set_xlabel(r"Re $\xi$"); ax[2].set_ylabel(r"Im $\xi$")
ax[2].set_title(r"$\log_{10}|a_{NN}(\xi)-a^*(\xi)|$ (300 held-out)")
fig.colorbar(sc, ax=ax[2])
fig.tight_layout()
os.makedirs(os.path.dirname(args.out), exist_ok=True)
fig.savefig(args.out, dpi=130)
print("saved", args.out)
