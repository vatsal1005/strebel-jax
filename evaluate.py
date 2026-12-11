"""Evaluate a trained accessory network.

    python evaluate.py --run runs/main --gt data/ground_truth.npz
"""
import argparse, json, os
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from sftnn.network import accessory_nn
from sftnn.strebel import strebel_loss
from sftnn.sampling import sample_moduli
from train import load_params

CHECKPOINTS = {  # (xi, exact a); the last is the paper's Table 3 value, confirmed by sftnn.solver
    "exp(i pi/3)": (np.exp(1j * np.pi / 3), 2 + 2j / np.sqrt(3)),
    "1/2": (0.5 + 0j, 2 + 0j),
    "-0.2+1.5i": (-0.2 + 1.5j, 1.1224508908823694 + 1.2394802008484298j),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/main")
    ap.add_argument("--gt", default="data/ground_truth.npz")
    ap.add_argument("--n-test", type=int, default=10_000)
    ap.add_argument("--n-train", type=int, default=100_000, help="training moduli (as in train.py)")
    ap.add_argument("--seed", type=int, default=0, help="training seed (as in train.py)")
    args = ap.parse_args()
    p = load_params(os.path.join(args.run, "best_params.npz"))
    nn = jax.jit(lambda x: accessory_nn(p, x))
    loss = jax.jit(jax.vmap(strebel_loss))

    def stats(xs):
        l = np.concatenate([np.asarray(loss(nn(xs[i:i + 1000]), xs[i:i + 1000])) for i in range(0, xs.size, 1000)])
        return {"mean": float(l.mean()), "median": float(np.median(l)), "min": float(l.min()),
                "max": float(l.max()), "q90": float(np.quantile(l, 0.9))}

    out = {}
    test = jnp.asarray(sample_moduli(args.n_test, seed=12345))
    out["test_loss"] = stats(test)
    # the paper's Table 2 reports the loss on its training set; same statistic here (FULL rule)
    out["train_loss"] = stats(jnp.asarray(sample_moduli(args.n_train, seed=args.seed)))
    out["checkpoints"] = {}
    for name, (xi, a) in CHECKPOINTS.items():
        an = complex(nn(jnp.array([xi]))[0])
        out["checkpoints"][name] = {"a_exact": [a.real, a.imag], "a_nn": [an.real, an.imag], "abs_err": abs(an - a),
                                    "loss_nn": float(strebel_loss(an, xi)), "loss_exact": float(strebel_loss(a, xi))}
    gt = np.load(args.gt)
    an = np.asarray(nn(jnp.asarray(gt["xi"])))
    err = np.abs(an - gt["a"])
    out["vs_ground_truth"] = {"n": int(err.size), "median": float(np.median(err)), "q90": float(np.quantile(err, 0.9)),
                              "max": float(err.max())}
    # learned symmetries on test moduli whose image stays in the training region
    x = np.asarray(test)
    inside = lambda z: (np.abs(z - 0.5) <= 2) & (np.abs(z) >= 0.2) & (np.abs(z - 1) >= 0.2)
    a0 = np.asarray(nn(test))
    s = {}
    s["conj"] = np.abs(np.asarray(nn(jnp.conj(test))) - np.conj(a0))
    s["1-xi"] = np.abs(np.asarray(nn(1 - test)) - (4 - a0))
    m = inside(1 / x)
    s["1/xi"] = np.abs(np.asarray(nn(jnp.asarray(1 / x[m]))) - a0[m] / x[m])
    out["symmetries"] = {k: {"median": float(np.median(v)), "q90": float(np.quantile(v, 0.9))} for k, v in s.items()}
    print(json.dumps(out, indent=1))
    with open(os.path.join(args.run, "eval.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
