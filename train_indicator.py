"""Supervised training of the indicator network on labels from the traced critical graph.

    python train_indicator.py --out runs/indicator

Defaults follow Table 5 of arXiv:2211.09129 for the indicator network: hidden layers
[512, 32, 8, 8], ELU(0.25), AdamW (lr 7e-5, weight decay 1.5e-3), global-norm clip 4,
batch 64, lr x0.99 every 5 (counted in epochs here, as for the accessory network), early
stopping with patience 100 epochs on the validation loss.
"""
import argparse, json, os, time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import optax

from sftnn.indicator import init_params, bce, logit
from train import save_params


def accuracy(params, xi, y, chunk=20_000):
    f = jax.jit(logit)
    z = np.concatenate([np.asarray(f(params, jnp.asarray(xi[i:i + chunk]))) for i in range(0, len(xi), chunk)])
    return float(np.mean((z > 0) == (y > 0)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/indicator.npz")
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=7e-5)
    ap.add_argument("--decay", type=float, default=0.99)
    ap.add_argument("--period", type=int, default=5)
    ap.add_argument("--weight-decay", type=float, default=1.5e-3)
    ap.add_argument("--clip", type=float, default=4.0)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/indicator")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    d = np.load(args.data)
    xtr, ytr = jnp.asarray(d["xi_train"]), jnp.asarray(d["theta_train"], dtype=jnp.float64)
    xva, yva = jnp.asarray(d["xi_val"]), jnp.asarray(d["theta_val"], dtype=jnp.float64)

    sched = lambda e: args.lr * args.decay ** (e // args.period)
    opt = optax.chain(optax.clip_by_global_norm(args.clip),
                      optax.inject_hyperparams(optax.adamw)(learning_rate=sched(0), weight_decay=args.weight_decay))
    params = init_params(jax.random.PRNGKey(args.seed))
    state = opt.init(params)

    @jax.jit
    def epoch_steps(params, state, perm):
        def body(carry, idx):
            p, s = carry
            loss, g = jax.value_and_grad(bce)(p, xtr[idx], ytr[idx])
            upd, s = opt.update(g, s, p)
            return (optax.apply_updates(p, upd), s), loss
        (params, state), losses = jax.lax.scan(body, (params, state), perm)
        return params, state, jnp.mean(losses)

    val_loss = jax.jit(bce)
    rng = np.random.default_rng(args.seed)
    n, nb = len(ytr), len(ytr) // args.batch
    best, since, log = np.inf, 0, []
    for epoch in range(args.epochs):
        if since >= args.patience:
            break
        state[1].hyperparams["learning_rate"] = jnp.asarray(sched(epoch))
        perm = jnp.asarray(rng.permutation(n)[:nb * args.batch].reshape(nb, args.batch))
        t0 = time.time()
        params, state, tl = epoch_steps(params, state, perm)
        vl = float(val_loss(params, xva, yva))
        rec = {"epoch": epoch, "lr": sched(epoch), "train_bce": float(tl), "val_bce": vl, "sec": time.time() - t0}
        if epoch % 10 == 0:
            rec["val_acc"] = accuracy(params, np.asarray(xva), np.asarray(yva))
        log.append(rec)
        print(json.dumps(rec), flush=True)
        if vl < best:
            best, since = vl, 0
            save_params(os.path.join(args.out, "best_params.npz"), params)
        else:
            since += 1
        with open(os.path.join(args.out, "log.json"), "w") as f:
            json.dump(log, f)
    return params


if __name__ == "__main__":
    main()
