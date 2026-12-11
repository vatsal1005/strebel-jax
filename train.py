"""Unsupervised training of the accessory-parameter network on the Strebel loss (float64).

    python train.py --epochs 150 --out runs/main

Defaults follow Table 5 of arXiv:2211.09129 (AdamW, base lr 4e-4, weight decay 8e-5,
global-norm clip 6, batch 32, linear warm-up over 20 then x0.94 every 5), with warm-up and
decay counted in epochs rather than optimizer steps. That schedule needs ~700 epochs to reach
the lr ~ 1e-7 regime the paper describes; the run reported in the README uses the compressed
schedule

    python train.py --batch 128 --warmup 5 --period 1 --epochs 150 --out runs/main
"""
import argparse, json, os, pickle, time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import optax

from sftnn.network import init_params, accessory_nn
from sftnn.strebel import strebel_loss, FAST
from sftnn.sampling import sample_moduli


def batch_loss(params, xi):
    a = accessory_nn(params, xi)
    return jnp.mean(jax.vmap(lambda a_, x_: strebel_loss(a_, x_, FAST))(a, xi))


def per_sample_loss(params, xi):
    a = accessory_nn(params, xi)
    return jax.vmap(lambda a_, x_: strebel_loss(a_, x_, FAST))(a, xi)


def lr_at_epoch(e, base=4e-4, warmup=20, decay=0.94, period=5):
    """Linear warm-up for `warmup` epochs, then x`decay` every `period` epochs."""
    if e < warmup:
        return base * (e + 1) / warmup
    return base * decay ** ((e - warmup) // period)


def save_params(path, params):
    flat = {f"{i}_{k}": np.asarray(v) for i, layer in enumerate(params) for k, v in layer.items()}
    np.savez(path, **flat)


def load_params(path):
    d = np.load(path)
    n = len({k.split("_")[0] for k in d.files})
    return [{"W": jnp.asarray(d[f"{i}_W"]), "b": jnp.asarray(d[f"{i}_b"])} for i in range(n)]


def _save_checkpoint(path, **state):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(jax.device_get(state), f)
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written checkpoint


def _run_args(args):
    """Arguments that define the run; --epochs may be raised on --resume."""
    return {k: v for k, v in vars(args).items() if k not in ("resume", "epochs")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n-train", type=int, default=100_000)
    ap.add_argument("--n-val", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--period", type=int, default=5)
    ap.add_argument("--decay", type=float, default=0.94)
    ap.add_argument("--out", default="runs/main")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/checkpoint.pkl if present")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "checkpoint.pkl")

    train = jnp.asarray(sample_moduli(args.n_train, seed=args.seed))
    val = jnp.asarray(sample_moduli(args.n_val, seed=args.seed + 1))

    sched = lambda e: lr_at_epoch(e, args.lr, args.warmup, args.decay, args.period)
    opt = optax.chain(
        optax.clip_by_global_norm(6.0),
        optax.inject_hyperparams(optax.adamw)(learning_rate=sched(0), weight_decay=8e-5),
    )

    @jax.jit
    def step(params, state, xi):
        loss, g = jax.value_and_grad(batch_loss)(params, xi)
        g = jax.tree.map(jnp.conj, g)  # JAX returns conj of the descent direction for complex params
        upd, state = opt.update(g, state, params)
        return optax.apply_updates(params, upd), state, loss

    val_fn = jax.jit(per_sample_loss)

    rng = np.random.default_rng(args.seed)
    if args.resume and os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as f:
            ck = pickle.load(f)
        if ck["args"] != _run_args(args):
            raise SystemExit("checkpoint was written with different arguments (only --epochs may change)")
        params, state = jax.tree.map(jnp.asarray, ck["params"]), jax.tree.map(jnp.asarray, ck["opt_state"])
        rng.bit_generator.state = ck["rng"]
        start, best, since, log = ck["epoch"] + 1, ck["best"], ck["since"], ck["log"]
        print(f"resuming after epoch {ck['epoch']}", flush=True)
    else:
        params = init_params(jax.random.PRNGKey(args.seed))
        state = opt.init(params)
        start, best, since, log = 0, np.inf, 0, []
        with open(os.path.join(args.out, "args.json"), "w") as f:
            json.dump({k: v for k, v in vars(args).items() if k != "resume"}, f, indent=1)

    nb = args.n_train // args.batch
    for epoch in range(start, args.epochs):
        if since >= args.patience:
            break
        state[1].hyperparams["learning_rate"] = jnp.asarray(sched(epoch))
        perm = rng.permutation(args.n_train)
        t0, tot = time.time(), 0.0
        for b in range(nb):
            params, state, loss = step(params, state, train[perm[b * args.batch:(b + 1) * args.batch]])
            tot += float(loss)
        vl = np.concatenate([np.asarray(val_fn(params, val[i:i + 1000])) for i in range(0, args.n_val, 1000)])
        rec = {"epoch": epoch, "lr": sched(epoch), "train": tot / nb, "val_mean": float(vl.mean()),
               "val_median": float(np.median(vl)), "sec": time.time() - t0}
        log.append(rec)
        print(json.dumps(rec), flush=True)
        if rec["val_mean"] < best:
            best, since = rec["val_mean"], 0
            save_params(os.path.join(args.out, "best_params.npz"), params)
        else:
            since += 1
        with open(os.path.join(args.out, "log.json"), "w") as f:
            json.dump(log, f)
        _save_checkpoint(ckpt_path, epoch=epoch, params=params, opt_state=state, rng=rng.bit_generator.state,
                         best=best, since=since, log=log,
                         args=_run_args(args))
    return params


if __name__ == "__main__":
    main()
