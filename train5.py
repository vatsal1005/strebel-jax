"""Five punctures: unsupervised training of the accessory network on the Strebel loss (float64).

    python train5.py --out runs/main5

The network of train.py with two complex inputs (xi_1, xi_2) and two complex outputs (a_0, a_1)
(sftnn.network.accessory_nn_vec), trained on the general-n weighted Strebel loss over the 15
pairs of zeros (sftnn.general.strebel_loss, FAST rule). Moduli from sftnn.sampling.sample_moduli5.
Optimizer and the compressed schedule as in the README's n = 4 run: AdamW, base lr 4e-4, weight
decay 8e-5, global-norm clip 6, batch 128, warm-up 5 epochs, then x0.94 every epoch.
--init continues from saved parameters with a fresh optimizer and schedule (a second stage).
--hold keeps the base rate for that many epochs after the warm-up before the decay starts.
--ema keeps an exponential moving average of the parameters (decay per step); the average is
then what is validated, checkpointed as best_params.npz, and used downstream.
"""
import argparse, json, os, pickle, time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import optax

from sftnn.network import init_params, accessory_nn_vec
from sftnn import general as G
from sftnn.strebel import FAST
from sftnn.sampling import sample_moduli5
from train import lr_at_epoch, save_params, load_params, _save_checkpoint, _run_args


def loss_one(A, xi):
    return G.strebel_loss(A, G.punctures(xi), FAST)


def batch_loss(params, xi):
    A = accessory_nn_vec(params, xi)
    return jnp.mean(jax.vmap(loss_one)(A, xi))


def per_sample_loss(params, xi):
    return jax.vmap(loss_one)(accessory_nn_vec(params, xi), xi)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--n-train", type=int, default=100_000)
    ap.add_argument("--n-val", type=int, default=5_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--period", type=int, default=1)
    ap.add_argument("--decay", type=float, default=0.94)
    ap.add_argument("--out", default="runs/main5")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/checkpoint.pkl if present")
    ap.add_argument("--init", default=None, help="start from these parameters (a second stage with a "
                    "fresh optimizer and schedule) instead of a random initialisation")
    ap.add_argument("--hold", type=int, default=0, help="epochs at the base rate between warm-up and decay")
    ap.add_argument("--ema", type=float, default=0.0, help="decay per step of the parameter average (0: off)")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "checkpoint.pkl")

    train = jnp.asarray(sample_moduli5(args.n_train, seed=args.seed))
    val = jnp.asarray(sample_moduli5(args.n_val, seed=args.seed + 1))

    def sched(e):
        e = e if e < args.warmup else max(e - args.hold, args.warmup)
        return lr_at_epoch(e, args.lr, args.warmup, args.decay, args.period)
    opt = optax.chain(
        optax.clip_by_global_norm(6.0),
        optax.inject_hyperparams(optax.adamw)(learning_rate=sched(0), weight_decay=8e-5),
    )

    @jax.jit
    def step(params, state, avg, xi):
        loss, g = jax.value_and_grad(batch_loss)(params, xi)
        g = jax.tree.map(jnp.conj, g)  # JAX returns conj of the descent direction for complex params
        upd, state = opt.update(g, state, params)
        params = optax.apply_updates(params, upd)
        avg = jax.tree.map(lambda a, p: args.ema * a + (1 - args.ema) * p, avg, params)
        return params, state, avg, loss

    val_fn = jax.jit(per_sample_loss)

    rng = np.random.default_rng(args.seed)
    # arguments that define the run (--init only when given, so older checkpoints still resume)
    run_args = {k: v for k, v in _run_args(args).items()
                if not ((k == "init" and v is None) or (k in ("hold", "ema") and v == 0))}
    if args.resume and os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as f:
            ck = pickle.load(f)
        if ck["args"] != run_args:
            raise SystemExit("checkpoint was written with different arguments (only --epochs may change)")
        params, state = jax.tree.map(jnp.asarray, ck["params"]), jax.tree.map(jnp.asarray, ck["opt_state"])
        avg = jax.tree.map(jnp.asarray, ck.get("avg", ck["params"]))
        rng.bit_generator.state = ck["rng"]
        start, best, since, log = ck["epoch"] + 1, ck["best"], ck["since"], ck["log"]
        print(f"resuming after epoch {ck['epoch']}", flush=True)
    else:
        params = load_params(args.init) if args.init else init_params(jax.random.PRNGKey(args.seed), d_in=2, d_out=2)
        state = opt.init(params)
        avg = params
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
            params, state, avg, loss = step(params, state, avg, train[perm[b * args.batch:(b + 1) * args.batch]])
            tot += float(loss)
        out = avg if args.ema else params  # what is validated and kept
        vl = np.concatenate([np.asarray(val_fn(out, val[i:i + 1000])) for i in range(0, args.n_val, 1000)])
        rec = {"epoch": epoch, "lr": sched(epoch), "train": tot / nb, "val_mean": float(vl.mean()),
               "val_median": float(np.median(vl)), "sec": time.time() - t0}
        if args.ema:
            vr = np.concatenate([np.asarray(val_fn(params, val[i:i + 1000])) for i in range(0, args.n_val, 1000)])
            rec.update(raw_val_mean=float(vr.mean()), raw_val_median=float(np.median(vr)))
        log.append(rec)
        print(json.dumps(rec), flush=True)
        if rec["val_mean"] < best:
            best, since = rec["val_mean"], 0
            save_params(os.path.join(args.out, "best_params.npz"), out)
        else:
            since += 1
        with open(os.path.join(args.out, "log.json"), "w") as f:
            json.dump(log, f)
        extra = {"avg": avg} if args.ema else {}
        _save_checkpoint(ckpt_path, epoch=epoch, params=params, opt_state=state, rng=rng.bit_generator.state,
                         best=best, since=since, log=log, args=run_args, **extra)
    return params


if __name__ == "__main__":
    main()
