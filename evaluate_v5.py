"""Five punctures: v5 by Monte Carlo, with the networks and with exact ingredients.

    python evaluate_v5.py                    # after make_indicator_data5.py and train_indicator.py

With draws xi ~ density5 (sftnn.sampling.cauchy5, untruncated) and Theta = 0 outside D,

    int_{V05} mu d^2xi_1 d^2xi_2 = E[ Theta mu / density5 ],
    v5 = -(2/pi^2) E[...],   kappa^2 V_{t^5} = -v5/5! = E[...] / (60 pi^2).

1. Exact ingredients (A*, traced Theta, exact mu) on the labelled sets of
   make_indicator_data5.py: an independent check of the prism-cell value (make_v5.py).
2. On the same draws, each network ingredient swapped in one at a time (paired differences have
   far smaller Monte Carlo error than either estimate), and the accessory network followed by
   --newton Gauss-Newton steps at fixed xi.
3. Both networks on fresh draws (--draws, seeds 100, 101, ...), as Erbin et al. do for n = 4.
Writes runs/v5/mc.json (--out). The Gauss-Newton results and the fresh runs are cached under
runs/v5/cache_<hash of the two networks>/, so an interrupted run resumes.
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from sftnn import general as G
from sftnn import quintic as Q
from sftnn.network import accessory_nn_vec
from sftnn.indicator import logit
from sftnn.sampling import cauchy5, in_domain5, density5
from train import load_params

_net = jax.jit(accessory_nn_vec)
_log_radii = jax.jit(jax.vmap(lambda A, xi: G.log_radii(A, G.punctures(xi))))
_logit = jax.jit(logit)


def mu_of(A, xi, chunk=4000):
    out = [np.asarray(_log_radii(jnp.asarray(A[s:s + chunk]), jnp.asarray(xi[s:s + chunk]))).sum(axis=1)
           for s in range(0, len(xi), chunk)]
    return np.exp(-2 * np.concatenate(out))


def nets_on(xi, acc, ind, chunk=4000):
    """A_NN, mu from A_NN, Theta_NN at the moduli xi (inside D)."""
    A = np.concatenate([np.asarray(_net(acc, jnp.asarray(xi[s:s + chunk]))) for s in range(0, len(xi), chunk)])
    th = np.concatenate([np.asarray(_logit(ind, jnp.asarray(xi[s:s + chunk]))) > 0 for s in range(0, len(xi), chunk)])
    return A, mu_of(A, xi), th.astype(float)


def newton_from(A0, xi, iters, chunk=500):
    """iters undamped Gauss-Newton steps at fixed xi from A0 (sftnn.quintic); rows where a step
    gives a non-finite mu keep A0. Returns (A, number of rows kept)."""
    A = np.concatenate([Q.solve_many(xi[s:s + chunk], A0[s:s + chunk], xi[s:s + chunk], n_steps=1, iters=iters)[0]
                        for s in range(0, len(xi), chunk)])
    bad = ~np.all(np.isfinite(A), axis=1)
    if (~bad).any():
        bad[~bad] = ~np.isfinite(mu_of(A[~bad], xi[~bad]))
    A[bad] = A0[bad]
    return A, int(bad.sum())


def mc(values_inside, inside, density_inside):
    """Mean and standard error of Theta mu / density over all draws (zero outside D)."""
    f = np.zeros(len(inside))
    f[inside] = values_inside / density_inside
    return f.mean(), f.std(ddof=1) / np.sqrt(len(f)), f


def to_k(m):
    return m / (60 * np.pi ** 2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", default="runs/main5b/best_params.npz")
    ap.add_argument("--ind", default="runs/indicator5/best_params.npz")
    ap.add_argument("--draws", type=int, default=1_000_000)
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--sets", default="train,val,test,mc")
    ap.add_argument("--theta-sets", default="test,mc", help="sets on which the vertex-region network is "
                    "compared: not those it was trained or selected on")
    ap.add_argument("--out", default="runs/v5/mc.json")
    ap.add_argument("--newton", type=int, default=1, help="also: the accessory network followed by this many "
                    "Gauss-Newton steps, on the labelled draws (0: skip)")
    args = ap.parse_args(argv)
    acc, ind = load_params(args.acc), load_params(args.ind)
    h = hashlib.md5(open(args.acc, "rb").read() + open(args.ind, "rb").read()).hexdigest()[:10]
    cache = f"runs/v5/cache_{h}"
    os.makedirs(cache, exist_ok=True)
    out = {"paired": {}, "fresh": []}

    # 1-2: labelled draws, exact vs network ingredients on the same draws
    keys = ("exact", "A_nn", "theta_nn", "both_nn") + (("A_newton",) if args.newton else ())
    F = {k: {} for k in keys}
    sets = args.sets.split(",")
    tsets = [n for n in sets if n in args.theta_sets.split(",")]
    n_kept = 0
    n_fail = n_ok = wrong_in = wrong_out = n_fail_box = n_fail_near = n_fail_near_in = 0
    ext = json.load(open("runs/v5/region.json"))["extremes"]  # a box that contains V05 (v5_region.py)
    errs, rels, errs_nw, rels_nw = [], [], [], []
    for name in sets:
        d = np.load(f"data/indicator5_{name}.npz")
        inside, xi, ok = d["inside"], d["xi"], d["ok"]
        n_fail += int(np.sum(~ok))
        box = ((np.max(np.abs(xi - 0.5), axis=1) <= ext["max_dist_from_half"])
               & (np.min(np.abs(xi), axis=1) >= ext["min_abs"]) & (np.min(np.abs(xi - 1), axis=1) >= ext["min_abs_minus_1"])
               & (np.abs(xi[:, 0] - xi[:, 1]) >= ext["min_gap"]))
        near = ~ok & (d["res"] < 1e-10) & np.isfinite(d["girth"])  # failed only the 1e-12 tolerance
        n_fail_box += int(np.sum(~ok & box))
        n_fail_near += int(near.sum())
        n_fail_near_in += int(np.sum(near & (d["theta"] > 0)))
        th = np.where(ok, d["theta"], 0).astype(float)
        mu = np.where(ok, d["mu"], 0.0)
        A_nn, mu_nn, th_nn = nets_on(xi, acc, ind)
        dens = d["density"]
        # unresolved labels (ok = False) count as Theta = 0 in every column, so that paired
        # differences compare the same draws
        cols = [("exact", th * mu), ("A_nn", th * mu_nn), ("theta_nn", th_nn * mu),
                ("both_nn", np.where(ok, th_nn * mu_nn, 0.0))]
        if args.newton:
            cf = f"{cache}/newton{args.newton}_{name}.npz"
            if not os.path.exists(cf):
                np.savez(cf, *newton_from(A_nn, xi, args.newton))
            c = np.load(cf)
            A_nw, kept = c["arr_0"], int(c["arr_1"])
            n_kept += kept
            mu_nw = mu_of(A_nw, xi)
            cols.append(("A_newton", th * mu_nw))
        for k, v in cols:
            F[k][name] = mc(v, inside, dens)[2]
        err = np.abs(A_nn - d["A"])[ok].max(axis=1)
        agree = np.mean(((th_nn > 0.5) == (d["theta"] > 0))[ok])
        print(f"{name}: |A_nn - A*| median {np.median(err):.2e}, max {err.max():.2e}; "
              f"Theta agreement in D {agree:.5f}", flush=True)
        sel = ok & (d["theta"] > 0)  # labelled moduli in V05: relative error of mu from A_nn
        errs.append(err)
        rels.append(mu_nn[sel] / d["mu"][sel] - 1)
        if args.newton:
            errs_nw.append(np.abs(A_nw - d["A"])[ok].max(axis=1))
            rels_nw.append(mu_nw[sel] / d["mu"][sel] - 1)
        if name in tsets:
            n_ok += int(ok.sum())
            wrong_in += int(np.sum(ok & (th_nn > 0.5) & (d["theta"] == 0)))
            wrong_out += int(np.sum(ok & (th_nn < 0.5) & (d["theta"] > 0)))
    errs, rels = np.concatenate(errs), np.abs(np.concatenate(rels))
    out["accessory_nn"] = {"A_err_median": float(np.median(errs)), "A_err_p90": float(np.quantile(errs, 0.9)),
                           "A_err_max": float(errs.max()), "in_V05": len(rels),
                           "mu_rel_err_median": float(np.median(rels)), "mu_rel_err_p90": float(np.quantile(rels, 0.9))}
    out["indicator_nn"] = {"sets": tsets, "labelled_in_D": n_ok, "wrongly_inside": wrong_in, "wrongly_outside": wrong_out}
    if tsets:  # the theta_nn - exact difference, split into what the wrongly inside draws add and
        # what the wrongly outside draws remove (kappa^2 V units)
        dth = np.concatenate([F["theta_nn"][n] - F["exact"][n] for n in tsets])
        out["indicator_nn"]["wrongly_inside_adds"] = to_k(dth[dth > 0].sum() / len(dth))
        out["indicator_nn"]["wrongly_outside_removes"] = to_k(dth[dth < 0].sum() / len(dth))
    print("accessory network:", json.dumps(out["accessory_nn"]), flush=True)
    print("vertex-region network:", json.dumps(out["indicator_nn"]), flush=True)
    def paired(k, names):
        f, base = np.concatenate([F[k][n] for n in names]), np.concatenate([F["exact"][n] for n in names])
        diff = f - base
        return {"sets": names, "draws": len(f), "kappa2_V5": to_k(f.mean()), "stderr": to_k(f.std(ddof=1) / np.sqrt(len(f))),
                "minus_exact": to_k(diff.mean()), "minus_exact_stderr": to_k(diff.std(ddof=1) / np.sqrt(len(f)))}
    # the accessory network never saw these draws; the vertex-region network is compared on tsets only
    for k, names in [(k, sets) for k in keys if k not in ("theta_nn", "both_nn")] + \
                    [("exact_on_theta_sets", tsets), ("theta_nn", tsets), ("both_nn", tsets)]:
        out["paired"][k] = paired("exact" if k == "exact_on_theta_sets" else k, names)
        print(k, json.dumps(out["paired"][k]), flush=True)
    out["labelled_failures"] = {"total": n_fail, "inside_box_of_V05": n_fail_box,
                                "residual_below_1e-10": n_fail_near, "of_these_in_V05": n_fail_near_in}
    print("failed labels:", json.dumps(out["labelled_failures"]), flush=True)
    if args.newton:
        e, r = np.concatenate(errs_nw), np.abs(np.concatenate(rels_nw))
        out["newton"] = {"steps": args.newton, "kept_network_guess": n_kept, "A_err_median": float(np.median(e)),
                         "A_err_p90": float(np.quantile(e, 0.9)), "A_err_max": float(e.max()),
                         "mu_rel_err_median": float(np.median(r)), "mu_rel_err_p90": float(np.quantile(r, 0.9))}
        print("Gauss-Newton from the network:", json.dumps(out["newton"]), flush=True)

    # 3: both networks on fresh draws
    for r in range(args.runs):
        cf = f"{cache}/fresh_{100 + r}_{args.draws}.json"
        if os.path.exists(cf):
            rec = json.load(open(cf))
        else:
            t = time.time()
            xi_all = cauchy5(args.draws, np.random.default_rng(100 + r))
            inside = in_domain5(xi_all)
            xi = xi_all[inside]
            _, mu_nn, th_nn = nets_on(xi, acc, ind)
            m, se, _ = mc(th_nn * mu_nn, inside, density5(xi))
            rec = {"seed": 100 + r, "draws": args.draws, "kappa2_V5": to_k(m), "stderr": to_k(se),
                   "v5_EF_sign": -2 / np.pi ** 2 * m, "seconds": time.time() - t}
            json.dump(rec, open(cf, "w"))
        out["fresh"].append(rec)
        print(json.dumps(rec), flush=True)
    ks = np.array([r["kappa2_V5"] for r in out["fresh"]])
    if len(ks):
        out["fresh_mean"] = {"kappa2_V5": ks.mean(), "stderr": float(np.sqrt(np.sum([r["stderr"] ** 2 for r in out["fresh"]])) / len(ks)),
                             "v5_EF_sign": -120 * ks.mean()}
        print("fresh draws, all runs:", json.dumps(out["fresh_mean"]), flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
