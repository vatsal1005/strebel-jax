"""v4 from the neural-network pipeline of Erbin et al. (Sec. 3.3), and the same estimators with
exact ingredients.

    python evaluate_v4.py                 # network pipeline (trapezoid, 5 Monte Carlo runs): ~10 min
    python evaluate_v4.py --exact-grid    # also exact Theta and mu on the paper's grid: ~35 min more

Finished stages and grid blocks are kept in runs/v4/, so an interrupted run resumes.

Paper's estimators:
  trapezoid    700 x 700 grid on Re xi in [-1.1, 2.1], Im xi in [-2.1, 2.1];
  Monte Carlo  uniform points in the same box, 5 independent runs (mean +- std).
Integrand Theta(xi) mu(xi), mu = (rho_0 rho_1 rho_xi rho_oo)^-2, with Theta from the indicator
network and the radii computed from the accessory network's a(xi). The exact-grid variant uses
a*(xi) from Gauss-Newton and Theta from the traced critical graph at every grid point with
Im xi > 0 (the exact Theta and mu are symmetric under xi -> conj xi, and so is the grid); the
networks, which are not exactly symmetric, are evaluated on both halves. Swapping one network
at a time for its exact counterpart separates the error of the grid from that of each network.
Writes runs/v4/nn_pipeline.json.
"""
import argparse, json, os, time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from sftnn.network import accessory_nn
from sftnn import indicator
from sftnn.exact import mu_many, solve_many, graph_data
from train import load_params

RE, IM, N = (-1.1, 2.1), (-2.1, 2.1), 700


def grid():
    x = np.linspace(*RE, N)
    y = np.linspace(*IM, N)
    wx = np.full(N, x[1] - x[0]); wx[[0, -1]] /= 2
    wy = np.full(N, y[1] - y[0]); wy[[0, -1]] /= 2
    X, Y = np.meshgrid(x, y, indexing="ij")
    return (X + 1j * Y).ravel(), np.outer(wx, wy).ravel()


def nn_parts(acc, ind, xi, chunk=50_000):
    a = np.concatenate([np.asarray(jax.jit(jax.vmap(lambda x: accessory_nn(acc, x)))(jnp.asarray(xi[i:i + chunk])))
                        for i in range(0, len(xi), chunk)])
    z = np.concatenate([np.asarray(jax.jit(indicator.logit)(ind, jnp.asarray(xi[i:i + chunk])))
                        for i in range(0, len(xi), chunk)])
    return a, (z > 0)


OUT, BLOCKS, BLOCK = "runs/v4/nn_pipeline.json", "runs/v4/exact_grid", 10_000


def save(out):
    os.makedirs("runs/v4", exist_ok=True)
    with open(OUT + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(OUT + ".tmp", OUT)


def exact_block(acc, ind, xu):
    """Exact a*, Theta and mu, and the networks' a, Theta and mu, on one block of grid points."""
    a0, th_nn = nn_parts(acc, ind, xu)
    a_ex, res, nf = solve_many(xu, a0, chunk=1000)
    _, _, th_ex = graph_data(a_ex, xu)
    th_ex = th_ex.astype(bool)
    both = th_ex | th_nn
    mu_ex = np.zeros(len(xu)); mu_ex[both] = mu_many(a_ex[both], xu[both])
    mu_nn = np.zeros(len(xu)); mu_nn[both] = mu_many(a0[both], xu[both])
    return dict(a_ex=a_ex, res=res, nf=nf, th_ex=th_ex, th_nn=th_nn, mu_ex=mu_ex, mu_nn=mu_nn)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact-grid", action="store_true")
    ap.add_argument("--mc-points", type=int, default=2_000_000)
    ap.add_argument("--mc-runs", type=int, default=5)
    args = ap.parse_args(argv)
    acc = load_params("runs/main/best_params.npz")
    ind = load_params("runs/indicator/best_params.npz")
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}   # resume: finished stages are kept
    xi, w = grid()

    # trapezoid, network ingredients
    if "trapezoid_nn" not in out:
        t = time.time()
        a, th = nn_parts(acc, ind, xi)
        mu = np.zeros(len(xi))
        mu[th] = mu_many(a[th], xi[th])
        out["trapezoid_nn"] = float(2 / np.pi * np.sum(w * mu))
        out["grid_points_in_V_nn"] = int(th.sum())
        save(out)
        print(f"trapezoid, networks: v4 = {out['trapezoid_nn']:.6f} ({time.time() - t:.0f} s)", flush=True)

    # Monte Carlo, network ingredients (one random stream; finished runs are skipped on resume)
    area = (RE[1] - RE[0]) * (IM[1] - IM[0])
    rng = np.random.default_rng(2024)
    runs = out.get("mc_nn_runs", [])
    for r in range(args.mc_runs):
        z = rng.uniform(*RE, args.mc_points) + 1j * rng.uniform(*IM, args.mc_points)
        if r < len(runs):
            continue
        a, th = nn_parts(acc, ind, z)
        f = np.zeros(len(z))
        f[th] = mu_many(a[th], z[th])
        runs.append(2 / np.pi * area * f.mean())
        out["mc_nn_runs"] = runs
        save(out)
        print(f"Monte Carlo run {r}: {runs[-1]:.4f} ({th.sum()} points in V)", flush=True)
    out["mc_nn_mean"], out["mc_nn_std"] = float(np.mean(runs)), float(np.std(runs, ddof=1))
    save(out)

    if args.exact_grid:
        # The exact Theta and mu are symmetric under xi -> conj(xi), and so is the grid (no point
        # on the real axis): solve on the upper half only. Blocks are cached for resuming.
        up = xi.imag > 0
        xu, wu = xi[up], w[up]
        os.makedirs(BLOCKS, exist_ok=True)
        parts = []
        for b, s0 in enumerate(range(0, len(xu), BLOCK)):
            path = f"{BLOCKS}/block_{b:03d}.npz"
            if not os.path.exists(path):
                t = time.time()
                np.savez(path + ".tmp.npz", **exact_block(acc, ind, xu[s0:s0 + BLOCK]))
                os.replace(path + ".tmp.npz", path)
                print(f"exact grid block {b}: {time.time() - t:.0f} s", flush=True)
            parts.append(dict(np.load(path)))
        cat = lambda k: np.concatenate([np.atleast_1d(p[k]) for p in parts])
        a_ex, th_ex, th_nn, mu_ex, mu_nn, res = (cat(k) for k in ("a_ex", "th_ex", "th_nn", "mu_ex", "mu_nn", "res"))
        th_ex, th_nn = th_ex.astype(bool), th_nn.astype(bool)
        # Lower half: the exact Theta and mu are conjugation-symmetric, the networks are not, so
        # evaluate the networks at the mirror points xl = conj(xu) (same weights).
        xl = np.conj(xu)
        a_nl, th_nl = nn_parts(acc, ind, xl)
        need = th_nl & ~(th_ex | th_nn)                 # mu_ex not yet computed at these points
        mu_ex = mu_ex.copy(); mu_ex[need] = mu_many(a_ex[need], xu[need])
        mu_nl = np.zeros(len(xl)); m = th_ex | th_nl
        mu_nl[m] = mu_many(a_nl[m], xl[m])
        T = lambda th_u, mu_u, th_l, mu_l: float(2 / np.pi * (np.sum(wu * th_u * mu_u) + np.sum(wu * th_l * mu_l)))
        out["trapezoid_exact"] = T(th_ex, mu_ex, th_ex, mu_ex)
        out["trapezoid_theta_exact_mu_nn"] = T(th_ex, mu_nn, th_ex, mu_nl)
        out["trapezoid_theta_nn_mu_exact"] = T(th_nn, mu_ex, th_nl, mu_ex)
        out["trapezoid_nn_check"] = T(th_nn, mu_nn, th_nl, mu_nl)        # = trapezoid_nn
        out["trapezoid_nn_upper_half_x2"] = T(th_nn, mu_nn, th_nn, mu_nn)
        out["trapezoid_nn_lower_half_x2"] = T(th_nl, mu_nl, th_nl, mu_nl)
        out["grid_points_in_V_exact"] = int(2 * th_ex.sum())
        out["grid_nn_in_exact_out"] = int(np.sum(th_nn & ~th_ex) + np.sum(th_nl & ~th_ex))
        out["grid_nn_out_exact_in"] = int(np.sum(~th_nn & th_ex) + np.sum(~th_nl & th_ex))
        rel = np.concatenate([mu_nn[th_ex] / mu_ex[th_ex] - 1, mu_nl[th_ex] / mu_ex[th_ex] - 1])
        wt = np.concatenate([(wu * mu_ex)[th_ex]] * 2)
        out["mu_nn_rel_err_median_abs"] = float(np.median(np.abs(rel)))   # pointwise, over grid points in V
        out["mu_nn_rel_err_p90_abs"] = float(np.percentile(np.abs(rel), 90))
        out["mu_nn_rel_err_weighted_mean"] = float(np.sum(wt * rel) / np.sum(wt))
        # How much the trapezoid's error depends on where the grid points fall: the interleaved
        # sub-grids F[r::k, s::k] (spacing k h, k^2 offsets) of the exact integrand. Their mean is
        # the full-grid value; their scatter around v4 measures the placement-dependent error.
        if os.path.exists("runs/v4/ground_truth.json"):
            gt = json.load(open("runs/v4/ground_truth.json"))
            v4 = max(gt["runs"], key=lambda r: (r["levels"], r["method"] == "slices"))["v4"]
            F = np.zeros((N, N))
            F[(xi.imag > 0).reshape(N, N)] = np.where(th_ex, mu_ex, 0.0)
            F[:, :N // 2] = F[:, N // 2:][:, ::-1]                    # lower half by symmetry
            cell = (RE[1] - RE[0]) / (N - 1) * (IM[1] - IM[0]) / (N - 1)
            out["trapezoid_exact_error"] = out["trapezoid_exact"] - v4
            # where the indicator network errs: distance (in grid cells) to the exact boundary
            upm = (xi.imag > 0).reshape(N, N)
            E = np.zeros((N, N), bool); E[upm] = th_ex; E[:, :N // 2] = E[:, N // 2:][:, ::-1]
            L = np.zeros((N, N), bool); L[upm] = th_nn
            T_ = np.zeros((N, N), bool); T_[upm] = th_nl; L[:, :N // 2] = T_[:, N // 2:][:, ::-1]
            near = np.zeros_like(E)
            for di in range(-2, 3):
                for dj in range(-2, 3):
                    near |= np.roll(np.roll(E, di, 0), dj, 1) != E
            out["nn_label_errors"] = int(np.sum(L != E))
            out["nn_label_errors_within_2_cells_of_boundary"] = int(np.sum((L != E) & near))
            out["subgrid_rms_error"] = {}
            for k in (3, 4, 5, 7):
                e = [2 / np.pi * k * k * cell * F[r::k, s::k].sum() - v4 for r in range(k) for s in range(k)]
                out["subgrid_rms_error"][str(k)] = float(np.sqrt(np.mean(np.square(e))))
        out["exact_grid_max_residual"] = float(res.max())
        out["exact_grid_points_residual_above_1e-12"] = int(np.sum(res > 1e-12))
        out["exact_grid_points_residual_above_1e-12_in_V"] = int(np.sum((res > 1e-12) & th_ex))
        out["exact_grid_fallbacks"] = int(sum(int(p["nf"]) for p in parts))
        save(out)
        print(f"trapezoid, exact: v4 = {out['trapezoid_exact']:.6f}", flush=True)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
