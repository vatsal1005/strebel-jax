"""v5 without networks: the graded product rule of sftnn.v5 on the prism cell, every node solved
by continuation (sftnn.quintic) and checked.

Order of the solves (a comb). For each inner position (triangle, rho, sigma) of the hexagon, the
node with the largest r and smallest s (nearest the centre of the cell) is solved from the
symmetric point; the "spine" then follows s = s_min with r decreasing (toward the corner v of
Delta_s, where two vertical edges shrink together), and from each spine node a "tooth" follows
s increasing at fixed r (toward the wall phi_3 = 0). Every move is between neighbouring nodes
and approaches the walls head-on, so a few continuation steps suffice; moving along a wall
would drag a nearly merged pair of zeros sideways and needs tiny steps.

    python make_v5.py 8 8 6 6          # n_r n_s n_rho n_sig
Results: runs/v5/rule_<sizes>.npz and .json.
"""
import json
import os
import sys
import time

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)

from sftnn import quintic as Q
from sftnn import v5

OUT = "runs/v5"


def run(n_r, n_s, n_rho, n_sig, chunk=256):
    os.makedirs(OUT, exist_ok=True)
    tag = f"rule_{n_r}_{n_s}_{n_rho}_{n_sig}"
    t0 = time.time()
    phis, w_out = v5.outer_nodes(n_r, n_s)                 # index k = i * n_s + j (r_i, s_j)
    inner = v5.inner_nodes(n_rho, n_sig)
    P = len(inner)
    # node coordinates and weights on the (inner position, outer node) grid
    T = np.empty((P, n_r, n_s, 4))
    Wt = np.empty((P, n_r, n_s))
    for p, (tri, rk, sl, wi) in enumerate(inner):
        for i in range(n_r):
            for j in range(n_s):
                k = i * n_s + j
                t, area2 = v5.t_of(phis[k], tri, rk, sl)
                T[p, i, j] = t
                Wt[p, i, j] = 12 * w_out[k] * wi * area2
    # r is increasing in i, s increasing in j: spine = (i = n_r - 1 .. 0, j = 0)
    R0 = Q.cell_solve(T[:, -1, 0], chunk=chunk)
    assert np.all(R0["done"]), np.sum(~R0["done"])
    print(f"{tag}: {P} spine starts in {time.time() - t0:.0f} s", flush=True)
    spine_T = T[:, ::-1, 0][:, 1:]                         # remaining spine targets
    S = Q.sweep(spine_T, (R0["x"], R0["z"], R0["su"], T[:, -1, 0]), chunk=chunk)
    print(f"  spine sweeps: {time.time() - t0:.0f} s, failed rows {np.sum(~S['ok'][:, -1])}", flush=True)
    # spine states for every i (in increasing-r order)
    xs = np.concatenate([S["x"][:, ::-1], R0["x"][:, None]], axis=1)
    zs = np.concatenate([S["z"][:, ::-1], R0["z"][:, None]], axis=1)
    sus = np.concatenate([S["su"][:, ::-1], R0["su"][:, None]], axis=1)
    oks = np.concatenate([S["ok"][:, ::-1], np.ones((P, 1), bool)], axis=1)
    # teeth: for every (p, i), s increasing from j = 0
    teeth_T = T[:, :, 1:].reshape(P * n_r, n_s - 1, 4)
    start = (xs.reshape(P * n_r, 8), zs.reshape(P * n_r, 6), sus.reshape(P * n_r, 9, 4),
             T[:, :, 0].reshape(P * n_r, 4))
    Th = Q.sweep(teeth_T, start, chunk=chunk)
    print(f"  teeth sweeps: {time.time() - t0:.0f} s, failed rows {np.sum(~Th['ok'][:, -1])}", flush=True)
    X = np.concatenate([xs.reshape(P * n_r, 1, 8), Th["x"]], axis=1).reshape(-1, 8)
    Z = np.concatenate([zs.reshape(P * n_r, 1, 6), Th["z"]], axis=1).reshape(-1, 6)
    SU = np.concatenate([sus.reshape(P * n_r, 1, 9, 4), Th["su"]], axis=1).reshape(-1, 9, 4)
    OK = np.concatenate([oks.reshape(P * n_r, 1), Th["ok"]], axis=1).reshape(-1)
    Tf = T.reshape(-1, 4)
    Wf = Wt.reshape(-1)
    # nodes whose sweep failed: solve directly from the symmetric point
    bad = np.flatnonzero(~OK)
    if len(bad):
        Rb = Q.cell_solve(Tf[bad], chunk=chunk)
        X[bad], Z[bad], SU[bad], OK[bad] = Rb["x"], Rb["z"], Rb["su"], Rb["done"]
        print(f"  re-solved {len(bad)} nodes from the symmetric point, still failing {np.sum(~OK[bad])}", flush=True)
    F = Q.finish(Tf, X, Z, SU)
    f = F["mu"] * F["jac"]
    ok = OK & (F["res"] < 1e-10) & np.isfinite(f)
    I = float(np.sum(Wf * f))
    xi = X[:, 0:4:2] + 1j * X[:, 1:4:2]
    np.savez(f"{OUT}/{tag}.npz", T=Tf, W=Wf, f=f, mu=F["mu"], jac=F["jac"], res=F["res"], wmin=F["wmin"],
             ok=ok, xi=xi)
    summary = dict(rule=[n_r, n_s, n_rho, n_sig], nodes=len(Tf), I_cell=I, kappa2_V5=v5.kappa2_V5(I),
                   v5_EF_sign=-20 * 2 / np.pi ** 2 * I, all_ok=bool(np.all(ok)), n_bad=int(np.sum(~ok)),
                   max_residual=float(np.max(F["res"])), min_chord_weight=float(np.min(F["wmin"])),
                   seconds=time.time() - t0)
    with open(f"{OUT}/{tag}.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1), flush=True)
    return summary


if __name__ == "__main__":
    run(*map(int, sys.argv[1:5]))
