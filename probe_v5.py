"""The singularities of the v5 integrand f = mu |det d xi / d t| on the prism cell (README §12).

    python probe_v5.py          # a few minutes; writes runs/v5/probe.json

Along the straight line from the symmetric point t0 to a target T in the closed cell, f is
evaluated at t0 + lam (T - t0) with 1 - lam = 10^-1, ..., 10^-8 (each point continued from the
previous one). The targets, in (alpha_1, alpha_2, alpha_3 | beta_1, beta_2, beta_3):
  face       (0, pi/2, pi/2 | pi/3, pi/3, pi/3): l(e_1) = pi, on the boundary of V_{0,5};
  wall       (pi/2, pi/4, pi/4 | pi/2, pi/4, pi/4): phi_1 = l(f_1) = 0, u_1 and v_1 merge;
  two walls  (pi/2, pi/2, 0 | pi/2, pi/2, 0): phi_1 = phi_2 = 0;
  Z5 corner  (pi, 0, 0 | 0, pi, 0): the six zeros merge into two triple zeros.
Printed per decade: f, and the increments f(k+1) - f(k) (a constant for log(1/d), growing
linearly for log^2) or the ratios f(k+1)/f(k) (10^(4/5) = 6.31 for d^(-4/5)).
"""
import json

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)

from sftnn import quintic as Q

PI = np.pi
TARGETS = {
    "face": (0, PI / 2, PI / 3, PI / 3),
    "wall": (PI / 2, PI / 4, PI / 2, PI / 4),
    "two walls": (PI / 2, PI / 2, PI / 2, PI / 2),
    "Z5 corner": (PI, 0, 0, PI),
}


def main():
    t0 = np.asarray(Q.T_SEED)
    eps = 10.0 ** -np.arange(1, 9)
    T = np.array([[t0 + (1 - e) * (np.array(tt) - t0) for e in eps] for tt in TARGETS.values()])
    start = tuple(np.broadcast_to(np.asarray(a), (len(T),) + np.asarray(a).shape) for a in Q.seed_state())
    S = Q.sweep(T, start)
    n = T.shape[0] * T.shape[1]
    F = Q.finish(T.reshape(n, 4), S["x"].reshape(n, 8), S["z"].reshape(n, 6), S["su"].reshape(n, 9, 4))
    f = (F["mu"] * F["jac"]).reshape(T.shape[:2])
    res = F["res"].reshape(T.shape[:2])
    out = {}
    for (name, _), fk, rk, ok in zip(TARGETS.items(), f, res, S["ok"]):
        out[name] = {"one_minus_lambda": eps.tolist(), "f": fk.tolist(), "residual": rk.tolist(),
                     "ok": ok.tolist(), "increments": np.diff(fk).tolist(), "ratios": (fk[1:] / fk[:-1]).tolist()}
        print(name, "ok" if ok.all() else "FAILED", f"max residual {rk.max():.1e}")
        print("   f          ", " ".join(f"{v:.6g}" for v in fk))
        print("   increments ", " ".join(f"{v:.4f}" for v in np.diff(fk)))
        print("   ratios     ", " ".join(f"{v:.4f}" for v in fk[1:] / fk[:-1]))
    with open("runs/v5/probe.json", "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
