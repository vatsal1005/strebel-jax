"""Where the five-puncture vertex region lies in the (xi_1, xi_2) plane, from the quadrature nodes
of make_v5.py.

The nodes cover a fundamental domain of the prism cell (1/12 of it). Its images under the 120
relabellings of the punctures (0, 1, xi_1, xi_2, oo) and complex conjugation cover V_{0,5}, so
the extremes of |xi_k - 1/2|, |xi_k|, |xi_k - 1| and |xi_1 - xi_2| over the mapped nodes bound
the region up to the node spacing at its boundary. The domain D of sftnn/sampling.py, from which
the networks' moduli are drawn, keeps a margin on each. Also: vol V_{0,5} = 20 sum W |det dxi/dt|
in d^2 xi_1 d^2 xi_2.

    python v5_region.py      # after make_v5.py; a few seconds
Results: runs/v5/region.json
"""
import glob
import itertools
import json

import numpy as np

from sftnn.sampling import CENTER5, R5, HOLE5, GAP5


def _hom(z):
    """Homogeneous coordinates of points of the Riemann sphere (np.inf for oo)."""
    z = np.asarray(z, dtype=complex)
    oo = np.isinf(z.real)
    return np.stack([np.where(oo, 1.0, z), np.where(oo, 0.0, 1.0)], axis=-1)


def _det(x, y):
    return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]


def relabelled(xi):
    """All 120 relabellings of the moduli: xi (N, 2) -> (120, N, 2). Permutation s puts the
    punctures s(0), s(1), s(4) at 0, 1, oo (cross-ratio map) and s(2), s(3) at the new xi."""
    N = len(xi)
    P = np.stack([np.zeros(N), np.ones(N), xi[:, 0], xi[:, 1], np.full(N, np.inf)], axis=1)
    H = _hom(P)                                            # (N, 5, 2)
    out = []
    for s in itertools.permutations(range(5)):
        a, b, c = H[:, s[0]], H[:, s[1]], H[:, s[4]]
        new = [(_det(H[:, s[k]], a) * _det(b, c)) / (_det(H[:, s[k]], c) * _det(b, a)) for k in (2, 3)]
        out.append(np.stack(new, axis=1))
    return np.stack(out)


def main():
    rules = {}
    for f in sorted(glob.glob("runs/v5/rule_*.npz")):
        d = np.load(f)
        X = relabelled(d["xi"])
        rules[f.split("/")[-1][:-4]] = dict(
            max_dist_from_half=float(np.max(np.abs(X - CENTER5))),
            min_abs=float(np.min(np.abs(X))),
            min_abs_minus_1=float(np.min(np.abs(X - 1))),
            min_gap=float(np.min(np.abs(X[..., 0] - X[..., 1]))),
            volume=float(20 * np.sum(d["W"] * d["jac"])),
            int_mu=float(20 * np.sum(d["W"] * d["f"])))
    ext = dict(max_dist_from_half=max(r["max_dist_from_half"] for r in rules.values()),
               min_abs=min(r["min_abs"] for r in rules.values()),
               min_abs_minus_1=min(r["min_abs_minus_1"] for r in rules.values()),
               min_gap=min(r["min_gap"] for r in rules.values()))
    domain = dict(center=CENTER5, R=R5, hole=HOLE5, gap=GAP5)
    inside = (ext["max_dist_from_half"] < R5 and min(ext["min_abs"], ext["min_abs_minus_1"]) > HOLE5
              and ext["min_gap"] > GAP5)
    for k, r in rules.items():
        print(k, {a: round(b, 4) for a, b in r.items()})
    print("extremes over all rules:", {a: round(b, 4) for a, b in ext.items()}, "inside D:", inside)
    with open("runs/v5/region.json", "w") as fh:
        json.dump(dict(rules=rules, extremes=ext, domain=domain, inside_D=inside), fh, indent=1)


if __name__ == "__main__":
    main()
