"""Ground-truth v4 by two quadratures over the fundamental domain (sftnn/v4.py).

    python make_v4.py            # ~25 min: 3-4 min per coarse quadrature, 9-10 min per fine one;
                                 # resumable (finished runs in the output file are skipped)

Writes runs/v4/ground_truth.json: the integral over A cap V and v4 = (24/pi) * integral for
each method and level, and the boundary points of V found on the polar rays.
"""
import argparse, json, os, time

import jax
jax.config.update("jax_enable_x64", True)
import numpy as np

from sftnn.v4 import integral_polar, integral_slices, v4_from, corner_M


OUT = "runs/v4/ground_truth.json"


def save(out):
    os.makedirs("runs/v4", exist_ok=True)
    with open(OUT + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(OUT + ".tmp", OUT)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=[10, 14])
    ap.add_argument("--orders", type=int, nargs="+", default=[8, 12])
    args = ap.parse_args(argv)
    # resume: runs already in the output file are kept and skipped
    out = json.load(open(OUT)) if os.path.exists(OUT) else {"runs": []}
    out["M"] = [corner_M().real, corner_M().imag]
    done = {(r["method"], r["levels"], r["order"]) for r in out["runs"]}
    for lev, n in zip(args.levels, args.orders):
        for method in ("polar", "slices"):
            if (method, lev, n) in done:
                continue
            t = time.time()
            bnd = []
            if method == "polar":
                I, cross = integral_polar(lev, n, lev, n, boundary=bnd)
            else:
                I, cross = integral_slices(lev, n, lev, n)
            rec = {"method": method, "levels": lev, "order": n, "integral_A": I, "v4": v4_from(I),
                   "crossings": cross, "seconds": time.time() - t}
            out["runs"].append(rec)
            if bnd:
                out["boundary_points"] = [[z.real, z.imag] for z in bnd]
            save(out)
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
