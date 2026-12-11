"""Ground-truth a*(xi) on held-out moduli via the conventional solver (sftnn/ground_truth.py).

    python make_ground_truth.py --n 300 --seed 2 --out data/ground_truth.npz
"""
import argparse, os, time
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
from sftnn.ground_truth import a_star
from sftnn.sampling import sample_moduli

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--seed", type=int, default=2)
ap.add_argument("--out", default="data/ground_truth.npz")
args = ap.parse_args()
xi = sample_moduli(args.n, seed=args.seed)
t0 = time.time()
res = [a_star(x) for x in xi]
a = np.array([r[0] for r in res]); r = np.array([r[1] for r in res])
os.makedirs(os.path.dirname(args.out), exist_ok=True)
np.savez(args.out, xi=xi, a=a, residual=r)
print(f"{len(xi)} points in {time.time()-t0:.0f}s; max weighted residual {r.max():.1e}")
