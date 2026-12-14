"""Five punctures: labelled moduli for the vertex-region network, and the exact integrand.

    python make_indicator_data5.py          # after train5.py (stage 2); resumable

Moduli are drawn from sftnn.sampling.cauchy5 without truncation, so that density5 is their exact
density and any set doubles as a Monte Carlo sample of v5 with exact ingredients
(evaluate_v5.py). Draws outside the domain D (in_domain5) get Theta = 0: the vertex region lies
inside D. Draws inside D get A*(xi) by Gauss-Newton from the accessory network's guess (by
continuation from a solved neighbour where that fails, then POLISH_ITERS more steps at fixed xi
for rows still above the tolerance), the traced critical graph, Theta = [girth >= 2 pi] and
mu = prod over the five punctures of rho^-2. Rows that still fail (ok = False) are dropped.
Sets: train (1e5 draws, seed 10), val (1e4, seed 11), test (1e4, seed 12), mc (1e5, seed 13).
Writes data/indicator5_<set>.npz, and data/indicator5.npz for train_indicator.py. Within a set,
pieces of 10^4 moduli are saved as they are done (data/indicator5_<set>.part<k>.npz), so an
interrupted run resumes; the fallback continuation also draws on the moduli of earlier pieces.
A set file written before the polish step existed is polished in place when the script is rerun.
"""
import os
import sys
import time

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from scipy.spatial import cKDTree

from sftnn import general as G
from sftnn import quintic as Q
from sftnn.graph import trace_graph, edges_from_trace, girth, GIRTH_TOL
from sftnn.network import accessory_nn_vec
from sftnn.sampling import cauchy5, in_domain5, density5
from train import load_params

SETS = (("train", 100_000, 10), ("val", 10_000, 11), ("test", 10_000, 12), ("mc", 100_000, 13))
TOL = 1e-12
PIECE = 10_000  # moduli in D per saved piece
POLISH_ITERS = 20

_net = jax.jit(accessory_nn_vec)
_zeros = jax.jit(jax.vmap(lambda A, xi: G.zeros(A, G.punctures(xi))))
_trace = jax.jit(jax.vmap(lambda Z, xi: trace_graph(Z, G.punctures(xi))))
_log_radii = jax.jit(jax.vmap(lambda A, xi: G.log_radii(A, G.punctures(xi))))


def _feat(xi):
    return np.stack([xi.real, xi.imag], axis=-1).reshape(len(xi), 4)


def _pad(m, chunk):
    """Batch size for m rows: the next power of two (at least 16), at most chunk, so that the
    jitted solvers see a handful of shapes (rows are repeated to fill a batch, then dropped)."""
    return min(chunk, max(16, 1 << (m - 1).bit_length()))


def _fill(v, P):
    return np.concatenate([v, np.repeat(v[:1], P - len(v), axis=0)])


def _solve_many(xi, A_init, xi_init, chunk, **kw):
    m, P = len(xi), _pad(len(xi), chunk)
    A, r = Q.solve_many(_fill(xi, P), _fill(A_init, P), _fill(xi_init, P), **kw)
    return A[:m], r[:m]


def solve(xi, A0, chunk=500, rounds=4, pool_xi=None, pool_A=None):
    """A*(xi): Gauss-Newton at fixed xi from the network's guess A0; where that fails,
    continuation from the k-th nearest solved modulus (k = 1, 2, ... in successive rounds,
    with 8k steps), among these moduli and the solved pool (pool_xi, pool_A). Straight
    continuation from the symmetric point is not used: its path often passes close to a
    collision of punctures."""
    A = np.empty_like(A0)
    res = np.empty(len(xi))
    for s in range(0, len(xi), chunk):
        A[s:s + chunk], res[s:s + chunk] = _solve_many(xi[s:s + chunk], A0[s:s + chunk], xi[s:s + chunk], chunk,
                                                       n_steps=1, iters=5)
    n_newton_failed = int(np.sum(~(res < TOL)))
    if pool_xi is None:
        pool_xi, pool_A = np.empty((0, 2), complex), np.empty((0, 2), complex)
    X = _feat(xi)
    for k in range(1, rounds + 1):
        bad = np.flatnonzero(~(res < TOL))
        good = np.flatnonzero(res < TOL)
        c_xi, c_A = np.concatenate([xi[good], pool_xi]), np.concatenate([A[good], pool_A])
        if len(bad) == 0 or len(c_xi) < k:
            break
        _, nn = cKDTree(_feat(c_xi)).query(X[bad], k=k)
        src = nn if k == 1 else nn[:, -1]
        for s in range(0, len(bad), chunk):
            b, sr = bad[s:s + chunk], src[s:s + chunk]
            A[b], res[b] = _solve_many(xi[b], c_A[sr], c_xi[sr], chunk, n_steps=8 * k, iters=4)
    return A, res, n_newton_failed


def graph_and_mu(A, xi, chunk=500):
    """Girth of the traced critical graph (nan where tracing fails), and mu."""
    n = len(xi)
    g = np.full(n, np.nan)
    mu = np.empty(n)
    for s in range(0, n, chunk):
        nb = min(chunk, n - s)
        P = _pad(nb, chunk)
        AA, XX = jnp.asarray(_fill(A[s:s + chunk], P)), jnp.asarray(_fill(xi[s:s + chunk], P))
        Z = _zeros(AA, XX)
        end, karr, F, _ = (np.asarray(v)[:nb] for v in _trace(Z, XX))
        for i in range(nb):
            try:
                edges = edges_from_trace(end[i], karr[i], F[i])
            except ValueError:
                continue
            if len(edges) != 9:
                continue
            g[s + i] = girth(6, [(m, e, L) for m, _, e, _, L in edges])
        mu[s:s + chunk] = np.exp(-2 * np.asarray(_log_radii(AA, XX))[:nb].sum(axis=1))
    return g, mu


def polish(xi, A, res, chunk=500):
    """Rows still above TOL after solve(): POLISH_ITERS more Gauss-Newton steps at fixed xi from
    their current A (continuation can end a few steps short of the tolerance), kept where the
    residual falls. Returns (A, res, rows above TOL before, rows whose A changed)."""
    A, res = A.copy(), res.copy()
    bad = np.flatnonzero(~(res < TOL))
    changed = []
    for s in range(0, len(bad), chunk):
        b = bad[s:s + chunk]
        A2, r2 = _solve_many(xi[b], A[b], xi[b], chunk, n_steps=1, iters=POLISH_ITERS)
        keep = r2 < res[b]
        A[b[keep]], res[b[keep]] = A2[keep], r2[keep]
        changed.append(b[keep])
    return A, res, bad, np.concatenate(changed) if changed else np.zeros(0, int)


def finish(path, name, n, xi_all, inside, xi, A, res, g, mu, log=""):
    """Polish, then Theta and ok, and write the set file."""
    A, res, bad, changed = polish(xi, A, res)
    g, mu = g.copy(), mu.copy()
    if len(changed):
        g[changed], mu[changed] = graph_and_mu(A[changed], xi[changed])
    ok = (res < TOL) & np.isfinite(g) & np.isfinite(mu)
    theta = (g >= 2 * np.pi - GIRTH_TOL).astype(np.int8)
    np.savez_compressed(path, xi_all=xi_all, inside=inside, xi=xi, A=A, res=res, girth=g, theta=theta, mu=mu,
                        ok=ok, density=density5(xi), polished=len(bad))
    print(f"{name}: {n} draws, {len(xi)} in D, Theta=1 fraction (of draws) {theta[ok].sum() / n:.4f}, {log}"
          f"{len(bad)} above tolerance after continuation, failed after polishing {np.sum(~ok)} "
          f"(residual {np.sum(~(res < TOL))}, of which below 1e-10 {np.sum(~(res < TOL) & (res < 1e-10))}; "
          f"tracing {np.sum(~np.isfinite(g))}), max residual {res[ok].max():.1e}", flush=True)


def make_set(name, n, seed, net):
    path = f"data/indicator5_{name}.npz"
    if os.path.exists(path):
        d = dict(np.load(path))
        if "polished" in d:
            print(f"{name}: exists", flush=True)
            return
        # written before the polish step: the stored A, res, girth, mu are what a fresh run polishes
        finish(path, name, len(d["xi_all"]), d["xi_all"], d["inside"], d["xi"], d["A"], d["res"], d["girth"],
               d["mu"], log="existing file, ")
        return
    xi_all = cauchy5(n, np.random.default_rng(seed))
    inside = in_domain5(xi_all)
    xi = xi_all[inside]
    pieces = []
    for k, s in enumerate(range(0, len(xi), PIECE)):
        part = f"data/indicator5_{name}.part{k}.npz"
        if not os.path.exists(part):
            t = time.time()
            x = xi[s:s + PIECE]
            pool_xi = pool_A = None  # the solved moduli of the earlier pieces
            if pieces:
                pA, pr = np.concatenate([d["A"] for d in pieces]), np.concatenate([d["res"] for d in pieces])
                pool_xi, pool_A = xi[:s][pr < TOL], pA[pr < TOL]
            A, res, nf = solve(x, np.asarray(_net(net, jnp.asarray(x))), pool_xi=pool_xi, pool_A=pool_A)
            g, mu = graph_and_mu(A, x)
            np.savez(part, A=A, res=res, girth=g, mu=mu, n_fallback=nf, seconds=time.time() - t)
            print(f"{name}: piece {k} ({len(x)} moduli) {time.time() - t:.0f} s", flush=True)
        pieces.append(dict(np.load(part)))
    A, res = np.concatenate([d["A"] for d in pieces]), np.concatenate([d["res"] for d in pieces])
    g, mu = np.concatenate([d["girth"] for d in pieces]), np.concatenate([d["mu"] for d in pieces])
    n_fallback = int(sum(d["n_fallback"] for d in pieces))
    seconds = float(sum(d["seconds"] for d in pieces))
    finish(path, name, n, xi_all, inside, xi, A, res, g, mu,
           log=f"Newton from the network failed at {n_fallback} (continued from neighbours) in {seconds:.0f} s, ")
    for k in range(len(pieces)):
        os.remove(f"data/indicator5_{name}.part{k}.npz")


def training_file(names=("train", "val", "test")):
    """data/indicator5.npz in the layout train_indicator.py reads: the labelled moduli inside D."""
    out = {}
    for name in names:
        d = np.load(f"data/indicator5_{name}.npz")
        out[f"xi_{name}"], out[f"theta_{name}"] = d["xi"][d["ok"]], d["theta"][d["ok"]]
    np.savez_compressed("data/indicator5.npz", **out)


def main(argv):
    net = load_params(argv[0] if argv else "runs/main5b/best_params.npz")
    os.makedirs("data", exist_ok=True)
    for name, n, seed in SETS:
        make_set(name, n, seed, net)
        if name == "test":
            training_file()


if __name__ == "__main__":
    main(sys.argv[1:])
