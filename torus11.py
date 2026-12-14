"""Genus one, one puncture: the Strebel differential phi = -(wp(z) + c) dz^2 on C/(Z + tau Z) at a
few tau in the standard fundamental domain, found by Newton on the reality of its periods
(sftnn/torus.py), continued from the hexagonal torus. Prints c, the three edge lengths of the
critical graph (a theta graph; a figure eight for rectangular tori) and its shortest cycle.

    python torus11.py        # a few seconds
Results: runs/torus/strebel11.json
"""
import json
import os

import numpy as np

from sftnn import torus as T

HEX = complex(np.exp(1j * np.pi / 3))
PATH = [HEX, 0.45 + 0.9j, 0.4 + 1.0j, 0.3 + 1.2j, 0.1 + 1.3j, 0.02 + 1.4j, 1.4j, 2.0j, 3.0j]


def main():
    os.makedirs("runs/torus", exist_ok=True)
    rows, z0 = [], (1 + HEX) / 3
    for tau in PATH:
        z0, L = T.solve(tau, z0)
        l = np.sort(L.real)[::-1]
        rows.append(dict(tau=[tau.real, tau.imag], c=[T.accessory(z0, tau).real, T.accessory(z0, tau).imag],
                         lengths_over_pi=list(l / np.pi), max_imag=float(np.max(np.abs(L.imag))),
                         sum_over_pi=float(l.sum() / np.pi), shortest_cycle_over_pi=float((l[1] + l[2]) / np.pi)))
        print(f"tau = {tau:.4f}: c = {T.accessory(z0, tau):.6f}, edges/pi = {np.round(l / np.pi, 6)}, "
              f"max |Im| = {np.max(np.abs(L.imag)):.0e}, shortest cycle/pi = {(l[1] + l[2]) / np.pi:.4f}", flush=True)
    with open("runs/torus/strebel11.json", "w") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
