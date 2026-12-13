"""The quintic contact term without networks: a graded product rule on the prism cell.

Coordinates. On the cell (sftnn.quintic) put phi_a = l(f_a) = pi - alpha_a - beta_a (the
vertical edges). Then phi lies in the triangle Delta = {phi >= 0, sum phi = pi}, and for fixed
phi, alpha lies in the hexagon

    H(phi) = {alpha >= 0, sum alpha = pi, alpha_a <= pi - phi_a},

with beta = pi - phi - alpha. The map (phi_1, phi_2, alpha_1, alpha_2) -> (alpha_1, alpha_2,
beta_1, beta_2) has unit Jacobian, so

    I_cell = int_P f = int_Delta dphi int_H(phi) dalpha f,     f = mu |det d xi / d t|.

Singularities of f (measured, sftnn.quintic):
  * phi_a -> 0 (a vertical edge shrinks, two zeros merge): f ~ log(1/phi_a);
  * two phi_a -> 0: f ~ log^2;
  * the six Z_5 corners alpha = pi e_a, beta = pi e_b (a != b), where the six zeros merge into
    two triple zeros: f ~ d^{-4/5}.
In these coordinates the walls are the sides of Delta and the Z_5 corners sit at its vertices
(where H degenerates to a segment whose ends are the corners). The faces of H are smooth for f.

Symmetries (checked numerically to 1e-11): simultaneous permutations of the index a (S_3) and
alpha <-> beta, i.e. alpha -> pi - phi - alpha, the central reflection of H(phi). So

    I_cell = 12 int_{Delta_s} dphi int_{half of H(phi)} dalpha f,

with Delta_s = {phi_1 >= phi_2 >= phi_3} (corners c = (1, 1, 1) pi/3, m = (1, 1, 0) pi/2,
v = (1, 0, 0) pi) and half of H the triangles (c', V_1, V_2), (c', V_2, V_3), (c', V_3, V_4)
from its centre c' = (pi - phi)/2.

Rule. Outer: Duffy coordinates collapsed at v, phi = v + r((1 - s)(c - v) + s(m - v)),
area element r pi^2/6, graded r = u^K_R toward v and 1 - s = (1 - w)^K_S toward the wall
phi_3 = 0. Inner: Duffy coordinates in each triangle, alpha = c' + rho((1 - sig) V_i +
sig V_{i+1} - c'), graded toward the far edge (rho -> 1) and its ends (sig -> 0, 1, by a polynomial smoothstep),
where the hexagon's corners approach the Z_5 points as phi -> v. Gauss-Legendre in every graded
variable.

Normalisation: (2/pi^2) int_{V_{0,5}} mu = 20 (2/pi^2) I_cell (20 labelled prism cells), and
Moeller's kappa^2 V_{t^5} = (2/pi^2) int_{V_{0,5}} mu / 5! = I_cell / (3 pi^2).
"""
import numpy as np

PI = np.pi
C = np.full(3, PI / 3)
M = np.array([PI / 2, PI / 2, 0.0])
V = np.array([PI, 0.0, 0.0])


def graded(n, k, toward):
    """n-point Gauss-Legendre on [0, 1] in w, mapped by x = w^k (toward 0), 1 - (1 - w)^k
    (toward 1) or a symmetric sigmoid w^k / (w^k + (1 - w)^k) (toward both ends)."""
    w, v = np.polynomial.legendre.leggauss(n)
    w, v = (w + 1) / 2, v / 2
    if toward == 0:
        return w ** k, v * k * w ** (k - 1)
    if toward == 1:
        return 1 - (1 - w) ** k, v * k * (1 - w) ** (k - 1)
    # both ends: polynomial smoothsteps (x' ~ w^(k-1) at 0, (1-w)^(k-1) at 1); polynomial, so
    # smooth integrands lose nothing to the grading
    if k == 2:
        return w * w * (3 - 2 * w), v * 6 * w * (1 - w)
    if k == 3:
        return w ** 3 * (10 - 15 * w + 6 * w * w), v * 30 * w * w * (1 - w) ** 2
    raise ValueError("two-sided grading needs k = 2 or 3")


def hexagon(phi):
    """Corners V_1..V_6 of H(phi) (rows), in cyclic order, and its centre."""
    p1, p2, p3 = phi
    Vs = np.array([[0, PI - p2, p2], [p2, PI - p2, 0], [PI - p1, p1, 0],
                   [PI - p1, 0, p1], [p3, 0, PI - p3], [0, p3, PI - p3]])
    return Vs, (PI - phi) / 2


def t_of(phi, tri, rho, sig):
    """Cell coordinates t = (alpha_1, alpha_2, beta_1, beta_2) of the point with Duffy
    coordinates (rho, sig) in triangle tri (0, 1, 2) of H(phi). Affine in phi for fixed
    (tri, rho, sig), so moving phi alone is a straight line in t."""
    Vs, c = hexagon(phi)
    a, b = Vs[tri] - c, Vs[tri + 1] - c
    al = c + rho * ((1 - sig) * a + sig * b)
    be = PI - phi - al
    return np.array([al[0], al[1], be[0], be[1]]), abs(a[0] * b[1] - a[1] * b[0])


def outer_nodes(n_r, n_s, k_r=3, k_s=3):
    """Outer points phi in Delta_s with weights (area element included)."""
    r, wr = graded(n_r, k_r, 0)
    s, ws = graded(n_s, k_s, 1)
    phis, wts = [], []
    for ri, wri in zip(r, wr):
        for sj, wsj in zip(s, ws):
            phis.append(V + ri * ((1 - sj) * (C - V) + sj * (M - V)))
            wts.append(wri * wsj * ri * PI ** 2 / 6)
    return np.array(phis), np.array(wts)


def inner_nodes(n_rho, n_sig, k_rho=2, k_sig=2):
    """Inner Duffy nodes (tri, rho, sig) and weights (without the area factor)."""
    rho, wrho = graded(n_rho, k_rho, 1)
    sig, wsig = graded(n_sig, k_sig, 2)
    out = []
    for tri in range(3):
        for rk, wrk in zip(rho, wrho):
            for sl, wsl in zip(sig, wsig):
                out.append((tri, rk, sl, wrk * wsl * rk))
    return out


def nodes(n_r, n_s, n_rho, n_sig, k_r=3, k_s=3, k_rho=2, k_sig=2):
    """All quadrature nodes t, weights (including the symmetry factor 12), each node's outer
    index and inner (tri, rho, sig), and the outer points phi."""
    phis, wo = outer_nodes(n_r, n_s, k_r, k_s)
    inner = inner_nodes(n_rho, n_sig, k_rho, k_sig)
    T, W, outer, trs = [], [], [], []
    for k, (phi, w_out) in enumerate(zip(phis, wo)):
        for tri, rk, sl, wi in inner:
            t, area2 = t_of(phi, tri, rk, sl)
            T.append(t)
            W.append(12 * w_out * wi * area2)
            outer.append(k)
            trs.append((tri, rk, sl))
    return np.array(T), np.array(W), np.array(outer), np.array(trs), phis


def safe_phi(phi, floor=0.15):
    """phi moved toward the centre (pi/3)(1, 1, 1) until its smallest component is >= floor."""
    m = phi.min()
    th = 0.0 if m >= floor else (floor - m) / (PI / 3 - m)
    return phi + th * (C - phi)


def kappa2_V5(I_cell):
    """Moeller's normalisation of the quintic term (hep-th/0609209, eq. 6.12)."""
    return I_cell / (3 * PI ** 2)
