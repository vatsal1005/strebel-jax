# Strebel differentials and the four-string contact term from neural networks (JAX)

A reproduction of H. Erbin and A. H. Fırat, *Characterizing 4-string contact interaction using
machine learning*, [arXiv:2211.09129](https://arxiv.org/abs/2211.09129) (JHEP 04 (2024) 016).
The paper trains two networks on the four-punctured sphere: one for the accessory parameter of
the Strebel differential, without labels, and one for the vertex region. With the mapping radii,
these give the quartic contact term $v_4$ of the closed-string tachyon. This repository
reproduces each step and checks each network against a computation of the same quantity
without networks.

| | this repo | literature |
|---|---|---|
| $v_4$ without networks: Newton solver, traced critical graph, boundary-fitted quadrature (§8) | $72.3902754051$, two quadratures agreeing to $2\times10^{-11}$ | $72.390\pm0.003$ (Moeller 2004); $72.39$ (Belopolsky 1994); $72.414$ (Yang–Zwiebach 2005) |
| $v_4$ from the two networks: trapezoid on the paper's $700\times700$ grid / Monte Carlo, 5 runs of $2\times10^6$ points (§10) | $72.268$ / $72.26\pm0.09$ | $72.396$ / $72.366\pm0.096$ (Erbin–Fırat, best network) |
| the same grid with exact $a^{\ast}$ and exact vertex region (§10) | $72.339$ | – |
| mapping radii $\rho_0,\rho_1,\rho_\xi,\rho_\infty$ at $\xi=-0.2+1.5i$ (§6) | $0.698193,\ 0.886280,\ 1.341185,\ 0.461379$ | $0.69819,\ 0.88628,\ 1.34118,\ 0.46138$ (Moeller 2004) |
| accessory network: median loss on the training moduli (§5) | $1.7\times10^{-7}$ | $3.8\times10^{-8}$ |
| vertex-region network: accuracy on test moduli (§9) | $99.73\%$ | $99.68\%$ |
| tests | `pytest tests`: 75 tests, ~3 min on a laptop CPU | |

Without networks, $v_4=72.3902754051$, inside Moeller's error bar. The network pipeline is low by
$0.122$, or $0.17\%$, which is inside the spread of the paper's four networks, $72.320\pm0.146$.
Replacing its inputs one at a time on the same grid splits this into $-0.051$ from the trapezoid
grid itself, $-0.041$ from the accessory network and $-0.032$ from the vertex-region network (§10).

![vertex region and v4](figs/v4.png)

Section 2 explains why an earlier attempt at this reproduction (2025) failed: each numerical
defect hid the next behind an error floor several orders of magnitude higher.

---

## 1. The problem

Closed string field theory is non-polynomial: the action needs an $n$-string contact vertex at
every order $n$, and the vertex for $n$ strings is fixed by the **Strebel quadratic
differential** on the $n$-punctured sphere. Conventional (Newton-type) solvers work for
$n=4,5$, but for $n\ge 6$ the equations depend on the shape of the critical graph, which is
not known before the solution. The paper's idea is to replace those equations with a loss
that never mentions the graph.

For $n=4$ fix the punctures at $\lbrace 0,1,\xi,\infty\rbrace$. Up to one complex **accessory parameter**
$a$, the differential is (eq. 2.10)

$$
\varphi(z)=\frac{P(z)}{q(z)^2},\qquad q(z)=z(z-1)(z-\xi),\qquad
P(z)=-z^4+a z^3+\bigl(2\xi-(1+\xi)a\bigr)z^2+a\xi z-\xi^2 ,
$$

normalised so that $\varphi\sim-(z-p)^{-2}$ at every puncture $p$ (so $\mathrm{Res}_p\sqrt{\varphi}=\pm i$
and each puncture is surrounded by a ring domain of circumference $2\pi$).

**Strebel criterion.** $\varphi$ is Strebel iff every complex length between its zeros
$z_1,\dots,z_4$ is real,

$$
\ell_{ij}=\int_{z_i}^{z_j}\sqrt{\varphi(z)}\ dz\in\mathbb R \quad\forall\  i\lt j .
$$

We integrate along the straight segment $[z_i,z_j]$. Deforming the path across a puncture
changes $\ell_{ij}$ by $2\pi i\cdot(\pm i)\in\mathbb R$, and the overall sign of the root
drops out of $(\mathrm{Im}\ \ell)^2$. So (eq. 2.9)

$$
\mathcal L(a;\xi)=\frac1{6}\sum_{i\lt j}\bigl(\mathrm{Im}\ \ell_{ij}\bigr)^2\ \ge 0,
\qquad \mathcal L=0 \iff a=a^{\ast}(\xi),
$$

and a network $a=\mathrm{NN}(\xi)$ trained on $\mathbb E_\xi\ \mathcal L(\mathrm{NN}(\xi);\xi)$ needs no labels.

Analytic checkpoints (eq. 2.16 and Table 3): $a^{\ast}=4\xi$ on $0\lt \xi\lt 1$, $a^{\ast}=0$ for $\xi\lt 0$,
$a^{\ast}=4$ for $\xi\gt 1$, and $a^{\ast}(e^{i\pi/3})=2+2i/\sqrt3$.

**From $\varphi$ to the contact term.** Near a puncture $p$ take the branch $\sqrt\varphi\sim+i/(z-p)$.
If $z_c$ is a zero of $\varphi$, the coordinate $w_p(z)=\exp\bigl(-i\int_{z_c}^{z}\sqrt\varphi\ dz\bigr)$
maps the ring domain of $p$ onto the punctured unit disc: $\lvert w_p\rvert=1$ on the critical graph,
where $\sqrt\varphi\ dz$ is real. Near $p$, $\lvert w_p\rvert=\lvert z-p\rvert/\rho_p+O(\lvert z-p\rvert^2)$, which
defines the **mapping radius** (eq. 2.23)

$$
\log\rho_p=\lim_{\epsilon\to0}\Bigl(\mathrm{Im}\int_{p+\epsilon}^{z_c}\sqrt{\varphi}\ dz+\log\lvert\epsilon\rvert\Bigr),
$$

with $\rho_\infty$ defined in the coordinate $1/z$. The **vertex region** $V_{0,4}$ is the set of
$\xi$ for which every closed curve that separates the four punctures into two pairs has
$\varphi$-length $\int_\gamma\lvert\sqrt\varphi\ dz\rvert\ge2\pi$. The rest of moduli space is covered by
Feynman diagrams with two cubic vertices and a propagator. The quartic contact term of the
zero-momentum tachyon, in Moeller's normalisation, is (eq. 3.11)

$$
v_4=\frac{2}{\pi}\int_{V_{0,4}}\mu(\xi)\ d^2\xi,\qquad
\mu=\bigl(\rho_0\ \rho_1\ \rho_\xi\ \rho_\infty\bigr)^{-2},\qquad d^2\xi=d\mathrm{Re}\ \xi\ d\mathrm{Im}\ \xi .
$$

The paper learns both inputs: $a(\xi)$, from which $\mu$ follows, by the loss above, and the
indicator $\Theta$ of $V_{0,4}$ by supervised classification.

## 2. Why the May 2025 attempt did not reproduce: an error hierarchy

`legacy/accessory_nn_May2025.py` is the last surviving version of my code, unchanged. Its
earlier, commented-out variants are restored verbatim in `legacy/variants_May2025.py`.
At the exact point $\xi=e^{i\pi/3}$, $a=2+2i/\sqrt3$, three of the six segments $[z_i,z_j]$
avoid the punctures. Their mean $\lvert\mathrm{Im}\ \ell\rvert$ should be zero:

| tier | what is evaluated | mean $\lvert\mathrm{Im}\ \ell\rvert$ |
|---|---|---|
| 1 | active code: pole subtraction that does not match its integrand (note below), on top of tier 2 | $\approx 10$ |
| 2 | earlier trapezoid integrator, but with the poles softened, $z^2\to z^2+10^{-3}$ | $2\times10^{-3}$ (identical in float32 and float64) |
| 3 | earlier integrator with true poles, complex64 | $1.2\times10^{-7}$ |
| 4 | same in complex128 (1000-point trapezoid) | $5\times10^{-11}$ (falls as $1/N$) |
| 5 | this repo, **all six** pairs, including the three that run through a puncture | max $\lt 10^{-14}$ |

Tier 1 in detail: the subtracted terms are $i\ q'(x_k)/(z-x_k)$, built from $P(x_k)$ where
$\sqrt{P(x_k)}$ was needed (the residues of $\sqrt\varphi$ are $\pm i$), and the analytic
add-back is the closed form for a $\sqrt{1-t^2}$-weighted integrand, used on an unweighted one
and without the factor $i$.

(`tests/test_error_hierarchy.py` asserts each tier's band.) Each defect hides the next
behind a floor several orders of magnitude higher, so they have to be removed in order, and
**precision was the last thing that mattered**, not the first. The more sophisticated
pole-subtraction rewrite was a regression against the simpler code it replaced.

Two further problems sat in the training loop. They were found while building this repo
(`tests/test_training.py`):

* **Complex gradients were not conjugated.** For real $f$, `jax.grad` returns
  $\partial_x f-i\ \partial_y f=\overline{\nabla f}$, so passing it straight to `optax`
  ascends in the imaginary part of every complex weight.
* **The learning-rate schedule counted optimizer steps.** That follows the labels of the
  paper's Table 5 ("warm-up steps", "decay period steps"). The paper's text, though, counts
  the warm-up in epochs. Per step, a decay of $\times0.94$ every 5 steps puts the learning
  rate at $10^{-17}\times$ base after one epoch of $10^5$ samples at batch 32, so training
  freezes almost at once. Per epoch, it reaches the $\sim10^{-7}$ regime the paper describes
  after about 700 epochs.

A loss curve shows that something is wrong, not what. Each of these problems is caught at
once by a test against something known exactly: an analytic solution, a reference
quadrature, a one-line convex problem. That is the lesson the tests encode.

## 3. Numerics of the corrected loss (`sftnn/strebel.py`)

**Zeros.** Eigenvalues of the companion matrix of $P$ (`jnp.linalg.eigvals`), differentiable
for simple zeros.

**Factorisation.** On the segment $z(t)=m+ht$, $t\in[-1,1]$, $m=\tfrac{z_i+z_j}2$,
$h=\tfrac{z_j-z_i}2$, and with $\lbrace k,l\rbrace$ the other two zeros,

$$
P(z(t))=h^2(1-t^2)(z-z_k)(z-z_l)
\quad\Longrightarrow\quad
\ell_{ij}=h^2\int_{-1}^{1}\sqrt{1-t^2}\ g(t)\ dt,\qquad
g=\frac{\sqrt{z-z_k}\ \sqrt{z-z_l}}{q(z)} .
$$

The endpoint branch points become the Chebyshev weight $\sqrt{1-t^2}$, and $g$ has no
branch points on $[-1,1]$.

**Branch without tracking.** A segment $w(t)=c+ht$ that misses $0$ lies in the open half-plane
$\mathrm{Re}(w/u)\gt 0$, where $u$ is the unit bisector of its endpoint directions. So
$\sqrt{w}:=\sqrt u\ \sqrt{w/u}$ (principal root) is analytic along the whole segment.
This replaces sign-tracking on a grid (`continuous_sqrt`). Where a path crosses a pole of
$\sqrt\varphi$, sign-tracking keeps the *value* continuous, while the analytic continuation
$\pm i/(z-x)$ changes sign across $x$, so it lands on the wrong sheet.

**Poles, including poles on the path.** $g$ has simple poles at $t=\tau_p=(p-m)/h$,
$p\in\lbrace 0,1,\xi\rbrace$, with residues $R_p=\sqrt{p-z_k}\sqrt{p-z_l}/(q'(p)\ h)$. They are
subtracted and added back exactly using

$$
\int_{-1}^{1}\frac{\sqrt{1-t^2}}{t-\tau}\ dt=-\pi\Bigl(\tau-\sqrt{\tau-1}\ \sqrt{\tau+1}\Bigr).
$$

When $\tau\in(-1,1)$ (the segment runs through the puncture) the two one-sided limits differ
by $2\pi i\ \mathrm{Res}_p\sqrt\varphi=\pm2\pi$, which is real, so $\mathrm{Im}\ \ell$ is unaffected.

**Quadrature: graded in the angle.** With $t=\cos\theta$,
$\int_{-1}^1\sqrt{1-t^2}\ f\ dt=\int_0^\pi\sin^2\theta\ f(\cos\theta)\ d\theta$, and the integrand is
analytic in $\theta$. The rule is composite Gauss–Legendre in $\theta$ on panels graded
geometrically (ratio 2) toward both ends, plus a few uniform panels in the middle. At the nodes,
$z-p$ is computed from the nearer endpoint, $z-p=(z_i-p)+h(1+t)$ or $(z_j-p)-h(1-t)$, with
$1\pm t=2\cos^2\tfrac\theta2,\ 2\sin^2\tfrac\theta2$, so no cancellation occurs at the ends.
`FULL` (672 nodes) is used for tests, ground truth and evaluation, and `FAST` (192 nodes) for
training.

**Zeros near a segment.** The only non-polar singularities of $g$ are the other two zeros. An
$n$-point panel resolves a branch point at normalised distance $x$ (distance in $\theta$ over
panel width) to $\sim(2x+\sqrt{4x^2+1})^{-2n}$. Grading resolves zeros near the *ends* of a
segment, such as nearly merged double zeros, but a zero lying almost on the *interior* of
$[z_i,z_j]$ cannot be resolved by any fixed rule. Such a pair carries no independent
information, because continuing through $z_k$ gives $\ell_{ij}\in\lbrace \pm\ell_{ik}\pm\ell_{kj}\rbrace$
with both sub-pairs strictly shorter. The loss therefore weights each pair by a $C^1$ ramp
$w_{ij}\in[0,1]$, which is $0$ for $x\lt \tfrac12$ and $1$ for $x\gt 1$:

$$
\mathcal L_w=\frac{\sum_{i\lt j} w_{ij}^2(\mathrm{Im}\ \ell_{ij})^2}{\sum_{i\lt j} w_{ij}^2}.
$$

A pair gets $w=0$ only when a third zero splits it into strictly shorter pairs. By induction
on length, the pairs with $w\gt 0$ therefore connect all four zeros. Every path between zeros is
then homologous, on the double cover, to an integer combination of those segments and of
loops around punctures, and the loops have real periods. So $\mathcal L_w=0$ still iff
$\varphi$ is Strebel. With all $w_{ij}=1$, $\mathcal L_w$ is eq. (2.9) exactly.
`tests/test_strebel.py` checks connectivity on 400 random $(a,\xi)$.

**Two lessons from getting this wrong first.** (i) A fixed 128-node Chebyshev rule stalled 52
of 300 held-out Newton solves at residuals of $10^{-9}$ to $10^{-4}$, because a third zero sat
near a segment. (ii) The first fix weighted pairs by the Bernstein-ellipse distance of the third zero.
That also dropped pairs whose third zero sat near an *endpoint*, where the "strictly shorter"
argument fails. At $\xi=0.5+0.005i$ it dropped all four cross pairs between two nearly merged
double zeros, and Newton converged to a false solution, $a=2+0.0201i$ instead of
$2+0.0157i$. Both cases are now regression tests.

**Independent check.** `tests/test_strebel.py` compares $\ell_{ij}$ at random $(\xi,a)$ against
30-digit tanh-sinh quadrature of $\sqrt\varphi$ itself, without factorisation or pole
subtraction. They agree to $10^{-12}$. Autodiff gradients of $\mathcal L_w$ agree with central
differences to $10^{-6}$ relative.

**A by-product.** At $\xi=e^{i\pi/3}$ the punctures $\lbrace 0,1,\xi,\infty\rbrace$ are, up to a Möbius
map, the vertices of a regular tetrahedron. By uniqueness, the Strebel differential inherits
the tetrahedral rotation group. Its zeros sit at the dual vertices, its critical graph is the
tetrahedron's edge graph $K_4$ (every pair of zeros is joined by an edge), and the group acts
transitively on the six edges. Four ring domains of circumference $2\pi$ bound the graph, so
the edges total $4\pi$ and each has length $2\pi/3$. The code gives
$\lvert\ell_{ij}\rvert=2\pi/3$ for all six pairs to $10^{-12}$ (`tests/test_strebel.py`).

## 4. Ground truth without a network (`sftnn/solver.py`, `sftnn/ground_truth.py`)

The residuals $r_{ij}(a)=w_{ij}\ \mathrm{Im}\ \ell_{ij}$ are 6 real equations in the 2 real
unknowns $(\mathrm{Re}\ a,\mathrm{Im}\ a)$, consistent at $a^{\ast}$. They are solved by
Gauss–Newton, with the Jacobian from `jax.jacfwd`, and continuation from $e^{i\pi/3}$.
$\mathrm{Im}\ \xi\lt 0$ is reduced to $\mathrm{Im}\ \xi\gt 0$ by conjugation. All 300 held-out moduli
converge to residual $\lt 10^{-13}$. The symmetries hold to $10^{-11}$, although each side is reached
by a different continuation path: $a(1-\xi)=4-a(\xi)$ (from $z\mapsto1-z$) and
$a(1/\xi)=a(\xi)/\xi$ (from $z\mapsto z/\xi$).

This is the "conventional" method for $n=4$. It supplies labels that the accessory network never
sees, for evaluation only. `sftnn/exact.py` runs the same Gauss–Newton iteration vectorised over
thousands of moduli, starting from the accessory network's prediction. §§9–10 use it for the
vertex-region network's training labels and for the exact grid.

## 5. The accessory network and training (`sftnn/network.py`, `train.py`)

As in the paper (Sec. 3, App. B, Table 5):

* complex dense layers $1\to512\to128\to1028\to1$ with
  $\mathbb C\mathrm{ELU}(u)=\mathrm{ELU}(\mathrm{Re}\ u)+i\ \mathrm{ELU}(\mathrm{Im}\ u)$ (eqs. 3.2–3.3);
* $10^5$ training moduli, uniform on $\lvert\xi-\tfrac12\rvert\le2$ with
  $\lvert\xi\rvert,\lvert\xi-1\rvert\lt 0.2$ excised;
* AdamW, base lr $4\times10^{-4}$, weight decay $8\times10^{-5}$, global-norm clip 6, float64.

Deliberate differences, for a CPU budget of about 1.5 h:

* batch 128 (paper 32), warm-up 5 epochs, then $\times0.94$ every epoch (paper: 20 and 5), 150 epochs;
* $\alpha=1$ in $\mathbb C\mathrm{ELU}$ (Table 5 lists $\alpha=0$, a split ReLU); no separate L2 term
  (Table 5 also lists $8\times10^{-6}$);
* training uses the 192-node `FAST` rule; everything reported is evaluated with `FULL`.

Validation uses $10^4$ moduli, test another $10^4$, and the ground truth 300 held-out moduli.

**Results** (`python evaluate.py`; one run, seed 0, best validation epoch 147; the paper reports
the best of 10 runs with tuned hyperparameters):

![results](figs/results.png)

(Training curves use the `FAST` rule. The histogram, the table and all errors use `FULL`.)

| | this repo | paper (Tables 2–3) |
|---|---|---|
| loss on the $10^5$ training moduli: median / mean | $1.7\times10^{-7}$ / $2.1\times10^{-6}$ | $3.8\times10^{-8}$ / $8.9\times10^{-8}$ |
| loss on the training moduli: min / max | $1.4\times10^{-13}$ / $4.0\times10^{-4}$ | $1.3\times10^{-11}$ / $1.5\times10^{-5}$ |
| loss on $10^4$ test moduli: median / mean | $1.7\times10^{-7}$ / $2.1\times10^{-6}$ | – |
| $a_{\rm NN}(e^{i\pi/3})$, exact $2+1.154701i$ | $2.000044+1.154831i$ | $1.9997+1.1548i$ |
| $a_{\rm NN}(1/2)$, exact $2$ | $2.000342+0.000039i$ | $1.9995-0.0001i$ |
| $a_{\rm NN}(-0.2+1.5i)$, exact $1.122451+1.239480i$ | $1.122746+1.240956i$ | $1.12250+1.23965i$ |
| $\lvert a_{\rm NN}-a^{\ast}\rvert$ on 300 held-out moduli: median / 90% / max | $6.9\times10^{-4}$ / $1.8\times10^{-3}$ / $1.3\times10^{-2}$ | – |
| learned symmetries, median error: $\bar\xi$ / $1-\xi$ / $1/\xi$ | $7.5\times10^{-4}$ / $8.5\times10^{-4}$ / $1.3\times10^{-3}$ | shown in Fig. 9 |

At the three checkpoints the network is about as accurate as the paper's: closer at
$e^{i\pi/3}$, similar at $1/2$, and less accurate at $-0.2+1.5i$. Its loss distribution is
higher, about $4\times$ in the median, and more in the mean, which is set by a tail from
$10^{-5}$ to $10^{-4}$ near the real axis. Both gaps are consistent with the compressed schedule
(150 epochs against about 700) and a single untuned run. The largest errors in $a$ lie near the
real segment $0\lt \xi\lt 1$. On it $\varphi$ has two double zeros, and just off it $a^{\ast}$ varies
steeply in $\mathrm{Im}\ \xi$: at $\mathrm{Re}\ \xi=\tfrac12$, $\mathrm{Im}\ a^{\ast}/\mathrm{Im}\ \xi$
rises from $2.3$ at $\mathrm{Im}\ \xi=0.2$ to $3.3$ at $10^{-3}$. §10 uses this
network, as trained, for $v_4$.

## 6. Mapping radii (`sftnn/radii.py`)

**The limit in closed form.** Let $z_c$ be a zero of $\varphi$, $d=z_c-p$, and $P(z)=-\prod_{m=1}^{4}(z-z_m)$.
On the segment $z=p+s\ d$, $0\lt s\le1$,

$$
\sqrt{\varphi}\ dz=i\ H(s)\ \frac{ds}{s},\qquad
H(s)=\sqrt{1-s}\ \ \frac{\prod_{m\ne c}\sqrt{1+s\ \alpha_m}}{\prod_{k\ne p}\bigl(1+s\ \beta_k\bigr)},\qquad
\alpha_m=\frac{d}{p-z_m},\quad \beta_k=\frac{d}{p-p_k},
$$

where $k$ runs over the other finite punctures, and the constant $\sqrt{P(p)}/q_p(p)=i$, with
$q_p=q/(z-p)$, is the residue (normalisation $P(p)=-q_p(p)^2$). The principal roots are the
analytic continuation along the segment, because $1+s\ \alpha_m$ moves on a straight line from
$1$ and reaches $(-\infty,0]$ only if $z_m$ lies on $[p,z_c]$. Since $H(0)=1$, the limit is
taken exactly:

$$
\log\rho_p=\log\lvert d\rvert+\mathrm{Re}\int_0^1\bigl(H(s)-1\bigr)\frac{ds}{s}
=\log\lvert d\rvert+\mathrm{Re}\int_0^1\bigl(H(1-u^2)-1\bigr)\frac{2u\ du}{1-u^2}.
$$

The substitution $s=1-u^2$ removes the branch point at the zero, since $\sqrt{1-s}=u$, so the
integrand is analytic on $[0,1]$. $H-1$ is computed as $\mathrm{expm1}$ of a sum of $\mathrm{log1p}$
terms, so nothing cancels near $s=0$. The integral uses composite Gauss–Legendre, graded toward
both ends (12 levels of 16 nodes).

**Choice of zero.** For a Strebel differential the result depends neither on $z_c$ nor on the
path. Two such integrals differ by the integral of $\sqrt\varphi$ over a closed path on the double
cover branched at the zeros, which is an integer combination of the $\ell_{ij}$ and of $2\pi$, and
so is real. The code uses the zero whose segment the Gauss rule resolves best, i.e. the one
furthest from the other zeros and punctures in units of the local panel width.

**Infinity.** Under $u=1/z$ the differential keeps its form, with punctures $\lbrace0,1,1/\xi,\infty\rbrace$,
accessory parameter $a/\xi$ and zeros $1/z_m$. So $\rho_\infty(\xi)$ is $\rho_0$ of that differential.

**Checks** (`tests/test_radii.py`, 10 tests).

* Moeller's four values at $\xi=-0.2+1.5i$ (table above), to all quoted digits.
* At $\xi=-1$, $a^{\ast}=0$ and $\sqrt\varphi=i/z-i/(z-1)-i/(z+1)$, so the limit can be done by hand:
  $(\rho_0,\rho_1,\rho_\xi,\rho_\infty)=(\tfrac12,1,1,\tfrac12)$. Reproduced to $10^{-14}$.
* At the tetrahedral point all four radii equal $\sqrt3/2^{4/3}=0.687\ldots$ to $10^{-14}$. For $\rho_\infty$
  this is done by hand. In the frame $\lbrace\infty,1,\omega,\omega^2\rbrace$, $\omega=e^{2\pi i/3}$, the $\mathbb Z_3$
  symmetry and the normalisation fix $\varphi=-z(z^3+8)/(z^3-1)^2$. Through the zero $z=-2$ the limit
  reduces to $\log\rho_\infty=-\log2+\tfrac13\int_0^1\bigl(\tfrac{\sqrt{1-t}}{1+t/8}-1\bigr)\tfrac{dt}{t}=-\tfrac43\log2$,
  and the affine map $z\mapsto(z-1)/(\omega-1)$ to the standard frame multiplies $\rho_\infty$ by
  $\lvert\omega-1\rvert=\sqrt3$.
* A 30-digit `mpmath` evaluation of the limit (2.23) itself, at $\epsilon=10^{-30}$, with tanh-sinh
  quadrature and no subtraction: agreement to $10^{-13}$.
* The relabelling symmetries $\xi\mapsto1-\xi,\ 1/\xi,\ \bar\xi$ permute the radii (and rescale
  $\rho_\xi$ by $\lvert\xi\rvert^{-2}$ under $1/\xi$). They hold to $10^{-12}$, and the result is independent of the
  zero to $10^{-13}$.

## 7. Critical graph and vertex region (`sftnn/graph.py`)

**The graph is $K_4$.** The critical graph is the union of the horizontal trajectories between
zeros (curves along which $\sqrt\varphi\ dz\gt0$), i.e. the common boundary of the four ring domains. For simple
zeros it is trivalent, and Euler's formula on the sphere with four faces gives 4 vertices and 6
edges. Every face has perimeter $2\pi$. Among connected trivalent multigraphs with 4 vertices
only $K_4$ allows positive edge lengths. A loop bounds a face by itself, so it has length $2\pi$,
and the face on its other side runs twice along the edge that attaches it, so it is longer than
$2\pi$. The only loopless alternative, a 4-cycle with two opposite edges doubled, has faces
$a+a'$, $b+b'$, $a+b+c+d$ and $a'+b'+c+d$, which all equal $2\pi$ only if $c+d=0$. In $K_4$ each pair
of faces shares one edge, and the four triangle equations force opposite edges to be equal:

$$
x=\ell_{0\vert1}=\ell_{\xi\vert\infty},\qquad y=\ell_{0\vert\xi}=\ell_{1\vert\infty},\qquad
w=\ell_{0\vert\infty}=\ell_{1\vert\xi},\qquad x+y+w=2\pi,
$$

where $\ell_{p\vert q}$ is the edge between the faces (ring domains) of $p$ and $q$.

**Moduli space as two triangles.** By Strebel's theorem the edge lengths are coordinates on
moduli space. $\xi\mapsto(x,y,w)$ maps each open half-plane bijectively onto the open triangle
$\Delta=\lbrace x,y,w\gt0,\ x+y+w=2\pi\rbrace$, and the real intervals $(0,1)$, $(1,\infty)$, $(-\infty,0)$ onto its
sides $x=0$, $y=0$, $w=0$. On those intervals two pairs of zeros have merged into double zeros.

**The vertex region is the medial triangle.** In the metric $\lvert\varphi\rvert\ \lvert dz\rvert^2$ each ring
domain is a flat half-infinite cylinder of circumference $2\pi$, and projecting it onto its
boundary circle does not increase lengths. So every closed curve can be pushed onto the critical
graph without getting longer. A closed walk on the graph that is not null-homotopic contains a
simple cycle, and a simple cycle that is not a face boundary separates the punctures two and
two. Hence $\xi\in V_{0,4}$ iff the weighted girth of the critical graph (its shortest simple cycle)
is at least $2\pi$; the faces have exactly $2\pi$. In $K_4$ the remaining simple cycles are three
4-cycles, of lengths $2(x+y)$, $2(y+w)$ and $2(w+x)$, so

$$
V_{0,4}\cap\lbrace\mathrm{Im}\ \xi\gt0\rbrace=\lbrace\max(x,y,w)\le\pi\rbrace ,
$$

the medial triangle of $\Delta$. Its corners are the midpoints of the sides, where each side meets
the fixed line of the reflection that preserves it: $\mathrm{Re}\ \xi=\tfrac12$, $\lvert\xi-1\rvert=1$ and
$\lvert\xi\rvert=1$, at $\xi=\tfrac12$, $2$ and $-1$. These are the only points where $V_{0,4}$ touches the real
axis, and it does so in vertical cusps. Above $\xi=\tfrac12$ the half-width at height $y$ lies between
$0.18y$ and $0.20y$ at $y=10^{-2}$, and between $0.11y$ and $0.125y$ at $y=10^{-4}$.

**Tracing.** From each zero three horizontal trajectories leave at angles $2\pi/3$ apart. Each is
integrated by RK4 on $dz/dt=\overline{\sqrt\varphi}/\lvert\sqrt\varphi\rvert$ until it reaches a zero. Its length
$F=\int\sqrt\varphi\ dz$ is accumulated to rounding accuracy:

* 8-point Gauss–Legendre on the chord of each step;
* after each step, a correction moves the point back onto $\mathrm{Im}\ F=0$, and the chord of that
  move is integrated too;
* the first and last pieces are integrated in $v$, with $z-z_0\propto v^2$, which removes the
  square-root branch point at the zero.

The 12 half-edges must pair into 6 edges whose two traces agree in length, with
$\lvert\mathrm{Im}\ F\rvert\lt10^{-9}$. Faces follow from the ribbon structure: at each zero, the next half-edge
counter-clockwise. The girth is computed by Dijkstra, with a tolerance of $10^{-9}$ for the faces.
It needs no knowledge of the graph's shape.

**Checks** (`tests/test_graph.py`, 25 tests).

* At 12 random moduli the traced graph is $K_4$, its faces have length $2\pi$, and opposite edges
  agree, all to $10^{-12}$.
* Traced lengths equal the complex lengths $\ell_{ij}$ (§3) of homotopic straight segments to $10^{-13}$.
* At the tetrahedral point all six edges have length $2\pi/3$.
* The girth test agrees with $\max(x,y,w)\le\pi$.
* Edge lengths are invariant under the relabelling symmetries.
* The line $\mathrm{Re}\ \xi=\tfrac12$ stays inside $V_{0,4}$ down to $\mathrm{Im}\ \xi=10^{-4}$.

## 8. $v_4$ without networks (`sftnn/v4.py`, `make_v4.py`)

**Symmetry.** The twelve maps generated by $\xi\mapsto1-\xi$, $\xi\mapsto1/\xi$ and $\xi\mapsto\bar\xi$ relabel
the punctures or reverse orientation. They preserve $V_{0,4}$ and the measure $\mu\ d^2\xi$:
$\mu(1-\xi)=\mu(\xi)$, $\mu(1/\xi)=\lvert\xi\rvert^4\mu(\xi)$ and $\mu(\bar\xi)=\mu(\xi)$, tested to $10^{-12}$. The
triangle $A=\lbrace\mathrm{Im}\ \xi\gt0,\ \mathrm{Re}\ \xi\ge\tfrac12,\ \lvert\xi\rvert\le1\rbrace$ is a fundamental domain, so

$$
v_4=\frac{24}{\pi}\int_{A\cap V_{0,4}}\mu\ d^2\xi .
$$

In edge lengths, $A$ is the sixth of $\Delta$ where $w\ge y\ge x$, and $A\cap V_{0,4}=\lbrace w\le\pi\rbrace$. This is a
curvilinear triangle with three corners:

* $e^{i\pi/3}$, where $(x,y,w)=(\tfrac{2\pi}3,\tfrac{2\pi}3,\tfrac{2\pi}3)$;
* the cusp at $\tfrac12$, where $(x,y,w)=(0,\pi,\pi)$;
* the point $M$ on the unit circle, where $(x,y,w)=(\tfrac\pi2,\tfrac\pi2,\pi)$.

Its curved side $w=\pi$ is where the curve separating $\lbrace1,\xi\rbrace$ from $\lbrace0,\infty\rbrace$ has length
exactly $2\pi$. Numerically $M=(23+10\sqrt2\ i)/27$, and its image $T=1/(1-M)=\tfrac12+\tfrac{5\sqrt2}{4}i$ is
where the boundary of $V_{0,4}$ crosses $\mathrm{Re}\ \xi=\tfrac12$. Both closed forms hold to $10^{-12}$; they
were identified numerically, not derived.

**Two quadratures.** On each integration line the boundary of $V_{0,4}$ is located by Brent's
method on $\max(x,y,w)-\pi$, so the integrand is smooth up to both ends and Gauss–Legendre converges
geometrically.

1. Polar about $e^{i\pi/3}$: $\int_{-\pi/2}^{-\pi/6}d\theta\int_0^{R(\theta)}\mu\ r\ dr$. Here $R(\theta)$ is the distance to the
   boundary curve or to the unit circle, and $\theta$ is split at the direction of $M$.
2. Horizontal slices: $\int_0^{\sqrt3/2}dy\int_{1/2}^{X(y)}\mu\ dx$, split at $y=\mathrm{Im}\ M$.

Both rules are composite Gauss–Legendre, with panels graded geometrically toward the cusp,
the corners and the boundary end of each line. At every node, $a^{\ast}$ comes from Newton warm-started along the line (residual
$\lt10^{-11}$), and $\mu$ from §6.

| rule | levels × nodes per panel | $\int_{A\cap V_{0,4}}\mu\ d^2\xi$ | $v_4$ |
|---|---|---|---|
| polar | 10 × 8 | $9.4758648881909$ | $72.39027537727$ |
| slices | 10 × 8 | $9.4758648918131$ | $72.39027540494$ |
| polar | 14 × 12 | $9.4758648918294$ | $72.39027540507$ |
| slices | 14 × 12 | $9.4758648918326$ | $72.39027540509$ |

The two fine rules agree to $2.4\times10^{-11}$, so $v_4=72.3902754051$, uncertain in the last digit. This is
inside Moeller's $72.390\pm0.003$.

## 9. The vertex-region network (`sftnn/indicator.py`, `train_indicator.py`)

As in the paper (Table 5), the network is a real MLP $(\mathrm{Re}\ \xi,\mathrm{Im}\ \xi)\mapsto$ logit.

* Hidden widths $512,32,8,8$, ELU with $\alpha=0.25$, binary cross-entropy against $\Theta(\xi)\in\lbrace0,1\rbrace$.
* AdamW: learning rate $7\times10^{-5}$, weight decay $1.5\times10^{-3}$, global-norm clip 4, batch 64.
* Learning rate $\times0.99$ every 5 epochs. Table 5 says "steps", but per step the rate would fall
  to $4\%$ of its value within one epoch.
* Early stopping with patience 100, at most 600 epochs.

**Labels** (`make_indicator_data.py`, ~17 min). There are $10^5$ training, $10^4$ validation and $10^4$
test moduli, drawn from the paper's sampling region (§5). Each is labelled by Newton from the
accessory network's guess (largest residual $3.8\times10^{-13}$) and by the girth of the traced
graph. 49.2% of the training moduli lie in $V_{0,4}$.

**Result** (best validation epoch 551 of 600, about 7 min):

| accuracy | train | validation | test |
|---|---|---|---|
| this repo | 99.81% | 99.81% | 99.73% |
| paper | 99.34% | 99.27% | 99.68% |

## 10. $v_4$ from the networks (`evaluate_v4.py`)

The paper's integrand is $\Theta_{\rm NN}(\xi)\ \mu\bigl(\xi;a_{\rm NN}(\xi)\bigr)$, where $\Theta_{\rm NN}=1$ where the logit is
positive. It is integrated over the box $[-1.1,2.1]\times[-2.1,2.1]$, which contains $V_{0,4}$, by two
estimators: a $700\times700$ trapezoid rule, and Monte Carlo with $2\times10^6$ uniform points, repeated 5
times. Replacing each network by its exact counterpart on the same grid separates the error
sources.

| estimator | $\Theta$ from | $a$ from | $v_4$ | $v_4-72.3903$ |
|---|---|---|---|---|
| trapezoid, $700\times700$ | network | network | $72.268$ | −0.122 |
| trapezoid, $700\times700$ | exact | network | $72.298$ | −0.093 |
| trapezoid, $700\times700$ | network | exact | $72.307$ | −0.083 |
| trapezoid, $700\times700$ | exact | exact | $72.339$ | −0.051 |
| Monte Carlo, 5 runs of $2\times10^6$ points, mean ± s.d. | network | network | $72.26\pm0.09$ | −0.130 |
| boundary-fitted (§8) | exact | exact | $72.3902754051$ | 0 |
| paper: trapezoid, best of 4 networks | network | network | $72.396$ | +0.006 |
| paper: trapezoid, mean of 4 networks | network | network | $72.320\pm0.146$ | −0.070 |
| paper: Monte Carlo, best network, 5 runs | network | network | $72.366\pm0.096$ | −0.024 |

**Reading the table.** The total error of the network trapezoid, $-0.122$, splits into four parts.

1. **The grid, $-0.051$.** With exact $\Theta$ and $a^{\ast}$ the paper's trapezoid gives $72.339$. The
   integrand jumps across the boundary of $V_{0,4}$, so the rule's error depends on where the grid
   points fall near the boundary. The interleaved sub-grids of the same points (spacing $kh$, with
   $k^2$ offsets) scatter around $v_4$ with an rms of $0.091$, $0.102$, $0.158$ and $0.245$ for
   $k=3,4,5,7$, roughly in proportion to the spacing. At the paper's spacing this suggests a
   placement-dependent error of a few hundredths, of which $-0.051$ is this grid's value.
2. **The accessory network, $-0.041$** (exact $\Theta$). Computed from $a_{\rm NN}$, $\mu$ is off by a median
   $8.4\times10^{-4}$ relative (90th percentile $2.9\times10^{-3}$), and the $\mu$-weighted mean of the error is
   $-5.7\times10^{-4}$. The network's errors in $a$ do not average out; they bias $\mu$ low.
3. **The vertex-region network, $-0.032$** (exact $a^{\ast}$). It disagrees with the exact labels at
   1,185 of the 490,000 grid points (639 wrongly inside, 546 wrongly outside), all within two
   grid spacings of the boundary. The points it drops carry more weight than the points it adds.
4. **Interaction, $+0.002$.**

Neither network respects the symmetry $\xi\mapsto\bar\xi$ exactly. Doubling the network pipeline's
upper half-plane gives $72.315$, and doubling its lower half-plane gives $72.221$. That gap
measures the networks' error without any exact computation. Monte Carlo integrates the same
network integrand without a grid, so it should sit near $72.390-0.071=72.319$. Its 5-run mean is
$72.26\pm0.04$ (standard error), $1.4$ standard errors below.

All of these errors are a few hundredths, the size of the paper's own deviations from $72.390$,
so agreement at that level does not by itself validate the networks. The paper's uncertainty
from its four networks, $\pm0.146$, is the size of the total error found here, $-0.122$.

## 11. Reproduce

```bash
pip install -r requirements.txt
pytest tests                                   # 75 tests, ~3 min

# accessory network (§§4-5)
python make_ground_truth.py                    # 300 solves, ~2 min
python train.py --batch 128 --warmup 5 --period 1 --epochs 150 --patience 40 --out runs/main --resume
                                               # ~85 min on 3 CPU cores; --resume continues after an interruption
python evaluate.py --run runs/main             # ~3 min
python make_figure.py

# contact term (§§6-10)
python make_v4.py                              # v4 without networks, ~25 min
python make_indicator_data.py                  # vertex-region labels, ~17 min
python train_indicator.py                      # vertex-region network, ~7 min
python evaluate_v4.py --exact-grid             # v4 from the networks, and on the same grid
                                               # with exact ingredients, ~45 min
python make_figure_v4.py
```

`make_v4.py` and `evaluate_v4.py` save their progress and resume after an interruption.

## Layout

```
sftnn/strebel.py       zeros, complex lengths, weighted Strebel loss
sftnn/solver.py        Gauss-Newton + continuation for a*(xi); batched Gauss-Newton
sftnn/ground_truth.py  a*(xi) anywhere in the sampling region
sftnn/network.py       complex MLP, CELU (accessory network)
sftnn/sampling.py      moduli sampling (Appendix B region)
sftnn/radii.py         mapping radii rho_0, rho_1, rho_xi, rho_oo
sftnn/graph.py         critical graph by tracing horizontal trajectories; faces, girth, Theta
sftnn/v4.py            v4 without networks: boundary of V, two quadratures over 1/12 of V
sftnn/exact.py         a*, Theta and mu for many moduli at once
sftnn/indicator.py     vertex-region network (real MLP, ELU)
train.py, evaluate.py, make_ground_truth.py, make_figure.py              accessory network
make_v4.py, make_indicator_data.py, train_indicator.py, evaluate_v4.py,
make_figure_v4.py                                                         contact term
data/ground_truth.npz  a*(xi) on 300 held-out moduli
data/indicator.npz     Theta(xi) labels: 1e5 train, 1e4 validation, 1e4 test moduli
runs/main/             accessory network: parameters, training log, evaluation
runs/indicator/        vertex-region network: parameters, training log, accuracies
runs/v4/               ground_truth.json (v4 without networks), nn_pipeline.json (§10)
figs/                  results.png (§5), v4.png (top of this page)
legacy/                May 2025 code, unchanged; restored commented-out variants
tests/                 error hierarchy, checkpoints, mpmath cross-checks, symmetries, gradients,
                       merging zeros, training loop, mapping radii, critical graph, v4
```

## History

The `legacy/` code was written in March–May 2025, independently of the authors' repository,
as a first project in both string field theory and deep learning. It was set aside when I
started Part III at Cambridge. The diagnosis in §2 (August 2026), and the corrected package,
solvers, contact-term pipeline, tests and training runs (December 2026), were done with the
help of an AI assistant (Claude). Every number quoted here is produced by code in this
repository.
