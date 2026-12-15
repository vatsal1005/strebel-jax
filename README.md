# Strebel differentials and the four- and five-string contact terms from neural networks (JAX)

A reproduction of H. Erbin and A. H. Fırat, *Characterizing 4-string contact interaction using
machine learning*, [arXiv:2211.09129](https://arxiv.org/abs/2211.09129) (JHEP 04 (2024) 016).[^code]
The paper trains two networks on the four-punctured sphere: one for the accessory parameter of
the Strebel differential, without labels, and one for the vertex region. With the mapping radii,
these give the quartic contact term $v_4$ of the closed-string tachyon. This repository
reproduces each step and checks each network against a computation of the same quantity
without networks. Sections 11 to 13 extend the method to any number of punctures and compute
the quintic term $v_5$, without networks and from the networks. Section 14 discusses six and more
punctures, and section 15 the Strebel conditions at higher genus.

| | this repo | literature |
|---|---|---|
| $v_4$ without networks: Newton solver, traced critical graph, boundary-fitted quadrature (§8) | $72.3902754051$, two quadratures agreeing to $2\times10^{-11}$ | $72.390\pm0.003$ (Moeller 2004); $72.39$ (Belopolsky 1994); $72.414$ (Yang–Zwiebach 2005) |
| $v_4$ from the two networks: trapezoid on the paper's $700\times700$ grid / Monte Carlo, 5 runs of $2\times10^6$ points (§10) | $72.268$ / $72.26\pm0.09$ | $72.396$ / $72.366\pm0.096$ (Erbin–Fırat, best network) |
| the same grid with exact $a^{\ast}$ and exact vertex region (§10) | $72.339$ | – |
| $v_5$ without networks: Newton solver on the prism cells of the vertex region, product quadrature (§12) | $\kappa^2V_{t^5}=9.92118\pm0.00001$, i.e. $v_5=-1190.542\pm0.001$ | $\kappa^2V_{t^5}=9.924\pm0.008$ (Moeller 2006) |
| $v_5$ from the two networks: Monte Carlo, 4 runs of $5\times10^5$ draws (§13) | $\kappa^2V_{t^5}=9.636\pm0.020$, 2.9% low | – |
| mapping radii $\rho_0,\rho_1,\rho_\xi,\rho_\infty$ at $\xi=-0.2+1.5i$ (§6) | $0.698193,\ 0.886280,\ 1.341185,\ 0.461379$ | $0.69819,\ 0.88628,\ 1.34118,\ 0.46138$ (Moeller 2004) |
| accessory network: median loss on the training moduli (§5) | $1.7\times10^{-7}$ | $3.8\times10^{-8}$ |
| vertex-region network: accuracy on test moduli (§9) | 99.73% | 99.68% |
| tests | `pytest tests`: 110 tests, ~5 min on a laptop CPU | |

Without networks, $v_4=72.3902754051$, inside Moeller's error bar. The network pipeline is low by
$0.122$, or 0.17%, which is inside the spread of the paper's four networks, $72.320\pm0.146$.
Replacing its inputs one at a time on the same grid splits this into $-0.051$ from the trapezoid
grid itself, $-0.041$ from the accessory network and $-0.032$ from the vertex-region network (§10).
For five punctures, without networks, $\kappa^2V_{t^5}=9.92118\pm0.00001$, $0.35\sigma$ below Moeller's Monte
Carlo value $9.924\pm0.008$ (§12). From the two networks, trained by the paper's recipe, Monte
Carlo gives $9.636\pm0.020$, 2.9% low: the accessory network adds 1.7%, and the vertex-region
network, 95% accurate, removes 5.0 ± 0.8% (§13).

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
  to 4% of its value within one epoch.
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

## 11. Any number of punctures (`sftnn/general.py`)

Put the punctures at $\lbrace0,1,\xi_1,\dots,\xi_{n-3},\infty\rbrace$, write $p=(0,1,\xi_1,\dots,\xi_{n-3})$ for the
finite ones and $q(z)=\prod_j(z-p_j)$. Every quadratic differential with $\varphi\sim-(z-p)^{-2}$ at all
$n$ punctures is

$$
\varphi=\frac{P}{q^2},\qquad P(z)=q(z)\bigl(A(z)-z^{n-3}\bigr)+L(z),\qquad
L(z)=-\sum_j q'(p_j)\ \frac{q(z)}{z-p_j},
$$

with $A(z)=a_0+a_1z+\dots+a_{n-4}z^{n-4}$: $n-3$ complex accessory parameters. Indeed the conditions
are $P(p_j)=-q'(p_j)^2$ at the $n-1$ finite punctures and, at $\infty$, $\deg P=2n-4$ with leading
coefficient $-1$. $L$ is the Lagrange interpolant of the first set, so $P-L$ is divisible by $q$,
and the quotient is $A-z^{n-3}$. For $n=4$ this is §1's $P$ with $a=a_0+1+\xi$.

Nothing else changes. $\varphi$ is Strebel iff all $\binom{2n-4}{2}$ complex lengths between its
$2n-4$ zeros are real, which is $2(n-3)$ independent real conditions for $2(n-3)$ real unknowns.
The segment integrals of §3 (any number of other zeros and punctures on the factorised
integrand), the pair weights and their connectivity argument, and the mapping radii of §6 (with
$\infty$ treated in $1/z$) carry over unchanged.

**Checks** (`tests/test_general.py`, 18 tests).

* For $n=4$ the numerator and the six lengths equal those of `sftnn/strebel.py` to $10^{-13}$, and
  the four radii those of `sftnn/radii.py` to $10^{-14}$.
* The normalisation at every puncture, for $n=5,6,7$, and the inverse map from $P$ back to $A$.
* The exact solutions below, for $n=4,\dots,8$.
* The six-puncture family of §14 at $r=0.3$: the cube, its edge lengths, and a girth below $2\pi$.

**Symmetric points.** With the punctures at $0$, $\infty$ and the $m$-th roots of unity $\omega^k$, $\omega=e^{2\pi i/m}$, $m=n-2$,
$P=-(z^{2m}+(m^2-2)z^m+1)$, i.e. $A=0$. Under $t=z^m$ this is the unique differential with these
residues on the three-punctured $t$-sphere, hence Strebel, and so is its pull-back. The radii
are elementary there: on the ray from $0$ to the zero $t=-v$, where $v+1/v=m^2-2$, the integrand of §6
is $\sqrt{s^2-(m^2-2)s+1}/(s(1+s))$, whose antiderivative is a sum of logarithms, and the same
holds at $t=1$. For $m\ge3$,

$$
\rho_0=\rho_\infty=\Bigl(\frac{m-2}{m+2}\Bigr)^{1/2}\Bigl(\frac{4}{m^2-4}\Bigr)^{1/m},\qquad
\rho_{\omega^k}=\Bigl(\frac{m-2}{m+2}\Bigr)^{1/m}\frac{4}{\sqrt{m^2-4}},
$$

so $\mu=\rho_0^{-4}\rho_1^{-2m}$ is $5^{25/3}/2^{44/3}=25.6829$ for $n=5$, $3^9/2^8$ for $n=6$ and $2^{12}$ for
$n=8$. For $n=4$, i.e. $m=2$, it is $16$, with $\rho_0=\rho_\infty=\tfrac12$ and $\rho_{\pm1}=1$. For $n=4,\dots,8$ the code gives $A=0$ and
residuals below $10^{-13}$, and these radii to $2\times10^{-14}$.

## 12. Five punctures without networks (`sftnn/quintic.py`, `sftnn/v5.py`, `make_v5.py`)

**Target.** Moeller ([hep-th/0609209](https://arxiv.org/abs/hep-th/0609209), eq. 6.12) finds the quintic
tachyon coupling $\kappa^2V_{t^5}=9.924\pm0.008$, integrating $\mu$ over $1/120$ of $V_{0,5}$ by VEGAS Monte Carlo on
interpolated grids (eq. 6.2; the error is dominated by the interpolation). In the paper's normalisation
(eq. 3.11), $v_5=-\tfrac{2}{\pi^2}\int_{V_{0,5}}\mu\ d^2\xi_1d^2\xi_2=-5!\ \kappa^2V_{t^5}$, so the target is
$v_5=-1190.9\pm1.0$. In the same way $v_4=-4!\ \kappa^2V_{t^4}$.

**The critical graph is a prism.** For simple zeros the graph is trivalent, and Euler's formula
with five faces gives 6 vertices and 9 edges. In $V_{0,5}$ it has no loops, bridges or bigons.

* A loop bounds a face of perimeter $2\pi$ by itself, so the face on its other side exceeds $2\pi$.
* A bridge runs inside one face, and the closed curve around either side of it is shorter than
  that face's perimeter, $2\pi$. It encloses at least two punctures (with one, the outer face
  would again exceed $2\pi$).
* A bigon with edges $a,b$: the curves around it and either neighbouring face have lengths
  $4\pi-2a$ and $4\pi-2b$, so $a=b=\pi$, a set of measure zero.

Parallel edges imply a bigon or a bridge, so the graph is simple, and the only simple planar cubic
graph on 6 vertices is the triangular prism, since $K_{3,3}$ is not planar. Moeller finds the same.
Label its zeros $u_1,u_2,u_3$ (one triangle) and $v_1,v_2,v_3$ (the other), with vertical edges
$f_a=u_av_a$, triangle edges $e_a$ opposite $u_a$ and $e_{a+3}$ opposite $v_a$, and quadrilateral faces
$Q_a$ bounded by $e_a$, $e_{a+3}$ and the two verticals other than $f_a$. With

$$
\alpha_a=\pi-\ell(e_a),\qquad \beta_a=\pi-\ell(e_{a+3}),\qquad
\textstyle\sum_a\alpha_a=\sum_a\beta_a=\pi,\qquad \ell(f_a)=\pi-\alpha_a-\beta_a ,
$$

all five faces have perimeter $2\pi$, and $t=(\alpha_1,\alpha_2,\beta_1,\beta_2)$ are coordinates on the
**cell** of one labelling (Strebel's theorem: the metric graph determines the surface).

**Vertex region in the cell.** A curve around two faces that share edges of total length $x$ has
length $4\pi-2x$, so $V_{0,5}$ requires $\ell(e_a)\le\pi$ (around $Q_a$ and a triangle); around two
quadrilaterals the bound holds because the verticals sum to $\pi$. With positive verticals the cell
part of $V_{0,5}$ is the polytope

$$
P=\lbrace\alpha,\beta\ge0,\ \textstyle\sum\alpha=\sum\beta=\pi,\ \alpha_a+\beta_a\le\pi\rbrace,\qquad
\mathrm{vol}\ P=\pi^4/8 .
$$

(For fixed $\alpha$ the constraints cut three disjoint corners, of total area fraction $\sum_a\alpha_a^2/\pi^2$,
off the $\beta$-triangle of area $\pi^2/2$, and that fraction averages to $\tfrac12$ over the $\alpha$-triangle.)

The prism has 6 orientation-preserving automorphisms, so $V_{0,5}$ is the union of $5!/6=20$
labelled cells, all with the same integral (relabelling invariance of $\mu\ d^4\xi$), and

$$
\int_{V_{0,5}}\mu\ d^4\xi=20\ I_{\rm cell},\qquad I_{\rm cell}=\int_P\mu\bigl(\xi(t)\bigr)\ \Bigl\lvert\det\frac{\partial\xi}{\partial t}\Bigr\rvert\ d^4t,
\qquad \kappa^2V_{t^5}=\frac{I_{\rm cell}}{3\pi^2}.
$$

**Solving in the cell.** At the symmetric point of §11, $\xi=(\omega,\omega^2)$ with $\omega=e^{2\pi i/3}$ and $A=0$, the triangles are
the faces of $0$ and $\infty$ and all $\alpha_a=\beta_a=\pi/3$. Every point of $P$ is reached by
continuation from there. The unknowns are $(\xi_1,\xi_2,a_0,a_1)$ (8 real); the equations are the 15
weighted Strebel residuals and the nine weighted edge-length residuals
$w_e\ \mathrm{wrap}(s_e\ \mathrm{Re}\ \ell_e-L_e(t))$, where $\ell_e$ is the segment integral between the edge's
two zeros, $s_e=\pm1$ its orientation at the seed, and $\mathrm{wrap}$ removes the $2\pi$ by which the
segment can differ from the edge when it passes a puncture on the other side. Three things are
tracked along the path, because each fails silently otherwise:

* the zeros keep their labels (each is polished by Newton on $P$ from its previous position,
  never re-sorted from an eigenvalue solver);
* the root $\sqrt{u_k}$ of each bisector direction (§3) is chosen continuously: the principal root
  flips sign when $u_k$ crosses the negative axis, and with it the sign of $\ell_e$;
* chords of the outer triangle are computed in $1/z$, where they do not pass near $\infty$.

Steps are predictor–corrector along straight lines in $t$ (tangent from the implicit function
theorem, Gauss–Newton with QR, step halving on failure). The same Jacobian gives
$\partial\xi/\partial t$.

**Singularities.** In the coordinates $\phi_a=\ell(f_a)$ (the verticals) and $\alpha$, the cell is
$\phi\in\Delta=\lbrace\phi\ge0,\ \sum\phi=\pi\rbrace$ and $\alpha\in H(\phi)$, a hexagon, with unit Jacobian. The
walls $\phi_a=0$, where two zeros merge, are the sides of $\Delta$; the faces of $H$ are the boundary of
$V_{0,5}$. `probe_v5.py` follows $f=\mu\ \lvert\det\partial\xi/\partial t\rvert$ along straight lines from the
symmetric point to the distance $d=10^{-8}$ (in units of the line's length) from a target:

| target | $f$ per decade of $d$ | behaviour |
|---|---|---|
| a face, $\ell(e_1)=\pi$ | increments $1.64,\ 0.18,\ 0.019,\dots$ | smooth, $f\to19.1687$ |
| a wall, $\phi_1=0$ | increments $\to5.0150$ | $\log(1/d)$ |
| two walls, $\phi_1=\phi_2=0$ | increments $52,54,62,72,82,92,102$ | $\log^2(1/d)$ |
| a $\mathbb Z_5$ corner, $\alpha=\pi e_1$, $\beta=\pi e_2$ | ratios $\to6.310=10^{4/5}$ | $d^{-4/5}$ |

At the six $\mathbb Z_5$ corners, $\alpha=\pi e_a$ and $\beta=\pi e_b$ with $a\ne b$, four edges shrink to zero and the
six zeros merge into two triple zeros joined by five edges of length $\pi$. The punctures then sit
at the fifth roots of unity (up to a Möbius map): $\varphi=-25z^3dz^2/(z^5-1)^2$ is the pull-back of
$-dt^2/(t(t-1)^2)$ under $t=z^5$, and every $\rho=4/5$. In the frame here the corner is
$\xi=\bigl(\tfrac{3-\sqrt5}2,\tfrac{1-\sqrt5}2\bigr)$, with $\mu=2205.4035111795$ in closed form, which the cell
solver approaches as $d^{4/5}$.

**Quadrature.** $f$ is invariant under simultaneous permutations of $a$ and under $\alpha\leftrightarrow\beta$, the 12
symmetries of the prism (six relabel the punctures, six also reverse the orientation, which
conjugates $\xi$ and preserves $\mu$). So $I_{\rm cell}$ is 12 times the integral over $\phi_1\ge\phi_2\ge\phi_3$ and
half of $H(\phi)$. Outer: Duffy coordinates collapsed at the corner $\phi=(\pi,0,0)$, graded cubically
toward it and toward the wall $\phi_3=0$. Inner: three triangles from the hexagon's centre, graded
quadratically toward the far edge and by a polynomial smoothstep toward its ends, where the
hexagon's corners approach the $\mathbb Z_5$ points. Gauss–Legendre in every variable. Each node is
solved by continuation from a neighbouring node (`make_v5.py` orders them so that every step
approaches a wall head-on) to a residual below $10^{-10}$. The exceptions (third column below)
are the outer rule's nodes closest to a corner $\phi=\pi e_a$, at distance $1.2\times10^{-5}$ for $n_r=8$ and
$1.2\times10^{-6}$ for $n_r=12$, with residuals up to $2\times10^{-6}$; together they contribute less than
$10^{-15}$ to $I_{\rm cell}$.

| rule $(n_r,n_s,n_\rho,n_\sigma)$ | nodes | residual above $10^{-10}$ | $I_{\rm cell}$ | $\kappa^2V_{t^5}$ |
|---|---|---|---|---|
| (4,4,4,4) | 768 | 0 | 293.34868 | 9.90748 |
| (6,6,6,6) | 3,888 | 0 | 293.75598 | 9.92123 |
| (8,8,6,6) | 6,912 | 0 | 293.75810 | 9.92131 |
| (8,8,8,8) | 12,288 | 2 | 293.75406 | 9.92117 |
| (12,12,8,8) | 27,648 | 18 | 293.75433 | 9.92118 |
| (8,8,12,12) | 27,648 | 15 | 293.75407 | 9.92117 |

Refining the outer rule from 6 to 8 to 12 points changes $I_{\rm cell}$ by $+2.1\times10^{-3}$, then
$+2.7\times10^{-4}$; refining the inner rule in the same steps changes it by $-4.0\times10^{-3}$, then
$+1.0\times10^{-5}$. For a product rule,
$Q_o\otimes Q_i-1=(Q_o-1)\otimes1+1\otimes(Q_i-1)+(Q_o-1)\otimes(Q_i-1)$: the outer and inner errors add,
up to a product of the two. So the two 12-point refinements combine to
$I(12,12,8,8)+I(8,8,12,12)-I(8,8,8,8)$, and taking the sum of the last two changes as its error,

$$
I_{\rm cell}=293.7543\pm0.0003,\qquad \kappa^2V_{t^5}=9.92118\pm0.00001,\qquad v_5=-1190.542\pm0.001 .
$$

This is $0.35\sigma$ below Moeller's $9.924\pm0.008$.

**Checks** (`tests/test_quintic.py`, 7 tests).

* At the symmetric point the traced graph is the prism with triangle edges $2\pi/3$ (around $0$ and
  $\infty$) and verticals $\pi/3$, to $10^{-12}$.
* At a random cell point the traced graph is the prescribed prism, with all nine edge lengths
  equal to their targets to $10^{-10}$, and it lies in $V_{0,5}$.
* The integrand at the 12 images of that point under the cell symmetries agrees to $10^{-10}$.
* Just outside $P$, at $\ell(e_1)=\pi+0.2$, the girth is $2\pi-0.4$ (the curve around $Q_1$ and a
  triangle), to $10^{-9}$.
* $z\mapsto1-z$ and $z\mapsto1/z$ map a Strebel solution to a zero of the loss, below $10^{-24}$, that Newton
  recovers from a perturbed start, and $\mu$ transforms as a density, to $10^{-12}$.
* The $\mathbb Z_5$ corner limit above, to $2\times10^{-5}$ at $d\approx10^{-6}$.

## 13. Five punctures from the networks (`train5.py`, `make_indicator_data5.py`, `evaluate_v5.py`)

The paper's pipeline (§§5, 9, 10) with two complex moduli $\xi=(\xi_1,\xi_2)$: an accessory network
$\xi\mapsto(a_0,a_1)$ trained on the loss of §11, labels by Newton from its guess, a vertex-region network
trained on the labels, and Monte Carlo over moduli space. §12 gives the value to compare with.

**Where the vertex region lies** (`v5_region.py`). The 120 relabellings of the punctures, with
complex conjugation, map the nodes of a product rule of §12 onto nodes that fill $V_{0,5}$. Over the
nodes of all six rules,

$$
\lvert\xi_k-\tfrac12\rvert\le3.089,\qquad \lvert\xi_k\rvert,\ \lvert\xi_k-1\rvert\ge0.2889,\qquad \lvert\xi_1-\xi_2\rvert\ge0.1776 .
$$

These extremes move by less than $0.005$ from the $(8,8,8,8)$ to the $(12,12,8,8)$ rule, whose nodes come
closer to the boundary. The networks work on the domain $D$ given by $\lvert\xi_k-\tfrac12\rvert\le3.4$,
$\lvert\xi_k\rvert,\lvert\xi_k-1\rvert\ge0.2$ and $\lvert\xi_1-\xi_2\rvert\ge0.12$. Moduli are drawn with density
$p(\xi)=\prod_k\pi^{-1}\bigl(1+\lvert\xi_k-\tfrac12\rvert^2\bigr)^{-2}$, the round measure of the sphere centred at $\tfrac12$
(`sftnn/sampling.py`), restricted to $D$ for training. The nodes' weights also give the volume of
$V_{0,5}$, $142.87$, and $\int_{V_{0,5}}\mu=5875.09=60\pi^2\times9.92118$.

**Accessory network** (`train5.py`). The network of §5 with two complex inputs and outputs, trained
on the loss of §11 over the 15 pairs of zeros, on $10^5$ moduli in $D$, with AdamW as in §5, batch 128.

| | learning rate | epochs | time | validation loss: median | mean |
|---|---|---|---|---|---|
| stage 1 | $4\times10^{-4}$ after a 5-epoch warm-up, then $\times0.96$ per epoch | 49 | 1.7 h, 4 cores | $1.2\times10^{-3}$ | $2.1\times10^{-3}$ |
| stage 2, from stage 1 | 8-epoch warm-up to $2\times10^{-4}$, held for 52 epochs, then $\times0.93$ per epoch; parameters averaged | 120 | 3.7 h, 4 cores | $3.2\times10^{-4}$ | $6.1\times10^{-4}$ |
| four punctures (§5) | $4\times10^{-4}$ after a 5-epoch warm-up, then $\times0.94$ per epoch | 150 | 1.4 h, 3 cores | $1.7\times10^{-7}$ | $2.2\times10^{-6}$ |

Stage 1 is the first 49 epochs of a run planned for 150 and interrupted; `--epochs 49` reproduces
it. Stage 2 starts from its best epoch and validates an exponential average of the parameters
(decay $0.9995$ per step). At the constant rate, the validation median of the raw parameters
scatters between $9\times10^{-4}$ and $8\times10^{-3}$ from epoch to epoch, while that of the average falls
steadily, by about 1% per epoch. In the final decay the two meet, at $3.4\times10^{-4}$ and
$3.2\times10^{-4}$. The same network, with as many training moduli in twice the dimension, ends three
orders of magnitude above four punctures. On the labelled moduli below, $\max_j\lvert a_j-a_j^{\ast}\rvert$ has
median $0.032$ and 90th percentile $0.086$ (four punctures: $6.9\times10^{-4}$ and $1.8\times10^{-3}$, §5). In $V_{0,5}$ the
network's $\mu$ is off by a median 3.3%, 90th percentile 9.8% (four punctures: 0.08% and 0.29%, §10).

**Labels** (`make_indicator_data5.py`, ~4 h). $10^5$ training, $10^4$ validation, $10^4$ test and $10^5$ further
moduli are drawn from $p$ on all of $\mathbb C^2$, and $\Theta=0$ outside $D$. Inside $D$, which holds 75.3% of
the draws, five Gauss-Newton steps from the network's guess bring the residual (the largest weighted
$\lvert\mathrm{Im}\ \ell\rvert$) below $10^{-12}$ at 98.6% of the moduli. The rest are continued from the nearest
solved moduli, and the 0.6% still above $10^{-12}$ get 20 more steps. Then $\Theta$ follows from the girth
of the traced graph (§7), and $\mu$ from the radii. 0.33% of the moduli in $D$ end with residuals
between $10^{-12}$ and $6\times10^{-11}$; by their girth none of them lies in $V_{0,5}$, and they are dropped.
19.1% of all draws lie in $V_{0,5}$.

**Vertex-region network** (`train_indicator.py --data data/indicator5.npz`, ~8 min). The network and
training of §9, with the four inputs $\mathrm{Re}\ \xi_k$, $\mathrm{Im}\ \xi_k$, on the labelled moduli in $D$.

| accuracy | train | validation | test |
|---|---|---|---|
| five punctures: at most 600 epochs, as in §9 (best epoch 562) | 96.50% | 94.95% | 95.06% |
| five punctures: at most 3000 epochs (stopped early after 941, best epoch 840) | 97.02% | 95.13% | 95.46% |
| four punctures (§9) | 99.81% | 99.81% | 99.73% |

The longer run repeats the shorter one exactly for 600 epochs and then gains 0.2% in validation and
0.4% in test accuracy: the gap to four punctures is not the epoch budget. The 600-epoch network is used below.

**Monte Carlo** (`evaluate_v5.py`, ~1.5 h). With $\Theta=0$ outside $D$, $\kappa^2V_{t^5}=\mathbb E_p[\Theta\mu/p]/(60\pi^2)$.
On the labelled draws, each network ingredient replaces its exact counterpart in turn; the paired
differences have far smaller errors than the estimates themselves. The vertex-region network is
compared only on the test and further draws, which it has not seen. Both networks are also run on
fresh draws, as the paper does for four punctures. Errors are standard errors.

| draws | $\Theta$ from | $a$ from | $\kappa^2V_{t^5}$ | minus exact, same draws |
|---|---|---|---|---|
| all labelled, $2.2\times10^5$ | exact | exact | $9.999\pm0.056$ | |
| all labelled, $2.2\times10^5$ | exact | network | $10.167\pm0.057$ | $+0.168\pm0.004$ |
| all labelled, $2.2\times10^5$ | exact | network, then one Gauss-Newton step | $9.999\pm0.056$ | $+0.0004\pm0.0002$ |
| test and further, $1.1\times10^5$ | exact | exact | $10.031\pm0.080$ | |
| test and further, $1.1\times10^5$ | network | exact | $9.529\pm0.086$ | $-0.502\pm0.077$ |
| test and further, $1.1\times10^5$ | network | network | $9.698\pm0.087$ | $-0.333\pm0.077$ |
| fresh, 4 runs of $5\times10^5$ | network | network | $9.636\pm0.020$ | |
| prism cells (§12) | exact | exact | $9.92118\pm0.00001$ | |
| Moeller 2006 | | | $9.924\pm0.008$ | |

**Reading the table.**

1. **Exact ingredients**, $9.999\pm0.056$, are $1.4$ standard errors above §12: the sampling, the domain
   $D$ and the labels reproduce the integral.
2. **The accessory network, +1.7%.** Its errors in $\mu$ do not average out. One Gauss-Newton step
   from its guess brings $\max_j\lvert a_j-a_j^{\ast}\rvert$ to a median $3.6\times10^{-4}$, the error in $\mu$ to 0.016%,
   and the shift to 0.004%.
3. **The vertex-region network, −5.0 ± 0.8%.** Of the 82,441 labelled moduli in $D$ that it has
   not seen, it puts 1,790 wrongly inside, which add $+1.53$, and 2,411 wrongly outside, which remove
   $-2.03$. Its error is the difference of two terms of 15% and 20% of the integral. The
   3000-epoch network gets 1,836 and 2,153 wrong, adding $+1.44$ and removing $-1.84$, a net
   $-0.40\pm0.07$.
4. **Both networks**, $-0.33\pm0.08$ on the same draws, the sum of the two. On fresh draws the
   pipeline gives $9.636\pm0.020$, $0.285\pm0.020$ or 2.9% below §12; in the paper's sign,
   $v_5=-1156.3\pm2.4$ against $-1190.542\pm0.001$.

At four punctures the same recipe is low by 0.17% (§10); at five, by 2.9%, about 35 times
Moeller's error bar. Both networks lose accuracy in the larger moduli space with the same sizes and
numbers of training moduli. The accessory network's guess remains good enough for Newton: five
steps reach $10^{-12}$ at 98.6% of the moduli, and one step removes its bias. The vertex-region
network's error, a balance of wrong inclusions and exclusions that carry 15% and 20% of
the integral, is the larger one.

## 14. Beyond five punctures (`n6_family.py`)

**What carries over.** The building blocks are written for any $n$: the differential and loss (§11), the
mapping radii, the tracing of the critical graph and its girth (`sftnn/graph.py` never assumes a
graph shape), Newton from a network's guess, and the networks, with $n-3$ complex inputs and
outputs. The loss needs no knowledge of the critical graph, which a direct method such as the
cells of §12 must fix in advance.

**The vertex region needs the girth.** The paper replaces "every closed curve around two or more
punctures has length at least $2\pi$" by "every edge of the critical graph has length at most
$\pi$", and notes that this holds for four and five punctures only. In $V_{0,n}$ the critical graph
has no edge cut of size one or two. For a cut $\lbrace e,e'\rbrace$, the two faces on either side of $e$ are
also those of $e'$, and their boundaries, minus $e$ and $e'$, form one closed curve on each side of the
cut, of total length $4\pi-2(\ell_e+\ell_{e'})$. For a bridge $e$ the face on both sides is the same,
and the total is $2\pi-2\ell_e$. Either way one of the curves is shorter than $2\pi$. A curve around a
single puncture is at least $2\pi$ long: the closed trajectories of that puncture's ring domain have
length $2\pi$ and are geodesics of the flat metric $\lvert\varphi\rvert^{1/2}\lvert dz\rvert$, whose cone angles at the
zeros exceed $2\pi$, so they are the shortest curves in their class. The short curve therefore has at
least two punctures on each side, and the surface is outside $V_{0,n}$. So in $V_{0,n}$ the graph is
3-edge-connected. For simple zeros it is cubic, hence 3-connected, and it is the dual of a
triangulation of the sphere with the punctures as vertices. Each simple cycle bounds a set $F$ of
faces with connected union and connected complement. The cycle has length
$2\pi\lvert F\rvert-2\sum_{e\subset F}\ell_e$, the sum over the edges inside $F$, so

$$
\Theta=1\iff\sum_{e\subset F}\ell_e\le\pi\bigl(\lvert F\rvert-1\bigr)\quad\text{for all such}\ F\ \text{with}\ 2\le\lvert F\rvert\le n-2 .
$$

Two faces with a connected union share exactly one edge, so for $\lvert F\rvert=2$ this is $\ell_e\le\pi$. For
$n\le5$, $F$ or its complement has two faces, and that is the whole condition. From $n=6$ on, three
faces against three add new conditions. `n6_family.py` follows the six-punctured spheres with
punctures $r\omega^k$ and $e^{i\pi/3}\omega^k/r$, with $k=0,1,2$ and $\omega=e^{2\pi i/3}$, by continuation from the regular
octahedron at $r=0.5176$, where every edge is $\pi/2$. The critical graph stays a cube. The three
edges at each of its zeros $z=0$ and $z=\infty$ have length $a$, the other six $\pi-a$, and the curve
around the three punctures $r\omega^k$ is the hexagon of the short edges, of length $6(\pi-a)$:

| $r$ | $a/\pi$ | $\mathrm{girth}/\pi$ | every edge $\le\pi$ | girth $\ge2\pi$ |
|---|---|---|---|---|
| 0.5176 | 0.5000 | 2.0000 | yes | yes |
| 0.45 | 0.5887 | 2.0000 | yes | yes |
| 0.40 | 0.6525 | 2.0000 | yes | yes |
| 0.35 | 0.7138 | 1.7173 | yes | no |
| 0.30 | 0.7718 | 1.3692 | yes | no |
| 0.27 | 0.8047 | 1.1715 | yes | no |

The Strebel residuals are below $2\times10^{-14}$ and the face perimeters equal $2\pi$ to $2\times10^{-14}$.
The family leaves $V_{0,6}$ at $r^{\ast}=0.38864$, where $a=2\pi/3$, while every edge stays below $\pi$. The girth
test of §7 needs no change.

**What grows with $n$.**

* The loss: $\binom{2n-4}{2}$ segments, each with $3n-7$ factors per quadrature node: $6\times5$ for $n=4$,
  $15\times8$ for $n=5$ and $28\times11$ for $n=6$.
* The networks: with the paper's sizes and as many training moduli, at $n=5$ the accessory
  network's loss ends three orders of magnitude above $n=4$, and the vertex-region network's test
  accuracy falls from 99.7% to 95.1%. The pipeline's error grows from 0.17% to 2.9% (§13).
* The labels: every labelled modulus needs an exact solution. At $n=5$, five Newton steps from the
  network's guess converge at 98.6% of the moduli, and the $2.2\times10^5$ labels of §13 take about
  4 h on 4 cores.
* The direct method of §12 needs one cell solver and one product rule per type of critical
  graph in $V_{0,n}$, each the dual of a triangulation of the sphere with $n$ vertices. There are
  $1,1,2,5,14,50,233$ such triangulations for $n=4,\dots,10$ (OEIS A000109), and each type has its own
  walls and corners. Monte Carlo over moduli space
  with the two networks never needs the cells; its error depends on how well the sampling density
  follows $\mu$ on $V_{0,n}$.

We know of no published value of the sextic coupling to compare with.

## 15. Higher genus: the Strebel conditions, and one puncture (`sftnn/torus.py`, `torus11.py`)

Let $\Sigma$ be a compact Riemann surface of genus $g$ with punctures $P=\lbrace p_1,\dots,p_n\rbrace$, $n\ge1$,
$2g-2+n\gt0$, and let $Q_P$ be the quadratic differentials that are holomorphic on $\Sigma\setminus P$ and
equal $-dz^2/z^2+O(z^{-1})dz^2$ in a local coordinate at each puncture (circumference $2\pi$).

**Accessory parameters.** The difference of two elements of $Q_P$ has at most simple poles at $P$, so
$Q_P$ is an affine space over $H^0(\Sigma,K^2(P))$, which by Riemann–Roch has dimension $3g-3+n$, since
$\deg K^2(P)=4g-4+n\gt2g-2$. For $g=0$ these are the $n-3$ parameters of §11; for $g=n=1$, on
$\mathbb C/(\mathbb Z+\tau\mathbb Z)$ with the puncture at $0$, $\varphi=-(\wp(z)+c)dz^2$.

**The conditions.** Let $\varphi\in Q_P$ have simple zeros $Z$, $\lvert Z\rvert=4g-4+2n$, and let $\pi:\hat\Sigma\to\Sigma$ be
the double cover branched over $Z$ (genus $\hat g=4g-3+n$). On it $\lambda=\sqrt\varphi$ is a meromorphic
1-form, odd under the deck involution $\sigma$, with simple poles of residue $\pm i$ over $P$.

*Proposition.* $\varphi$ is the Strebel differential of $(\Sigma,P)$ iff every period of $\lambda$ on
$\hat\Sigma\setminus\pi^{-1}P$ is real.

*Proof.* If $\varphi$ is Strebel, $\Sigma\setminus P$ retracts onto the critical graph, along whose edges $\lambda$ is
real. Conversely, if all periods are real, $h=\mathrm{Im}\int\lambda$ is a single-valued harmonic function on
$\hat\Sigma\setminus\pi^{-1}P$ that tends to $\mp\infty$ at the poles of residue $\pm i$. Its level sets are
therefore compact, and horizontal trajectories lie in them, so every non-critical trajectory is
closed: $\varphi$ is Jenkins–Strebel. A ring domain that is an annulus has zeros on both boundaries,
and a path across it between two of them lifts to a closed cycle (zeros are branch points) whose
period has imaginary part $\pm2\times$ its height. So every ring domain is a punctured disc around a
puncture, which with these residues characterises the Strebel differential. $\square$

*Count.* Odd cycles have rank $2(\hat g-g)+n=2(3g-3+n)+n$ in $H_1(\hat\Sigma\setminus\pi^{-1}P)$; even cycles have
period $0$. The $n$ odd combinations of the loops around the two preimages of a puncture have period
$\pm4\pi$ for every $\varphi\in Q_P$. That leaves $2(3g-3+n)$ real conditions on the $2(3g-3+n)$ real accessory
parameters, the balance of genus $0$, where the conditions are the reality of the lengths between
zeros and the loss of §3 enforces them. On $\Sigma$ itself they read $\mathrm{Im}\int\sqrt\varphi=0$ along every path
between zeros and every closed curve along which $\sqrt\varphi$ returns to itself.

**One puncture on a torus.** `sftnn/torus.py` evaluates $\wp$ from theta functions and solves
$\mathrm{Im}\ \ell_1=\mathrm{Im}\ \ell_\tau=0$ in the zero $z_0$, where $c=-\wp(z_0)$, with
$\ell_w=\int_{z_0}^{-z_0+w}\sqrt\varphi\ dz$ on straight segments. Oriented so that
$\mathrm{Re}\ \ell_w\gt0$, they satisfy $\ell_1+\ell_\tau+\ell_{1+\tau}=\pi$ for every $z_0$ near the solution,
not only at it (on the double cover their cycles add up to a loop around the puncture), so the third
condition follows. The critical graph has 2 zeros, 3 edges and one face of perimeter $2\pi$: a theta
graph with $\ell_1+\ell_2+\ell_3=\pi$, or a figure eight when the zeros merge at a half-period.
`torus11.py`:

| $\tau$ | $c$ | edge lengths, in units of $\pi$ | shortest cycle, in units of $\pi$ |
|---|---|---|---|
| $e^{i\pi/3}$ | $0$ | $1/3,\ 1/3,\ 1/3$ | $0.6667$ |
| $0.4+1.0i$ | $0.7945-0.3568i$ | $0.4486,\ 0.3383,\ 0.2131$ | $0.5514$ |
| $0.3+1.2i$ | $1.7577-0.2707i$ | $0.5932,\ 0.2936,\ 0.1132$ | $0.4068$ |
| $2i$ | $3.1427$ | $0.8902,\ 0.1098$ (double zero) | $0.1098$ |

The periods are real to $10^{-13}$. The tests check the theta-function $\wp$ (periodicity, $g_2$ of the
square lattice), the symmetric tori (hexagonal: $c=0$ and three edges $\pi/3$; rectangular: a double
zero at $(1+\tau)/2$, two loops of $\pi/2$ at $\tau=i$) and covariance: $c(\tau+1)=c(\tau)$ and $c(-1/\tau)=\tau^2c(\tau)$.

**Consequence for string field theory.** On a once-punctured torus the shortest cycle of the
critical graph is at most $2\pi/3$, and for one puncture at any genus $g\ge1$ the whole graph has
length $\pi$, while all its cycles are non-separating. So these surfaces never meet the
length condition of a vertex region: there is no Strebel vertex at higher genus with one puncture.
Closed string field theory there uses minimal-area metrics, whose bands of saturating geodesics
cross at non-zero genus, so that they are not Jenkins–Strebel (Headrick–Zwiebach,
[arXiv:1806.00450](https://arxiv.org/abs/1806.00450)), or hyperbolic metrics (Costello–Zwiebach,
[arXiv:1909.00033](https://arxiv.org/abs/1909.00033); Fırat, [arXiv:2306.08599](https://arxiv.org/abs/2306.08599)). The unsupervised
loss carries over to Strebel differentials at any genus, but higher-genus contact terms need a
different target.

## Reproduce

```bash
pip install -r requirements.txt
pytest tests                                   # 110 tests, ~5 min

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

# five punctures without networks (§§11-12)
python make_v5.py 8 8 8 8                      # v5 without networks, 12,288 nodes, ~18 min on 4 cores
python make_v5.py 12 12 8 8                    # finer outer rule, ~42 min
python make_v5.py 8 8 12 12                    # finer inner rule, ~40 min
python probe_v5.py                             # the integrand near walls and corners, ~2 min

# five punctures from the networks (§13), times on 4 cores
python v5_region.py                            # where V05 lies, from the rules above, seconds
python train5.py --epochs 49 --decay 0.96 --patience 40 --out runs/main5 --resume
                                               # accessory network, stage 1, ~1.7 h
python train5.py --init runs/main5/best_params.npz --lr 2e-4 --warmup 8 --hold 52 --decay 0.93 \
    --ema 0.9995 --epochs 120 --patience 200 --out runs/main5b --resume     # stage 2, ~3.7 h
python make_indicator_data5.py                 # labels, ~4 h
python train_indicator.py --data data/indicator5.npz --out runs/indicator5   # ~8 min
python train_indicator.py --data data/indicator5.npz --epochs 3000 --out runs/indicator5_long  # ~12 min
python evaluate_v5.py --draws 500000 --runs 4  # Monte Carlo, ~1.5 h
python evaluate_v5.py --ind runs/indicator5_long/best_params.npz --sets test,mc --newton 0 --runs 0 \
    --out runs/v5/mc_long.json                 # the 3000-epoch network on the unseen draws, ~10 min

# beyond five punctures (§14)
python n6_family.py                            # six punctures through the octahedron, ~1 min

# higher genus (§15)
python torus11.py                              # the once-punctured torus, a few seconds
```

`make_v4.py`, `evaluate_v4.py`, `make_indicator_data5.py` and `evaluate_v5.py` save their progress
and resume after an interruption, as do `train.py` and `train5.py` with `--resume`; `make_v5.py`
does not (one rule per run).

## Layout

```
sftnn/strebel.py       zeros, complex lengths, weighted Strebel loss
sftnn/solver.py        Gauss-Newton + continuation for a*(xi); batched Gauss-Newton
sftnn/ground_truth.py  a*(xi) anywhere in the sampling region
sftnn/network.py       complex MLP, CELU (accessory network; n - 3 complex inputs and outputs)
sftnn/sampling.py      moduli sampling (Appendix B region; five punctures: density p, domain D)
sftnn/radii.py         mapping radii rho_0, rho_1, rho_xi, rho_oo
sftnn/graph.py         critical graph by tracing horizontal trajectories; faces, girth, Theta
sftnn/v4.py            v4 without networks: boundary of V, two quadratures over 1/12 of V
sftnn/exact.py         a*, Theta and mu for many moduli at once
sftnn/indicator.py     vertex-region network (real MLP, ELU; 2(n - 3) real inputs)
sftnn/general.py       any n: differential, complex lengths, loss, mapping radii, symmetric points
sftnn/quintic.py       n = 5: Gauss-Newton solver; the prism cell in edge-length coordinates
sftnn/v5.py            n = 5: coordinates and graded product rule on the prism cell
sftnn/torus.py         genus 1, one puncture: wp from theta functions, Strebel solver
train.py, evaluate.py, make_ground_truth.py, make_figure.py              accessory network
make_v4.py, make_indicator_data.py, train_indicator.py, evaluate_v4.py,
make_figure_v4.py                                                         contact term
make_v5.py, probe_v5.py                                                   five punctures
v5_region.py, train5.py, make_indicator_data5.py, evaluate_v5.py          five punctures, networks
n6_family.py                                                              six punctures (§14)
torus11.py                                                                higher genus (§15)
data/ground_truth.npz  a*(xi) on 300 held-out moduli
data/indicator.npz     Theta(xi) labels: 1e5 train, 1e4 validation, 1e4 test moduli
data/indicator5.npz    five punctures: Theta labels of the train, validation and test moduli in D
runs/main/             accessory network: parameters, training log, evaluation
runs/indicator/        vertex-region network: parameters, training log, accuracies
runs/main5*/           five punctures: accessory network, stages 1 (main5) and 2 (main5b)
runs/indicator5*/      five punctures: vertex-region network, 600 and at most 3000 epochs
runs/v4/               ground_truth.json (v4 without networks), nn_pipeline.json (§10)
runs/v5/               rule_*.json: v5 without networks, one file per rule; probe.json (§12);
                       region.json (where V05 lies), mc.json and mc_long.json (Monte Carlo, §13)
runs/n6/               family.json: the six-puncture family of §14
runs/torus/            strebel11.json: the once-punctured torus (§15)
figs/                  results.png (§5), v4.png (top of this page)
legacy/                May 2025 code, unchanged; restored commented-out variants
tests/                 error hierarchy, checkpoints, mpmath cross-checks, symmetries, gradients,
                       merging zeros, training loop, mapping radii, critical graph, v4,
                       general n, five punctures, five-puncture networks, six punctures, torus
```

## History

The `legacy/` code was written in March–May 2025, independently of the authors' repository,
as a first project in both string field theory and deep learning. It was set aside when I
started Part III at Cambridge. The diagnosis in §2 (August 2026), and the corrected package,
solvers, contact-term pipeline, tests and training runs (December 2026), were done with the
help of an AI assistant (Claude). Every number quoted here is produced by code in this
repository.

[^code]: The authors' repository [HaroldErbin/pysft-nn](https://github.com/HaroldErbin/pysft-nn), linked in the paper's footnote 13, provides the weights and architectures of the two four-puncture networks with an example; the paper leaves the complete code to a later release, which has not appeared there as of December 2026 (last commit 6 January 2023), so the solvers, training and contact-term pipeline here are written from the paper's text.
