# Strebel differentials from an unsupervised complex-valued network (JAX)

A reproduction of the accessory-parameter network of H. Erbin and A. H. Fırat,
*Characterizing 4-string contact interaction using machine learning*,
[arXiv:2211.09129](https://arxiv.org/abs/2211.09129) (JHEP 04 (2024) 016), together with a
regression-tested diagnosis of why my first attempt (March–May 2025) did not reproduce it.

| | |
|---|---|
| Loss at the paper's exact point $\xi=e^{i\pi/3}$ | May 2025 code: $\lvert\mathrm{Im}\ \ell\rvert\sim 10$ &nbsp;→&nbsp; this repo: all six $\lvert\mathrm{Im}\ \ell\rvert \lt  10^{-14}$, loss $\lt 10^{-28}$ |
| Conventional solver for $a^{\ast}(\xi)$ | Gauss–Newton + continuation; matches the paper's $a(-0.2+1.5i)=1.12245+1.2394i$, and the symmetries $a(1-\xi)=4-a(\xi)$, $a(1/\xi)=a(\xi)/\xi$, $a(\bar\xi)=\overline{a(\xi)}$ to $10^{-11}$ |
| Trained network (float64, 83 min on 3 CPU cores) | training-set loss median $1.7\times10^{-7}$ (paper: $3.8\times10^{-8}$); median $\lvert a_{\rm NN}-a^{\ast}\rvert=6.9\times10^{-4}$ on held-out moduli |
| Tests | `pytest tests`: 33 tests, ~1.5 min on a laptop CPU |

---

## 1. The problem

Closed string field theory is non-polynomial: the action needs an $n$-string contact vertex at
every order $n$, and the vertex for $n$ strings is fixed by the **Strebel quadratic
differential** on the $n$-punctured sphere. Conventional (Newton-type) solvers work for
$n=4,5$, but for $n\ge 6$ the equations depend on the shape of the critical graph, which is
not known before the solution. The paper's idea is to replace those equations with a loss
that never mentions the graph.

For $n=4$ fix the punctures at $\lbrace 0,1,\xi,\infty\rbrace $. Up to one complex **accessory parameter**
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
$h=\tfrac{z_j-z_i}2$, and with $\lbrace k,l\rbrace $ the other two zeros,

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
$p\in\lbrace 0,1,\xi\rbrace $, with residues $R_p=\sqrt{p-z_k}\sqrt{p-z_l}/(q'(p)\ h)$. They are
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
information, because continuing through $z_k$ gives $\ell_{ij}\in\lbrace \pm\ell_{ik}\pm\ell_{kj}\rbrace $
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

**A by-product.** At $\xi=e^{i\pi/3}$ the punctures $\lbrace 0,1,\xi,\infty\rbrace $ are, up to a Möbius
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

This is the "conventional" method for $n=4$. It supplies the labels the network never sees,
for evaluation only.

## 5. The network and training (`sftnn/network.py`, `train.py`)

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
higher, about $4\times$ in the median, and more in the mean, which is set by a tail of
$10^{-5}$–$10^{-4}$ near the real axis. Both gaps are consistent with the compressed schedule
(150 epochs against about 700) and a single untuned run. The largest errors in $a$ lie near the
real segment $0\lt \xi\lt 1$. On it $\varphi$ has two double zeros, and just off it $a^{\ast}$ varies
steeply in $\mathrm{Im}\ \xi$: at $\mathrm{Re}\ \xi=\tfrac12$, $\mathrm{Im}\ a^{\ast}/\mathrm{Im}\ \xi$
rises from $2.3$ at $\mathrm{Im}\ \xi=0.2$ to $3.3$ at $10^{-3}$. Closing the gap to the paper
is the next step.

## 6. Reproduce

```bash
pip install -r requirements.txt
pytest tests                                   # 33 tests, ~1.5 min
python make_ground_truth.py                    # 300 solves, ~2 min
python train.py --batch 128 --warmup 5 --period 1 --epochs 150 --patience 40 --out runs/main --resume
                                               # ~85 min on 3 CPU cores; --resume continues after an interruption
python evaluate.py --run runs/main             # ~3 min
python make_figure.py
```

## Layout

```
sftnn/strebel.py       zeros, complex lengths, weighted Strebel loss
sftnn/solver.py        Gauss–Newton + continuation for a*(xi)
sftnn/ground_truth.py  a*(xi) anywhere in the sampling region
sftnn/network.py       complex MLP, CELU
sftnn/sampling.py      moduli sampling (Appendix B region)
train.py, evaluate.py, make_ground_truth.py, make_figure.py
data/ground_truth.npz  a*(xi) on 300 held-out moduli
runs/main/             trained parameters, training log, evaluation
figs/results.png       the figure above
legacy/                May 2025 code, unchanged; restored commented-out variants
tests/                 error hierarchy, checkpoints, mpmath cross-check, symmetries,
                       gradients, merging zeros, training loop
```

## History

The `legacy/` code was written in March–May 2025, independently of the authors' repository,
as a first project in both string field theory and deep learning. It was set aside when I
started Part III at Cambridge. The diagnosis in §2 (August 2026), and the corrected package,
solver, tests and training run (December 2026), were done with the help of an AI assistant
(Claude). Every number quoted here is produced by code in this repository.
