# Why the score and the overlap loss decay at different rates

At a large diagonal, an isolated spin near a sign threshold can improve the
score. For two starts on the same step lattice to choose different cycles,
at least **two** spins must be near thresholds. The difference translates
to an inverse first power for the excess score and an inverse second power
for the overlap loss.

![Comparison of leading terms and simulations](response.png)

The dashed line means exact agreement with the leading term. Shading gives
pointwise 95% bootstrap intervals. The right panel deliberately transfers the
uniform prediction to a different starting distribution and perturbation.

## Statement

Use deterministic, unscaled SignGD, excluding gradient ties. Divide coordinates
by the step length so one update is $x'=x-\mathrm{sign}(Hx)$. Write
$H=\lambda I+J$, with symmetric zero-diagonal $J$. Here $\lambda$ is the
**total diagonal**. To map from the earlier SK experiments, add the ridge to
$-\lambda_{\min}(J)$. Let $s$ be the even-time terminal gradient sign.
[The two-cycle argument](../README.md) applies for positive definite $H$.

For independent uniform $r_i$ on $(-1,1)$, start one trajectory at $r$ and
one at $r'=r-\mathrm{sign}(r)$. The second takes the step that the uncoupled
system would take. Let $s'$ be its terminal sign and $q=|s^Ts'|/d$.
Take independent symmetric $\pm1/\sqrt d$ upper-triangle couplings, reflected
across the diagonal. For fixed $d\ge4$, averaging over starts and couplings,

$$
\mathbb E\frac{s^TJs}{d}=\frac{2(1-1/d)}{\lambda}+O_d(\lambda^{-2}),
\qquad
\mathbb E(1-q)=\frac{2(1-1/d)}{\lambda^2}+O_d(\lambda^{-3}).
$$

These are large-$\lambda$ expansions at fixed dimension. The bounds below
need no uniformity as dimension grows. Their leading terms at practical
diagonals are empirical forecasts. The second coefficient specifically uses
the paired starts above.

## An exact bipartite system for the cycle

Set $R=\max_i\sum_j |J_{ij}|$ and suppose $\lambda>3R$. Write $k_i$ for the
nearest integer to $x_{0i}$, $z_i=x_{0i}-k_i$, $p_i=k_i\bmod 2$ and
$\tau_i=(-1)^{p_i}$. Ignore half-integer ties. The two endpoints of any
aligned cycle must satisfy

$$
x_i(p_i)=z_i,\qquad x_i(1-p_i)=z_i-\tau_i s_i.
$$

To see this, bound the largest absolute endpoint coordinate $M$. At that
endpoint the update must point inward on this coordinate. At the other
endpoint reversal requires $\lambda(M-1)\le RM$, hence $M<3/2$.
At time parity $p_i$ the coordinate lies in $z_i+2\mathbb Z$, leaving
only $z_i$. The other endpoint then follows by the update.

At the near endpoint the gradient condition becomes

$$
s_i=\mathrm{sign}\left[
\tau_i(\lambda z_i+(Jz)_i)+
\sum_{j:p_j\ne p_i}J_{ij}s_j\right].
$$

At the far endpoint $|x_i|\ge1/2$, so the diagonal enforces reversal.
Thus the equations are necessary and sufficient for a cycle in this lattice.
The interactions between variable signs are bipartite. Same-parity
couplings still contribute to the fixed fields.

For $x_0=r$ this also specifies a solver. The coordinates stay within
$(-3/2,3/2)$ by induction since any coordinate of magnitude at least $1/2$
must move inward. Initialize $s=\mathrm{sign}(r)$, update the even block
by the equation, then the odd block, and alternate. At time zero the odd
coordinates already occupy their far endpoints. Each update sets the near
coordinates' next far locations and returns the other block to its near
locations. This proves the solver tracks the trajectory. At smaller diagonals
it becomes an approximation. The companion start has identical $z$ and
reversed $\tau$, giving the same equations upon aligning its signs as $-s'$.

## One vulnerable spin gives the first-order score

Under the uniform law, the $z_i$ are independent uniform on $(-1/2,1/2)$,
independent of the fair parity bits. Set $b=\mathrm{sign}(r)$, so
$b_i=\tau_i\mathrm{sign}(z_i)$. Call a coordinate vulnerable if
$|z_i|\le 3R/(2\lambda)$. Every other spin stays at $b_i$ in the aligned
solver. For fixed $d$, the probability of at least $m$ vulnerable spins is
$O_d(\lambda^{-m})$ for SK.

When only $i$ is vulnerable, substitute the other spins' baseline values.
The extra field at the near endpoint is $h_i^0=(Jr)_i$ for even parity or
$h_i^1=(J(r-b))_i$ for odd parity. Both are independent of $r_i$.
A threshold shifted by $h/\lambda$ in a unit-width uniform interval changes
the integrated sign by $2h/\lambda$. Averaging over parities, with opposite
orientations, the one-spin approximation to $s_i-b_i$ has conditional mean
$(h_i^0-h_i^1)/\lambda=(Jb)_i/\lambda$. Replacing the true change by this
single-spin rule costs $O_d(\lambda^{-2})$ in expectation since they agree
unless two spins are vulnerable.

The baseline $b^TJb$ averages to zero. The quadratic term in $s-b$ requires
two changed spins because $J_{ii}=0$. Thus the leading expectation of
$s^TJs/d$ is $2\mathbb E\|Jb\|^2/(d\lambda)=2\|J\|_F^2/(d\lambda)$.
This score result holds conditional on any fixed $J$, with constants then
depending on $J$.

## Two vulnerable spins give the second-order overlap loss

An isolated vulnerable spin has the same aligned solution at both starts.
Two vulnerable spins of equal parity cannot change each other's response.
Consider opposite parities, $i$ even and $j$ odd. With all other spins
fixed, the two equations have the form $s_i=\mathrm{sign}(A_i+J_{ij}s_j)$
and its counterpart. Two solutions exist exactly when
$|A_i|,|A_j|<|J_{ij}|$. Otherwise one spin fixes the other.

Conditional on the outside coordinates, each inequality cuts a window of
width $2|J_{ij}|/\lambda$ in its own $z$ coordinate at leading order. Indeed
$A_i=\tau_i\lambda z_i+C_i+\tau_iJ_{ij}z_j$, where $C_i$ depends only on
the outside variables, and similarly for $A_j$. Each window lies within the
vulnerable region. Dropping the last term moves either boundary by
$O_d(\lambda^{-2})$ there, so the joint area changes by
$O_d(\lambda^{-3})$. The leading rectangle is independent of the sign
of $J_{ij}$. Three or more vulnerable spins contribute at most the same
order of error.

Inside that rectangle, away from the boundary error, the first start updates
$i$ first, retaining $b_j$ on $j$. The companion updates $j$ first and
retains aligned $b_i$ on $i$. The two branches disagree exactly when
$b_i b_j\ne\mathrm{sign}(J_{ij})$, which occurs half the time after
averaging the independent edge sign. Multiplying the joint area by the
opposite-parity probability $1/2$ and this additional $1/2$ gives
$J_{ij}^2/\lambda^2$ per unordered pair. A disagreeing pair costs $4/d$
in absolute overlap for $d\ge4$. Summing gives the claimed coefficient.
The same argument bounds the leading loss by twice that coefficient for
any companion formed by shifting all coordinates by odd integers, since
the two-solution event remains necessary even if selection changes.

## Where the prediction works and breaks

The solver matched the entire cut up to reversal on 98.24% of uniform
512-spin starts at $\lambda=4$ (95% interval 97.66–98.78%), but only
0.88% at 2.25. Both are outside the sufficient region $\lambda>67.75$
(rounded). An accurate average overlap can coexist with poor prediction of
the individual cut.

| Spins | Total diagonal | Score, leading / measured | Overlap loss, leading / measured | Gaussian overlap loss |
|---:|---:|---:|---:|---:|
| 32 | 32 | .06055 / .05974 | .00189 / .00190 | .00039 |
| 512 | 2.25 | .8872 / .7879 | .3943 / .3927 | .5328 |
| 512 | 4 | .4990 / .4664 | .1248 / .1317 | .1224 |
| 512 | 8 | .2495 / .2393 | .0312 / .0346 | .0263 |
| 512 | 16 | .1248 / .1210 | .0078 / .0089 | .0050 |

The transfer test uses normalized Gaussian starts divided by
$0.04\sqrt{18/d}$ and independent random signed one-step perturbations.
At 512 spins and total diagonal 4 the leading formula predicts overlap
.8752 against .8776 measured. At 32 spins and diagonal 32 it overstates
the loss by nearly fivefold.

Crossing both start distributions with both perturbations helps locate the
failure. At 32 spins and diagonal 32, the measured overlap losses are

| Starts | Step against the sign of the remainder | Independent signed step |
|---|---:|---:|
| Uniform | .001904 | .000731 |
| Normalized Gaussian | .000378 | .000395 |

The remainder is taken modulo two in $(-1,1)$. Switching the step rule
matters much more here for uniform starts. Neither Gaussian arm obeys
the uniform coefficient in this setting.

[Aggregate estimates](response.csv) use seeds 12000–12031, each with
$32768/d$ starts per protocol. Each score subtracts the same start's
uncoupled sign score as a zero-mean control variate. The script verifies
positive definiteness and requires reversal within 500 steps. Intervals
use 5,000 paired whole-seed bootstrap draws. For reproduction from the
repository root, use NumPy, Matplotlib and pytest.

```sh
python -m experiments.spin_selection.theory.response
python -m experiments.spin_selection.theory.plot
python -m pytest -q tests/test_spin_theory.py
```
