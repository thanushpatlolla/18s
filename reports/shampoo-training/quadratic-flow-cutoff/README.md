# When does central flow predict the wrong direction for one-sided Shampoo?

A consecutive pair of Shampoo updates can be large even when their average moves slowly. Central flow tries to predict the average. On the quadratic below, the flow predicts that the last weight column will eventually contain nearly all the remaining distance from the minimizer. We can calculate exactly when discrete Shampoo makes the same directional prediction, to first order around a repeating pair of updates.

For one example, the interval is **0.03061 < β < 0.98276**. At β=.008, after 32 updates the flow puts essentially all the remaining weights in the slow column. The measured midpoint points 83.05° away from that column. At β=.50 the angle is below .001°. At β=.995 the angle is initially small and reaches 85.31° at update 128, when the absolute error is only 1.62 × 10⁻⁸. All three forecasts start at the same observed midpoint, of norm 9.71 × 10⁻⁴, and with the same row memory.

![Direction, absolute forecast error and matrix-memory intervention across training](midpoint-directions.png)

## What we forecast and how we score it

- The observation after update pair $n$ is $M_n=(W_n+W_{n+1})/2$. We compare it with the central-flow solution $\bar W(n)$ initialized at $M_0$. Every later discrete weight is held out. Both methods know the quadratic.
- Direction means the angle of this weight matrix, measured from the subspace containing only the slow column. Zero degrees means the remaining signal is entirely in that column. Ninety degrees means it is entirely in the other columns. This is the direction of the midpoint **from the known minimizer**, rather than the direction of an individual update.
- Absolute error is $\|M_n-\bar W(n)\|_F$, the Euclidean distance across all weights. Both methods can approach zero while pointing in different directions. The directional threshold and the error at any fixed update answer different questions.
- The example uses deterministic full-gradient, one-sided row Shampoo, step size 2 in normalized units, zero damping, no momentum or bias correction, and no inverse-root approximation. The local perturbations have amplitudes .0001 and .001. The reference orbit has one unit-sized weight in each row.

| β | Observed angle at update 32 | Absolute error at 32 | Observed angle at 128 | Absolute error at 128 |
|---|---:|---:|---:|---:|
| .008 | 83.05° | 2.68 × 10⁻⁴ | 90.00° | 2.19 × 10⁻⁵ |
| .50 | <.001° | 6.10 × 10⁻⁶ | <.001° | 1.30 × 10⁻⁹ |
| .995 | .35° | 6.11 × 10⁻⁶ | 85.31° | 1.62 × 10⁻⁸ |

These are the 4 × 5 matrix, $q=.90$, $c=.80$, and a .001 pulse. At update 32 and β=.008 the measured fast-column midpoint norm is .000268. Zeroing the off-diagonal memory entries at each update lowers it to 3.90 × 10⁻⁸ and changes the angle to .068°. This intervention uses the principal row basis of the example. All runs still update the diagonal memory.

## Predicting the size of the forecast error

For an error threshold that an experiment can measure directly, take the distance between the forecast and the actual midpoint and divide by the **initial midpoint's distance from zero**. This denominator is fixed for the whole run. We chose 10% to illustrate how to read the entire error curve. The choice of 10% has no theoretical significance.

![Predicted and observed central-flow error across beta at five times](finite-error.png)

Curves are predictions from the loss and starting pulse. Open circles are measurements from discrete Shampoo. For the main preparation, the initial fast and slow pulse components each have unit norm before scaling by $\epsilon$. Their forecast errors are perpendicular. The first-order formula at any update $n$ is therefore
$$
\frac{\|M_n-\bar W(n)\|_F}{\|M_0\|_F}
=
\frac{\sqrt{[f_n-(1-c)e^{-2cn}]^2+
[(1+q)(q^n-e^{-(1-q)n})/2]^2}}{\sqrt{(1-c)^2+[(1+q)/2]^2}}
+O(\epsilon)
$$
at fixed $n$. The recurrence and starting values for $f_n$ are given below. For the 4 × 5 example we solved this formula for a 10% miss, then independently located the crossing by running the nonlinear optimizer at a pulse of .001. The largest β discrepancy across the five crossings was $4.3\times10^{-9}$. Smaller β gives a larger forecast error near each crossing.

| Updates ahead | Predicted β for a 10% miss | Measured β |
|---:|---:|---:|
| 8 | .069416 | .069416 |
| 16 | .035244 | .035244 |
| 32 | .017664 | .017664 |
| 64 | .008858 | .008858 |
| 128 | .004438 | .004438 |

The cutoff for this error measure moves toward zero with time. The disturbed midpoint itself decays for positive β, so a forecast may end up very close in absolute terms even when its direction is wrong. The analytical curves use a limit as β approaches zero from above for the prepared checkpoint. The separate polar experiment below uses a fully consistent finite-amplitude β=0 orbit.

## Does the result depend on how we average the weights?

We rescored the same 4 × 5 quadratic with the second-order midpoint used by Cohen, Damian et al. It averages three successive weights with weights ¼, ½ and ¼. The original forecast remains fixed. We compare each observed average to the flow at its own time, half an update earlier for the three-weight measurement. We also saved the errors obtained by averaging the two corresponding forecast points. [Authors’ midpoint implementation](https://github.com/centralflows/centralflows/blob/main/src/processes.py)

![Direction and absolute forecast error under two averaging rules](midpoint-averaging.png)

With short memory (β=.008), by update pair 32 the two-weight average points 83.05° away from the slow column and the three-weight average points 82.76° away. The absolute errors are .000268 and .000271. With long memory (β=.995), by pair 128 the angle drops from 85.31° to 8.71° and the absolute error drops from $1.62\times10^{-8}$ to $1.38\times10^{-9}$. The three-weight angle eventually exceeds 45° at pair 152, compared with pair 97 for the two-weight average. The remaining absolute weight difference is already very small.

The distinction follows from the recurrence below. If a signed component is proportional to $z^n$, averaging two successive midpoints multiplies that component by $(1+z)/2$ relative to the earlier one. A contribution that alternates almost perfectly ($z$ near −1) largely cancels. A slowly decaying contribution with the same sign ($z$ near +1) survives. For the selected perturbation and $0<\beta<1$, $p(-1)=2(1-\beta)>0$, so the extra average preserves the asymptotic rates. It changes how large a discrepancy one can actually see at a finite time.

We ran 26 β values, two disturbance amplitudes, and 160 successive measurements on the same deterministic quadratic. The short-memory discrepancy is the clearer finite-time result to present. [Every observation](midpoint-averaging.csv) · [Reproduction script](../../../scripts/shampoo_midpoint_averaging.py)

## The quadratic and its central flow

Let $W$ have $m$ rows and $m+1$ columns. Let $A$ be diagonal with positive entries $a_i$. Define the strictly convex quadratic
$$
L(W)=\tfrac12\sum_{ij} a_i C_{ij}W_{ij}^2,\qquad G=A(C\odot W).
$$
The symbol $\odot$ denotes entrywise multiplication. In the first $m$ columns use $C_{ii}=1$ and $C_{ij}=c$ off the diagonal, with $1/2<c<1$. Set the last column of $C$ to $s=(1-q)/2$, with $0<q<1$. Here $c$ measures curvature for a weight mixing two different axes, and $q$ is the fraction of the slow-column disturbance left after one discrete update.

One-sided Shampoo uses
$$
V^+=\beta V+(1-\beta)GG^\top,\qquad W^+=W-2(V^+)^{-1/2}G.
$$
Write $B=[I_m\;0]$. The weights alternate between $B$ and $-B$, with $V=A^2$. The gradient changes sign, so its row Gram matrix stays $A^2$. Unlike the earlier example with column curvatures 1 and 2, this orbit satisfies the central flow's frozen stability inequality in every direction. The normalized frozen curvature of coordinate $ij$ is $2C_{ij}\le 2$.

On a quadratic, the third derivative of the loss vanishes. The central-flow weight equation here is $\dot{\bar W}=-2\bar V^{-1/2} A(C\odot \bar W)$. The state equation averages the gradient Gram over the oscillation. For our initial midpoints an exact solution of the **coupled** equations is
$$
\bar V(t)=A^2,\qquad \bar W_{ij}(t)=(M_0)_{ij}\exp(-2 C_{ij}t).
$$
To check the state equation, let $Z=C\odot\bar W(t)$. Our off-diagonal pulse uses disjoint weight pairs, and the slow column uses one row. Thus $ZZ^\top$ is diagonal and smaller than $I$ throughout the forecast. Choose mean-zero oscillations in the critical diagonal weights with variances $1-(ZZ^\top)_{ii}$. Their gradient Gram plus the mean-gradient Gram is exactly $A^2$. This gives zero memory derivative, positive covariance, and support only where $2C_{ii}=2$. Constancy of the flow's memory follows from its own equations. The physical optimizer recomputes its full matrix at every step. This solution uses the covariance and critical-space equations in [Cohen, Damian et al., Appendix A.5](https://centralflows.github.io/central-flows-draft.pdf#page=70).

## Deriving the cutoff

Follow one off-diagonal pair $i,j$. Remove the alternating sign from the weights and call their perturbation $X$. Let $u=X_{ij}+X_{ji}$ and let $e=\delta V_{ij}/(a_i a_j)$. Expanding the discrete update to first order gives
$$
e'=\beta e+(1-\beta)c u,\qquad u'=(2c-1)u-2e'.
$$
For the second equation, differentiate the square root of the memory. At $V=A^2$, the change $D$ in the square root satisfies $AD+DA=\delta V^+$. Thus $D_{ij}=\delta V^+_{ij}/(a_i+a_j)$. Substitution into the weight update and addition of its $ij$ and $ji$ entries gives the stated coefficient of $e'$. This off-diagonal feedback is what the diagonal-memory intervention removes.

For the main sweep we excite the direction $X=A^{-1}K$ with $K$ symmetric and supported on disjoint off-diagonal pairs. The two-variable system above then contains the whole fast response. Restoring the physical sign and averaging adjacent weights preserves the following recurrence for each signed fast midpoint component $f_n$:
$$
f_{n+2}=[1-(1+2c)\beta]f_{n+1}-(2c-1)\beta f_n.
$$
The independent slow-column midpoint is multiplied by $q$ per update. Let $R$ be the larger absolute value of the two roots of the fast recurrence. In the linear response, $R<q$ means the slow column eventually dominates the observed midpoint. For $R>q$ the fast component dominates along a subsequence, even for oscillatory roots. The central flow always points toward the slow-column subspace at late times because $s<c$. At equality the exponential rates tie and prefactors or repeated roots matter.

To derive the interval, use $p(z)=z^2-[1-(1+2c)\beta]z+(2c-1)\beta$. Both roots lie inside the circle of radius $q$ precisely when $p(q)>0$, $p(-q)>0$ and $(2c-1)\beta<q^2$. In the parameter range of the sweeps all the following denominators are positive. The interval for the correct asymptotic direction is
$$
\frac{q(1-q)}{(1+2c)q+2c-1}<\beta<
\min\left\{\frac{q^2}{2c-1},\frac{q(1+q)}{(1+2c)q-(2c-1)}\right\},\quad 0<\beta<1.
$$

**Matched initialization.** Choose $W_0=B+\epsilon X$ with the extra slow-column pulse, set $V_1=A^2$, and take $W_1=(1-2C)\odot W_0$. Both methods see the same $W_0,W_1,V_1$ across β. This is a legal discrete checkpoint. The required preceding memory $V_0=[A^2-(1-\beta)G_0G_0^\top]/\beta$ is positive definite in every tested case. For a unit off-diagonal pulse, $f_0=1-c$ and $f_1=(1-2c)(1-c\beta)$. Substitution yields $f_1^2-[1-(1+2c)\beta]f_1f_0+(2c-1)\beta f_0^2=c(2c-1)(1-\beta)^2>0$. Thus this preparation does excite both roots for distinct roots and $0<\beta<1$. At exactly β=1 the memory is fixed and this cancellation changes the answer. The formula applies to the open interval.

## Higher dimensions and checks

![Analytical intervals across nine quadratics and two additional tests in rotated bases](geometry-comparisons.png)

1. **Nine curvature settings in three sizes.** We crossed $q=.75,.90,.96$ with $c=.65,.80,.95$, at sizes 2 × 3, 4 × 5 and 8 × 9. Neither threshold was fitted. An independent centered finite difference of the physical full-matrix update supplied the two response rates, and a numerical root search located both crossings. All 54 computed crossings agreed within $1.6\times10^{-11}$ in β. These are deterministic algebra checks, with the same nine predictions repeated at three sizes. The physical sweep also follows finite disturbances for 128 updates. The largest full-trajectory deviation from the linearized midpoint, over the main sweep, was below $1.6\times10^{-7}$ in weight units at pulse .001 and $1.6\times10^{-9}$ at .0001.
2. **Different directions in one matrix.** Two additional quadratics use independent random row and column bases, unequal row curvatures, and pulses in diagonal, symmetric and skew directions. In the principal basis a skew perturbation with $X_{ij}=-X_{ji}$ leaves the row Gram unchanged to first order and retains a magnitude $|1-2c_{ij}|$ per step. A diagonal pulse obeys the same quadratic recurrence with $c=1$. Take the maximum rate over the modes excited by the pulse. In the 6 × 7 case the resulting interval is (.03253, .8464). At update 128 the observed angles were 89.92° at β=.008, under .001° at .50, and 81.59° at .90. In the 10 × 11 case a skew direction retains .94 per update while the slow column retains .85. This predicts **no β interval** for this preparation. All seven tested β values gave more than 89.9° at update 128. These are two designed examples, one rotated realization per example.
3. **An exact finite-amplitude failure at β=0.** On the same family remove the slow-column pulse and take a small nonzero offset $X=A^{-1}K$ in the fast columns, with $K$ symmetric and off diagonal. The two gradients on $\pm B+X$ have square fast blocks $\pm A+cK$. For sufficiently small $X$ these are positive and negative definite respectively. Their row-polar factors are $\pm B$. Consequently Shampoo steps between $B+X$ and $-B+X$ forever, with exact nonzero midpoint $X$. At that mean, any finite positive definite flow preconditioner gives a strictly negative loss derivative. The true constant center cannot follow the central-flow weight equation. Nine finite-amplitude tests up to $\|X\|_F=.2$ kept the midpoint within $3.4\times10^{-14}$ of $X$ for 128 updates. This endpoint uses the exact polar update with zero momentum.

## What the result establishes

For positive β the exact statement concerns the **direction of the linearized midpoint**, taking the small-pulse limit before the long-time limit. Direct nonlinear trajectories test finite errors and finite horizons. No universal permissible error, universal β, or theorem about MNIST follows. For some settings central flow identifies the lasting column while missing the speed at which its weights shrink. In particular a slow weight shrinks as $q^n$ in the discrete dynamics and as $e^{-(1-q)n}$ in the flow. The high-β failure can take many updates to appear because its initial amplitude is tiny. At β=0 the separate finite-amplitude example proves a persistent absolute midpoint discrepancy from any flow path that would track that constant center.

The older [two-update stability calculation](../damped-shampoo-report.pdf) tests whether a disturbance grows on an alternating orbit. The new criterion compares two decaying rates observable in the **averaged weights** to the direction predicted by a feasible central flow. The general adaptive-flow construction and scalar RMSProp oscillations are earlier work. The off-diagonal comparison here is a project derivation. Its publication priority is unverified.

The next empirical question is whether two local decay rates measured at a neural-network checkpoint predict **how large** the midpoint error will be over the next updates. The theory gives a baseline for that test and explains why recording only the angle or only the loss would be misleading.

## Reproduce

From the repository root run `python scripts/shampoo_quadratic_flow_cutoff.py` with NumPy, SciPy, and Matplotlib installed. The script uses NumPy float64 on CPU, including the exact eigendecomposition for the inverse square root. No cloud compute is required. Run `python scripts/shampoo_midpoint_averaging.py` for the comparison of averaging rules.

[Experiment code](../../../scripts/shampoo_quadratic_flow_cutoff.py) · [All 129 midpoint scores per main trajectory, compressed CSV](paths.csv.gz) · [Per-trajectory errors](errors.csv) · [Directional cutoffs](cutoffs.csv) · [10% error crossings](finite-error.csv) · [Mixed-direction tests](mixed-modes.csv) · [Polar endpoint tests](polar-endpoint.csv)
