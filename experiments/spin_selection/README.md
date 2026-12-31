# Which cut does SignGD remember?

[Open the initial study in Colab](https://colab.research.google.com/github/thanushpatlolla/18s/blob/research/spin-glass-selection/experiments/spin_selection/replicate.ipynb) · [Prior cycle audit](https://github.com/thanushpatlolla/18s/pull/2)

Move each starting coordinate by a randomly signed step. On 512-spin SK
quadratics with shift 2, the terminal cut has **0.876 overlap** with the
original. Move half as far and overlap falls to **0.038**. The peaks recur
at whole steps. Varying the first 24 step sizes largely removes the peaks
and **reduces** average cut quality on independent instances.

![Matched perturbations and exact excess scores](selection.png)

Overlap means $|s^Tt|/d$, so swapping the two sides of a cut changes nothing.
A score of 0.876 corresponds to 93.8% of spins matching after choosing the
better orientation. Each point compares two runs under the same schedule.
The spherical perturbation has the same Euclidean length as the signed one.
Intervals resample whole seeds. The [full scan](scan.csv) includes the
spherical control under both schedules.

## Why a step matters

Use deterministic unscaled SignGD, $w_{t+1}=w_t-\eta s_t$ with
$s_t=\mathrm{sign}(Hw_t)$. Assume $H$ is symmetric positive definite,
$\eta>0$ and no gradient component ties. Every coordinate moves by an
odd multiple of the step at odd times and an even multiple at even times.
Write $w_0=c+r$, rounding each coordinate to its nearest multiple of
$2\eta$ to get $c$. The even iterates preserve the remainder $r$.

For a positive diagonal matrix the coordinates move independently toward
zero. Once each oscillates across zero, its even endpoint equals $r_i$.
Hence the cut is exactly $\mathrm{sign}(r)$ up to reversal. Adding any
vector of signed whole steps of the same magnitude preserves this cut.
An odd number of steps reverses all signs together. For coupled coordinates
this is a prediction to test. Many cycles can share a lattice.

### Why the quadratic dynamics must reach a two-cycle

Set $B_t=w_t^THw_{t+1}$. Symmetry gives

$$
B_t-B_{t-1}=-\eta (Hw_t)^T(s_t+s_{t-1})\le 0.
$$

Any coordinate repeating its previous sign makes this strict. Also
$B_t=\|w_t-\eta s_t/2\|_H^2-\eta^2 s_t^THs_t/4$.
The sign set is finite, so $B_t\le B_0$ bounds the iterates. A bounded
region contains finitely many points of the translated step lattice.
Eventually equality must occur, which forces $s_t=-s_{t-1}$ and
$w_{t+1}=w_{t-1}$. This argument gives no useful bound on settling time
and makes no optimality claim. It applies after the last change of step size.

If $\mathrm{sign}(0)=0$, the same bounded-lattice argument gives eventual
period at most two. On the plateau every currently nonzero sign must be
the opposite of the previous one. Thus supports can only shrink. Once the
support stops changing all signs reverse, including the trivial stationary
case. The experiments below require full signs.

### An exact selection rule on one edge

The rotated-coordinate step below is also derived for a rescaled two-mode
quadratic in [Ma et al., Lemma 14](https://arxiv.org/pdf/2601.13474#page=33).
Here we use it to decide which cut is reached.

For one edge of weight $b>0$ with Laplacian plus $\delta I$, put
$x=(w_1+w_2)/2$ and $y=(w_1-w_2)/2$. The gradients are
$\delta x\pm(2b+\delta)y$. Only the larger weighted mode in absolute
value moves, taking one step toward zero. Let $D(z)$ denote distance to
$\eta\mathbb Z$. The terminal cut **misses** the edge exactly when

$$
\delta D(x_0) > (2b+\delta) D(y_0).
$$

Indeed, the oscillating mode visits both sides of zero and its smallest
absolute value equals its lattice distance. On that visit it beats the
stationary mode, whose absolute value is at least its own lattice distance.
This decides the winner outside ties. For independent uniform mode
remainders the two distances are independent uniform on $[0,\eta/2]$,
giving miss probability $\delta/[2(2b+\delta)]$. For $m$ independent
disjoint edges of equal weight the probability of cutting all edges is
$(1-\delta/[2(2b+\delta)])^m$. There is no frustration in this example.

## Paired experiments

**Step schedule.** SK uses a symmetric zero-diagonal random sign matrix
scaled by $1/\sqrt d$, shifted to minimum eigenvalue zero, then given
ridge $\delta$. The ridge preserves every sign ranking. Starts are normalized
Gaussians and $\eta=0.04\sqrt{18/d}$. The varied schedule uses 12 pairs
$\eta(1+u),\eta(1-u)$ with independent uniform $u$ in $[-0.5,0.5]$,
shared across all starts and both ridges within a seed. This matches total
step length over the first 24 updates. Both schedules then use constant
steps. The simulation stops on observed reversal under constant steps.
All SK runs reversed within 500 constant steps.

- **Overlap.** Seeds 400–419, 32 starts each, lengths from 0 to 4 steps
  in quarters. At 512 spins and shift 2 the signed minus spherical overlap at
  one step was 0.835 [0.832, 0.839] with fixed steps and 0.005
  [−0.004, 0.015] with varied steps. At shift 0.05 those differences were
  0.219 and 0.001. [Scan data](scan.csv)
- **Quality.** Independent seeds 500–599, 128 unperturbed starts each.
  Score the terminal gradient sign directly. Write
  $E(s)=s^THs-\mathrm{tr}(H)$, whose random-sign expectation is zero.
  At 18 spins divide by the exact maximum over 131,072 signs up to reversal.
  At larger sizes report $E/d$ without estimating the optimum. The intervals
  below use 5,000 paired bootstrap resamples of the 100 seeds. All other
  intervals also use 5,000 whole-seed resamples. [Quality data](quality.csv)

| Spins | Shift | Units | Fixed | Varied | Change [95% interval] |
|---:|---:|---|---:|---:|---:|
| 18 | 0.05 | Exact fraction | .660 | .569 | −.092 [−.100, −.084] |
| 18 | 2 | Exact fraction | .359 | .151 | −.208 [−.225, −.192] |
| 128 | 0.05 | Per spin | .913 | .816 | −.098 [−.105, −.090] |
| 128 | 2 | Per spin | .491 | .205 | −.285 [−.302, −.269] |
| 512 | 0.05 | Per spin | .929 | .870 | −.059 [−.066, −.053] |
| 512 | 2 | Per spin | .494 | .218 | −.276 [−.292, −.259] |

**Change the starting point.** At 18 spins use two independent starts
$A=c_A+r_A$ and $B=c_B+r_B$. Compare $A$ to $c_B+r_A$ (same phase) or
$c_A+r_B$ (same rounded location). These swaps have unequal lengths, hence
the separate matched scan. Each entry below is the mean overlap for
**same phase / same location**. Seeds 200–239, 128 starts, step 0.04.

| Model | Shift 0.05 | Shift 0.5 | Shift 2 |
|---|---:|---:|---:|
| SK | .297 / .288 | .382 / .253 | .797 / .207 |
| Weighted bipartite graph | .395 / .374 | .543 / .241 | .921 / .196 |
| Frozen teacher Hessian | .601 / .613 | .515 / .472 | .611 / .282 |
| Nonlinear tanh | .426 / .582 | .482 / .463 | .612 / .275 |

The graph connects each vertex to offsets 1 and 3 modulo 18, with independent
uniform weights in [0.125, 0.375]. The network has five inputs, three tanh
units, a scalar linear readout and no biases. Its 18 teacher weights are
independent Gaussian with variance 1/5. Fit the teacher on 64 standard
Gaussian examples by squared error scaled so the teacher Hessian has trace 18.
The ridge penalizes displacement from the teacher. Compare against the
quadratic at that exact fit, scoring both on the **same teacher Hessian**.
At shift 0.05 the two models' signs from identical starts have overlap .468.
At shift 2 it is .761. At least 99.6% of trajectories in each main arm reversed.
All summaries retain the last sign on unresolved paths. The local test asks
whether flipping any individual spin strictly improves the teacher or graph score.

**Can we steer the cut?** Keep $c_A$ and $|r_A|$, setting remainder signs
to random signs, the rounded leading eigenvector, or a maximizer from
enumeration. On SK at shift 2 these achieve .354, .923 and .988 of optimal
excess. Directly scoring the rounded eigenvector already gives .923.
At shift 0.05 even the oracle reaches only .669 versus .647 for random
signs. The intervention uses knowledge of the quadratic center and direction.
It is a diagnostic for memory of the start, with no demonstrated solver gain.

[All 18-spin metrics](summary.csv) · [Smaller step, 0.01, seeds 300–339 and 64 starts](small_step.csv)

## Related dynamics

[Islamov et al., Eq. 14](https://arxiv.org/pdf/2603.05002#page=7) connect
worst-case box curvature to Ising energy. Their adjacent Eq. 13 multiplies
the step by the gradient one-norm. That scaling changes the lattice.
[Erba et al., Eq. 5](https://arxiv.org/pdf/2405.04267#page=7) study
synchronous binary spin updates. With the threshold set to the total
diagonal, their greedy fixed-point test agrees with the centered-cycle sign
test here. The translated continuous iterates can have nonzero midpoints.
We make no claim of priority.

## Follow-up results

[Explore the results and rerun the follow-ups in Colab](https://colab.research.google.com/github/thanushpatlolla/18s/blob/research/spin-glass-selection/experiments/spin_selection/followup.ipynb)

- [When can we predict the selected cut?](theory/) For sufficiently large
  diagonals the cycle equations reduce to two interacting groups of spins.
  On paired uniform starts we derive different leading powers for excess
  energy and loss of overlap. The coefficient can fail for other starts.
- [Can a cycle be repaired?](schedules/) Swapping coordinates between
  endpoints guarantees eventual one-flip optimality under the quadratic
  assumptions. With the same matrix-vector budget, greedy restarts won
  at 128 and 512 spins. Integer and fractional step schedules matched in
  their first two moments also differed markedly.
- [Can a simple landscape mimic this effect?](theory/spike.md) A single
  unfrustrated rank-one spike produces a dip in absolute overlap.
- [What happens on MNIST and CIFAR-10?](neural/) With no extra penalty
  the late checkpoints show little signed-step advantage. Adding a strong
  penalty pins the period-two movement near the checkpoint. The one-step
  perturbation flips its orientation. We compare full Hessian forecasts
  and approximations with 1 through 64 modes.

[![Response to a checkpoint penalty](neural/checkpoints.png)](neural/)

The SK, rank-one and neural studies use different scales. In the SK
theory, λ is the total diagonal. In the schedule experiments the shift
is the minimum eigenvalue after shifting. In the neural scans the penalty
is reported relative to the estimated operator norm of the loss Hessian.
Matrix seeds 12000–12031 overlap between the SK theory and swap studies.
Those results should not be pooled as independent experiments.

## Reproduce

From this directory with NumPy and Matplotlib (tested with Python 3.12,
NumPy 2.6.0, Matplotlib 3.11.2). The notebook pins the experiment source
revision and runs on CPU.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python study.py
python study.py --first 300 --n 64 --eta .01 --out small_step.csv
python scan.py
python quality.py
python plot.py
cd ../..
python -m pytest -q tests/test_spin_selection.py
```
