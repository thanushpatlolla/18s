# A one-step perturbation changes from agreement to reversal

At an MNIST checkpoint, shift every weight up or down by a single learning
rate, at random. After 128 more updates, the two gradient signs agree on
**99.2%** of coordinates on average. An equal-length random direction
works just as well. Add a strong quadratic penalty for leaving the
checkpoint and the result changes. Now **99.9%** of signs disagree after
the signed perturbation. Moving two steps instead restores agreement.

This is easy to miss when treating a spin configuration and its negative
as equivalent. The left panel compares cuts. The middle panel retains
orientation. The right panel tests two ways of predicting the absolute
overlap on fresh checkpoints. Shading shows pointwise 95% intervals.

![Signed overlap, unsigned overlap and prediction error](checkpoints.png)

## What changed?

We swept the strength of an artificial quadratic penalty centered at the
saved weights. Its coefficient is a multiple of the estimated Hessian
operator norm at the checkpoint. The zero row continues the original loss.
At each setting we perturb the start of a pair of trajectories and measure
their gradient signs after the same number of updates. Signed overlap is
the mean product of corresponding signs. The last column compares **absolute**
overlap for a one-step signed displacement against an equal-length spherical
displacement. Positive gaps favor the signed displacement.

| Dataset | Penalty multiple | Signed, one step | Signed, two steps | Absolute gap [95% interval] |
|---|---:|---:|---:|---:|
| MNIST | 0 | +.985 | +.982 | .000 [−.008, .007] |
| MNIST | .5 | +.155 | −.122 | −.242 [−.302, −.176] |
| MNIST | 1.25 | −.998 | +.998 | .990 [.987, .992] |
| CIFAR-10 | 0 | +.792 | +.681 | .020 [−.038, .082] |
| CIFAR-10 | .5 | +.237 | −.199 | −.139 [−.234, −.045] |
| CIFAR-10 | 1.25 | −.996 | +.996 | .989 [.986, .991] |

These are the later checkpoints from [the main sweep](checkpoints.csv).
With no penalty, **none** of the base trajectories on either dataset had
reversed every gradient sign at the observation time. The fraction of
coordinates reversing on the last update averaged 95.8% on MNIST and
97.2% on CIFAR-10. At 1.25 every base trajectory reversed completely.
The mean directional curvature of the original loss at the step midpoint
fell from 6.61 to .062 on MNIST and 25.97 to .249 on CIFAR-10. Meanwhile,
mean midpoint cross-entropy increased from .151 to .353 and from 1.138 to
1.336, respectively. A strong penalty prevents most training progress.

The shift leaves the ordering of sign scores **at a fixed point** unchanged.
It changes the trajectories, which then sample different Hessians. The
reversal is a response to an intervention. Neither ordinary training nor
a typical trained network can be inferred to sit in this regime.

## What can the checkpoint predict?

For displacement v, compare the actual gradient to the first-order gradient
model g + Hv. We also keep g but approximate H with its largest-magnitude
mode. Add the same penalty to each gradient. We measure the absolute error
in the predicted **absolute overlap** for each pair before averaging.

On [new seeds at half the learning rate](transfer.csv), the one-step
signed overlap at penalty 1.25 was −.997 on both datasets. At zero penalty
it was +.980 on MNIST and +.976 on CIFAR-10. The middle of the sweep is
harder. At .5 the full Hessian predicted the overlap with errors .021
[.011, .033] on MNIST and .058 [.016, .122] on CIFAR-10. Keeping one mode
gave .262 [.184, .340] and .395 [.314, .476]. A
[single spike](../theory/spike.md) can produce an overlap dip on its own,
but these trained networks need a richer model for accurate prediction.

A good overlap forecast need not recover the actual directions. For
example, on the same half-rate CIFAR-10 cohort at zero penalty the full
Hessian gave .024 overlap error but only .513 absolute agreement with
the nonlinear base direction. These quadratics include the true linear
term and may be indefinite. No convergence guarantee applies.

## How many directions matter?

We trained [a third cohort](ranks.csv) on seeds 1400–1411 at step .001.
At update 256 we kept the checkpoint gradient and projected its Hessian
onto successively larger subspaces. The table averages absolute one-step
overlap errors across penalty multiples .25, .5 and .75 with equal weight.

| Modes | MNIST | CIFAR-10 |
|---:|---:|---:|
| 1 | .200 | .298 |
| 2 | .161 | .267 |
| 4 | .122 | .201 |
| 8 | .089 | .166 |
| 16 | .084 | .141 |
| 32 | .084 | .130 |
| 64 | .077 | .129 |
| Full | .074 | .137 |

Sixteen modes got close to the full-model **average error** on this grid.
There is no universal threshold here. At .75 on MNIST, four modes beat 16.
At zero penalty on CIFAR-10, one mode gave .100 error versus .158 for 16.
Truncation can cancel errors in the local approximation. This comparison
does not price the work of constructing the subspace.

For the rank sweep we used 10 iterations of symmetric subspace iteration
with 80 random columns, then diagonalized the projected Hessian. Modes are
ordered by absolute Ritz value and retain their eigenvalue signs. The
mean maximum retained eigenpair residual at rank 64 was below .002 of
the estimated Hessian norm in each dataset. This is a residual check,
not a bound on the missing spectrum. The full and reduced models use
the same starts, directions and checkpoint. We also report zero and
unit penalty separately in the CSV.

## Protocol

- Each training run uses 1,024 examples sampled without replacement and
  an independent 1,024-example test subset. [MNIST](https://keras.io/api/datasets/mnist/)
  uses 28 × 28 pixels. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
  uses 16 × 16 RGB after 2 × 2 average pooling. Each channel is standardized
  using training-subset statistics. Both classifiers have two width-16 tanh
  hidden layers and a linear 10-class head, with biases. All parameters
  start uniform within the inverse square root of the layer fan-in.
- Full-batch unscaled SignGD minimizes mean cross-entropy. At updates 32
  and 256, start four base trajectories uniformly within one learning rate
  of the checkpoint in each coordinate. For each, use the same independent
  sign vector at multipliers .5, 1, 1.5 and 2, plus a Gaussian direction
  normalized to one sign step in Euclidean length. No replica is selected
  using its score. Gradient signs include the penalty during the probe.
- The primary run uses seeds 1200–1211, learning rate .001 and 11 penalty
  strengths. Test accuracy at update 256 was 82.7% on MNIST and 30.8% on
  CIFAR-10. The transfer experiment uses seeds 1300–1311, learning rate
  .0005 and eight strengths. All probes take 128 updates, retaining integer
  displacement counts in float64. We resample whole seeds 5,000 times
  after averaging the paired comparisons within each seed. Intervals are
  descriptive and unadjusted for multiple comparisons.
- Twenty power iterations estimate the scale as the norm of H applied to
  the final unit vector. The transfer model uses its signed Rayleigh
  quotient. Matrix-free products differentiate the full loss gradient.
  Tests compare gradients and products with PyTorch autograd.
- In the CSVs, cycle, reversal, live_agreement, distance, mode and midpoint
  statistics refer to base trajectories. Distance is displacement divided
  by checkpoint weight norm. Mode is absolute cosine with the power vector.
  Midpoint statistics evaluate the original loss halfway between the
  observation and its next step. Curvature is the Hessian quadratic form
  there divided by parameter count. The peak is one-step absolute overlap
  minus the average at .5 and 1.5. Advantage subtracts the spherical control.
  Train and test columns refer to the original checkpoint.

## Reproduce

From the repository root with NumPy, PyTorch and Matplotlib, use the commands
below. The scripts fetch and verify both public files on first use. Only
aggregates are versioned. The recorded runs used a Modal A100 with PyTorch
2.8.0 and NumPy 2.3.2 in float64. CPU also works. Small changes in reduction
order can change an individual sign trajectory.

```sh
work=experiments/spin_selection/neural
python "$work/probe.py" --out "$work/checkpoints.csv"
python "$work/probe.py" --first 1300 --eta .0005 --transfer --out "$work/transfer.csv"
python "$work/probe.py" --first 1400 --ranks --out "$work/ranks.csv"
python "$work/plot.py"
python -m pytest -q tests/test_spin_neural.py
```

For the optional Modal runner, replace each invocation of Python on probe.py
with `modal run experiments/spin_selection/neural/hosted.py`, keeping the
arguments. This starts one billed GPU for that run. The host prepares public
subsets and sends them to an ephemeral function. No Drive mount is required.
