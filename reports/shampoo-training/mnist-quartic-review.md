# Review: can a checkpoint predict how far the central flow will miss on the MNIST quartic?

This note reviews the MNIST-quartic central-flow study in two rounds:

1. the full central-flow test with "predicted versus actual" error curves;
2. its checkpoint-only follow-up.

It judges the design and the claims. It assumes the code is correct and reruns nothing. The study is not on main yet. Every number below is quoted from its write-ups:

- `polynomial-landscapes/README.md`
- `central-flow/README.md` and `central-flow/methods.md`
- `central-flow/settings.csv`
- `central-flow/checkpoint-test/results.md`

**Short version.**

- The test bed is well chosen and the algebra is exact.
- The first round's "predicted miss" curves are a numerical consistency check, not a prediction. Where they look most like a prediction, at the original learning rate and β = .99, the plotted curve after update 16 is the median of earlier seeds.
- The follow-up says this itself. It then tests two formulas that use only the checkpoint. Both fail at horizons past the first update, and the write-up reports that honestly.
- The most important result is in neither headline. At the learning rate the network was actually trained with, the central flow cannot start from the real optimizer state: 108 of 108 checkpoints were above the frozen edge. In the follow-up grid, whether the flow can start does not depend on β, but whether it later fails depends strongly on β.
- Both points are what the [regime-boundary result](https://github.com/thanushpatlolla/optimizer-geometry-eos/blob/70c48591c094df788bc6dfca62fc32b3a34e1c32/docs/shampoo-regime-boundaries.md) is about.

## What the study did

The network is two linear layers, 49 → 16 → 10 (944 weights), on all 60,000 MNIST images pooled to 7 × 7, with squared loss. One-sided Shampoo warms up for 96 full-batch steps at η = .03, β = .9. From that checkpoint, an adaptive central flow forecasts the midpoint of consecutive weights for 64 updates. The flow has one row memory per layer and an oscillation covariance on near-critical modes.

The miss is the Euclidean distance from the flow's center to the actual midpoint, as a percent of the starting midpoint norm. The sweep varies:

- β;
- a layer rescaling (aU, V/a) that leaves the classifier unchanged;
- the learning-rate schedule.

The first round adds a second model meant to forecast that miss. The follow-up replaces it with formulas that use only the checkpoint.

## What holds up

- **The test bed.** A two-layer linear network with squared loss is an exact degree-4 polynomial in its weights. Its gradient and all its derivatives come from two data statistics, X^T X/N and Y^T X/N. Curvature changes as the weights move, unlike on a quadratic, but nothing is approximated. This is the right next step after the quadratic toys.
- **The midpoint identity.** On any quartic, the mean of the gradients at m − d and m + d is exactly ∇L(m) + ½∇³L(m)[d, d]. That is the correction the central flow is built on. The study also separates it from the error caused by the preconditioner changing between the two steps. That split is clean and worth keeping.
- **The flow's own accuracy.** The median miss as a share of how far the midpoint actually moved is:

  | Schedule | 8 updates | 32 updates | 64 updates |
  |---|---:|---:|---:|
  | Original learning rate | 57.1% | 42.3% | 37.1% |
  | Matched-edge rates | 48.0% | 36.4% | 27.1% |
  | Feasible control | 35.6% | 12.5% | 8.8% |

  These measure how good a forecaster the central flow is here. They are the study's most useful numbers.
- **The covariance term hurts short forecasts.** At 8 updates the flow without the oscillation covariance is closer in all three schedules: 1.31 vs 1.76, 1.10 vs 1.29, and .46 vs .54 percentage points (pp) of starting norm. The covariance pays off only by 32 updates. This is a real and reportable finding.

## Round 1: the "predicted versus actual miss" curves

**1. The predictor re-runs the same optimizer, so close agreement is expected.**

- The moving cubic proxy runs discrete Shampoo on the cubic Taylor model of the loss, re-expanded along the flow's path.
- On this quartic the only term it drops is ½ tr(KCK^T) with K = AD. That term is fourth order in the displacement and small over 64 updates.
- So the proxy essentially reproduces the real training. Its distance to the flow then equals the measured miss.
- In the feasible control the selected predictor and the moving cubic have the same error, 0.000276 pp. That checks the numerics. It does not say how the miss depends on β or layer scale.
- The follow-up concedes the point: "A good approximate continuation can consequently reproduce the flow's error."

**2. At the original rate, much of the "prediction" is an average of earlier seeds.** The calibrated selector chooses, for each setting and horizon band, between the moving proxies and the median curve from four reference seeds.

- At the original learning rate, all three β = .99 settings switch to that median from update 17 onward (`settings.csv`, `choice_17_32 = typical`). That switch is the kink at update 16 in the plotted curves.
- The median alone scores 0.318 pp mean absolute error (MAE), against 0.182 for the selector.
- So the size of the miss is mostly a reproducible function of the settings. The checkpoint adds a little on top.

**3. The cubic runs away because of the truncation, not because of the central flow.**

- At the original rate the moving cubic's MAE is 8.44 pp, against 0.318 for the seed median.
- The dropped quartic term is the positive one that keeps this loss bounded below. A cubic is unbounded below.
- Once Shampoo with long memory takes large steps, the stand-in model escapes. That says nothing about the central flow.

**4. "Layer scale" is a per-layer learning-rate ratio, and it also changes the ruler.**

- Replacing (U, V) by (aU, V/a) and rescaling memories and damping with the squared gradient scaling makes every Shampoo increment identical in the new coordinates.
- In the original coordinates, that is exactly a run with rate η/a on U and ηa on V, for every step, not just the first.
- So the scale sweep compares relative layer step sizes, not different points on the same loss.
- The miss is also a Euclidean distance in the rescaled weights, normalized by the rescaled starting norm, so the yardstick itself changes with a.
- The first quartic study scored test-score errors, which do not have the ruler problem. The rate-ratio point applies to it too.

**5. β = .25 is outside the flow's assumptions.**

- The flow treats the memory as relaxing smoothly at rate 1 − β.
- At β = .25 the memory turns over in about 1.3 updates, faster than a two-update bounce.
- This is the same category of failure as sweeping β with a frozen preconditioner. Errors there say nothing about the flow where it is meant to apply.

**6. The case that works changes the problem.**

- At the original rate, 108 of 108 starts had frozen edge ratio 1.48 to 2.63. The strict central flow is undefined there.
- To start it anyway, the flow's memory was inflated until the edge ratio reached 1. The real optimizer kept its true memory, so the two began from different states.
- Choosing a different way to adjust the memory, aimed at the same edge, changed the miss by up to 1.53 pp out of roughly 5.
- The feasible control, where the flow does well, lowers the learning rate until the start sits at .90 of the edge.
- So the success and the original training are different problems.

**7. Minor point on the first quartic study.** "Aligned 5.10% > random 0.088% > perpendicular 0.013%" is guaranteed by how u was chosen. Only the size of the gap is informative.

## Round 2: the checkpoint-only follow-up

This round fixes the biggest design problems:

- It states plainly that the cubic proxy only reproduces the flow's error.
- It drops the memory repair. It labels starts the flow cannot represent before running anything: 483 of 882.
- It holds out six new seeds, and the protocol was written before scoring.
- It tests two formulas that use only the checkpoint and reports that both fail.

What remains:

**1. The "exact checkpoint result" defines where the flow can start; it does not predict a miss.** η_start = 2/λ_max(B^½ H B^½) is the frozen edge (ρ = 1) written as a learning rate. It is correct and a useful label. It is also independent of the new β by construction, because it uses the incoming memory.

**2. The one-step agreement is close to automatic.** The next observed midpoint increment is one algebraic evaluation of the optimizer at the stored weights. Matching it to 0.0028 pp shows the flow's initial velocity and acceleration are right. The write-up itself calls this a modest result.

**3. Local information does not give the failure time.**

| Formula | 1% crossings caught (of 128) | False alarms (of 271) |
|---|---:|---:|
| Constant-drift formula | 128 | 244 |
| Alternating-gradient formula | 128 | 258 |

- All 35 correctly timed crossings happened on update 1.
- None of the 93 later crossings was placed within four updates.
- This is a clean negative result, and the write-up reports it as one.

**4. What works is an empirical curve with a small adjustment from the checkpoint.**

- The median curve from earlier seeds at the same setting, scaled by (individual / typical predicted drift)^.399, improves MAE from .0653 to .0575 pp.
- It improves mean timing error from 7.76 to 6.04 updates, and beats the plain median on 5 of 6 new seeds.
- The checkpoint carries some information beyond the settings, but the empirical curve does most of the work.
- The unseen-setting test interpolates between neighboring β or learning-rate values, so it does not show extrapolation.

**5. The failure event mixes two things: how well the flow tracks and how far the run travels.**

- "Failure" means the miss first exceeds 1% of the starting weight norm. That is a fixed distance in weight units.
- Runs at higher learning rates travel farther in 64 updates, so they cross a fixed distance more easily even if the flow tracks them equally well in relative terms.
- At the .5% tolerance, 388 of 399 starts cross, so that threshold says almost nothing.
- Errors relative to travel distance are in the exported data, but the headline event counts do not use them. Point 4 of Round 1 also applies here.

**6. β = 0 and .25 are still in the grid.** At β = 0 the discrete memory is replaced on every step, while the flow relaxes it continuously over one time unit. Failures there are expected whatever else is going on.

## How this connects to the regime-boundary result

The [regime-boundary note](https://github.com/thanushpatlolla/optimizer-geometry-eos/blob/70c48591c094df788bc6dfca62fc32b3a34e1c32/docs/shampoo-regime-boundaries.md) works on a quadratic with two weight columns of curvature 1 and r. There, discrete Shampoo has stable states with frozen edge ratio ρ > 1. They exist only because the memory responds within each bounce, and the frozen central flow cannot represent them. Two exact memory thresholds separate the regimes:

$$
\beta_{\rm rot}(r)=\frac{r+2}{r(2r+1)}\;<\;\beta_c(r)=\frac{r}{2r^2-3r+2}.
$$

- Above β_c, every start settles into the state the central flow describes.
- Below β_rot, every start settles into the Muon-like cycle, which has ρ = r. The one exception is at zero damping with r > 4.26, where the edge sits a few percent lower.
- Between the two thresholds, the outcome depends on the start.

Three observations in the MNIST study line up with this.

**1. The 108/108 finding.**

- Even the state the central flow describes, a rotating one-column bounce at finite memory, sits slightly above the frozen edge: ρ − 1 ≈ √((1 − β)/8), which is ρ ≈ 1.16 at β = .9.
- A checkpoint at 1.5 to 2.6 is far outside that state.
- Pushing the flow's memory up to reach ρ = 1 starts the flow in a different state from the training. Much of the original-rate error is likely that mismatch rather than ordinary drift over the forecast.

**2. Failure depends on β, but the domain test does not.**

- At scale 1 and rate .016, β = .75 crossed 1% in 5 of 5 feasible seeds and β = .99 in 0 of 5.
- Both started from the same memory at the same rate, so they had the same frozen edge ratio.
- Frozen-edge reasoning cannot tell these apart. A memory threshold that depends on curvature can.
- The toy's thresholds depend on the curvature ratio r between the top directions, which the study does not report, so no quantitative comparison is possible.
- Part of the small-β failure is also expected from the timescale problem above. The two explanations point the same way.

**3. Longer memory helps.** In the feasible control the miss shrinks as β approaches .99. That matches the toy, where the central-flow state approaches the frozen edge as β → 1.

Neither study gives a universal critical β, and neither claims one.

## Claims the evidence supports

**Supported:**

- On this exact quartic, the adaptive central flow is a reasonable forecaster when training starts below the edge with long memory: 8.8% of movement after 64 updates.
- At the learning rate the network was actually trained with, the real optimizer state lies outside the flow's domain at every checkpoint tested, and the flow misses by 37–57% of movement.
- The oscillation covariance helps only beyond about 8 updates.
- Whether the flow can start is decided exactly by the frozen edge. Whether it fails later depends strongly on β, which the frozen edge cannot see.
- Formulas using only the checkpoint do not predict when failure happens. Empirical curves from earlier seeds, with a small checkpoint adjustment, predict the typical miss.

**Not supported:**

- That the miss can be predicted from the checkpoint in any sense beyond re-running the optimizer.
- That layer imbalance helps forecasting. The scale sweep is a per-layer learning-rate ratio, measured with a scale-dependent ruler.
- Any statement about the flow at β ≤ .25.
