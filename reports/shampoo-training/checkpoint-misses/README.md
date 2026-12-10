# Why a good first-step prediction failed to warn us about later Shampoo errors

**Giving our predictor the exact first error changed zero of its 399 yes/no warnings.** On the MNIST quartic, it still raised 244 false alarms and timed none of the 93 later crossings to within four updates. On a separate nonlinear MNIST classifier, we *could* estimate the first miss accurately during ordinary training. These results support using the checkpoint to calculate a local correction. Extending that correction over 64 updates requires a model of how the discrepancy changes.

## What we predicted

One-sided Shampoo trains the network in discrete steps. The central flow is a continuous model for the **average weight path**. We integrated the flow forward from the checkpoint, evolving both the weights and Shampoo's gradient-memory matrices. Real training continued independently. At each update we averaged the two consecutive real weight vectors and measured their distance from the flow center.

There were two forecasts to evaluate. The **flow** predicted the averaged weights. A **second rule** predicted how far the flow would miss at each future update, using only information at the starting checkpoint. The 244 false alarms belong to this second rule. The numerical flow path was available for scoring at all 64 updates.

## The long-horizon test

We used all 60,000 MNIST training images, pooled to 7 × 7, with two linear layers (49 → 16 → 10) and squared loss. The loss is quartic in the 944 trainable weights. We took the checkpoint after 96 updates. On each of six held-out initializations we varied seven β values from 0 to .999, seven learning rates from .004 to .030, and three reciprocal layer rescalings. Of 882 starting conditions, 399 satisfied the flow's initial curvature constraint with the recorded memory. We scored those 399 and kept a record of every exclusion. Settings on the same seed are paired observations. [All starting conditions](data/quartic-starts.csv)

We chose a warning threshold **before scoring**: the first update at which the flow missed by more than 1% of the starting weight norm. An accurate warning needs both the right trajectory and the right time. The discrete optimizer can continue training normally after a crossing. At thresholds of 0.5%, 1%, and 2%, respectively, 388, 128, and 32 trajectories crossed within 64 updates. [Threshold sensitivity and baselines](data/quartic-performance.csv)

### How the warning worked

Let $d_h$ be the real averaged weight vector minus the flow center at update $h$. At the checkpoint, the current weights and gradient tell us exactly what the next discrete Shampoo update will be. We estimated the flow's next position from its initial velocity and acceleration. Subtracting gave a predicted first error vector $\hat d_1$.

For later updates, we used the gradients at the two most recent weights. For each gradient we calculated the step Shampoo would take with the incoming memory and the proposed β and learning rate. We averaged those two step vectors and subtracted the flow's initial velocity, giving a single vector $v$. The warning rule used

$$
\hat d_h=\hat d_1+(h-1)v.
$$

It raised an alarm when the length of this vector exceeded the tolerance. **The assumption under test was that the discrepancy would keep accumulating at that initial rate and in that direction.** The flow itself continued to update its curvature, weights, and memory. [Checkpoint formula and sweep](quartic/sweep.py) · [Flow integrator](quartic/run.py)

### Give the predictor the correct first error

We reran the scoring after replacing $\hat d_1$ with the measured $d_1$, including all 944 components. The modified forecast was $d_1+(h-1)v$. We changed only the first error. This diagnostic deliberately uses future information unavailable to a live warning.

| Held-out result at the 1% tolerance | Original rule | Given the exact first error |
|---|---:|---:|
| True crossings flagged at some time | 128 / 128 | 128 / 128 |
| False alarms among trajectories that stayed below threshold | 244 / 271 | 244 / 271 |
| Later crossings called within four updates | 0 / 93 | 0 / 93 |
| Mean absolute error in the predicted miss, across updates 1–64 | 1.300 percentage points | 1.307 percentage points |

The other 35 crossings occurred on update one. For context, simply looking up the typical error curve from earlier seeds at the same settings caught 86 of 128 crossings, with 15 false alarms. Its mean absolute error was 0.065 percentage points. Flagging nearly everything gave the checkpoint rule high recall and little warning value. [Every forecast and measured miss](data/quartic-updates.csv.gz) · [Per-trajectory comparison](data/quartic-first-error-replacement.csv)

![The measured miss falls after step one while both extrapolated error curves rise and cross 1%.](quartic-first-error.png)

At β = .90 and learning rate .012 on seed 901, the rule called a crossing at update 20. The measured miss there was **0.222%**. At update 64 the rule predicted **2.670%**, the corrected version predicted **2.695%**, and the measured miss was **0.824%**. In this run it stayed below the threshold throughout. [Values behind the figure](data/quartic-example.csv)

### What the extrapolation missed

We went back to the saved vectors and compared the **actual change in the error from update 1 to 64**, $d_{64}-d_1$, with the rule's predicted change, $63v$. This is a retrospective check on the mechanism.

- **Size.** In 366 of 399 cases, the observed net change was smaller than predicted. Its median length was **35.1% of the predicted length**.
- **Direction.** The median cosine between the two vectors was **−0.075**, close to perpendicular. In 265 cases the observed change had a negative projection onto the predicted direction. This measures the net change over 63 updates. It does not imply that each intervening step reversed.
- **Why correcting the first step had little effect.** The two forecasts differ at every horizon by the same vector, $d_1-\hat d_1$. Its median length was **0.0097%** of the starting norm. At update 64 the median distance between predicted and observed error *vectors* was **2.21%**. Replacing the small initial offset leaves the rest of the extrapolation intact.

![Length ratio and directional agreement for all 399 valid starts. The vertical line marks agreement in length and the horizontal line marks perpendicular directions.](drift-check.png)

These observations identify a failure of the fixed-drift assumption. They do not identify whether changing curvature, changing gradient directions, or memory feedback contributed most to it. We also tried letting the memory evolve exactly under a repeating pair of checkpoint gradients. That rule raised **258 false alarms**. Solving for the memory under those assumed gradients was insufficient. We have no analytical critical β for long-horizon forecast failure on this landscape. [Direction and size per case](data/quartic-drift.csv) · [Earlier quadratic result and its assumptions](../quadratic-flow-cutoff/)

## What held up on nonlinear MNIST

We trained a one-hidden-layer tanh classifier with 12,730 weights and biases on all 60,000 full-resolution MNIST training images. The loss was full-batch cross-entropy with squared-weight regularization. For the cleanest test, three fresh initializations trained with fixed settings from the beginning. We used β values .25, .90 and .99, learning rates .008 and .016, and checkpoints at updates 64 and 192. Of 36 starts, 19 satisfied the flow's starting constraint. Those 19 stayed inside the boundary during the measured update. We retained the other 17 in the eligibility table.

**The unknown in this one-step test was how far the continuous flow would move.** For full-batch Shampoo, the next discrete weight and hence the next two-weight average can be calculated exactly from the current gradient and memory. All three estimates below used this same discrete endpoint. In the interior the flow starts with velocity $f=-\eta B g$, where $B$ is Shampoo's current preconditioner. Its acceleration is $-\eta(BHf+\dot B g)$. We tested whether adding each term helped predict the distance between the two endpoints.

| One-step estimate on 19 eligible fixed-setting checkpoints | Median absolute error as a percentage of the actual miss |
|---|---:|
| Use the initial velocity for one update | 49.80% |
| Add acceleration from loss curvature | 45.15% |
| Also include acceleration from the changing Shampoo memory | **0.21%** |

The misses themselves were small, averaging **0.00393% of the starting weight norm**. The 0.21% in the table uses the *measured miss* as its denominator. The largest relative error for the full correction was 5.34%. For one concrete example (seed 4903, update 64, β = .90, learning rate .008), the measured Euclidean distance was **0.00031881**. Curvature alone predicted **0.00054706**. Adding the change in memory predicted **0.00031949**. [All predicted and measured distances](data/predictions.csv)

![Single-update results split by unchanged settings, interventions and cases that reached the edge.](one-update.png)

Across the fresh and archived experiments, 103 of 132 starts admitted a strict flow from the recorded memory. In 12 switched-setting runs that reached the edge during the update, including memory lowered the mean absolute error from 0.0153 to 0.0120 percentage points of starting weight norm, while median relative error rose from 2.17% to 2.57%. The improvement during smooth, uninterrupted training does not establish an advantage on that boundary. A checkpoint can tell us a great deal about the next update while providing a poor forecast of the accumulation of errors. [All starting conditions](data/conditions.csv) · [Vector and magnitude scores](data/summary.csv) · [Scores by initialization](data/seed-scores.csv)

## Reproduce the comparisons

From this folder, `python3 verify_scores.py` recomputes the headline scores from the published per-update data using the Python standard library. The [reproduction instructions](REPRODUCING.md) cover rerunning the numerical experiments, required MNIST files, checkpoint provenance, and numerical checks.
