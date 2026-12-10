# Can we predict where training goes when the weights bounce?

Shampoo uses recent gradients to decide how far to step. How much history it keeps changes what happens when the weights bounce. On three handwritten-digit networks, longer memory made it easier to predict where the middle of the bounce would go. The forecast started beating simpler predictions even while the weights were far above the frozen edge.

[Quadratic follow-up with an exact local formula for the forecast error](quadratic-flow-cutoff/)

[Checkpoint follow-up on MNIST](checkpoint-misses/) measures the one-update correction during uninterrupted training and tests why the same checkpoint failed to predict later errors on a quartic loss.

[Review of the MNIST-quartic central-flow study: what its error forecasts do and do not show](mnist-quartic-review.md)

## What we predicted

A network learns by adjusting numbers called weights. Late in training, those weights can bounce back and forth even as they drift in one direction. We took the middle of two consecutive steps and tried to predict where that middle would be 32 steps later. Then we let training continue and checked.

![One training run. The weights zigzag while their middle moves steadily upward. The forecast follows that drift.](forecast-example.png)

A real run on the small network. The graph follows one direction so we can draw it. We scored the forecast across all the weights.

## Can we reproduce the published RMSProp result?

We ran the authors’ code on their 500-update CIFAR example. The predicted average training loss missed the smoothed observed loss by 0.00081 on average. Their CNN experiment also reproduced the split between the central flow and the simpler smooth flow.

On MNIST, the forecast gets the current weights, the previous weights, RMSProp’s memory and the training images. It predicts where the middle of the bounce will go by measuring the slope and curvature at its own predicted weights. We can score every update. We chose 32 as a common endpoint across experiments. At 99% memory, about 72.5% of the starting memory still survives then.

![Forecast against actual training through 128 updates](mnist-paired-3089.png)

One of the three starts. At the original rate the forecast misses abrupt movements around updates 25 and 64. At half rate the network still moves, and the forecast follows. The upper panels show one direction. The lower panels measure error across all weights.

Using the authors’ solver on three late starts of our small tanh network, the average miss after 32 updates was 94.5% of the observed movement. From exactly the same checkpoints, halving the learning rate cut that error to 5.5%. At 128 updates, the averages were 89.9% and 10.3%. At half rate the first 32 updates were smooth enough that the solver needed no bounce correction. These runs give us little evidence that we can forecast strong bounces on MNIST or that Shampoo is generally easier to predict. [All six trajectories, paper reproduction and methods](https://github.com/thanushpatlolla/optimizer-geometry-eos/blob/c201ac11593ecc980a7a8fa37c8491bc35ab6ee4/docs/rmsprop-reproduction.md)

## One idea connects the math to the digit runs

Imagine nudging the weights a tiny distance along their sharpest direction. If we hold Shampoo’s step scaling fixed, we can calculate how big the nudge will be after one update. We call a reading of 1 the frozen edge. There, the nudge comes back the same size in the opposite direction. Above 1, it would come back larger.

Our toy model shows what that calculation can miss. The weights bounce between two points. Shampoo uses exactly the same scaling at both. Yet a nudge changes the scaling it picks next. At the same frozen reading of 2, the real bounce can damp out a small disturbance or amplify it, depending on how much history Shampoo keeps.

We tried the nudge on MNIST and predicted where the middle of the bounce would go 32 updates later. β tells us how much old history Shampoo keeps at each step. The table uses four late snapshots from each of three training runs per network.

| History kept (β) | Typical frozen reading | Networks where the forecast beat every baseline |
|---|---:|---:|
| 0% | 6.61 | 0 of 3 |
| 25% | 6.03 | 0 of 3 |
| 50% | 4.84 | 1 of 3 |
| 75% | 3.12 | 3 of 3 |
| 90% | 1.93 | 3 of 3 |
| 99% | 1.19 | 3 of 3 |
| 99.9% | 1.04 | 1 of 3 |

With 25% memory, letting Shampoo react to the nudge changed its response substantially. The forecast missed by more than the full distance the middle moved on all three networks. With 99% memory, the frozen and live responses nearly agreed. The forecast beat staying put, following the recent velocity, and following the slope without accounting for the bounce.

The revealing case is 75%. The forecast won on every network while the frozen reading was still roughly three times the edge. Even that winning forecast missed by 71–90% of the distance the middle moved, depending on the network. At 99.9%, training came closest to the edge, yet simply following the slope gave a better forecast on two networks. Predicting the middle can work well before the edge reading reaches 1.

We also checked how much the scaling changed on actual steps. With zero memory, reusing the previous scaling changed the step by only 3.4% at the median, even though nudging those weights gave the largest live response correction. The toy model explains how a steady bounce can still be sensitive to a disturbance.

## How Shampoo compared with other optimizers

We compared three ways to update the weights. Gradient descent follows the current slope. RMSProp remembers recent slopes for each weight. One-sided Shampoo also remembers which rows of weights tend to move together.

In a separate experiment with 99% memory for Shampoo and RMSProp, we tried nine step sizes to catch the three methods equally close to that point. At 32 of 36 late snapshots, their edge readings agreed within 10%.

## How far off were the predictions?

Lower is better. If the middle moved 10 units and our prediction landed 2 units away, the error would be 20%. Predicting that it stays put gives 100%.

| Network | Gradient descent | RMSProp | Shampoo |
|---|---:|---:|---:|
| One layer, 16 units (tanh) | 27.9% | 90.6% | 1.2% |
| One layer, 128 units (tanh) | 12.9% | 21.8% | 8.3% |
| Two layers, 64 + 32 units (SiLU) | 18.1% | 31.0% | 68.1% |

On the two-layer network, Shampoo initially looked easier to predict than RMSProp (71% versus 80% error). Matching the edge flipped the result. RMSProp’s error fell to 31%, while Shampoo’s barely changed. We saw that reversal in the average across three starts; at the matched edge, all three favored RMSProp.

## Can we predict how far the forecast will miss?

We trained an error predictor on 756 MNIST checkpoints, then tested it on 36 checkpoints from three separate seeds. Using only the optimizer memory setting, its average miss was 34.0 percentage points. Including the network and training age reduced that to 11.9 points. This estimates the typical error for a setting. The harder question is which particular runs will deviate from it.

![Held-out predictions of forecast error](independent-seeds.png)

A mathematical constraint helps explain part of the error. If two continuations start from the same midpoint and memory, on opposite sides of the bounce, the central flow predicts the same path for both. At least one miss must be half their final separation or larger. On late small-network MNIST checkpoints, that minimum was typically 38.7% of average movement at β=.50 and 5.4% at β=.99. One start in each pair is deliberately reversed. The bound applies to the pair. [Derivation, graphs and all held-out predictions](https://github.com/thanushpatlolla/optimizer-geometry-eos/blob/5d5b481a/docs/shampoo-error-forecast.md)

## What we can conclude

We also tried a more direct test. We gave two copies of the small network identical weights and identical settings for the next 32 steps. The only difference was how much recent history Shampoo remembered. Keeping a longer history cut the error from 35% to 16% on digits.

The toy result shows when a particular bounce becomes unstable. Predicting the size of the error on an ordinary MNIST run still requires a quantitative test against the architecture, memory and training-age baseline.

[Download this short report](https://github.com/thanushpatlolla/18s/raw/refs/heads/main/reports/shampoo-training/final-report.html) · [Full technical report, figures and data](https://github.com/thanushpatlolla/18s/raw/refs/heads/main/reports/shampoo-training/technical-report.html) · [Earlier companion study](https://github.com/thanushpatlolla/18s/blob/8456e7f3abb4de5673edea8e46796cecc11f6c0e/reports/shampoo-training/README.md)
