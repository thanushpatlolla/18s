# Can we predict where training goes when the weights bounce?

On two networks trained to recognize handwritten digits, we could predict where Shampoo training would go 32 steps ahead with less than 9% error. On a third network, the same forecast missed by 68%.

## What we predicted

A network learns by adjusting numbers called weights. Late in training, those weights can bounce back and forth even as they drift in one direction. We took the middle of two consecutive steps and tried to predict where that middle would be 32 steps later. Then we let training continue and checked.

![One training run. The weights zigzag while their middle moves steadily upward. The forecast follows that drift.](forecast-example.png)

A real run on the small network. The graph follows one direction so we can draw it. The table scores movement across all the weights.

## How we made the comparison

We compared three ways to update the weights. Gradient descent follows the current slope. RMSProp remembers recent slopes for each weight. One-sided Shampoo also remembers which rows of weights tend to move together.

Take too large a step and the weights can overshoot and bounce back. Researchers call that tipping point the edge of stability. We tried nine step sizes to catch the three methods equally close to that point. At 32 of 36 late snapshots, their edge readings agreed within 10%.

## How far off were the predictions?

Lower is better. If the middle moved 10 units and our prediction landed 2 units away, the error would be 20%. Predicting that it stays put gives 100%.

| Network | Gradient descent | RMSProp | Shampoo |
|---|---:|---:|---:|
| One layer, 16 units (tanh) | 27.9% | 90.6% | 1.2% |
| One layer, 128 units (tanh) | 12.9% | 21.8% | 8.3% |
| Two layers, 64 + 32 units (SiLU) | 18.1% | 31.0% | 68.1% |

On the two-layer network, Shampoo initially looked easier to predict than RMSProp (71% versus 80% error). Matching the edge flipped the result. RMSProp’s error fell to 31%, while Shampoo’s barely changed. We saw that reversal in the average across three starts; at the matched edge, all three favored RMSProp.

## Why memory matters

We also tried a more direct test. We gave two copies of the small network identical weights and identical settings for the next 32 steps. The only difference was how much recent history Shampoo remembered. Keeping a longer history cut the error from 35% to 16% on digits.

The clearest clue came from the wide network. Gradient descent kept moving almost straight ahead. Shampoo often reversed direction. Both were near the same edge, yet only Shampoo’s forecast improved when we accounted for bouncing.

[Download this short report](https://github.com/thanushpatlolla/18s/raw/refs/heads/main/reports/shampoo-training/final-report.html) · [Full technical report, figures and data](https://github.com/thanushpatlolla/18s/raw/refs/heads/main/reports/shampoo-training/technical-report.html) · [Earlier companion study](https://github.com/thanushpatlolla/18s/blob/8456e7f3abb4de5673edea8e46796cecc11f6c0e/reports/shampoo-training/README.md)
