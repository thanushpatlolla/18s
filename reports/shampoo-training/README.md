# One-sided Shampoo on MNIST and Fashion-MNIST

**[Download the final HTML report](https://github.com/thanushpatlolla/18s/raw/refs/heads/main/reports/shampoo-training/final-report.html)** and open it in a browser for the derivations, figures and downloadable measurements. [Report file on main](final-report.html).

On full-batch MNIST, we compared 32-update forecasts of the midpoint of the training weights. We matched GD, RMSProp and one-sided Shampoo by the measured edge ratio near one, holding network, initialization and checkpoint age fixed. Both adaptive optimizers used β=.99. We found matches at 32 of 36 late checkpoints across three seeds. Lower error means a closer forecast. A stationary prediction has 100% error.

| Network | GD | RMSProp | One-sided Shampoo |
|---|---:|---:|---:|
| Tanh-16 | 27.9% | 90.6% | 1.2% |
| Tanh-128 | 12.9% | 21.8% | 8.3% |
| SiLU-64×32 | 18.1% | 31.0% | 68.1% |

![Late midpoint forecast errors before and after matching the measured edge ratio](matched-edge-forecasts.png)

Shampoo retained its forecast advantage over RMSProp on both tanh networks. On SiLU, RMSProp produced the closer forecast after matching. The ordering held across all three seeds for each network at the primary 10% matching tolerance. The report gives the tighter-tolerance and solver-refinement checks.

## Earlier companion study


The experiments follow one optimizer across three questions. When does a local curvature mode reverse? Can a model at a checkpoint predict what a small perturbation will do? Can it predict where the average training weights will move? The last question tests the central-flow approximation directly.

| Study | Main observation | Report and supporting measurements |
|---|---|---|
| Damped quadratic cycle | The joint weight and row-state dynamics can change transverse stability even when the frozen Hessian stays fixed. | [Derivation and numerical tests](damped-shampoo-report.pdf) · [Crossings](damped-boundary.csv) |
| Optimizer baselines | Matched full-batch MNIST trajectories compare GD, RMSProp, Adam and one-sided Shampoo. The occupied direction and the sharpest direction can give different edge ratios. | [Research report](optimizer-geometry-full-report.pdf) · [Baseline figures](mnist-baselines.pdf) · [Run scores](mnist-run-scores.csv) |
| Sharpness and oscillations | Shortening memory increased the late frozen sharpness ratio. A local forecast that updates the row state reduced false alarms in a separate smooth-activation cohort. | [Forecast study](shampoo-forecast-study.pdf) · [Late edge ratios](late-edge.csv) |
| Perturbation response through one million parameters | At the largest width, the model that updates memory correctly called 19 of 24 clear two-step growth or decay outcomes; holding memory fixed gave 11 of 24. | [Width study](shampoo-width-study.pdf) · [Checkpoint scores](checkpoint-scores.csv) · [Width scores](width-scores.csv) |
| Held-out average weight path | On three fresh seeds per condition, the finite-memory correction changed little at β=.99 and worsened all six β=.5 forecasts. | [Derivation and results](shampoo-memory-path.md) · [Protocol](shampoo-memory-protocol.md) · [Figure](paired-errors.png) |

## Reading the held-out scores

The forecasts start at update 256 of a width-16 tanh classifier trained on all 60,000 examples. Both predict the midpoint of successive weight vectors 16 and 32 updates ahead. Each error is divided by the distance the observed midpoint moved from its starting point. One is the score for predicting zero movement.

- [Endpoint errors](midpoint-errors.csv) contains 64 rows across 12 trajectories and four finer-resolution repeats. Each row identifies the seed, dataset, β, horizon, method and integration settings.
- [Paired scores](paired-scores.csv) averages the two endpoint errors per method and run. The primary comparison uses refresh 4. Refresh 2 repeats one seed per condition.
- [Checkpoint audit](checkpoint-audit.csv) compares predicted and measured within-cycle correlations on the same 12 trajectories. These retrospective measurements diagnose forecast errors and use information withheld from the forecasts.

The reports and data come from the [original experiment snapshot](https://github.com/thanushpatlolla/optimizer-geometry-eos/tree/f60df1ffc52aa35f34237ca719fb32b661c9b478). The endpoint and audit files above concatenate its per-run CSVs. The [forecast implementation](https://github.com/thanushpatlolla/optimizer-geometry-eos/blob/f60df1ffc52aa35f34237ca719fb32b661c9b478/experiments/shampoo_averaged_path.py) and [evaluation driver](https://github.com/thanushpatlolla/optimizer-geometry-eos/blob/f60df1ffc52aa35f34237ca719fb32b661c9b478/experiments/modal_shampoo_memory.py) record the launch and scoring details.
