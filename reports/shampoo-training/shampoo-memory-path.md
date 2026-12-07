# Does correcting the within-cycle Shampoo memory improve a central-flow forecast?

A central flow forecasts the moving center of oscillating training weights. If successive weights alternate across a valley, their midpoint can move smoothly even when neither weight does. Damien's question is whether the flow can predict that center for a matrix-preconditioned optimizer. Predicting a perturbation response or locating a curvature threshold answers a different question. The published experiments establish the averaging approach for GD, scalar RMSProp and RMSProp. Appendix A.5 gives a broader construction and leaves its accuracy for other members open. Our baseline is the project's three-mode numerical specialization to one-sided Shampoo. [Central Flows, Appendix A.5](https://arxiv.org/html/2410.24206v2#A5)

## What gets frozen?

For a layer, let G denote the current gradient matrix, V the row second-moment state, ε positive damping and η the learning rate. The actual optimizer first computes V⁺=βV+(1−β)GGᵀ, then applies W⁺=W−ηB(V⁺)G, with B(V)=(V+εI)⁻¹ᐟ². In the row-Gram matrix each entry is the inner product between two rows of the current gradient. Memory averages these magnitudes and correlations over time. The optimizer uses the current signed gradient in its numerator on every step.

Freeze means condition on the current slow state when analyzing one fast oscillation. With fixed B, a small weight perturbation obeys δw⁺≈(I−ηBH)δw, where H is the loss Hessian and B here denotes the operator acting on all layers. A positive-curvature mode of B¹ᐟ²HB¹ᐟ² flips sign without decaying at λ=2/η. This identifies directions whose variance may influence the mean motion. The actual training run updates V on every step. The central flow also evolves the mean V, using the mean gradient Gram plus an estimated contribution from oscillation variance.

Averaging over the fast phases replaces two applied multipliers by one in the original weight equation. This is a separation-of-timescales assumption. The mean age of past Grams is β/(1−β) steps for a stationary EMA. At .99 it is 99 steps, versus 1 at .5. Damping and the scale of Gram innovations matter too. A small absolute change in V can substantially change the inverse square root along a weakly damped direction.

## Derivation of the prospective correction

1. Approximate the two fast gradient phases by G+Q and G−Q at a slow center. First order in the weight oscillation gives Q=reshape(Hu) for half-displacement u. Their Grams have common part GGᵀ+QQᵀ and signed part ±E, where E=GQᵀ+QGᵀ.
2. On a stationary alternating input the EMA's positive phase satisfies A=−βA+(1−β)E, where A is the signed deviation of the applied state from its phase mean. Thus A=αE with α=(1−β)/(1+β). The plus sign refers to the state **after** the current gradient enters the EMA. A one-step change in timing would reverse the sign of the predicted correlation.
3. Write B₊=B(V̄+A), B₋=B(V̄−A). The exact two-phase mean applied direction is (B₊+B₋)G/2+(B₊−B₋)Q/2. The second term is the one we can add to the flow. To first order in the state swing it equals α DB(V̄)[E]Q. If S=(V̄+εI)¹ᐟ², solve SX+XS=E. Differentiating the square and inverse gives DB[E]=−S⁻¹XS⁻¹. This keeps the order of matrix factors.
4. For an estimated weight covariance Σ=Σᵢuᵢuᵢᵀ with the square roots of the covariance eigenvalues absorbed into uᵢ, replace the single term by a sum. Define Qᵢ for each layer by reshaping that layer's block of the **full network** Hessian-vector product Huᵢ. The added weight velocity is

       −η α Σᵢ DB(V̄)[GQᵢᵀ+QᵢGᵀ] Qᵢ.

   This contraction needs only the model, objective, current predicted weights and row state, and the baseline flow's predicted covariance. Each model autonomously refreshes its own quantities. The factor α equals .00503 at β=.99 and 1/3 at β=.5. The per-mode Hessian responses here are computed by autodiff.

This estimates one omitted term. In particular, the average of B₊ and B₋ differs from B(V̄) at second order in A. There are also errors if fast motion has multiple temporal frequencies, the mean state moves during a pair, or the predicted covariance has the wrong size or orientation. The exact stationary filter gain leaves these questions open. The covariance and mean-state equations are carried over from the original implementation so that the comparison isolates the added weight drift. The frozen approximation often used for local curvature is therefore distinct from imposing a constant Shampoo state for the entire forecast.

## What the experiment measures

Both forecasts receive the same midpoint (w₂₅₅+w₂₅₆)/2 and incoming state at step 256. Their future evaluations of the training objective are at their own predicted weights. The held-out targets are the actual midpoints at updates 272 and 288. Each endpoint error is the Euclidean distance between the predicted and observed center divided by the observed displacement since update 256. A score of one is the error of predicting no motion. The primary score averages the two endpoints per run. A new seed changes the entire trajectory, while the endpoints of one trajectory are correlated. The historical rate is matched by initial update norm across β. All 60,000 training images contribute to each full-batch gradient. The experiment tests future training dynamics on fresh initializations rather than classification on unseen images. [Protocol](shampoo-memory-protocol.md)

## Paired results

| Dataset | β | Original mean error | Corrected mean error | Seeds improved |
|---|---:|---:|---:|---:|
| MNIST | .99 | .042968 | .042973 | 2/3 |
| Fashion-MNIST | .99 | .226391 | .224473 | 3/3 |
| MNIST | .5 | .402901 | 22.389776 | 0/3 |
| Fashion-MNIST | .5 | 2.822009 | 88.796502 | 0/3 |

At slow memory the baseline already tracks MNIST to roughly 4.3% of the observed displacement. The Fashion reduction was 0.19 percentage points of displacement, about 0.85% of the baseline error. At fast memory even the unmodified Fashion forecast loses to predicting no displacement. The added term destabilizes forecasts on both datasets. These are errors of the autonomous forecast; the target networks trained with ordinary one-sided Shampoo.

![Paired differences in forecast error for each dataset and memory](paired-errors.png)

Each panel uses its own vertical scale. Negative differences favor the correction. For seed 3079 the finer grid retained the Fashion slow-memory gain and the fast-memory failures. It reversed the sign of the tiny slow-memory MNIST difference. At β=.5 refinement reduced the corrected error from 20.20 to 12.78 on MNIST and from 79.88 to 39.11 on Fashion. The precise fast-memory errors depend on integration resolution. All reported covariance solves had scaled projected optimality residual below 0.000001. This checks the solver against its own equations. [Paired scores](paired-scores.csv)

## Why the fast-memory correction missed

After scoring the forecasts, we audited the pair of gradient evaluations at weights 255 and 256. This pair straddles the forecast midpoint. Its applied states are V₂₅₆ and V₂₅₇. The exact cross term uses their realized multipliers. A diagnostic with the actual half-difference of states and gradients tests the derivative approximation in isolation. The prospective model must estimate those quantities. For each run we computed the following statistics, then took medians over the three seeds. The half-step direction includes slow drift, so its projection measures the observed step and only approximates a pure oscillation direction.

| Dataset | β | True cross term / mean update, by norm | Relative error of derivative using actual state swing | Predicted / true cross-term norm | Squared half-step share in predicted three-mode subspace |
|---|---:|---:|---:|---:|---:|
| MNIST | .99 | .0022 | .00001 | .90 | 57.0% |
| Fashion-MNIST | .99 | .099 | .00095 | .30 | 33.7% |
| MNIST | .5 | 1.05 | .313 | 16.9 | .22% |
| Fashion-MNIST | .5 | 2.33 | .690 | 33.1 | .061% |

At slow memory, the derivative closely reproduced the cross term when given the observed swing. The term itself amounted to 0.22% of the mean update on MNIST, versus 9.9% on Fashion. At fast memory, the actual cross term was large enough to cancel other contributions to the mean. Its norm can therefore exceed that of the total mean update. The derivative evaluated on the observed state swing is already inaccurate there. Replacing observed quantities by the forecast exaggerates the term by another substantial amount: its predicted norm is 17 or 33 times the true norm. Low overlap with the baseline covariance subspace identifies one candidate explanation. These are local diagnostics at one checkpoint per run; they do not uniquely attribute later trajectory errors. [Individual diagnostics](checkpoint-audit.csv)

## Implication for the next experiment

Keep the uncorrected flow as the slow-memory benchmark. On fresh seeds vary β through .8, .9, .95 and .99. Cross two choices at the checkpoint: estimate the phase direction from the original covariance solve or from a short window of previous alternating displacements, and apply the derivative or the exact two-matrix inverse-square-root difference on physically realizable phase Grams. Use identical phase inputs in each derivative-versus-exact comparison. Report the first held-out pair's cross-term norm ratio, direction cosine and relative vector error before testing autonomous midpoint forecasts. For autonomous history-based forecasts, initialize the phase direction once from pre-checkpoint history and specify how to transport it to later predicted centers. Future gradients remain reserved for scoring. This experiment separates a temporal modeling problem from a matrix-function approximation problem.

## Reproduction

Run these commands in the [original experiment checkout](https://github.com/thanushpatlolla/optimizer-geometry-eos/tree/f60df1ffc52aa35f34237ca719fb32b661c9b478) with a research Modal profile selected.

    PYTHONPATH=. modal run experiments/modal_shampoo_memory.py
    PYTHONPATH=. modal run experiments/modal_shampoo_memory.py --audit
    .venv/bin/python -m experiments.summarize_shampoo_memory
    .venv/bin/python -m pytest -q

Each run used an A100, float32 full-network differentiation with TF32 disabled, and float64 host subspace and row-matrix operations. The 16 forecast workers include the four numerical checks. Outputs are checkpointed locally and existing files are reused. Two float64 regression tests check the derivative against a known filtered pair and verify invariance under a change of basis. [Forecast implementation](https://github.com/thanushpatlolla/optimizer-geometry-eos/blob/f60df1ffc52aa35f34237ca719fb32b661c9b478/experiments/shampoo_averaged_path.py) · [Data and evaluation driver](https://github.com/thanushpatlolla/optimizer-geometry-eos/blob/f60df1ffc52aa35f34237ca719fb32b661c9b478/experiments/modal_shampoo_memory.py)
