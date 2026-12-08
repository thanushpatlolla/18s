# Speaker notes: Shampoo (final slides)

## 1. We trained a few small networks on MNIST to see if we can predict how the optimizer behaves

SAY: One-sided Shampoo, full-batch MNIST, 2,048 steps. Nine fully connected networks with one, two and four hidden layers (tanh, SiLU, ReLU), two seeds. Each β₂ gets the learning rate that makes its first step the same size as at β₂ = .99, so β₂ and learning rate change together.

## 2. Expected: the frozen preconditioner is correct when 1 − β2 ≪ 1

SAY: One-step gain: how much one optimizer step amplifies a small perturbation of the weights, worst direction. Frozen: memory held fixed. Real: exact derivative of the full step on weights and memory. Thick lines are medians of nine networks, thin lines each network. At β₂ = .99 frozen and real agree within 8% on every network. At β₂ = 0 frozen is ×6.7–22 and real is ×0.73–1.07. Both ends are expected.

## 3. Central flow applied to Shampoo, checked on a toy model

SAY: Identity: the gradient bounces between G + D and G − D; the bounce cancels in the average gradient but stays in the memory. For two-sided Shampoo the column memory gains DᵀD the same way. From Cohen and Damian, central flows, Appendix A.5. Plot: 2×2 quadratic with curvatures 1 and 2, one-sided Shampoo, zero damping. Same nudge in both curves, a small pulse on the off-diagonal weight followed for two steps (one full bounce). Blue: real optimizer, memory updating. Red: memory held fixed. Ten values of β₂ from .35 to .6, float64; measured gain differs from (4β₂ − 1)² by at most 8e-10. Rectangular cases 2×4, 3×3, 3×4, 4×2: 105 checks, largest eigenvalue error 6.0e-07. Be precise if asked: the plot is for one-sided Shampoo only, and the gain formula comes from linearizing the two-step update around the bounce, in the same spirit as the central flow analysis but not an output of the flow itself. It verifies algebra on a model we wrote down. On two MNIST networks the real bounce does not satisfy the toy assumptions once β₂ > 0, so it does not transfer yet.

## 4. On MNIST the forecast helps when memory is long and fails when memory is short

SAY: Forecast: the central flow integrated 32 steps ahead from the true state at 24 points in training, nine networks, two seeds; error is the miss divided by the distance the weights actually moved. Our forecast: 0: 1.04, .25: 1.00, .5: 0.82, .75: 0.60, .9: 0.47, .99: 0.33, .999: 0.11. Best simple guess (best of a straight line through the last 16 steps, the flow without the oscillation term, and no movement, picked after the fact): 0: 0.26, .25: 0.60, .5: 0.79, .75: 0.78, .9: 0.79, .99: 0.51, .999: 0.11. Limits to state plainly: 32 steps is short next to the memory time at β₂ = .99; even where the forecast is ahead its error is 0.3 to 0.6; at β₂ = .999 nothing oscillates. Toy check on MNIST (tanh 16 and tanh 2×64, one seed, three late points): at β₂ = .25 to .99 the largest bounce amplitude is 1.1 to 3.3 times the toy maximum, directions mix by 10–59%, and the toy stability bound calls all 30 first-layer cases unstable although every run trains stably.
