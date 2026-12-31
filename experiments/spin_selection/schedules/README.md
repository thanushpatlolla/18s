# From a SignGD cycle to a one-flip maximum

On an 18-spin SK glass at shift 2, swapping one coordinate between the endpoints of a cycle and letting SignGD settle again raised mean excess capture from **36.0% to 91.8%** after repeated swaps. Ordinary greedy flips on the first cut already reached **91.5%** at lower computational cost. The point of the swap is a guarantee about which cycles can survive.

## A finite termination argument

Let $H$ be symmetric positive definite, $\eta>0$ fixed, and assume no gradient component ties anywhere along the run. Use unscaled SignGD until it reverses at two endpoints $a,b=a-\eta s$, $s=\operatorname{sign}(Ha)$. A sign vector with a profitable single flip cannot survive this procedure.

1. Read $Hs=(Ha-Hb)/\eta$ from the two gradients. Find the smallest $s_i(Hs)_i-H_{ii}$. Stop if this minimum is nonnegative.
2. Swap coordinate $i$ between $a$ and $b$. Resume ordinary SignGD from the modified $a'$ until another reversal. Repeat.

**Proof.** Take the cross energy $B(a,b)=a^THb$ and $Q(s)=s^THs$. A spin flip increases $Q$ by $4[H_{ii}-s_i(Hs)_i]$. Swapping any subset of endpoint coordinates changes the direction to the corresponding sign vector $t$ and preserves the midpoint $m$. Consequently,

$$
B(a',b') = m^THm-\tfrac{\eta^2}4 Q(t)
          = B(a,b)-\tfrac{\eta^2}4[Q(t)-Q(s)].
$$

This strictly decreases $B$ whenever the proposed cut improves. The actual next point from $a'$ minimizes $B(a',\cdot)$ over all displacements by a sign step. It can only decrease $B$ further, even when $b'$ is no longer the other endpoint. At every ordinary step the previous point is another candidate. With no gradient ties the minimum is unique, so $B$ decreases strictly unless the step reverses.

A common upper bound on $B$ bounds $m$ by positive definiteness and finiteness of the sign set. Both endpoints stay bounded and live on $w_0+\eta\mathbb Z^d$, including across swaps. There are only finitely many pairs. Every reversal either terminates or forces a strict decrease, so the procedure ends at a reversing pair whose cut is one-flip maximal. Searching improving subsets of size up to $k$ instead gives the same argument for $k$-flip maximality, with higher search cost. Only single flips were tested.

This proof controls the cross energy through a swap and relaxation. The midpoint can move during relaxation, so the **terminal cut can get worse**. That happened in 10 of 2,048 runs at 18 spins, shift 0.05.

## How much does swapping help?

| Spins | Shift | Initial cycle | Swaps | Greedy | Swaps minus greedy [95% interval] |
|---:|---:|---:|---:|---:|---:|
| 18 | 0.05 | .659 | .925 | .921 | .0048 [.0017, .0078] |
| 18 | 2 | .360 | .918 | .915 | .0029 [.0006, .0053] |
| 128 | 0.05 | .914 | 1.335 | 1.327 | .0077 [.0051, .0101] |
| 128 | 2 | .494 | 1.321 | 1.317 | .0034 [−.00005, .0070] |
| 512 | 0.05 | .930 | 1.364 | 1.359 | .0051 [.0033, .0070] |
| 512 | 2 | .496 | 1.358 | 1.353 | .0046 [.0029, .0063] |

At 18 spins the denominator is the exact maximum excess. Larger sizes use excess per spin. Both methods start from the same first cycle and select the most profitable flip, breaking ties by smallest index. Greedy flips the sign directly and updates its field incrementally. Swapping allows other signs to respond through SignGD before the next decision. At 512 spins, shift 2, no final swap cut matched its greedy counterpart up to reversal. Swaps took 456 gradient calls on average including the 29 to obtain the initial cycle. This comparison does not match compute. The modest score difference also appeared with continuous Gaussian couplings in four smaller settings.

[Swap results](swap.csv) · [Gaussian control](gaussian.csv)

## Does matching step lengths explain the earlier schedule effect?

Change only the first 24 steps. Compare six copies of each of the following four multipliers, sorted in either direction or shuffled by the same random permutation of ranks per matrix.

- Integer multipliers $1,1,2,2$ preserve the residue difference between perturbed and original trajectories modulo $2\eta$.
- Fractional multipliers $0.8,1.4,1.6,2.2$ preserve both the sum (36 over 24 steps) and sum of squares (60). They generally disturb that residue difference.

For the [paired study](matched.csv), the overlap gap is the signed minus spherical perturbation overlap at one step, as defined in the [original experiment](../README.md). Each score uses unperturbed starts. At **512 spins, shift 2** we found the following results.

| First 24 steps | Overlap gap | Excess per spin |
|---|---:|---:|
| Fixed | .834 | .496 |
| Integer, shuffled | .818 | .491 |
| Fractional, shuffled | .061 | .240 |
| Fractional, ascending | .180 | .428 |
| Fractional, descending | .177 | .409 |
| Linear ramp from 5 to 1 | −.038 | .589 |
| Linear ramp from 1 to 5 | .087 | .480 |
| Direct rounded top eigenvector | — | 1.268 |

The shuffled fractional schedule lost .251 [.226, .276] per spin relative to shuffled integers. Sorting the same fractional steps reduced the penalty. The [CSV](matched.csv) also interpolates between the two shuffled sets by rotating the centered multiplier vector through 0.02 and 0.1 radians. The corresponding overlap gaps were .785 and .433. The phase cosine measures the mean cosine of $\pi$ times the change in signed replica separation in step units, coordinate by coordinate.

The two linear ramps match one another in all moments but have larger steps than the fixed baseline. The descending ramp increased score by .109 [.104, .113] relative to the reversed ramp and .092 [.088, .097] relative to fixed steps, despite losing the overlap peak. At shift 0.05 it scored .007 below fixed steps. Matching two moments rules out total length and squared length as sole explanations. Differences in transient gradients and higher moments remain. Preserving the peak is unnecessary for a good score here.

## Design and reproduction

Use the same shifted SK distribution, normalized Gaussian starts, $\eta=0.04\sqrt{18/d}$, and trace-subtracted score as [before](../README.md). Schedules use 24 starts per matrix on seeds 11000–11063. The ramp was selected after exploratory tests on seeds 10000–10029. After the prefix, run constant steps to reversal. Swaps use 32 starts on seeds 12000–12063. The Gaussian control uses seeds 13000–13063 and replaces the binary couplings by independent standard normals before the same scaling and shift. All endpoints settled, with a tolerance of $10^{-10}$ for off-diagonal alignment ties and an independent final local check. Intervals are pointwise paired percentile intervals from 5,000 resamples of whole matrix seeds.

From the repository root with NumPy installed, run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.spin_selection.schedules.matched
python -m experiments.spin_selection.schedules.swap
python -m experiments.spin_selection.schedules.swap --first 13000 --dims 18 128 --gaussian --out experiments/spin_selection/schedules/gaussian.csv
python -m pytest -q tests/test_spin_schedules.py
```
