# What does a repeating SignGD direction tell us about Max-Cut?

On a weighted bipartite graph, a two-coloring cuts every edge. Even on this easy
family, unscaled SignGD can repeat a direction that misses many edges. At shift
2, **1,499 of 1,500** reference trajectories on bipartite graphs reached
two-cycles whose cuts could improve by changing a single sign. The remaining
trajectory reached a suboptimal one-flip local maximum.

![Cycle endpoints by graph family and shift](cycles.png)

## From a graph to a spin glass

Assign each vertex a spin $s_i$ of +1 or −1. An edge crosses the partition
exactly when its endpoints disagree. If $W$ is the symmetric nonnegative weight
matrix and $L$ its graph Laplacian, the cut weight is

$$
C(s)=\sum_{i<j}W_{ij}\frac{1-s_i s_j}{2}=\frac14 s^\top Ls.
$$

For an Ising energy $E=-\sum_{i<j}J_{ij}s_i s_j$, choosing $J=-W$ makes
minimizing energy equivalent to maximizing the cut. Random mixed signs allow
some pairs to prefer agreement and others disagreement. A loop is frustrated
when the product of its preferred relative signs is negative. Multiplying
the actual relative signs around any loop always gives +1.

### Why the general problem is NP-hard

The decision question asks if a cut of weight at least K exists. Checking a
proposed cut takes one pass through the edges. To see the difficulty of
finding a witness, start with Not-All-Equal 3-SAT, an NP-complete problem.

* Make a vertex for each literal and connect each variable to its negation
  with a unit edge. A cut can collect at most n units from these edges.
* For each clause, connect its three literals in a unit-weight triangle.
  Each triangle contributes at most two, attained precisely when both truth
  values occur. Add weights for repeated edges. Self-loops contribute zero.
* The cut reaches n + 2m for n variables and m clauses exactly when **all**
  these bounds are tight. A satisfying assignment gives such a cut, and
  reading off the two sides gives a satisfying assignment in reverse.

The construction has polynomial size. An exact polynomial-time Max-Cut
algorithm would therefore solve the NP-complete decision problem in polynomial
time. This is a worst-case statement. A triangle alone already has frustration
and is easy to solve. For the full reduction from ordinary 3-SAT, see
[Steurer's notes](https://www.cs.cornell.edu/courses/cs4820/2014sp/notes/reduction-maxcut.pdf).
The sign-curvature connection appears in
[Islamov et al., Eq. 14](https://arxiv.org/pdf/2603.05002#page=7).

## Why a two-cycle can miss even a local optimum

For $H=L+\delta I$ with $\delta>0$, the loss $w^\top H w/2$ is strictly
convex. Its curvature along a sign direction is $Q(s)=4C(s)+d\delta$.
Changing the shift preserves the ordering of **all** sign patterns.

Unscaled SignGD takes $w'=w-\eta\,\mathrm{sign}(Hw)$. Consider starting
at $w=\eta s/2$. The next two iterates are $-w$ and $w$ exactly when
every margin $a_i=s_i(Hs)_i$ is positive. For a graph,

$$
a_i=\delta+2\sum_{j:s_i\ne s_j} W_{ij}>0.
$$

Thus **every sign pattern admits a centered cycle**, including a zero cut.
For a cycle with midpoint $m$, both endpoint gradients must have the correct
signs. Substituting $m\pm\eta s/2$ yields the sharper criterion
$\eta a_i>2|(Hm)_i|$ for every coordinate, excluding ties. The experiment
checks actual gradient reversal and this midpoint test separately.

Flipping spin i changes Q by $4(H_{ii}-a_i)$. A one-flip local maximum
therefore requires $a_i\ge H_{ii}$ for all i. For a graph this says at least
half of the edge weight incident on each vertex crosses the cut. The paper's
[local sign iteration](../../src/sharpness.py#L397-L423) can stop much earlier.
The [later theory audit](https://github.com/thanushpatlolla/18s/blob/research/icml-audit-v3/experiments/icml_audit_v3/Theory.md)
also distinguishes the diagonal and flip conditions.

## Experiment and uncertainty

Each shift uses the same matrix and starts. We score the final gradient sign
directly, without refinement. The table shows means over 100 matrices at
dimension 18 with the paper's 15 starts. Each change compares shifts 2 and
0.05 on matched matrices. Intervals are percentile intervals from 5,000
bootstrap samples of 100 whole matrix seeds, conditional on these starts.

| Family and metric | 0.05 | 0.50 | 2.00 | Change in percentage points (95% interval) |
|---|---:|---:|---:|---:|
| Bipartite, cut / optimum | 79.8% | 68.6% | 60.4% | −19.4 [−19.9, −18.8] |
| Triangles, cut / optimum | 84.4% | 81.1% | 74.9% | −9.5 [−9.9, −9.2] |
| SK, excess curvature | 64.8% | 55.9% | 34.2% | −30.6 [−32.3, −28.9] |

The SK metric is $(Q-\mathrm{tr}(H))/(Q_{max}-\mathrm{tr}(H))$.
Zero is the random-sign expectation and one is the best sign. The graph
rows instead divide the cut weight by its exact maximum. Compare shifts
within a row. The graph with triangles has a lower attainable fraction
of total edge weight than the bipartite graph.

* **Static enumeration.** Count all signs up to global reversal. At d = 18,
  this gives 131,072 patterns per matrix. On SK, the mean fraction admitting
  centered cycles rises from 54.43% to 99.94%. The one-flip local fraction
  stays at 0.0142%. On both graph families the centered fraction stays at
  100%. The observed change on those graphs concerns which cycles are
  reached, even though the set of possible centered directions is identical.
* **Families.** SK uses the project's symmetric random ±1 couplings scaled
  by the inverse square root of dimension and shifted to minimum eigenvalue
  zero before adding the ridge. Both graphs share an 18-cycle. Each vertex i
  also connects to i+3 (bipartite) or i+2 (triangles), modulo 18. They share
  the same 36 edge weights drawn uniformly from [0.125, 0.375] for each seed.
  Rewiring changes other graph properties too. No causal effect of frustration
  alone is inferred.
* **Reference.** Seeds 0–99, unit-normalized Gaussian starts 0–14, step
  size 0.04, 250 steps. The original SK seed 17 reproduces excess scores
  0.644, 0.518 and 0.316. We also run SK at dimensions 10 and 14.
* **Sensitivity.** At d = 18 use 15 fresh starts per matrix seed, paired
  across shifts and learning rates, for 1,000 steps. At step sizes 0.02,
  0.04 and 0.08 the bipartite cut drops 23.5, 21.6 and 18.9 points.
  All 63,000 trajectories across both cohorts reverse at the observation
  point. The design reuses starts and matrices. These are dependent runs.
* **Scope.** These checks concern deterministic unscaled SignGD on small
  fixed quadratics. Existence of a cycle gives no attraction guarantee.
  This experiment cannot infer neural-network performance, typical
  computational complexity or Muon behavior. A next experiment could freeze
  small network Hessians and compare the sign and flip tests to those
  observed along the original nonlinear trajectories.

## Reproduce from the repository root

Tested on Python 3.12 with NumPy 2.6.0, PyTorch 2.16.0 and Matplotlib 3.11.2.

```sh
python -m experiments.signgd_cycles.audit
python -m experiments.signgd_cycles.plot
python -m pytest -q tests/test_signgd_cycles.py
```

[Summary CSV](summary.csv) contains estimates, intervals and paired changes.
The cycle and one-spin tests are separate. The tests check direct graph
counts, exhaustive neighbor comparisons, an off-center cycle, reference
seed scores and agreement with the repository optimizer.
