# ICML verification report • 13 December 2026

**Recommendation.** Lead with a theory of centered oscillations. For a full-row undamped cycle on an SPD quadratic, negative-definite tangent curvature is equivalent to stability at some interior memory. Adding attainment of the row SDP is equivalent to stability at every interior memory. Between these cases the stable set can have arbitrarily many components even with a tight relaxation. A universal scalar memory cutoff is impossible.

Read Theory.md §§2, 4 and 5 and figures/reentry.png first. Ledger.md gives the page-level decisions and eight-page plan. README.md, tables.txt and provenance.json contain commands, measurements and input hashes. These notes are for author review. No submission or manuscript changes were made.

## Review verdicts

| Review sections | Verdict |
|---|---|
| 01–02 | The main criticisms hold. The existing geometry reversal changes task, feasible set and baseline. A within-instance theorem is stronger. |
| 03–04 | Pass under the stated convention for the scalar cutoff, both graphs and instantaneous drift. Occupancy is a separate empirical question. |
| 05 | Pass conditional on centered quadratic stationarity and weight-coordinate support. A damped regularized dual and converse follow. |
| 06 | Linearization passes. Correct the off-axis interpretation. The previous audit used another matrix. |
| 07 | Fail as a universal Jacobian. The actual code also differs from the normalized scaled rules. Both conventions now have derivative tests. |
| 08 | Orientation effect replicated. The assigned-branch contrast is inconclusive. Strong persistence failed. |
| 09 | Compact paired geometry, teacher, architecture and validation selection tests run. Exact historical replay open. |
| 10 | Numerical dual checks and 100-start calibration implemented. Some intervals remain wide. No interval-arithmetic guarantee for neural Hessians. |
| 11 | See Ledger.md for main-text decisions and scope of Figures 1–7 and Tables 1–3. |
| 12 | Theory-first recommendation. Fixed memory beat the proposed diagnostic on average. An acceptance score cannot be inferred. |

## Mathematical checks

**Direct derivative.** On 60 independent SPD rectangular or square problems at three memories each, plus the exact example and column controls, maximum joint Jacobian Frobenius discrepancy was below $4.89\times10^{-9}$. Maximum matched spectral discrepancy between the enlarged pencil and joint derivative was $1.40\times10^{-13}$ including redundant memory roots. Source optimizer scaled projective and unscaled two-step tests passed within $4.42\times10^{-10}$ on controlled 2×2 examples.

**Exact checks.** The two-row example uses a quintic Hurwitz test, the many-component proof a rational contraction certificate plus the implicit function theorem, and the active rotor a simple root of a degree-seven polynomial. At .24, .33, .42 and .60, the two-row branch has spectral radii .92829, 1.00441, .99498 and 2.60553. The stable sets follow from root isolation, independent of trajectory length and sampling resolution.

**Cuts.** Enumerated shifted SK, dimension 12, seeds 1600–1619 up to global sign. For the optimum and two sampled admissible entries per instance (possible overlap), both bracketing tests agreed with prediction, capping upper probes at .999. Maximum radius discrepancy $4.53\times10^{-7}$. This is an independent sample. With 100 Gaussian starts each, incoming ones, step two and 1,000 iterations, mean last-sign excess peaked at .982 for .70 on the nine-point grid. Median optimal cutoff .70037. Yet only 26.2% ended within $10^{-5}$ max norm of an optimal centered sign at .70. On the triangle at .61 all final signs were optimal, none centered. On the four-cycle at .59 all 100 were centered and optimal. At .99 all had optimal signs but none met the centered tolerance. No asymptotic occupancy claim.

**Locked controls.** Audit 1 uses an SK matrix with diagonal 1.6674. Theory §7 gives the missing proof of a diagonal optimum through 1.5 on that matrix. The val1 matrix changes sign, seed, scale and ridge. Its diagonal is .8431. At 1.5 the diagonal optimum is 23.9393, a permutation scores 24, and the computed bracket is [25.5682,26.0544] rounded. The separate m=20 nonlinear sweep changes both off-axis and mixed terms. At 1.5 all ten final operators beat their diagonal comparators. Mean diagonal optimum 33.302 vs feasible 33.908 and upper 34.969. Diagonal mass fell to .751. At zero, two of ten endpoint operators had negative eigenvalues. Treat those as isometry comparisons.

## Recovery and intervention

Reimplemented $\|W_2W_1-M_*\|_F^2/2$, 16×16 factors, rank eight, iid Gaussian initialization SD .08 and target values $k^{-p}$. Layer maps are identity, matrix symmetries or exponentials of isotropic skew generators with seed offset 500. GD LR .45, unscaled exact polar and bias-corrected left Shampoo LR .025 with inside-root ridge $10^{-8}$ for the memory arms. No momentum. Recovery is the first of ten consecutive states with every fixed target projection $a_k^\top W_2W_1b_k/\sigma_k^*\ge .90$ for modes 5–8. This tolerates overshoot. A miss scores the horizon. Unlike v2, the last eligible window counts. Seeds 0–7 reproduce 63.875 GD, 19.125→163.125 polar and 31.125 mixed Shampoo .70. Maximum physical product mismatch over 100 updates was $7.22\times10^{-16}$ for rotated GD and $3.23\times10^{-8}$ for symmetry-transformed polar.

**Fresh seeds 100–119, horizon 350, p=1.2.** All below recovered. Intervals use 10,000 paired percentile resamples over seeds, RNG 836, averaging phases inside seeds. The study was exploratory with disjoint pilot seeds 90–92. No prospective registration or multiplicity correction.

| Angle | GD | Polar | Shampoo .70 | Shampoo .99 | Switch after 8 |
|---|---:|---:|---:|---:|---:|
| 0 | 67.15 | 23.10 | 20.40 | 24.60 | 19.30 |
| .35 | 67.15 | 40.95 | 31.65 | 45.70 | 32.05 |
| .75 | 67.15 | 71.65 | 32.05 | 49.55 | 33.10 |
| 1.57 | 67.15 | 127.80 | 33.20 | 56.30 | 36.75 |

Mean paired log orientation contrast relative to GD was 1.628 [1.388,1.869]. Mixed polar minus .70 was 94.6 steps [69.2,122.1]. At p=1 this was 22.0 [12.85,32.5]. At p=1.2 the mixed polar score bracket at step 8 was [.297,.340] vs [.147,.288] unmixed. At step 40 mixed capture was [.926,.992]. Poor early capture relative to the original basis does not explain the delay. First 10%-loss time improved for polar under mixing, 26.6→13.1, while GD took 7.75. Mixed final losses averaged .0043 polar and .0037 Shampoo .70. CPU timings include transformations and exclude probes, about 194 and 163 microseconds per step under concurrent work. Treat these timings as descriptive.

**Assignment at update 8.** Common polar prefix. Branch from the midpoint of states 7 and 8 with both phases and total perturbation norm .08. Select maximum and minimum endpoints of 100 isometry searches with 70 shifted iterations on the same midpoint Hessian. The shift affects search only. No assumption that endpoints are distinct local maxima. Include random isometry, unperturbed midpoint and actual continuation. Inherit shadow EMAs of the prefix or reset clock and memory. At zero memory these coincide. Keep all seeds. Phase-averaged mixed initial losses were .2863 and .2859, scores 27.83 and 24.41. Mean absolute assigned overlap for 16 steps was .139 high, .083 low, .040 sham for polar. Horizon 120.

| Mixed branch | Low minus high recovery steps | 95% paired interval |
|---|---:|---:|
| Polar | −1.25 | [−7.65, 4.88] |
| .70 inherited | −.025 | [−.225, .175] |
| .70 reset | .225 | [−.150, .626] |
| .99 inherited | 0 | [−.125, .150] |
| .99 reset | −.20 | [−.650, .275] |

Only 45% of low and 47.5% of high assignments recovered for mixed polar. Other rows had complete recovery. Unmixed polar low minus high was −1.30 [−3.75,.275]. No sustained locking contrast.

In a nonlinear locked model we used random perturbations of the ridged four-cycle, a .0125 sum of fourth powers on the diagonal, .30 off-axis curvature, and $U(y)=y^2/2-y$ with rank-one coupling along either cut. Slow GD step .002, fast step 2, both phases, 20 instances. Under polar, coupling to high produced mean $y_{64}=-.1203$ on high and $+.1203$ on low. Reversing the coupling reversed the signs. With .70 inherited, coupling to high gave −.1210 and −.0432. This designed example shares midpoint zero but branch costs differ (14.09 vs 10.05). No endpoint loss or gradient overlap matching. It establishes a drift mechanism only.

**Diagnostic.** At initialization average $\|G_\ell\|_*/(4\|G_\ell\|_F)$ over layers. A pilot-informed .73 threshold selected .70 memory above threshold and polar otherwise. Across four orientations at p=1.2 the policy averaged 32.33 steps vs 41.55 cyclically permuted assignments, 65.88 fixed polar and 29.33 fixed .70. The policy was 3.00 [1.31,4.86] steps worse than fixed .70. At p=1 it tied the sham at 26.64 vs 25.83 fixed .70. With equal three-rate grids (.0125,.025,.0375) selected on the p=1.2 pilot mean, fixed polar .0125 took 63.29 and fixed .70 at .0375 took 24.29. The latter did sacrifice endpoint loss. No diagnostic win.


## Neural twin and certification

**Material changes to v2.** Audit 3 used 60 starts while reporting 100, computed model derivatives in float32 before upcasting, discarded individual feasibility diagnostics and used a raw path comparator against refined cold starts. Audit 2 used terminal PI scores on an indefinite Hessian and sampled after many baseline recoveries. Audit 1 tested a dimension-normalized scaled rule, unlike the source. Results from those runs are historical observations.

**New design.** On CPU use double precision throughout, 8 seeds (0–7), 1,000 standardized MNIST images downsampled to 8×8, centered one-hot targets and half mean squared error. Train both unscaled sign and full reduced-SVD polar from shared initialization for 160 full-batch steps at .008 (.004 for deep). No momentum, bias or damping. No masking in the reduced SVD, so a rank-deficient input can acquire a completion. Flatten convolutions by output channel. Impose the constraint on the shorter side, transposing tall blocks for the dual. Compare $G=J^\top J/(NC)$, Haar $Q^\top GQ$, $(H+G)/2$ and $H$. Use $Q^\top g$ as the rotated frozen probe. Cases include permuted targets, covariance-matched Gaussian inputs with reused labels, depth-six gain 2.6, and shared convolution. A second pass crosses both probes on the same checkpoint and adds a common linear teacher plus shared additive noise on real and Gaussian inputs. The SK control has d=444. A 32-step local quadratic continuation retains the original linear term. Its update reversal sequence and the real one are saved separately.

**Numerical certificates.** For each operator keep the best feasible initial, warm and independent cold scores. Use 100 starts and 50 oracle iterations, then 30 refinement iterations of greedy sign flips or shifted polar iteration with shift $\max(0,-\lambda_{\min}(H))$. Each cold curve is the mean of nonoverlapping best-of-k groups, $k=1,5,20,100$. The last is one maximum. Search shifts never affect reported scores or training. The early assignment search in factor.py serves only to propose directions.

For the upper bound iterate a rank-14 covariance factor $Y$ by normalized power ascent. Given $F=HY$, form diagonal multipliers from row products for signs. For a short matrix side, concatenate factor columns horizontally within each layer and take $\mathrm{sym}(F_iY_i^\top)$. Restore the lifted operator $P$. Add $\max(0,-\lambda_{\min}(P-H))+10^{-9}(\|P-H\|_F+\|H\|_F)$ to every multiplier eigenvalue. Recheck the slack by **dense eigensolve and Cholesky**, then add a further Cholesky residual allowance as specified in bounds.py. Each repair costs its scalar times the total short dimensions. All 1,286 stored certificates passed positive slack and $L\le U$, minimum recorded slack $9.33\times10^{-10}$ or greater. The factor iterate need not solve the SDP. This is a floating-point feasibility check with conservative padding, separate from the exact rational proofs. The script reconstructs matrices deterministically from seeds. It does not store dense witnesses.

Bracket each raw, refined and cold-median score separately by sorting $q/U,q/L$. For baseline subtraction use the same procedure only with a positive separated denominator. For indefinite operators the target is restricted to signs or isometries. The relaxation may exceed the best feasible score even at exact dual optimality. Solver width, correlation, and dynamical locking are distinct.

| Training path | Raw G | Raw H | Warm H | Cold G median | Cold rotated G median |
|---|---|---|---|---|---|
| Tanh sign | .853–.943 | .847–.936 | .875–.968 | .820–.908 | .878–.986 |
| Tanh polar | .425–.678 | .416–.658 | .624–.989 | .615–.983 | .919–1 |
| Deep sign | .760–.812 | .728–.776 | .921–.983 | .879–.938 | .933–.999 |
| Deep polar | .472–.573 | .397–.480 | .804–.992 | .780–.969 | .943–.999 |
| Conv sign | .753–.783 | .744–.775 | .769–.800 | .866–.900 | .936–.996 |
| Conv polar | .197–.487 | .191–.465 | .409–1 | .404–.999 | .938–1 |

These are means of endpoint brackets, not confidence intervals. At the **same sign-trained convolutional checkpoint**, the alternative polar probe scores .370–.696 on H, below the sign bracket. At the polar checkpoint the alternative sign probe scores .207–.215. Which optimizer trained the network matters. The mean subsequent cosine against the negative preceding step was −.675 on the polar CNN and .820 for sign. Calling every raw gap a period-two trap is unsupported. The sign CNN cold comparison survives solver uncertainty on average. Many other intervals overlap. Haar mixing changes many eigenvector properties at once. Localization alone is unproven. No universal polar protection emerged.

The fixed-weight permutation test returned zero Gram difference. Maximum absolute directional finite-difference discrepancies were $6.23\times10^{-8}$ for H and $2.01\times10^{-9}$ for G, maximum rotated eigenvalue difference $7.14\times10^{-14}$. With common teacher, polar raw G intervals .569–.731 real and .600–.815 Gaussian overlap. See tables.txt for remaining controls.

**Factorial and selection.** Width 4, eight linear maps, tanh and no biases. Cross nonaffine LayerNorm, residual mixing divided by $\sqrt2$, and gain 1 vs 2.8. Cell ID equals 4×LN + 2×residual + high gain. Raw LR .08 GD and .01 polar. Matched runs fix initial hidden output RMS .7 per layer by frozen multipliers and global first update/weight .008 by a fixed per-run LR. 128 train and 128 validation images, 80 steps. Actual initialization seeds 400–407 select the best two by mean validation alone on MNIST. Seeds 408–415 test MNIST and Fashion-MNIST. No divergence in 768 trajectories. Both raw screens selected {0,2}. Matched GD selected {0,5}, polar {2,0}. On fresh polar-trained MNIST the selected-minus-pool difference in cold polar median divided by L was .0016 [−.0084,.0102], on Fashion .0086 [.0004,.0176]. Absolute certification intervals overlap. All candidates share the same small open pool, and selection uses only eight development seeds. No optimizer-specific or historical selection conclusion.

## Sprint and scale

- **Rank and NS-5.** Prior low-rank scores use rank-specific heuristic denominators. The top-k partial isometry maximizes a linear form under spectral norm ≤1 and nuclear norm ≤k, with support function the Ky Fan k-norm. This differs from an oracle constrained by the Ky Fan norm itself. The NS version uses five polynomial iterations with coefficients 3.4445, −4.7750, 2.0315 on a Frobenius-normalized matrix. Do not identify it with an exact polar map. Separate all momentum settings.
- **Architecture.** The sprint's depth-eight comparison uses short multistart HVP searches and projected probes. A LayerNorm association cannot isolate residual curvature or prove a causal explanation. See the new factorial.
- **Clipping.** Historical matched-loss issues are in the ledger. In icml_exp3, SVD uses float32 and CIFAR tuning selects by best test accuracy. The advertised 70.45/69.35/69.87 are peaks for full SVD, NS-5 and SpecClip. Final means are 68.93/64.07/68.07. Reserve these as exploratory. A fresh validation split would be required for a clean performance claim.
- **Flow.** icml_exp4 advances memory before saving the checkpoint and then recomputes a step from the same weights. This double-counts the current gradient in the discrete comparison. Squared cosines onto individually normalized mapped eigenvectors need not sum to true subspace energy. Steps 160–300 do not isolate the cause of step-2048 error. Treat the momentum/minibatch loss of an FFT peak as a limitation. No independent full forecast campaign was run.
- **Scale replay.** The actual script name was icml_exp5_modern_scale_sanity.py. Reproduced its GN/SiLU ResNet-9 on the effective 2,040 CIFAR images (balanced floor division) and 1,000 test images. Added a one-block, width-32, single-head causal Transformer on sequences of modular sums with vocab 16, context 16, 256 train and 256 test sequences. Fixed full batches, 220 steps, seeds 0–2, LR .008/.016/.032, second memory 0 or .70, no first momentum. Use inside-root ridge $10^{-6}$ or eigenvalue floor $\max(10^{-6},.05\lambda_{\max})$ after bias correction. Float32 training, FP64 Gram matrices and eigensolves. The 24-step Lanczos value at update index 180 is a diagnostic, never a global certificate. The original single-seed FFT pattern was not retested across the full grid.
- At .008 with memory zero the mean ResNet frozen ratio estimate fell from 136.94 to 4.17, while last-ten training cross-entropy rose from .0046 to 1.290. At .70 it fell from 10.81 to 3.06 with loss .090→1.271. Even at .032 the floored .70 loss was 1.247. Test accuracy at .008 was .483 standard vs .445 floored for .70. On the Transformer at .032, .70 memory, test cross-entropy rose from .611 to .947 with flooring. These are stress tests without tuning on the test set. Lower frozen ratio alone is a poor success criterion.


- **First-step norm match.** For each seed we set the floored LR to .008 times the ratio of unfloored to floored first-step norms. The mean matched LR was .0455, initial relative update .0123. Training losses remained 1.291 and 1.290 for memory 0 and .70. Frozen estimates were 5.41 and 3.22. Test accuracy was .458 and .428. At zero memory the floored variant improved test cross-entropy despite worse train loss, so the direction depends on the endpoint.

## Closest results checked

- [Islamov et al., Eq. 14 and appendix](https://arxiv.org/pdf/2603.05002) already discuss the Ising optimization and the difficulty of estimating generalized sharpness. Give credit before introducing the locked reduction.
- [Cohen et al., ICLR 2025, Prop. 2 and Eq. 11](https://proceedings.iclr.cc/paper_files/paper/2025/file/62bf42cc047db5b290e7d5737c1f6a8d-Paper-Conference.pdf#page=10) and the [authors' derivation](https://centralflows.github.io/part3/) already connect the stationary diagonal program to Max-Cut. Claim only the matrix extension and its connection to the **discrete** stability set after independent review.
- [Zaika and Shumaylov](https://arxiv.org/pdf/2610.15223) study multiple edges for homogeneous non-Euclidean descent. The result here varies memory at one fixed centered branch of an augmented system. [Loh et al., §5.2 and SM9.5](https://arxiv.org/pdf/2610.30078) establish admissible corners and their large-step continuation with epsilon outside the root. Strict admissibility and existence have precedent. This note studies zero damping or explicitly inside-root damping. No priority claim for the scalar formula.
- [Cović et al.](https://arxiv.org/pdf/2610.24305) and [Chen et al.](https://arxiv.org/pdf/2609.34915) motivate distinguishing a frozen metric, generalized sharpness, balance and temporal alignment. [Regis and Chewi](https://arxiv.org/pdf/2611.08358) develop the edge-coupling and averaging perspective for GD. Our stationary calculation does not establish a limiting flow theorem.
- [Shampoo under nonstationary stochastic optimization](https://arxiv.org/pdf/2610.16923) analyzes ridge, drift and noise. A relative eigenvalue floor in deterministic left Shampoo is a different intervention. This is a conceptual connection only.
- The prior [team threshold note](https://github.com/thanushpatlolla/optimizer-geometry-eos/blob/70c48591c094df788bc6dfca62fc32b3a34e1c32/docs/shampoo-regime-boundaries.md) already gives the rotor parametrization, missing-column edge and numerical active instability. Retain its attribution. The new polynomial proof covers the undamped active mode. This was a focused overlap check, not an exhaustive priority search.

## Manifest and unresolved checks

The new files live under experiments/icml_audit_v3 on research/icml-audit-v3, parent b0ee462. Remote experiment directory /root/18s/runs/icml_audit_v3. H100 80GB HBM3, driver 595.112.07. Runpod Python 3.12.3, torch 2.8.0+cu128, torchvision 0.23.0+cu128, NumPy 2.5.2 and SciPy 1.18.1. CPU workers used one numerical thread apiece. Local proof environment Python 3.12.13, SymPy 1.14.0, NumPy 2.5.5, SciPy 1.18.1 and matplotlib 3.11.2. TF32 disabled for new torch jobs. No checkpoints. Code hashes for historical inputs and raw individual measurements are in the archive. The new experiments use independent scripts or adapted prior model definitions. Preserved original files were checksum-checked.

**Still open.** A full independent historical replication of every plot was not possible from the identified archives. The 317/345 scaled data, full matching of training histories and forecast cohorts, a corrected multi-seed 2,048-step SiLU replay with truncation and phase-aware baselines, original deployment timing, and a complete stochastic/momentum replication remain outside the evidence. The selection experiment is small and does not include an exhaustive equally-performing pool. No claim is made of validation at language-model pretraining scale, of a lock causing the recovery gap, or of ICML acceptance. The recommended theorem does not depend on those experiments.
