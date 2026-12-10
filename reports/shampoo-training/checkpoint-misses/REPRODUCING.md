# Reproducing the Shampoo checkpoint experiments

Run these commands from the folder containing the report. The score check needs only Python. The simulations use Python 3.12, NumPy, and SciPy. Matplotlib is used for plotting and PyTorch for the independent nonlinear gradient and Hessian checks. All calculations use local CPU float64 apart from the original archived training checkpoints, whose original weight arrays were float32.

~~~sh
python3 verify_scores.py
~~~

## Quartic experiment

The six published NPZ checkpoints contain the previous and current weights, the two incoming row memories, and damping. They were taken after 96 steps at β = .9 and rate .03. Each of the 60,000 training images was average-pooled to 7 × 7 and centered by training means. For this two-layer linear network, the full squared-loss gradient is determined by the input covariance and input–label cross products in [statistics.npz](quartic/statistics.npz). The replay starts at the original checkpoint without downloading MNIST.

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 quartic/sweep.py --seeds 901 --scales 1 --betas .9 --rates .012 --workers 1
python3 quartic/sweep.py --workers 4
python3 quartic/diagnose.py
~~~

The first command after the thread settings runs the illustrated case. The full sweep skips completed cases and regenerates 882 setting records (399 eligible trajectories). The original numerical integration used eight substeps per update and tracked all curvature modes within its spectral window. For a one-seed refinement, use `python3 quartic/sweep.py --fine`. The previous comparison of first crossing time changed by at most one update in the 12 eligible refinement cases. [Numerical checks](data/quartic-integration-check.csv)

The diagnosis writes the per-update file and endpoint direction check to `quartic/recomputed/`. The matching published tables are under `data/`. The horizon is 64. In the crossing-time tables, 65 means there was no crossing in that interval. Percentages in these tables divide Euclidean weight distance by the starting midpoint norm and multiply by 100. The reported drift cosine compares $d_{64}-d_1$ with $63v$. To regenerate its scatterplot from the published scores, run `python3 plot_drift.py`.

The [earlier baseline table](data/quartic-performance.csv) also includes comparisons from four independent reference seeds. The rows named `paired,prior` give the median error from eligible reference seeds at the same settings. The checkpoint replay above covers the six held-out seeds used for the first-error intervention. The per-update export includes the measured, original, and corrected errors on those same physical continuations.

## Nonlinear experiment

Set `MNIST_DIR` to the directory containing the standard four gzip IDX files, named `train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, and `t10k-labels-idx1-ubyte.gz`. The network takes full-resolution pixels divided by 255. It has 16 tanh units, a 10-class linear head, and biases. Its loss is mean cross-entropy plus 0.001 times the sum of squared weights.

- [Fresh fixed-setting training](nonlinear/unchanged.py) reproduces three seeds (4903, 4919 and 4931), three β values, two rates and two checkpoint ages from initialization.
- The [archived inputs](nonlinear/inputs/) contain the required weight pairs, incoming memory, and stored next training weight for six prior initializations. Seeds 3079, 3083 and 3089 used β = .9 at checkpoints 64 and 192. Seeds 3109, 3119 and 3121 used β = .99 at checkpoints 192 and 1590. The stored next weight is read for a replay check only. Historical β, age and seed varied together; those groups do not isolate an effect of the historical β.
- The [integration and forecast code](nonlinear/study.py) starts the flow at the weight midpoint using the incoming memory. Near a boundary it solves for oscillation covariance using the tracked sharp directions. Discrete updates use the usual exponential moving average. The flow uses memory relaxation rate $1-\beta$. All unmodified archived native starts exceeded the starting constraint. Their records remain in the published conditions table. Intervention rates are 45% and 92% of each checkpoint's computed starting limit. A second control lets each low-rate branch run for 12 updates before forecasting one more update at unchanged settings.

~~~sh
export MNIST_DIR=/path/to/mnist
python3 nonlinear/study.py --workers 3
python3 nonlinear/unchanged.py
python3 nonlinear/assess.py
python3 nonlinear/verify.py
~~~

These commands regenerate the per-case output under `nonlinear/`; the published score tables are in `data/`. The verification compares the full-data nonlinear gradient and Hessian-vector product against PyTorch autograd, checks acceleration by finite differences, replays the archived next updates, and checks all 132 starting conditions. In the published runs, replay error was at most 0.0013% of archived discrete update length. Absolute errors in `predictions.csv` use Euclidean weight units. Columns ending in `_pp` express distances as percentage points of starting weight norm. The table’s `relative_magnitude_error` is a fraction of the actual miss. Multiply by 100 to obtain the percentages in the report.
