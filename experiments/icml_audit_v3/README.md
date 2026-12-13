# ICML audit v3

The main result is in Theory.md §§2–5. The audit report is Audit.md and the manuscript decisions and eight-page recommendation are in Ledger.md. Original project revision b0ee462496d2998af56daafd2ab45885e5fcd266. Analysis only. Keep the manuscript frozen pending author approval. No manuscript source, bibliography, figure or PDF is needed for the theory.

### Reproduce

Use Python 3.12. The numerical scripts used NumPy 2.5.2 on Runpod, 2.5.5 locally and SciPy 1.18.1. The proofs use SymPy and figures use matplotlib. Full Runpod reproduction also needs torch 2.8.0+cu128, torchvision 0.23.0+cu128, cached datasets under the project data directory and the original project src modules. The standalone archive includes the full experiment directory. Place it two levels below the 18s checkout root for the project-dependent checks. Work in a fresh copy with an empty results directory for new training. File-level resume logic skips some existing files.

Run from this experiment directory. The first four scripts and plots require no GPU. The algebra checks take seconds. The remaining CPU experiments take minutes in parallel. Scale runs take longer on an H100.

```sh
export PYTHONPATH="$(cd ../.. && pwd)"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p results
python verify.py
python many.py
python rotor.py
python occupancy.py
python source_checks.py
python spin.py
python unlock.py
python factor.py
python twin.py
python paired.py
python arch.py
python scale.py
python normmatch.py
python summarize.py > tables.txt
python extra.py >> tables.txt
python figures.py
```

- verify.py checks the original joint update by full finite differences, the symmetric pencil by root matching, the exact Hurwitz intervals, two perturbation magnitudes and transposition-related pair thresholds. reentry.py defines the rational matrix. many.py proves the parameter box and verifies 55 exact block signs. rotor.py proves the active rotor crossing. Exact polynomial algebra is kept separate from FP64 numerical checks.
- spin, occupancy and unlock reproduce sign, synchronization, slow-coordinate and locked-model tests. source_checks imports the parent optimizer. factor provides the physical and mixed trajectories and intervention arms. twin and paired run complementary probes. arch selects the top two on validation loss using development seeds. scale and normmatch are stress probes.
- results/f* store every seed × angle × exponent. Grid order for new seeds is GD, three polar rates, three .70 rates, .99, switch. In each file inspect the explicit b and lr fields. An arm's phase is nested in its seed. For b=0 the inherited arm duplicates reset. No network weights are stored.
- results/twin* list sign then polar trajectories. Cases 0–5 are true, permuted, Gaussian, deep, convolutional, and shifted SK. cross* stores the other geometry at the same weights, adding 5–6 for the common teacher. a* stores architecture runs. after and before are cold-start block-max means at budgets 1/5/20/100 after and before final refinement. path, local and frozen are score brackets. rot is an instantaneous pullback probe. Do not interpret it as a rotated optimizer trajectory.
- results/scale* and match* give individual learning-rate and seed records. Last means last ten pre-update training losses. The fixed LR arms use the same seeds at each rate. This is a controlled stress test with no held-out model selection.
- tables.txt contains seed summaries. For scale rows each subarray gives training loss, test loss, accuracy, initial relative update and, when available, the iteration-180 Ritz estimate. Recompute or inspect the records for exact values.
- Source hashes in provenance.json refer to the earlier scripts and data used for auditing. Only new experiment results are included. Earlier server-side scripts are not dependencies. Local code is formatted after execution. No scheduled jobs or further spending are implied.

### Future research

Ask another mathematician to check the signs in the two Cayley transforms and the contraction certificate. Prioritize a construction with natural data or architectural structure that produces separated components. Record complete paths from real checkpoints before testing a predictive switch. Locate the missing scaled SignGD archive and distinguish the submitted PDF from the Overleaf source before considering edits.
