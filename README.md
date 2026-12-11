# 18s: Edge of Stability & Preconditioner Geometry Beyond SGD/Adam

Full-batch deterministic experimental framework investigating **Edge of Stability (EoS)**, preconditioning geometry, oscillation structure, Central Flow ODEs, and implicit bias for Euclidean and non-Euclidean / matrix-preconditioned optimizers (`GD`, `SignGD`, `RMSProp`, `Muon` with exact SVD, `Shampoo-1S`, `Shampoo-2S`, `SOAP`, `Hyperball`).

---

## Read the Full Research Report (`reports/index.html`)

The complete Distill-style narrative report — with **all 34 high-DPI figures base64-embedded** into a single self-contained HTML file — lives at:

- **Conference Paper Draft (PDF & LaTeX):** [`paper/main.pdf`](paper/main.pdf) ([Direct Download](https://github.com/thanushpatlolla/18s/raw/refs/heads/main/paper/main.pdf)) · [`paper/main.tex`](paper/main.tex) · [`paper/refs.bib`](paper/refs.bib)
- **Primary Report:** [`reports/index.html`](reports/index.html) (also linked via root [`index.html`](index.html))
- **Presentation Slides (14-Slide Deck):** [`slides/deck.pdf`](slides/deck.pdf) (compiled 16:9 PDF, ready to open/present anywhere) · [`slides/index.html`](slides/index.html) (editable interactive source with presenter notes `N`, overview grid `G`, and click-to-zoom) · [`slides/narrative.md`](slides/narrative.md) (slide-by-slide story & editing guide for teammates). **Slides 11 & 12 are clearly marked (`WILLIAM'S EDITABLE SECTION`)** for William or his AI agent to edit directly.
- [When does one-sided Shampoo diverge from its central-flow forecast on a quadratic?](reports/shampoo-training/quadratic-flow-cutoff/) Derivation, learning curves, code, and every measured midpoint error.
- [Why a good first-step prediction failed to warn us about later Shampoo errors](reports/shampoo-training/checkpoint-misses/). Two MNIST experiments, including every forecast, the false alarms, and a test that gives the predictor the exact first error.
- [Can a checkpoint predict how far the central flow will miss on the MNIST quartic?](reports/shampoo-training/mnist-quartic-review.md) Review of the two-layer linear MNIST study and its checkpoint-only follow-up, with the link to the exact memory thresholds.
- **Final Shampoo forecast report:** [Read the short report](reports/shampoo-training/README.md) · [Download the short HTML report](https://github.com/thanushpatlolla/18s/raw/refs/heads/main/reports/shampoo-training/final-report.html).
- **Shampoo Training Companion Study (William's PR #1):** [Earlier results and files](https://github.com/thanushpatlolla/18s/blob/8456e7f3abb4de5673edea8e46796cecc11f6c0e/reports/shampoo-training/README.md)

### Quick Ways to Open the Report (for Friends & Agents)

```bash
git clone git@github.com:thanushpatlolla/18s.git
cd 18s

# Option 1: Open directly (works offline!)
open paper/main.pdf              # Conference-style LaTeX paper PDF (macOS)
open slides/deck.pdf             # Compiled 16:9 PDF presentation (macOS)
open slides/index.html           # Interactive slides with speaker notes (macOS)
open reports/index.html          # Full 34-figure Distill report (macOS)

# Option 2: Serve locally (keeps all relative links active)
python3 -m http.server 8000
# Then open http://localhost:8000/slides/index.html or http://localhost:8000/reports/index.html
```

> **Note for AI Agents:** The full report is already built and committed on `main` (and `report/morning-briefing`) at `reports/index.html`. Structured machine-readable metrics for every experiment are in `reports/*_summary.json`, and individual PNG figures are in `reports/figures/<track>/`.

---

## Experiment Branches & Data Map

All code, configs, unit tests, lightweight summary JSONs, and figures are organized into one clean branch per research track (and consolidated into `reports/` on `main` and `report/morning-briefing`):

| Track / Branch | Topic | Summary JSON | Figures Directory |
|---|---|---|---|
| `exp/maxcut-paradox` | Tier 1: Exact Quadratics (Spiked, Spin-Glass, Matrix) & SDP Brackets | `reports/branch1_summary.json` | `reports/figures/branch1/` |
| `exp/river-valley-bias` | Tier 2: 2D/3D River Valleys, 16×16 Deep Linear MF & Hyperball | `reports/branch2_summary.json` | `reports/figures/branch2/` |
| `exp/shampoo-beta2-sweep` | The $\beta_2 \to 0$ Bridge & Coupled Shampoo-1S Central Flow ODE | `reports/branch3_summary.json` | `reports/figures/branch3/` |
| `exp/real-landscapes` | Tier 3: Real Neural Nets (CIFAR-10, ICL Transformer, Mod-67) | `reports/branch4_summary.json` | `reports/figures/branch4/` |
| `exp/mnist-eigenmodes-and-pspin` | Track 1: 60k MNIST Eigenmodes, Global Flatness & Nonlinear 3-Spin Glass | `reports/ext1_summary.json` | `reports/figures/ext1/` |
| `exp/cf-to-maxcut-handoff` | Track 2: Central Flow ↔ Power-Iteration Handoff & SOAP Refresh Sweep | `reports/ext2_summary.json` | `reports/figures/ext2/` |
| `exp/codesign-feasibility` | Track 3: Frustration Dial, Architecture & Data-Structure Ablations | `reports/ext3_summary.json` | `reports/figures/ext3/` |
| `exp/grokking-and-clean-ch4` | Track 4: Controlled 6×4×3 Zero-WD Grokking & Clean MSE vs. CE Ch. 4 | `reports/ext4_summary.json` | `reports/figures/ext4/` |
| `exp/spectral-maxcut-spinglass` | Track 5: Exact Spectral-Space Max-Cut & Non-Abelian $O(4)^{10}$ Spin Glass | `reports/ext5_summary.json` | `reports/figures/ext5/` |
| `exp/intermediate-memory-regime` | Follow-Up 1: Intermediate $\beta_2$ FFT/Lags, Coupled $3\times 3$ KKT & Universal Collapse | `reports/fu1_summary.json` | `reports/figures/fu1/` |
| `exp/arch-interaction-and-frustration-boundary` | Follow-Up 2: 6-LR×3-Seed DiD Interactions, Depth 2/6/10 & Frustration Boundary | `reports/fu2_summary.json` | `reports/figures/fu2/` |
| `report/morning-briefing` | Unified narrative report branch (synced with `main`) | `reports/index.html` | `reports/figures/` |

---

## Repository Structure

- `slides/deck.pdf`, `slides/index.html` & `slides/narrative.md`: Compiled 14-slide 16:9 PDF deck, lightweight agent-editable HTML/CSS source (Slides 11 & 12 marked for William), and slide-by-slide teammate story guide.
- `index.html` & `reports/index.html`: Self-contained Distill-style HTML research report (34 embedded figures).
- `reports/shampoo-training/`: William's ground-truth held-out checkpoint forecast study and CSV/PDF data.
- `src/`: Core optimizers (exact SVD for Muon, float64 matrix roots), Tier 1–3 & extension models, exact Hessian & float64 Lanczos HVP, tri-alignment & worst-case sharpness solvers, coupled $3\times 3$ KKT Central Flow ODE solver, diagnostics, plotting, and HTML math formatter.
- `tests/`: Unit tests (`pytest -q`, 27 passing tests) verifying `Shampoo(beta2=0) == Muon`, `RMSProp(beta2=0) == SignGD`, operator symmetry, exact vs. HVP/Lanczos Hessians, Fréchet derivatives, tri-alignment, and the coupled KKT solver.
- `scripts/`: Reproducible experiment drivers (`run_*.py`) and report builder (`scripts/build_narrative_report.py`).
