# Exact memory thresholds between Shampoo's central-flow and Muon-like regimes

![Phase map, hysteresis at r = 2, and the three-column cascade](regime-boundaries-paper.png)

On the quadratic ½‖W₁‖² + (r/2)‖W₂‖², one-sided Shampoo keeps the central-flow state for β > β_rot(r) = (r+2)/(r(2r+1)) and the zero-memory alternating cycle for β < β_c(r) = r/(2r²−3r+2). Because β_rot < β_c for every r > 1, the state in between depends on history. On 3 × 3 matrices the same transition becomes a cascade in which columns drop out one at a time.

This figure is Figure 6 of the [paper](../../../paper/main.pdf). The derivation, the symbolic check, the numerical tests and the simulations behind it are in the [regime-boundary note](https://github.com/thanushpatlolla/optimizer-geometry-eos/blob/70c48591c094df788bc6dfca62fc32b3a34e1c32/docs/shampoo-regime-boundaries.md). [`paper_figure.py`](paper_figure.py) redraws this paper-width version from that note's saved CSV files without rerunning anything: `python paper_figure.py /path/to/optimizer-geometry-eos`.
