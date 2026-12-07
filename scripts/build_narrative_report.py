#!/usr/bin/env python3
"""Generate a Distill-style narrative technical report at reports/index.html.

Weaves all 18 high-DPI figures (base64-embedded) directly into a cohesive 5-chapter
scientific story with clean offline HTML math typography, wide figure breakouts,
key pull-quotes, and collapsible appendices for full experimental tables and anomalies.
"""

from __future__ import annotations

import base64
import csv
import datetime
import json
import os
import sys
from statistics import mean
from typing import Any, Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from jinja2 import Template
from src.report import format_math_html


def b64_img(rel_path: str) -> str:
    full = os.path.join(REPO_ROOT, rel_path)
    with open(full, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def fmt_table(tbl: Dict[str, Any]) -> Dict[str, Any]:
    def _clean(s: str) -> str:
        out = format_math_html(str(s))
        out = out.replace("O(4)^10", "<i>O</i>(4)<sup>10</sup>").replace("S_worst", "<i>S</i><sub>worst</sub>")
        return out
    return {
        "title": _clean(tbl["title"]),
        "columns": [_clean(c) for c in tbl["columns"]],
        "rows": [[_clean(cell) for cell in row] for row in tbl["rows"]],
    }


NARRATIVE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Beyond SGD and Adam: How Non-Euclidean Optimizers Ride the Edge of Stability</title>
<style>
  :root {
    --bg: #ffffff;
    --surface: #f8fafc;
    --ink: #0f172a;
    --body: #1e293b;
    --muted: #64748b;
    --border: #e2e8f0;
    --accent: #1d4ed8;
    --accent-soft: #eff6ff;
    --warm-bg: #fffbeb;
    --warm-border: #f59e0b;
    --green-bg: #f0fdf4;
    --green-border: #16a34a;
    --serif: Georgia, "Iowan Old Style", "Palatino Linotype", Palatino, serif;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--body);
    font-family: var(--serif);
    font-size: 18px;
    line-height: 1.78;
    -webkit-font-smoothing: antialiased;
  }

  /* Top subtle navigation bar */
  .topbar {
    position: sticky;
    top: 0;
    z-index: 100;
    background: rgba(255, 255, 255, 0.94);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    font-family: var(--sans);
  }
  .topbar-inner {
    max-width: 1080px;
    margin: 0 auto;
    padding: 10px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }
  .topbar-brand {
    font-weight: 700;
    font-size: 0.88rem;
    color: var(--ink);
    letter-spacing: -0.01em;
  }
  .topbar nav { display: flex; gap: 16px; flex-wrap: wrap; }
  .topbar nav a {
    font-size: 0.82rem;
    color: var(--muted);
    text-decoration: none;
    font-weight: 500;
  }
  .topbar nav a:hover { color: var(--accent); }

  /* Article Hero */
  .hero {
    background: linear-gradient(180deg, #f8fafc 0%, #ffffff 100%);
    border-bottom: 1px solid var(--border);
    padding: 64px 24px 48px;
  }
  .hero-inner {
    max-width: 760px;
    margin: 0 auto;
  }
  .kicker {
    font-family: var(--sans);
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--accent);
    margin-bottom: 12px;
  }
  .hero h1 {
    font-family: var(--sans);
    font-size: 2.55rem;
    line-height: 1.16;
    letter-spacing: -0.03em;
    color: var(--ink);
    margin: 0 0 18px;
    font-weight: 800;
  }
  .hero .deck {
    font-family: var(--serif);
    font-size: 1.22rem;
    line-height: 1.6;
    color: #475569;
    margin: 0 0 26px;
  }
  .byline {
    font-family: var(--sans);
    font-size: 0.84rem;
    color: var(--muted);
    display: flex;
    flex-wrap: wrap;
    gap: 20px;
    padding-top: 18px;
    border-top: 1px solid var(--border);
  }
  .byline strong { color: var(--ink); }

  /* Prose Column & Wide Figure Breakouts */
  article {
    padding: 36px 24px 96px;
  }
  .prose {
    max-width: 740px;
    margin: 0 auto;
  }
  .wide {
    max-width: 1080px;
    margin: 34px auto;
  }

  /* Headings */
  h2 {
    font-family: var(--sans);
    font-size: 1.72rem;
    line-height: 1.25;
    letter-spacing: -0.02em;
    color: var(--ink);
    margin: 60px 0 18px;
    padding-top: 12px;
    scroll-margin-top: 72px;
  }
  .chap-num {
    display: block;
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--accent);
    margin-bottom: 4px;
  }
  h3 {
    font-family: var(--sans);
    font-size: 1.18rem;
    color: var(--ink);
    margin: 34px 0 10px;
    letter-spacing: -0.01em;
  }
  p { margin: 0 0 20px; }
  strong { color: var(--ink); }

  /* Clean inline math typography */
  .m {
    font-family: var(--serif);
    font-style: italic;
    white-space: nowrap;
  }
  sub, sup { font-size: 0.72em; line-height: 0; position: relative; vertical-align: baseline; }
  sup { top: -0.45em; }
  sub { bottom: -0.25em; }
  code {
    font-family: var(--mono);
    font-size: 0.84em;
    background: #f1f5f9;
    padding: 2px 6px;
    border-radius: 4px;
    color: #0f172a;
  }

  /* Abstract & Key-Finding Callouts */
  .abstract-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 24px 28px;
    margin: 0 auto 32px;
    max-width: 740px;
  }
  .abstract-box .label {
    font-family: var(--sans);
    font-size: 0.75rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    margin-bottom: 10px;
  }
  .abstract-box p { font-size: 1.02rem; line-height: 1.68; margin-bottom: 12px; }
  .abstract-box p:last-child { margin-bottom: 0; }

  .insight {
    background: var(--accent-soft);
    border-left: 4px solid var(--accent);
    padding: 18px 22px;
    border-radius: 0 8px 8px 0;
    margin: 26px 0;
    font-family: var(--sans);
    font-size: 0.96rem;
    line-height: 1.62;
    color: #1e3a8a;
  }
  .insight strong { color: #0f172a; }

  .surprise {
    background: var(--warm-bg);
    border-left: 4px solid var(--warm-border);
    padding: 18px 22px;
    border-radius: 0 8px 8px 0;
    margin: 26px 0;
    font-family: var(--sans);
    font-size: 0.96rem;
    line-height: 1.62;
    color: #78350f;
  }
  .surprise strong { color: #451a03; }

  .takeaway {
    background: var(--green-bg);
    border-left: 4px solid var(--green-border);
    padding: 18px 22px;
    border-radius: 0 8px 8px 0;
    margin: 26px 0;
    font-family: var(--sans);
    font-size: 0.96rem;
    line-height: 1.62;
    color: #14532d;
  }

  /* Compact 4-stat highlight strip */
  .stat-strip {
    max-width: 1080px;
    margin: 30px auto 40px;
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 16px;
    font-family: var(--sans);
  }
  .stat-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px 20px;
  }
  .stat-num {
    font-size: 1.85rem;
    font-weight: 800;
    color: var(--ink);
    letter-spacing: -0.03em;
    line-height: 1.15;
  }
  .stat-label {
    font-size: 0.83rem;
    color: var(--muted);
    margin-top: 6px;
    line-height: 1.42;
  }

  /* Primer box */
  .primer {
    max-width: 1080px;
    margin: 28px auto 38px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 22px 26px;
    font-family: var(--sans);
  }
  .primer h4 {
    margin: 0 0 12px;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
  }
  .primer-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
    gap: 14px;
    font-size: 0.88rem;
    line-height: 1.5;
  }
  .primer-item { background: #ffffff; border: 1px solid var(--border); border-radius: 7px; padding: 11px 14px; }
  .primer-item .term { font-weight: 700; color: var(--ink); margin-bottom: 3px; }
  .palette {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 14px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
    font-size: 0.82rem;
    color: #334155;
  }
  .sw { display: inline-flex; align-items: center; gap: 6px; font-weight: 600; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }

  /* Figures */
  figure {
    margin: 34px auto;
    max-width: 1080px;
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px 18px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
  }
  figure img {
    width: 100%;
    height: auto;
    display: block;
    border-radius: 6px;
  }
  figcaption {
    font-family: var(--sans);
    font-size: 0.88rem;
    line-height: 1.55;
    color: var(--muted);
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid #f1f5f9;
  }
  figcaption strong { color: var(--ink); }

  /* Clean Tables */
  .table-box {
    max-width: 1080px;
    margin: 26px auto;
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow-x: auto;
    font-family: var(--sans);
  }
  table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
  th, td { text-align: left; padding: 10px 13px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { background: #f1f5f9; font-weight: 700; color: var(--ink); white-space: nowrap; }
  tbody tr:nth-child(even) td { background: #fafbfd; }
  tbody tr:hover td { background: #eff6ff; }
  tbody tr:last-child td { border-bottom: none; }

  .badge {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    font-family: var(--sans);
  }
  .b-ok { background: #dcfce7; color: #166534; }
  .b-nu { background: #fef3c7; color: #92400e; }

  /* Collapsible Appendices */
  details.appendix {
    max-width: 1080px;
    margin: 18px auto;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 18px;
    background: var(--surface);
    font-family: var(--sans);
  }
  details.appendix summary {
    cursor: pointer;
    font-weight: 700;
    font-size: 0.94rem;
    color: var(--ink);
  }
  details.appendix .table-box { margin: 14px 0 4px; background: #ffffff; }

  hr.sep {
    border: none;
    border-top: 1px solid var(--border);
    max-width: 740px;
    margin: 48px auto;
  }
  ol.next-steps {
    padding-left: 22px;
    margin: 14px 0 24px;
  }
  ol.next-steps li { margin-bottom: 14px; }
</style>
</head>
<body>

<div class="topbar">
  <div class="topbar-inner">
    <div class="topbar-brand">Edge of Stability Beyond SGD &amp; Adam</div>
    <nav>
      <a href="#intro">Overview</a>
      <a href="#ch1">1. Max-Cut &amp; Spectral</a>
      <a href="#ch2">2. Valleys &amp; MNIST</a>
      <a href="#ch3">3. Central Flow &amp; β<sub>2</sub></a>
      <a href="#ch4">4. Real Nets</a>
      <a href="#ch5">5. Codesign &amp; Depth</a>
      <a href="#ch6">6. Zero-WD Grokking</a>
      <a href="#ch7">7. Synthesis</a>
      <a href="#appendix">Tables</a>
    </nav>
  </div>
</div>

<header class="hero" id="intro">
  <div class="hero-inner">
    <div class="kicker">Overnight Research Report &middot; Full-Batch Deterministic Study</div>
    <h1>Beyond SGD and Adam: How Non-Euclidean Optimizers Ride the Edge of Stability</h1>
    <p class="deck">
      Gradient descent bounces back and forth across a single steep canyon wall when training hits the Edge of Stability.
      Using a ladder from exact quadratics to real Transformers on an H100, we uncover how <strong>SignGD</strong>, <strong>Muon</strong>, <strong>Shampoo</strong>, <strong>SOAP</strong>, and <strong>Hyperball</strong> reshape that geometry — why they run 6–15× faster, when smooth ODE theory breaks down, and why momentum-Muon unexpectedly groks modular arithmetic with zero weight decay.
    </p>
    <div class="byline">
      <span><strong>Date:</strong> {{ generated_at }}</span>
      <span><strong>Regime:</strong> Strictly full-batch deterministic (float64 linear algebra/ODEs, TF32 off, exact SVD for Muon)</span>
      <span><strong>Scope:</strong> 11 research branches &middot; 3 waves (Initial + Extension + Follow-Ups) &middot; {{ "%.1f"|format(total_wall_minutes) }} min total compute</span>
    </div>
  </div>
</header>

<article>

  <div class="abstract-box">
    <div class="label">Executive Summary</div>
    <p>
      In standard gradient descent (GD), full-batch training follows a classic script: curvature grows steadily until the top Hessian eigenvalue reaches 2/η, where weights enter a period-2 oscillation right on the <strong>Edge of Stability (EoS)</strong>. Modern non-Euclidean and matrix-preconditioned optimizers — <strong>SignGD</strong>, <strong>RMSProp</strong>, <strong>Muon</strong> (exact SVD polar factor), <strong>Shampoo</strong>, <strong>SOAP</strong>, and <strong>Hyperball</strong> — reshape that geometry completely.
    </p>
    <p>
      Across eleven experimental branches spanning exact quadratics, changing nonlinear 3-spin and non-Abelian <i>O</i>(4)<sup>10</sup> spin glasses, 60k MNIST &amp; Fashion-MNIST, CIFAR-10, and deep Pre-LN/No-LN Transformers, we trace the complete story: when Muon literally solves NP-hard Max-Cut vs. escapes via continuous rotations; why Central Flow breakdown and Power Iteration are separated by a distinct broadband <em>intermediate coupled-memory regime</em>; which architectural codesign interactions survive unconfounded multi-LR difference-in-differences; and why <strong>Hyperball-Muon</strong> groks modular arithmetic to 100% with zero weight decay.
    </p>
  </div>

  <div class="stat-strip">
    <div class="stat-card">
      <div class="stat-num">0.85 vs. 0.994</div>
      <div class="stat-label"><strong>Spectral Max-Cut Dichotomy:</strong> Pinning singular vectors traps Muon in frustrated basins (ρ<sub>basin</sub> = 0.85–0.88); unpinned <i>O</i>(4)<sup>10</sup> escapes via Burer–Monteiro smooth rotations (0.994).</div>
    </div>
    <div class="stat-card">
      <div class="stat-num">R<sup>2</sup> = 0.921</div>
      <div class="stat-label"><strong>Intermediate β<sub>2</sub> &amp; Universal Collapse:</strong> Period-2 power dips to 29.2% in β<sub>2</sub> ∈ [0.50, 0.88]; breakdown across 36 (ε, η, β<sub>2</sub>) runs collapses against active-subspace ‖<i>A</i>‖<sub>F</sub>/‖<i>V̄</i>+ε<i>I</i>‖<sub>F</sub>.</div>
    </div>
    <div class="stat-card">
      <div class="stat-num">+3.9% DiD</div>
      <div class="stat-label"><strong>Unconfounded Codesign &amp; Depth:</strong> Removing LayerNorm boosts Hyperball-Muon +3.9% over GD on CIFAR-10, but Muon's No-LN edge reverses by Transformer depth 10.</div>
    </div>
    <div class="stat-card">
      <div class="stat-num">100.0% Grok</div>
      <div class="stat-label"><strong>Zero-WD Grokking Controlled Matrix:</strong> Hyperball-Muon groks across β<sub>1</sub> ∈ {0.5, 0.9, 0.95} with 4× smaller norms and 34.2% 2D Fourier circuit purity; GD never groks.</div>
    </div>
  </div>

  <div class="primer">
    <h4>Quick Reading Guide &mdash; The Six Quantities Used Throughout This Report</h4>
    <div class="primer-grid">
      <div class="primer-item">
        <div class="term">Effective Sharpness: η · <i>S</i><sub>eff</sub></div>
        Curvature along the actual update direction, multiplied by learning rate η. Sitting right at <strong>2.0</strong> means the optimizer is riding the Edge of Stability.
      </div>
      <div class="primer-item">
        <div class="term">Worst-Case Alignment: ρ<sub>∞</sub> / ρ<sub>op</sub></div>
        A 0-to-1 ratio comparing the curvature the optimizer <em>actually</em> feels to the worst possible direction in its norm ball. <strong>1.0</strong> means the theoretical worst-case bound is tight.
      </div>
      <div class="primer-item">
        <div class="term">Update Reversal: cos(<i>u</i><sub>t</sub>, <i>u</i><sub>t−1</sub>)</div>
        Cosine similarity between consecutive updates. <strong>−1.0</strong> is pure back-and-forth zigzagging; values near <strong>0 or positive</strong> mean moving forward without reversing.
      </div>
      <div class="primer-item">
        <div class="term">Condition Ratio: κ<sub>10</sub>(<i>H̃</i>)</div>
        Ratio of the 1st to 10th largest eigenvalue of the preconditioned Hessian (λ<sub>1</sub> / λ<sub>10</sub>). Closer to <strong>1.0</strong> means a rounder, easier-to-optimize valley.
      </div>
      <div class="primer-item">
        <div class="term">Central Flow Error: <i>E</i><sub>CF</sub>(β<sub>2</sub>)</div>
        Maximum relative distance between the smooth continuous-time ODE prediction and the discrete optimizer's rolling-mean path. Smaller means the ODE theory holds.
      </div>
      <div class="primer-item">
        <div class="term">Preconditioner Drift: Δ<i>P</i><sub>t</sub></div>
        How much the preconditioner changes from step <i>t</i>−1 to step <i>t</i>. Small (0.02) means slowly varying; large (&gt;1) means flickering every step.
      </div>
    </div>
    <div class="palette">
      <span><strong>Consistent Plot Colors:</strong></span>
      <span class="sw"><span class="dot" style="background:#475569"></span>GD</span>
      <span class="sw"><span class="dot" style="background:#ea580c"></span>SignGD</span>
      <span class="sw"><span class="dot" style="background:#2563eb"></span>RMSProp</span>
      <span class="sw"><span class="dot" style="background:#dc2626"></span>Muon (Exact SVD)</span>
      <span class="sw"><span class="dot" style="background:#0d9488"></span>Shampoo-1S</span>
      <span class="sw"><span class="dot" style="background:#7c3aed"></span>Shampoo-2S</span>
      <span class="sw"><span class="dot" style="background:#16a34a"></span>SOAP</span>
      <span class="sw"><span class="dot" style="background:#db2777"></span>Hyperball</span>
    </div>
  </div>

  <!-- ================================================================== -->
  <!-- CHAPTER 1: THE MAX-CUT PARADOX                                     -->
  <!-- ================================================================== -->
  <div class="prose">
    <h2 id="ch1"><span class="chap-num">Chapter 1</span>The Max-Cut Paradox — And How Real Neural Networks Resolve It</h2>
    <p>
      For gradient descent on a quadratic bowl, stability is governed by one clean number: the largest Hessian eigenvalue λ<sub>max</sub>. Choose a step size below 2/λ<sub>max</sub> and GD converges; step even slightly above it and GD explodes.
    </p>
    <p>
      When you switch to non-Euclidean optimizers like <strong>SignGD</strong> (which steps in the ℓ<sub>∞</sub> box of ±1 corners) or <strong>Muon</strong> (which steps in the spectral-norm ball of orthogonal matrices), recent theory (Islamov et al., 2026) replaces λ<sub>max</sub> with a <em>worst-case non-Euclidean sharpness</em>: for SignGD, that means finding the sign vector <i>v</i> ∈ {±1}<sup><i>d</i></sup> that maximizes <i>v</i><sup>T</sup><i>Hv</i> — literally an NP-hard <strong>Max-Cut</strong> problem.
    </p>
    <p>
      This raises an immediate puzzle. If worst-case sharpness is an NP-hard maximum over exponentially many sign patterns, how could a simple gradient step ever find it? Shouldn't the bound be wildly pessimistic on complex, frustrated Hessians?
    </p>

    <h3>Testing the bound on friendly vs. adversarial quadratics</h3>
    <p>
      To test this cleanly in exact <code>float64</code> arithmetic, we ran 4,200 sweeps across five exact quadratics (15 learning rates × 10 random initializations each): an axis-aligned spiked Hessian, a Haar-rotated spiked Hessian, an adversarial frustrated <strong>Sherrington-Kirkpatrick Spin-Glass</strong> (a genuinely hard Max-Cut instance, which we bracketed rigorously to <code>[216.4, 230.6]</code> using Sign Power Iteration + 1-bit local search below and the exact SDP dual upper bound above), plus Kronecker and non-Kronecker 16×16 matrix quadratics.
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.b1_f1 }}" alt="Stability Phase Diagrams" />
    <figcaption>
      <strong>Figure 1 — Exact stability thresholds (left) and "One Edge vs. Many Edges" across 25 random initializations (right).</strong> Left: normalizing every optimizer's empirical critical LR by its exact theoretical limit (2/λ<sub>max</sub>, 2/<i>S</i><sub>∞</sub>, or 2/<i>S</i><sub>op</sub>) puts all models on a single axis where <code>1.0</code> is theory. GD, aligned SignGD, and Kronecker Muon sit right on <code>1.00×</code>, whereas frustrated Spin-Glass SignGD survives to <strong>1.17× (1.13–1.21×)</strong> and non-Kronecker Muon to <strong>1.05×</strong>. Right: sorting 25 seeds reveals GD's ruler-straight vertical cliff ("One Edge"), SignGD-Scaled's jagged coastline past 2/<i>S</i><sub>∞</sub>, and RMSProp's fractal band of interwoven EoS and divergence ("Many Edges").
    </figcaption>
  </figure>

  <div class="prose">
    <p>
      The alignment trajectories (Figure 2) immediately confirmed half of our suspicion, while adding a crucial twist. On an axis-aligned spiked quadratic, SignGD aligns <strong>100%</strong> with the worst-case Max-Cut direction (ρ<sub>∞</sub> = 1.000). On a rotated spiked Hessian or an adversarial Spin-Glass, average alignment drops sharply to <strong>58–59%</strong>.
    </p>
    <p>
      Yet despite that 40% gap in <em>average</em> alignment, SignGD-Scaled on Spin-Glass still destabilized around <strong>1.17×</strong> of the worst-case threshold 2/<i>S</i><sub>∞</sub> (1.13–1.21× across 25 seeds, vs. 1.00× on spiked quadratics). Why doesn't 59% average alignment buy 1.7× extra step size? Look at the red curve in Figure 2 (left): even though its mean sits at 0.59, occasional fluctuations spike up near 0.78–0.80. On a pure quadratic, a single burst of alignment above 2/(η<i>S</i><sub>∞</sub>) amplifies exponentially and breaks stability.
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.b1_f2 }}" alt="Max-Cut Alignment and SDP Bracket" />
    <figcaption>
      <strong>Figure 2 — Average alignment drops on Spin-Glass, while SDP duality tightly brackets NP-hard <i>S</i><sub>∞</sub>.</strong> Left: SignGD-Scaled alignment ratio ρ<sub>∞</sub>(<i>t</i>) stays locked at 1.00 on axis-aligned spiked quadratics (blue), but fluctuates around 0.59 on Spin-Glass (red) and 0.58 on Haar-rotated spiked (teal). Right: our smooth SDP dual upper bound matches Sign Power Iteration within 0.4% on rotated spiked and 6.5% on Spin-Glass, tightening dramatically over the naive <i>d</i>·λ<sub>max</sub> bound.
    </figcaption>
  </figure>

  <div class="prose">
    <p>
      We also verified the exact mechanism by which <em>unscaled</em> SignGD and Muon — the versions people actually use in practice, whose step size doesn't shrink with gradient magnitude — still land squarely on η·<i>S</i><sub>eff</sub> = 2 even on a fixed quadratic where curvature never changes. Because the update magnitude is fixed, the weights slide toward the minimum until the gradient norm shrinks to the exact equilibrium where ‖<i>g</i><sub>t</sub>‖<sub>1</sub> = (η/2) sign(<i>g</i><sub>t</sub>)<sup>T</sup><i>H</i> sign(<i>g</i><sub>t</sub>) (and analogously for Muon's nuclear norm ‖<i>G</i><sub>t</sub>‖<sub>*</sub>). Figure 3 shows this equilibrium locking in to four decimal places.
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.b1_f3 }}" alt="Scaled vs Unscaled Mechanism" />
    <figcaption>
      <strong>Figure 3 — How unscaled SignGD and Muon self-regulate onto η·<i>S</i><sub>eff</sub> = 2.</strong> Top row: the observed gradient ℓ<sub>1</sub> norm (SignGD) and nuclear norm (Muon) fall directly onto the dashed theoretical EoS target and stay locked there forever. Bottom row: every unscaled non-Euclidean optimizer pins cleanly onto η·<i>S</i><sub>eff</sub> = 2.0 while locking into period-2 reversal (FFT frequency 0.50) on static quadratics.
    </figcaption>
  </figure>

  <div class="prose">
    <p>
      Finally, comparing Kronecker versus non-Kronecker matrix quadratics (Figure 4) shows why scale-proportional <strong>Muon-Scaled</strong> obliterates GD on static bowls (reaching loss 10<sup>−19</sup> on Kronecker and 10<sup>−67</sup> on non-Kronecker), while unscaled <strong>Shampoo-1S</strong> displays a striking spectral split: it crushes every trailing eigenmode (<i>k</i> &gt; 50) all the way to machine precision (10<sup>−15</sup>), leaving only the top 50 modes hovering at the constant-step-size EoS floor.
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.b1_f4 }}" alt="Kronecker vs Non-Kronecker Mode Decay" />
    <figcaption>
      <strong>Figure 4 — Per-eigenmode decay across all 256 modes of 16×16 matrix quadratics.</strong> Lower means faster convergence. GD decays leading modes rapidly but stalls on trailing modes; Shampoo-1S collapses all trailing modes (<i>k</i> &gt; 50) to machine precision on Kronecker geometry; Muon-Scaled decays all 256 modes uniformly to 10<sup>−19</sup>–10<sup>−67</sup>.
    </figcaption>
  </figure>

  <div class="prose">
    <h3>The plot twist: real neural networks resolve the paradox themselves</h3>
    <p>
      If we had stopped at quadratics, we might have concluded that worst-case spectral bounds are only half-tight on messy landscapes. Jumping ahead to our real neural networks on the H100 (CIFAR-10 MLP, CIFAR-10 ConvNet, and a 2-layer Pre-LN Transformer), we ran the exact same alignment test across training — and uncovered the single clearest unifying result of the night.
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.b4_f4 }}" alt="Real-Landscape Max-Cut Alignment" />
    <figcaption>
      <strong>Figure 5 — Real neural networks dynamically self-align to worst-case spectral curvature.</strong> Left &amp; center: at initialization (<i>t</i> = 0), CIFAR-10 and Transformer gradients start with low alignment (0.27–0.66, right near our Spin-Glass baseline). The instant training enters the Edge of Stability (<i>t</i> ≥ 150), progressive sharpening rotates gradients directly into the worst-case non-Euclidean direction: Muon reaches <strong>ρ<sub>op</sub> = 0.90–0.92</strong> across all three architectures. Right: inside the Transformer, MLP projections and the output head align tightest (0.83), while Attention QKV stays looser (0.65).
    </figcaption>
  </figure>

  <div class="prose">
    <div class="insight">
      <strong>Tri-Alignment Decomposition:</strong> To separate <em>local convergence</em> from <em>global Max-Cut frustration</em>, we factor global alignment into two exact pieces: ρ<sub>align</sub> = ρ<sub>loc</sub> × ρ<sub>basin</sub>, where ρ<sub>loc</sub> = (<i>û</i><sup>T</sup><i>Hû</i>)/<i>S</i><sub>loc</sub> measures whether the optimizer locks into its own local Power-Iteration basin, and ρ<sub>basin</sub> = <i>S</i><sub>loc</sub>/<i>S</i><sub>worst</sub> measures how far that local basin sits below the global worst-case maximum.
    </div>

    <h3>Changing nonlinear 3-spin glass — and making Muon solve literal Spectral Max-Cut</h3>
    <p>
      What happens when the Hessian genuinely rotates at every step while staying Max-Cut frustrated? On a 32-dimensional nonlinear <strong>3-Spin Glass</strong> (<i>H</i>(<i>w</i><sub>t</sub>) rotating 0.70–0.75 across 10 seeds, SDP hardness gap 0.054; Figure 5b), <strong>SignGD-Unscaled</strong> locks 100% into a <em>suboptimal local basin</em> (ρ<sub>loc</sub> = 1.00, ρ<sub>basin</sub> = 0.87, ρ<sub>align</sub> = 0.87), whereas <strong>Muon-Unscaled</strong> (viewing the same 32 coordinates as a 4×8 matrix) escapes frustration completely (ρ<sub>loc</sub> = 1.00, ρ<sub>basin</sub> = 0.99).
    </p>
    <p>
      Why did Muon escape while SignGD got trapped? Can we construct a model where <strong>Muon itself</strong> is forced to solve NP-hard Max-Cut in spectral space? Yes — and testing two exact <code>float64</code> matrix spin glasses exposes the precise geometric boundary (Figure 5c):
    </p>
    <p>
      <strong>1. Exact Spectral-Space Max-Cut (Pinned Singular Basis, <i>W</i> ∈ ℝ<sup>20×20</sup>):</strong> Hide two random orthogonal bases (<i>U</i><sub>*</sub>, <i>V</i><sub>*</sub>) and couple the rotated spectral diagonal <i>s</i> = diag(<i>U</i><sub>*</sub><sup>T</sup><i>WV</i><sub>*</sub>) via a frustrated SK quadratic plus a state-dependent nonlinear 3-spin tensor (rotating the top Hessian eigenvector by 0.52). At zero off-diagonal coupling (<i>c</i><sub>off</sub> = 0), we have an exact identity: <i>S</i><sub>op</sub>(<i>H</i>) ≡ <i>S</i><sub>∞</sub>(<i>H</i><sub>s</sub>). Every singular value gets mapped to ±1, flipping the roles of SignGD and Muon completely: <strong>Muon-Unscaled</strong> locks 100% into suboptimal frustrated spectral Max-Cut basins across 15 seeds (ρ<sub>loc</sub> = 1.000, <strong>ρ<sub>basin</sub> = 0.845 [0.75–0.96]</strong> fixed; <strong>0.882 [0.76–0.97]</strong> changing 3-spin; SDP gap 0.050–0.057), while standard-basis SignGD is untrapped (0.973). Turning up off-diagonal coupling to <i>c</i><sub>off</sub> = 1.50 unlocks continuous rotations and snaps Muon straight back to ρ<sub>basin</sub> = 1.000 ± 0.000.
    </p>
    <p>
      <strong>2. True Non-Abelian <i>O</i>(4)<sup>10</sup> Orthogonal Synchronization Spin Glass (No Pinned Basis, Changing 3-Body Hessian, rot = 0.82):</strong> Couple <i>K</i> = 10 interacting 4×4 matrix blocks through frustrated random orthogonal rotations <i>R</i><sub>ab</sub> ∈ <i>O</i>(4) plus a nonlinear cubic trace term. Here, <strong>SignGD</strong> (on the discrete hypercube <i>O</i>(1)<sup>160</sup> = {±1}<sup>160</sup>) gets trapped at <strong>ρ<sub>basin</sub> = 0.875 [0.80–0.93]</strong>, while <strong>Muon</strong> (on the smooth orthogonal manifold <i>O</i>(4)<sup>10</sup>) escapes to <strong>ρ<sub>basin</sub> = 0.994 [0.98–1.00]</strong>! This is the exact analog of the <strong>Burer–Monteiro / Boumal–Voroninski–Bandeira theorem</strong>: continuous orthogonal rotations bypass the discrete sign barriers that trap {±1}<sup><i>d</i></sup>. Muon only inherits NP-hard Max-Cut trapping when the landscape pins the singular vectors (<i>U</i><sub>*</sub>, <i>V</i><sub>*</sub>).
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.e1_f3 }}" alt="Nonlinear 3-Spin Glass Dynamics" />
    <figcaption>
      <strong>Figure 5b — Truly changing nonlinear 3-Spin Glass (<i>d</i> = 32, 10 seeds, exact float64).</strong> Despite strong Hessian eigenvector rotation (0.70–0.75), SignGD-Unscaled locks into suboptimal local basins (ρ<sub>loc</sub> = 1.00, ρ<sub>basin</sub> = 0.87), whereas matrix-valued Muon escapes combinatorial frustration (ρ<sub>basin</sub> = 0.99).
    </figcaption>
  </figure>

  <figure>
    <img src="data:image/png;base64,{{ figs.e5_f1 }}" alt="Spectral-Space Max-Cut and Non-Abelian O(4)^10 Spin Glass" />
    <figcaption>
      <strong>Figure 5c — Exact Spectral-Space Max-Cut vs. Non-Abelian <i>O</i>(4)<sup>10</sup> Escape (exact float64).</strong> Left: pinning singular vectors forces Muon into frustrated spectral Max-Cut basins with wide 15-seed dispersion (ρ<sub>basin</sub> = 0.882 [0.76–0.97]) even under a changing 3-spin Hessian, while SignGD (in the wrong basis) sits at 0.973. Center: raising off-diagonal coupling to <i>c</i><sub>off</sub> = 1.50 unlocks continuous rotations and snaps ρ<sub>basin</sub> to 1.000. Right: on an unpinned non-Abelian <i>O</i>(4)<sup>10</sup> spin glass, SignGD is trapped (0.875) while Muon escapes via smooth Burer–Monteiro rotations (0.994).
    </figcaption>
  </figure>

  <div class="prose">
    <div class="insight">
      <strong>Chapter 1 Takeaway:</strong> Real neural networks start unaligned at initialization (57–66%) and dynamically rotate into 90–92% alignment at EoS. Even on frustrated spin glasses, discrete {±1}<sup><i>d</i></sup> SignGD gets trapped in suboptimal local basins (ρ<sub>basin</sub> ≈ 0.85–0.88), whereas unpinned Muon escapes via continuous <i>O</i>(<i>r</i>) rotations unless the singular basis itself is pinned.
    </div>
  </div>

  <!-- ================================================================== -->
  <!-- CHAPTER 2: INSIDE THE VALLEY                                       -->
  <!-- ================================================================== -->
  <div class="prose">
    <h2 id="ch2"><span class="chap-num">Chapter 2</span>Inside the Valley: Multi-Mode Bouncing, Inverted Learning &amp; Hidden Asymmetry</h2>
    <p>
      Quadratics have fixed curvature, so they cannot show <em>progressive sharpening</em> — the process by which weights move into steeper regions until they hit the Edge of Stability. To watch how non-Euclidean optimizers behave when curvature actually changes along the path, we moved to two minimal nonlinear landscapes in exact <code>float64</code>: <strong>2D/3D River Valleys</strong> and <strong>16×16 Deep Linear Matrix Factorization</strong> (with exact 512×512 Hessians at every step).
    </p>

    <h3>Coordinate normalization wakes up sleeping curvature modes</h3>
    <p>
      Picture walking down a curved 3D canyon where one wall rises steeply (curvature <i>e</i><sup>2<i>x</i></sup> along <i>y</i><sub>1</sub>) and a second perpendicular wall rises more gently (curvature <i>e</i><sup><i>x</i></sup> along <i>y</i><sub>2</sub>). Under standard GD, as you walk into the narrow part of the canyon, you hit the stability limit of the steep wall <i>y</i><sub>1</sub> first and start bouncing back and forth across it — while the gentler wall <i>y</i><sub>2</sub> remains completely below 2/η and damps smoothly to zero (RMS amplitude <code>4.5 × 10<sup>−79</sup></code>).
    </p>
    <p>
      <strong>SignGD and RMSProp destroy that hierarchy.</strong> Because they normalize every coordinate individually, both walls look equally steep to the optimizer. As Figure 6 shows, SignGD and RMSProp excite the gentler <i>y</i><sub>2</sub> direction to <strong>100% of the oscillation amplitude of <i>y</i><sub>1</sub></strong> (ratio <i>y</i><sub>2</sub>/<i>y</i><sub>1</sub> = 0.99–1.00).
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.b2_f1 }}" alt="2D and 3D River Valley Phase Portraits" />
    <figcaption>
      <strong>Figure 6 — 2D &amp; 3D River-Valley phase portraits and multi-mode excitation.</strong> Bottom center &amp; right: in the 3D canyon, GD (slate) completely damps the lower-curvature mode <i>y</i><sub>2</sub> down to 10<sup>−79</sup> while oscillating only along steep <i>y</i><sub>1</sub>. SignGD-Scaled, SignGD-Unscaled, and RMSProp excite <i>y</i><sub>2</sub> to the exact same amplitude as <i>y</i><sub>1</sub>.
    </figcaption>
  </figure>

  <div class="prose">
    <h3>Matrix optimizers invert the order in which features are learned</h3>
    <p>
      Next we trained a two-layer deep linear network <i>W</i><sub>2</sub><i>W</i><sub>1</sub> ≈ <i>M</i><sup>*</sup> (16×16 matrices, rank-8 power-law target) from small initialization (σ<sub>init</sub> = 0.05) across 16 optimizer variants — including momentum (β<sub>1</sub> = 0.9) and our <strong>Hyperball</strong> stretch goal (fixing Frobenius norm on a sphere of feasible radius <i>R</i><sub>0</sub> ≈ 1.60).
    </p>
    <p>
      Under GD, deep linear networks famously learn singular modes one at a time, top-down: the largest singular value σ<sub>1</sub> shoots up first (3 steps), followed sequentially by σ<sub>2</sub>, σ<sub>3</sub>, ..., σ<sub>6</sub> (15 steps). Matrix-orthogonalized and Kronecker-preconditioned optimizers — <strong>Muon, Shampoo-1S, Shampoo-2S, SOAP, and Hyperball-Muon</strong> — completely invert this script (Figure 7). Because the polar factor gives every singular direction the exact same velocity, <strong>all eight singular values climb in parallel at the same linear slope</strong>, meaning the <em>smaller</em> target singular values reach their destinations <em>first</em> (e.g., σ<sub>6</sub> finishes in 5–12 steps while σ<sub>1</sub> finishes in 13–26 steps)!
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.b2_f2 }}" alt="Singular Value Learning Curves" />
    <figcaption>
      <strong>Figure 7 — Top-down staggered learning (GD) vs. equalized parallel emergence (Muon, Shampoo, SOAP, Hyperball).</strong> Zooming into the first 120 steps reveals GD firing σ<sub>1</sub> immediately into giant oscillations while trailing modes lag. Muon, Shampoo-1S/2S, SOAP, and Hyperball-Muon lift all 8 singular modes at identical speed, peeling them off cleanly onto their dotted targets from smallest to largest.
    </figcaption>
  </figure>

  <div class="prose">
    <h3>Every optimizer leaves a distinct oscillation fingerprint — and One-Sided Shampoo hides a sharp flaw</h3>
    <p>
      Projecting the detrended weight oscillations δ<i>w</i><sub>t</sub> onto the top 30 Hessian eigenvectors produces striking heatmaps (Figure 8). GD confines 100% of its bouncing to a single razor-thin horizontal line at mode <i>k</i> = 1. SignGD and SOAP light up all 30 modes uniformly like broadband static. RMSProp exhibits dramatic alternating cycles of violent multi-mode bursts followed by quiet valleys (also visible in the eigenvalue spikes of Figure 9). Muon locks cleanly onto the active rank-8 subspace and damps modes <i>k</i> &gt; 15 to near zero.
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.b2_f4 }}" alt="Mode-by-Time Oscillation Heatmaps" />
    <figcaption>
      <strong>Figure 8 — Mode-by-time oscillation energy heatmaps across the top 30 Hessian eigenvectors.</strong> Bright yellow = strong oscillation; black = completely damped. Notice GD's pure 1-mode line, RMSProp's rhythmic catapult/quiescent waves, SignGD &amp; SOAP's uniform 30-mode excitation, and Muon's clean damping of trailing modes after step 400.
    </figcaption>
  </figure>

  <figure>
    <img src="data:image/png;base64,{{ figs.b2_f3 }}" alt="Top-15 Raw and Preconditioned Hessian Eigenvalues" />
    <figcaption>
      <strong>Figure 9 — Top-15 raw (top row) and preconditioned (bottom row) Hessian eigenvalues on 16×16 Deep Linear MF.</strong> Preconditioned eigenvalues pin near 2/η (dashed line) for Shampoo-1S/2S and SOAP, while RMSProp cycles repeatedly through catapult drops and progressive sharpening. Look closely at Shampoo-1S (top row, col 4): its <em>raw</em> Hessian eigenvalues drift relentlessly upward all the way to step 1,500.
    </figcaption>
  </figure>

  <div class="prose">
    <p>
      Why did Shampoo-1S's raw sharpness keep climbing while Shampoo-2S stayed completely flat? Checking final implicit bias metrics (Figure 10) gave an immediate, startling answer:
    </p>
    <div class="surprise">
      <strong>Unexpected Discovery — The Asymmetry Tax of One-Sided Shampoo:</strong> In a two-layer product <i>W</i><sub>2</sub><i>W</i><sub>1</sub>, left-only preconditioning treats the outer layer <i>W</i><sub>2</sub> and inner layer <i>W</i><sub>1</sub> asymmetrically, breaking the balancedness conservation law <i>W</i><sub>2</sub><sup>T</sup><i>W</i><sub>2</sub> − <i>W</i><sub>1</sub><i>W</i><sub>1</sub><sup>T</sup>. As a result, <strong>Shampoo-1S develops massive layer imbalance (2.40) and the sharpest final solution (λ<sub>max</sub> = 3.02)</strong>. Simply adding the second side (<strong>Shampoo-2S</strong>) restores symmetry and yields the <em>lowest</em> layer imbalance of every optimizer tested (<strong>0.11</strong> — even better than GD's 0.19) and the flattest solution (λ<sub>max</sub> = 1.89). Meanwhile, spherical norm-fixing (<strong>Hyperball-Muon</strong>) hits clean EoS convergence (loss <code>8.94e-4</code>, η·<i>S</i><sub>eff</sub> = 2.01) while capping sharpness cleanly at 2.09.
    </div>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.b2_f5 }}" alt="Final Implicit Bias and Hyperball Comparison" />
    <figcaption>
      <strong>Figure 10 — Final implicit bias across all 11 optimizers (including Hyperball stretch).</strong> Left: Shampoo-1S towers above every other method in layer imbalance (2.40), whereas Shampoo-2S sits at the very bottom (0.11). Center: all matrix optimizers match the minimum nuclear norm ‖<i>M</i><sup>*</sup>‖<sub>*</sub> = 2.33 tightly. Right: RMSProp, Muon, Shampoo-2S, SOAP, and Hyperball all land in substantially flatter minima than GD.
    </figcaption>
  </figure>

  <div class="prose">
    <h3>Does Chapter 2 hold on real 60k MNIST? Eigenmodes, imbalance, and optimizer-specific flatness bias</h3>
    <p>
      To test whether these valley dynamics and layer-imbalance pathologies transfer to real deep learning, we ran all seven core optimizers on full-batch 60,000-example <strong>width-16 Tanh MNIST</strong> (William's exact architecture, TF32 disabled, float64 Lanczos top-20 spectra and mode-by-time heatmaps; Figures 10b &amp; 10c). Two sharp corrections to toy-model intuition emerged:
    </p>
    <p>
      <strong>1. Global flatness bias is strongly optimizer-specific.</strong> Tracking raw global sharpness directly alongside η·<i>S</i><sub>eff</sub> reveals a stark split: <strong>RMSProp</strong> genuinely flattens the entire landscape (raw λ<sub>max</sub> drops 2.3 → 0.40, Tr(<i>H</i>) falls 72 → 48, <i>S</i><sub>op</sub> drops 17 → 9.1, <i>S</i><sub>∞</sub> drops 4,700 → 1,400), and <strong>SOAP</strong> similarly caps global sharpness. By contrast, <strong>Muon</strong> lets raw global sharpness <em>climb</em> (λ<sub>max</sub> → 2.99, Tr(<i>H</i>) → 297, <i>S</i><sub>op</sub> → 46.4) while holding η·<i>S</i><sub>eff</sub> = 2.22 via gradient nuclear norm with razor-sharp alignment (ρ<sub>align</sub> = 0.97, ρ<sub>loc</sub> = 0.97, ρ<sub>basin</sub> = 1.00). Across all 7 optimizers on real MNIST, ρ<sub>basin</sub> sits at <strong>0.96–1.00</strong> — zero local-basin frustration.
    </p>
    <p>
      <strong>2. Rectangular real nets invert Shampoo-1S's imbalance pathology.</strong> On square 16×16 Deep Linear MF, Shampoo-1S had the worst imbalance. On rectangular 784→16→16→10 MNIST, <strong>Shampoo-1S actually achieves the highest test accuracy (95.0%) with moderate imbalance (32.2)</strong> — whereas <strong>SOAP (532.7)</strong> and <strong>RMSProp (212.6)</strong> grow imbalance linearly throughout training, and <strong>Hyperball-Muon</strong> locks layer imbalance rigidly near zero (0.38).
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.e1_f1 }}" alt="60k MNIST Top-20 Eigenvalues and Mode Oscillation Heatmaps" />
    <figcaption>
      <strong>Figure 10b — Real 60k MNIST (width-16 Tanh): top-20 raw/preconditioned eigenvalues and mode-by-time oscillation heatmaps.</strong> Just like on Deep Linear MF, GD concentrates oscillation energy in leading modes while RMSProp, Muon, Shampoo-1S/2S, and SOAP redistribute oscillation across the top 30 eigenvectors.
    </figcaption>
  </figure>

  <figure>
    <img src="data:image/png;base64,{{ figs.e1_f2 }}" alt="60k MNIST Global Flatness, Layer Imbalance and Tri-Alignment" />
    <figcaption>
      <strong>Figure 10c — Global flatness trajectories, layer imbalance, and tri-alignment on 60k MNIST.</strong> RMSProp drives global sharpness (λ<sub>max</sub>, Tr(<i>H</i>), <i>S</i><sub>op</sub>, <i>S</i><sub>∞</sub>) down dramatically, whereas Muon and Shampoo let raw global sharpness climb while balancing η·<i>S</i><sub>eff</sub> ≈ 2.2 via gradient norm. On rectangular 16×784 layers, SOAP and RMSProp — not Shampoo-1S — develop the largest imbalance.
    </figcaption>
  </figure>

  <!-- ================================================================== -->
  <!-- CHAPTER 3: CENTRAL FLOW ODE AND THE BETA2 -> 0 BRIDGE              -->
  <!-- ================================================================== -->
  <div class="prose">
    <h2 id="ch3"><span class="chap-num">Chapter 3</span>Watching Smooth Theory Break Down Into Muon (The β<sub>2</sub> → 0 Bridge)</h2>
    <p>
      There is a deep mathematical bridge connecting two of today's most talked-about optimizers: <strong>Shampoo</strong> maintains an exponential moving average (EMA) of squared gradients with decay rate β<sub>2</sub> (typically 0.99); when you turn that memory all the way down to β<sub>2</sub> = 0, Shampoo collapses <em>exactly</em> into <strong>Muon</strong> (verified to &lt; 10<sup>−6</sup> in our unit tests).
    </p>
    <p>
      Recently, Alex Damian and collaborators showed that when an optimizer sits on the Edge of Stability with a slowly moving preconditioner (β<sub>2</sub> close to 1), its wild discrete oscillations average out into a smooth, deterministic differential equation called a <strong>Central Flow</strong>. Our question was bold: <em>does a full coupled Central Flow ODE work for matrix-valued One-Sided Shampoo — and can we watch it break down step by step as β<sub>2</sub> → 0 into Muon?</em>
    </p>
    <p>
      We implemented the exact coupled 512-dimensional Central Flow DAE (evolving both the time-averaged weights <i>W̄</i> and the left preconditioner <i>L̂</i> simultaneously via float64 RK4 with Δ<i>t</i> = 0.25, solving for oscillation variance σ<sup>2</sup>(<i>t</i>) on the fly to hold λ<sub>max</sub>(<i>H̃</i>) = 2/η) on the full 16×16 Deep Linear network.
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.b3_f1 }}" alt="One-Sided Shampoo Central Flow Overlay" />
    <figcaption>
      <strong>Figure 11 — Coupled One-Sided Shampoo Central Flow ODE vs. real discrete training as β<sub>2</sub> shrinks.</strong> At β<sub>2</sub> = 0.99 (left column), the dashed ODE smoothly traces the discrete loss descent and tracks preconditioned λ<sub>max</sub>(<i>H̃</i>) right onto 2/η, holding trajectory error near 0.21. As β<sub>2</sub> drops through 0.85 and 0.50 down to 0.10 (right column), the ODE's own loss becomes noisy and trajectory error triples to 0.63.
    </figcaption>
  </figure>

  <div class="prose">
    <p>
      All six One-Sided Shampoo ODE runs integrated cleanly with zero numerical stiffness and traced a textbook phase-transition curve (Figure 12). When memory is slow (β<sub>2</sub> = 0.999 or 0.99), Central Flow error stays flat around <strong>0.215</strong>. As soon as 1 − β<sub>2</sub> crosses ~0.05, error climbs monotonically through 0.240 (0.95), 0.295 (0.85), and 0.490 (0.50) to <strong>0.627</strong> at β<sub>2</sub> = 0.10.
    </p>
    <p>
      The middle panel of Figure 12 exposes the exact physical mechanism behind this failure: as β<sub>2</sub> → 0, step-to-step <strong>preconditioner drift Δ<i>P</i><sub>t</sub> explodes 200-fold</strong> (from 0.026 at β<sub>2</sub> = 0.999 to 5.06 at β<sub>2</sub> = 0.10 and 11.12 at β<sub>2</sub> = 0). Central Flow assumes the preconditioner evolves slowly compared to period-2 weight oscillations. Once 1 − β<sub>2</sub> becomes O(1), the preconditioner itself flickers at the period-2 frequency — and the smooth continuous-time approximation breaks cleanly into Muon's instantaneous regime.
    </p>
    <p style="font-size: 0.92rem; color: #64748b;">
      <em>Transparency note on RMSProp ODE:</em> Under our strict ε = 10<sup>−12</sup> damping, explicit RK4 for the diagonal RMSProp baseline blew up on its very first substep (<i>t</i> = 0.25) because a single near-zero initial gradient coordinate (3.96 × 10<sup>−5</sup>) created a coordinate-local factor <i>P</i><sub>0</sub><sup>−1</sup> = 25,282. Shampoo-1S couples 16 entries per row and avoided that coordinate singularity completely.
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.b3_f2 }}" alt="Beta2 Phase-Transition Breakdown Curve" />
    <figcaption>
      <strong>Figure 12 — The β<sub>2</sub> → 0 phase-transition breakdown.</strong> Left: Shampoo-1S Central Flow error <i>E</i><sub>CF</sub>(β<sub>2</sub>) rises smoothly with EMA rate 1 − β<sub>2</sub>. Center: Preconditioner drift Δ<i>P</i><sub>t</sub> surges orders of magnitude as β<sub>2</sub> → 0 — notice SOAP (<i>k</i> = 1) exploding past 10<sup>7</sup> due to eigenbasis thrashing. Right: adding momentum (β<sub>1</sub> = 0.9, dotted) lifts update reversal cosine from −1.0 toward positive values.
    </figcaption>
  </figure>

  <div class="prose">
    <h3 id="shampoo-training">Can the central flow predict where training weights will move?</h3>
    <p>On MNIST and Fashion-MNIST, we trained a width-16 tanh classifier and forecast its average weight path from update 256. The original flow evolves the mean Shampoo state while holding its multiplier fixed across the two halves of a fast oscillation. The corrected flow estimates how the multiplier and gradient vary together across those halves. Both forecasts use only the checkpoint and the training objective.</p>
    <table>
      <caption>Mean relative midpoint error over three fresh seeds, scored 16 and 32 updates ahead. Lower is better. Predicting no movement scores 1.</caption>
      <thead><tr><th>Dataset</th><th>β<sub>2</sub></th><th>Original flow</th><th>Corrected flow</th></tr></thead>
      <tbody>{% for dataset, beta, original, corrected in midpoint_scores %}<tr><td>{{ dataset }}</td><td>{{ beta }}</td><td>{{ "%.5f"|format(original) }}</td><td>{{ "%.5f"|format(corrected) }}</td></tr>{% endfor %}</tbody>
    </table>
    <p>At β<sub>2</sub>=.99 the original flow tracked the MNIST midpoint to about 4.3% of its displacement. The correction gave a small improvement on Fashion-MNIST. At β<sub>2</sub>=.5 it worsened all six forecasts. In the checkpoint audit, the predicted correlation term had a median norm 17 times the measured value on MNIST and 33 times on Fashion-MNIST. Finer integration on one seed per dataset reduced the size of the fast-memory errors while preserving the deterioration.</p>
    <p><a href="shampoo-training/shampoo-memory-path.md">Derivation and held-out protocol</a> · <a href="shampoo-training/midpoint-errors.csv">Per-run endpoint errors</a> · <a href="shampoo-training/README.md">Damped boundary, optimizer baselines and width-scaling studies</a></p>
  </div>
  <figure>
    <img src="data:image/png;base64,{{ figs.midpoint_errors }}" alt="Paired forecast error changes on MNIST and Fashion-MNIST at slow and fast memory" />
    <figcaption>Each dot shows the corrected error minus the original error for one seed. Negative values favor the correction. The two panels use different vertical scales. Open diamonds show finer integration for one seed.</figcaption>
  </figure>

  <div class="prose">
    <h3>Why Kronecker preconditioners actually work on nonlinear networks</h3>
    <p>
      A common objection to Shampoo and SOAP is: <em>"Neural network Hessians aren't Kronecker products — why should left/right gradient covariance matrices help?"</em> Running 120 exact-Hessian sweeps across both the Deep Linear model (<i>d</i> = 512) and a genuinely nonlinear 2-layer Tanh MLP (<i>d</i> = 768) answers this directly (Figures 13 &amp; 14):
    </p>
    <p>
      First, even on the nonlinear Tanh MLP, the top-4 eigenspaces of Shampoo's <i>L̂</i><sub>t</sub> and <i>R̂</i><sub>t</sub> achieve <strong>68–97% subspace overlap</strong> with the true row and column contractions of the exact Hessian! That alignment compresses the preconditioned condition number κ<sub>10</sub>(<i>H̃</i>) down to <strong>1.09–1.17</strong> (vs. raw 2.3) and boosts preconditioned effective rank up to 355. Second, we caught a practical surprise for <strong>SOAP</strong>: at low β<sub>2</sub>, refreshing SOAP's eigenbasis every step (<i>k</i> = 1) causes catastrophic basis thrashing (Δ<i>P</i><sub>t</sub> &gt; 10<sup>7</sup>), whereas freezing the eigenbasis for 10 steps (<strong>SOAP <i>k</i> = 10</strong>) acts as a stabilizer and produces flatter conditioning.
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.b3_f3 }}" alt="Spectral Flattening Across DLMF and Tanh MLP" />
    <figcaption>
      <strong>Figure 13 — Spectral flattening across β<sub>2</sub> on Deep Linear MF (top) and nonlinear Tanh MLP (bottom).</strong> At high β<sub>2</sub> (left side of x-axis), Shampoo-2S and SOAP flatten κ<sub>10</sub>(<i>H̃</i>) to ~1.1 and maximize effective rank. As 1 − β<sub>2</sub> increases, SOAP (<i>k</i> = 1) spikes violently while stale-basis SOAP (<i>k</i> = 10, dashed green) stays much calmer.
    </figcaption>
  </figure>

  <figure>
    <img src="data:image/png;base64,{{ figs.b3_f4 }}" alt="Kronecker Subspace Alignment" />
    <figcaption>
      <strong>Figure 14 — Empirical alignment between Shampoo/SOAP factors and true Hessian contractions.</strong> Left (Deep Linear MF): analytically <i>H</i><sub>22</sub> = <i>I</i> ⊗ <i>W</i><sub>1</sub><i>W</i><sub>1</sub><sup>T</sup>, so row contraction is isotropic (overlap ~0.26 = 4/16) while column factor <i>R̂</i><sub>t</sub> hits <strong>0.71–1.00</strong> overlap. Right (nonlinear Tanh MLP): <em>both</em> row and column factors hit <strong>0.68–0.97</strong> overlap with the true nonlinear Hessian.
    </figcaption>
  </figure>

  <div class="prose">
    <h3>Three regimes, not two: proving the Intermediate Coupled-Memory Regime on 60k MNIST &amp; Fashion-MNIST</h3>
    <p>
      Building directly on William's checkpoint protocol (width-16 Tanh on full 60k MNIST and Fashion-MNIST, 3 fresh seeds, evaluating both midpoint and EMA centers, and explicitly separating instantaneous <i>L</i>(<i>W</i><sub>t</sub>) from midpoint/EMA <i>L</i>(<i>W̄</i><sub>t</sub>) and ODE <i>L</i>(<i>W</i><sub>ODE</sub>)), we swept both <strong>Shampoo-1S → Muon</strong> and <strong>RMSProp → SignGD</strong> across a fine 12-point grid β<sub>2</sub> ∈ {0.99, 0.96, 0.92, 0.88, 0.84, 0.80, 0.70, 0.50, 0.30, 0.15, 0.05, 0.00} and upgraded our 3-mode Central Flow solver to solve the <strong>exact coupled 3×3 KKT complementarity system</strong> (achieving machine-precision KKT residual &lt; 4 × 10<sup>−16</sup> and cutting MNIST β<sub>2</sub> = 0.99 forecast error down to <strong>0.086–0.095</strong> at η = 0.018, with top-3 frozen share jumping to 39.2–42.9%).
    </p>
    <p>
      The side-by-side audit (Figures 14b–14e) uncovered a striking <strong>three-regime phase diagram</strong>: Central Flow breakdown (β<sub>2</sub> ≈ 0.84–0.90) does <em>not</em> coincide with the onset of memoryless Power Iteration (β<sub>2</sub> ≤ 0.15). Instead, they are separated by a wide <strong>intermediate coupled-memory regime (β<sub>2</sub> ∈ [0.50, 0.88])</strong> with a dramatic non-monotonic temporal signature:
    </p>
    <div class="surprise">
      <strong>Smoking-Gun Spectral Signature (Figure 14d):</strong> Both endpoints — slow frozen-<i>B</i> Central Flow (β<sub>2</sub> = 0.99) and memoryless Power Iteration (β<sub>2</sub> → 0) — are clean, low-entropy <strong>period-2 limit cycles</strong> (84–94% power at ω = π on β<sub>2</sub> = 0.99; snapping to <strong>99.9–100.0%</strong> with 2-cycle closure 0.00–0.01 at β<sub>2</sub> ≤ 0.15). In the middle (β<sub>2</sub> ∈ [0.50, 0.88]), the EMA memory timescale τ = β<sub>2</sub>/(1 − β<sub>2</sub>) ≈ 1–7 steps resonates with the fast oscillation period: period-2 power plunges to <strong>65.7%</strong> on MNIST and <strong>29.2%</strong> on Fashion-MNIST, broadband spectral entropy peaks at <strong>0.65–0.78</strong> (0.85 for RMSProp), lag-4 update cosine collapses from +0.90 down to <strong>+0.18</strong>, and <em>both</em> frozen-<i>B</i> Central Flow and memoryless Power Iteration fail simultaneously — while universal directional sharpness η·<i>S</i><sub>eff</sub>/2 ≈ 1.0 holds across every single β<sub>2</sub>!
    </div>
    <p>
      <strong>What dimensionless quantity governs Central Flow breakdown?</strong> Crossing ε ∈ {10<sup>−8</sup>, 10<sup>−6</sup>, 10<sup>−4</sup>} × η ∈ {0.018, 0.036} × 6 values of β<sub>2</sub> (36 MNIST runs; Figure 14f) delivered an unexpected refinement: the naive nullspace ratio ‖<i>A</i>‖<sub>op</sub> / λ<sub>min</sub>(<i>V̄</i> + ε<i>I</i>) <strong>fails to collapse</strong> (log-log <i>R</i><sup>2</sup> = 0.235) because λ<sub>min</sub> merely measures inactive nullspace rows sitting at the ε floor. By contrast, the <strong>active-subspace dimensionless Gram swing</strong> ‖<i>A</i>‖<sub>F</sub> / ‖<i>V̄</i> + ε<i>I</i>‖<sub>F</sub> collapses all 36 runs across four orders of magnitude of ε and both learning rates onto a <strong>single universal scaling law (log-log <i>R</i><sup>2</sup> = 0.921 on Fréchet error)</strong>, with Central Flow breaking sharply once ‖<i>A</i>‖<sub>F</sub> / ‖<i>V̄</i> + ε<i>I</i>‖<sub>F</sub> ≳ 0.03!
    </p>
    <p>
      Finally, sweeping SOAP's eigenbasis refresh period <i>k</i> ∈ {1, 5, 10, 50} × β<sub>2</sub> ∈ {0.99, 0.85, 0.50, 0.0} (Figure 14c) mapped its exact two-timescale boundary: at β<sub>2</sub> = 0.50, refreshing every step (<i>k</i> = 1) triggers severe eigenbasis thrashing (Δ<i>P</i><sub>t</sub> = 3.59 × 10<sup>4</sup>), whereas refreshing every 5–50 steps cuts thrashing by <strong>6,000–34,000×</strong> (to 1.06) and cuts preconditioned κ<sub>10</sub> in half while maintaining 70–94% exact Gauss-Newton Kronecker overlap!
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.e2_f1 }}" alt="Central Flow Breakdown vs Power Iteration Handoff" />
    <figcaption>
      <strong>Figure 14b — Central Flow breakdown vs. non-Euclidean Power-Iteration handoff across β<sub>2</sub> (60k MNIST &amp; Fashion-MNIST, 3 fresh seeds).</strong> Top row: Central Flow error surges, top-3 frozen share collapses below 1%, frozen sharpness ratio <i>R</i> climbs, and linear Fréchet error explodes as β<sub>2</sub> drops below 0.85. Bottom row: universal directional sharpness η·<i>S</i><sub>eff</sub>/2 stays pinned near 1.0 everywhere, while clean Power-Iteration convergence (low residual 0.23–0.27) only kicks in at β<sub>2</sub> ≤ 0.10.
    </figcaption>
  </figure>

  <figure>
    <img src="data:image/png;base64,{{ figs.fu1_f1 }}" alt="Temporal FFT Waterfall and Multi-Lag Autocorrelations" />
    <figcaption>
      <strong>Figure 14d — Temporal spectral proof of the Intermediate Coupled-Memory Regime (12-point β<sub>2</sub> sweep, steps 200–320, 3 seeds).</strong> Top-left &amp; center: 2D FFT waterfalls show broadband power blooming across ω ∈ [0.15π, 0.95π] in β<sub>2</sub> ∈ [0.50, 0.88] before snapping pitch-black into a razor-sharp period-2 peak (100.0% at ω = π) for β<sub>2</sub> ≤ 0.30. Bottom row: spectral entropy peaks and lag-4 cosine collapses right in the intermediate band for both Shampoo and RMSProp.
    </figcaption>
  </figure>

  <figure>
    <img src="data:image/png;base64,{{ figs.fu1_f2 }}" alt="Coupled 3-Mode KKT Solver and Three-Regime Residual Separation" />
    <figcaption>
      <strong>Figure 14e — Upgraded coupled 3×3 KKT Central Flow solver and 4-curve loss separation.</strong> Top: 2-cycle state closure (red dashed) and weight closure (gold) drop abruptly to 0.00–0.01 at the fast-memory transition. Bottom-left: at β<sub>2</sub> = 0.99, instantaneous <i>L</i>(<i>W</i><sub>t</sub>) bounces on its <i>O</i>(η<sup>2</sup>) floor while discrete midpoint, EMA, and coupled KKT ODE <i>L</i>(<i>W</i><sub>ODE</sub>) glide downward in lockstep before breaking cleanly at β<sub>2</sub> = 0.84 and 0.50.
    </figcaption>
  </figure>

  <figure>
    <img src="data:image/png;base64,{{ figs.fu1_f3 }}" alt="Universal Dimensionless Breakdown Collapse" />
    <figcaption>
      <strong>Figure 14f — Universal scaling collapse across 36 MNIST runs (ε ∈ {10<sup>−8</sup>, 10<sup>−6</sup>, 10<sup>−4</sup>} × η ∈ {0.018, 0.036} × 6 β<sub>2</sub>).</strong> Row 1: curves split by ε and η vs. raw 1 − β<sub>2</sub>. Row 2: nullspace ratio ‖<i>A</i>‖<sub>op</sub> / λ<sub>min</sub> fails (<i>R</i><sup>2</sup> = 0.235, dominated by ε-floor). Row 3: active-subspace Gram swing ‖<i>A</i>‖<sub>F</sub> / ‖<i>V̄</i> + ε<i>I</i>‖<sub>F</sub> collapses all 36 runs onto one master law (<strong><i>R</i><sup>2</sup> = 0.921</strong> on Fréchet error).
    </figcaption>
  </figure>

  <figure>
    <img src="data:image/png;base64,{{ figs.e2_f3 }}" alt="SOAP Refresh Rate Boundary and Gauss-Newton Kronecker Overlap" />
    <figcaption>
      <strong>Figure 14c — SOAP two-timescale boundary (refresh period <i>k</i> vs. β<sub>2</sub>) and empirical Gauss-Newton Kronecker alignment.</strong> Slowing refresh from <i>k</i> = 1 to <i>k</i> = 5–50 cuts preconditioner thrashing up to 34,000× at moderate/low β<sub>2</sub> while preserving 70–94% top-4 Gauss-Newton Kronecker overlap on nonlinear Tanh MLP.
    </figcaption>
  </figure>

  <!-- ================================================================== -->
  <!-- CHAPTER 4: REAL NEURAL NETWORKS ON H100 (CLEAN MSE VS CE)          -->
  <!-- ================================================================== -->
  <div class="prose">
    <h2 id="ch4"><span class="chap-num">Chapter 4</span>Real Neural Networks: Separating Clean MSE EoS from Post-Interpolation Cross-Entropy</h2>
    <p>
      Bringing the entire optimizer suite to real full-batch neural networks on the H100 (CIFAR-10 MLP, CIFAR-10 ConvNet, and 2-layer Pre-LN Transformers) requires an important methodological separation that cluttered early plots: <strong>MSE regression tasks</strong> stay cleanly pinned at η·<i>S</i><sub>eff</sub> ≈ 2.0 indefinitely, whereas <strong>Cross-Entropy classification</strong> crosses 99.5% training interpolation early, plunging loss to 10<sup>−5</sup>–10<sup>−9</sup> where logits drift to infinity, raw Hessian curvature collapses toward zero, and η·<i>S</i><sub>eff</sub> enters post-interpolation sawtooth spikes (e.g., Muon at 3.1 × 10<sup>−9</sup> loss on CIFAR MLP-CE).
    </p>
    <p>
      Figure 15 separates these two regimes cleanly side by side. On <strong>MSE tasks</strong> (left two columns), every single optimizer locks squarely inside the green η·<i>S</i><sub>eff</sub> ≈ 2.0 band (1.90–2.26) with high basin feasibility (ρ<sub>basin</sub> = 0.88–1.00), while matrix preconditioners cut training loss 6–57× below GD (SOAP reaching 4.88 × 10<sup>−4</sup> vs. GD 2.79 × 10<sup>−2</sup> on CIFAR MLP-MSE; Muon/Shampoo-2S reaching 4–7 × 10<sup>−3</sup> vs. GD 3.22 × 10<sup>−2</sup> on ICL Transformer). On <strong>Cross-Entropy tasks</strong> (right two columns), pre-interpolation steps ride the exact same EoS near 2.0 until 99.5% training interpolation (dots), after which CE loss plunges exponentially while global alignment diverges sharply between Muon (0.98 on MLP-CE) and collapsed-curvature RMSProp/Shampoo/SOAP.
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.e4_f3 }}" alt="Clean Chapter 4 Separation of MSE EoS vs Post-Interpolation CE Sawtooth" />
    <figcaption>
      <strong>Figure 15 — Decluttered Chapter 4 separation: Stable MSE Edge of Stability (left two columns) vs. Post-Interpolation Cross-Entropy Sawtooth (right two columns).</strong> Top: log training loss with 99.5% interpolation dots on CE panels. Middle: clean η·<i>S</i><sub>eff</sub> locking tightly on 2.0 under MSE vs. post-interpolation sawtooth/collapse under CE. Bottom: final global alignment ρ<sub>align</sub> and basin ratio ρ<sub>basin</sub> (0.86–1.00 everywhere).
    </figcaption>
  </figure>

  <div class="prose">
    <h3>Closing the loop: proving that spectral flattening drives the 6–15× speedup</h3>
    <p>
      Why do SOAP, Shampoo-2S, and Muon beat GD so decisively on real networks? Across CIFAR-10 and the ICL Transformer (where SOAP reaches 90% loss drop in 24 steps vs. GD's 352 steps, and Muon/Hyperball-Muon ride non-reversing edges with cos = −0.69 to +0.04 vs. GD's −1.00), float64 Lanczos spectra (Figures 16 &amp; 17) tie the whole mechanism together: <strong>every fast-converging run clusters tightly in the low-κ<sub>10</sub> (1.2–2.2), high-effective-rank (17.5–19.5 out of 20) corner</strong>.
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.b4_f3 }}" alt="Top-20 Lanczos Spectra on Real Networks" />
    <figcaption>
      <strong>Figure 16 — Float64 Lanczos top-20 preconditioned spectra across CIFAR-10 and the ICL Transformer.</strong> Top row: SOAP (green) and Shampoo-2S (purple) hold κ<sub>10</sub>(<i>H̃</i>) tightly near 1.2–2.0 throughout training, while SignGD (orange) spikes wildly. Bottom row: final normalized eigenvalue decay curves confirm that matrix preconditioners keep the top 20 curvature directions much flatter than GD.
    </figcaption>
  </figure>

  <figure>
    <img src="data:image/png;base64,{{ figs.b4_f5 }}" alt="Convergence Speedup Attribution" />
    <figcaption>
      <strong>Figure 17 — Speedup attribution across all four core Tier-3 neural network tasks.</strong> Plotting early log-loss reduction rate against preconditioned condition ratio κ<sub>10</sub> (left) and effective rank (right) confirms that matrix preconditioners' 6–15× speedup maps directly onto flatter conditioning (κ<sub>10</sub> ≈ 1.2–2.2) and broader spectral rank.
    </figcaption>
  </figure>

  <!-- ================================================================== -->
  <!-- CHAPTER 5: ARCHITECTURE + DATA + OPTIMIZER CODESIGN                -->
  <!-- ================================================================== -->
  <div class="prose">
    <h2 id="ch5"><span class="chap-num">Chapter 5</span>Architecture–Data–Optimizer Codesign — And Where Frustration Actually Begins</h2>
    <p>
      Why did every real neural network in Chapters 1–4 avoid spin-glass local-basin trapping (ρ<sub>basin</sub> ≈ 0.90–1.00)? Is it because natural data is structured and low-rank, or because neural architectures themselves create non-frustrated Hessians? And do architectural choices like LayerNorm, residuals, and split Q/K/V genuinely interact with matrix optimizers once learning-rate and overfitting confounders are removed?
    </p>

    <h3>Frustration Dial &amp; Data Ablation: architecture — not data alone — prevents spin-glass trapping</h3>
    <p>
      First, dialing explicit spin-glass frustration α ∈ [0, 1] on an exact 80-parameter nonlinear 2-layer network (Figure 18) confirms that explicit random off-diagonal couplings monotonically break SignGD's basin ratio (ρ<sub>basin</sub>: <strong>0.977 → 0.854</strong> as SDP gap climbs to 0.078) and wipe out SOAP's speedup over GD (<strong>2.5× → 1.0×</strong>), while Muon's continuous spectral geometry stays untrapped (ρ<sub>basin</sub> = 0.95–1.00).
    </p>
    <p>
      Surprisingly, however, destroying <em>data</em> structure on fixed real architectures — replacing real CIFAR-10 and ICL labels with <strong>random labels</strong> or pure <strong>isotropic Gaussian inputs</strong> (Figure 19) — increases Hessian effective rank (e.g., ICL Muon effective rank 9.3 → 28.3) and lowers ConvNet global alignment (0.65 → 0.50), <strong>yet STILL fails to trigger local-basin trapping (ρ<sub>basin</sub> stays 0.90–1.00 everywhere!)</strong>. Even on pure Gaussian noise, shared convolution filters and narrow heads generate huge spectral spikes (λ<sub>1</sub>/λ<sub>10</sub> = 12–76).
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.e3_f1 }}" alt="Controlled Frustration Dial" />
    <figcaption>
      <strong>Figure 18 — Controlled Frustration Dial (α ∈ [0, 1], <i>d</i> = 80 exact float64, 5 seeds).</strong> Left: explicit spin-glass couplings drop SignGD ρ<sub>basin</sub> from 0.977 to 0.854 while Muon stays near 1.00. Right: SOAP's structured-data advantage (2.5×) vanishes monotonically as frustration destroys Kronecker structure.
    </figcaption>
  </figure>

  <figure>
    <img src="data:image/png;base64,{{ figs.e3_f3 }}" alt="Data-Structure Ablation on ConvNet and ICL Transformer" />
    <figcaption>
      <strong>Figure 19 — Data-structure ablation: Real structured data vs. Random Labels vs. Isotropic Gaussian inputs.</strong> Removing data structure raises effective rank on ICL and trims ConvNet alignment, yet both fixed architectures keep ρ<sub>basin</sub> ≈ 0.90–1.00 across all three regimes — proving architectural structure alone shields standard networks from Max-Cut trapping.
    </figcaption>
  </figure>

  <div class="prose">
    <h3>Unconfounded 6-LR × 3-Seed Difference-in-Differences &amp; Depth Scaling (2 → 6 → 10)</h3>
    <p>
      Initial single-LR pilots suggested that splitting Q/K/V projections gave SOAP a 21% test MSE boost on ICL Transformers and that removing LayerNorm helped Muon. To eliminate single-LR and CE-overfitting confounders completely, we ran a <strong>full 6-point LR envelope × 3 seeds</strong> across every architecture × optimizer pair on ICL Transformer (MSE) and CIFAR-10 MLP (both MSE on centered one-hot targets and <em>peak validation accuracy along trajectory</em> for CE), computing explicit <strong>Difference-in-Differences interactions</strong> Δ<sub>int</sub> relative to GD (Figure 20):
    </p>
    <p>
      <strong>1. Single-LR Split-QKV artifact busted:</strong> Across the full 6-LR envelope on ICL, SOAP's Bundled vs. Split QKV gap shrinks to statistical noise (0.2753 ± 0.029 vs. 0.2698 ± 0.032; Muon −0.015).
    </p>
    <p>
      <strong>2. Genuine LayerNorm &amp; Residual interactions confirmed on CIFAR-10:</strong> Removing LayerNorm (Pre-LN + Res → No-LN + Res) <em>hurts</em> GD on MSE (0.0422 → 0.0438) and leaves GD peak CE accuracy flat (+0.5%), while <strong>boosting Hyperball-Muon by +4.4% (DiD = +3.9% ± 0.9% over GD, achieving the best accuracy 41.9% and best MSE 0.0416 of all 20 cells!)</strong>, SOAP by +2.7% DiD, and Muon by +2.0% DiD. Conversely, removing residuals penalizes Muon (−2.5% DiD) and Hyperball-Muon (−2.7% DiD) far more severely than GD.
    </p>
    <p>
      <strong>3. Depth scaling (2 → 6 → 10) reverses Muon's No-LN advantage (Figure 21):</strong> Scaling ICL Transformer depth from 2 to 6 to 10 layers proves that Muon's No-LN + Res win at depth 2 (−0.035 MSE vs. Pre-LN) vanishes at depth 6 (−0.004) and <strong>reverses at depth 10 (+0.007, Pre-LN wins)</strong> — even while GD (−0.088) and RMSProp (−0.045) still favor No-LN + Res at depth 10 because unnormalized residual streams preserve linear scale for regression while Muon's fixed-norm spectral steps over-amplify across 10 unnormalized layers.
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.fu2_f1 }}" alt="Unconfounded 6-LR x 3-Seed Difference-in-Differences Interactions" />
    <figcaption>
      <strong>Figure 20 — Unconfounded full 6-LR × 3-seed Difference-in-Differences interactions (ICL Transformer top; CIFAR-10 MSE &amp; Peak-Val-Acc CE bottom).</strong> Right panels isolate true optimizer-specific codesign interactions Δ<sub>int</sub> relative to GD: Split QKV is tiny on ICL once LR is fully tuned, while CIFAR-10 reveals robust, multi-seed interactions favoring No-LN + Res for Hyperball-Muon (+3.9%), SOAP (+2.7%), and Muon (+2.0%) and strongly penalizing No-Res (−2.5% to −2.7%).
    </figcaption>
  </figure>

  <figure>
    <img src="data:image/png;base64,{{ figs.fu2_f2 }}" alt="Depth Scaling 2, 6, 10 for LayerNorm Codesign" />
    <figcaption>
      <strong>Figure 21 — LayerNorm × Optimizer depth scaling on ICL Transformer (depths 2, 6, 10; 6 LRs × 3 seeds).</strong> Left: Muon (teal) is the only optimizer whose No-LN advantage monotonically erodes and reverses by depth 10 (crossing above 0 into Pre-LN territory), while GD and RMSProp gain further from unnormalized linear residual pathways.
    </figcaption>
  </figure>

  <div class="prose">
    <h3>Pinpointing the architectural boundary of Max-Cut frustration</h3>
    <p>
      If neither random labels nor isotropic Gaussian inputs break ρ<sub>basin</sub> ≈ 1, what architectural stress test <em>actually</em> pushes a neural network into spin-glass frustration? Comparing five progressively extreme architectures (Figure 22) revealed a crisp geometric law:
    </p>
    <div class="insight">
      <strong>High Effective Rank Alone Never Creates Frustration — Chaotic Non-Gauss-Newton Depth Does:</strong> Inflating output fanout to <i>C</i> = 64 and <i>C</i> = 128 random targets boosts Hessian effective rank <strong>500-fold</strong> (from 11.0 on ConvNet to <strong>6,410</strong>!), yet keeps <strong>ρ<sub>basin</sub> = 1.000</strong> across SignGD, RMSProp, and Muon — because a Gauss-Newton Hessian <i>J</i><sup>T</sup><i>J</i> sums positive outer products without off-diagonal sign frustration. Destroying spatial weight sharing with an unshared ±1 dense mixing layer (effective rank 479) likewise stays at 0.993–1.000. <strong>Only a Depth-8 Chaotic-Init Unnormalized MLP (no LayerNorm, no residuals, gain 2.8)</strong> breaks ρ<sub>basin</sub> (dropping RMSProp to <strong>0.774 ± 0.19</strong>, ρ<sub>loc</sub> = 0.59) via strong negative-curvature residual Hessian cross-terms — and even there, Muon's continuous spectral geometry stays untrapped at <strong>0.999</strong>!
    </div>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.fu2_f3 }}" alt="Architectural Boundary of Max-Cut Frustration" />
    <figcaption>
      <strong>Figure 22 — Architectural boundary of Max-Cut frustration (5 stress tests × 3 seeds).</strong> Left &amp; right: Wide-Head MLPs (<i>C</i> = 64, 128) raise effective rank to 6,410 without denting ρ<sub>basin</sub> = 1.000. Only Depth-8 Chaotic-Init unnormalized composition drops RMSProp ρ<sub>basin</sub> to 0.774, while Muon's smooth spectral ball remains at 0.999.
    </figcaption>
  </figure>

  <!-- ================================================================== -->
  <!-- CHAPTER 6: CONTROLLED ZERO-WD GROKKING ABLATION                    -->
  <!-- ================================================================== -->
  <div class="prose">
    <h2 id="ch6"><span class="chap-num">Chapter 6</span>Zero-Weight-Decay Grokking: Controlled 6 × 4 × 3 Mechanistic Ablation</h2>
    <p>
      In our initial overnight sprint, Momentum-Muon (β<sub>1</sub> = 0.9) unexpectedly grokked Modular Addition (<i>a</i> + <i>b</i>) mod 67 to 88.0% test accuracy with <em>zero</em> weight decay while β<sub>1</sub> = 0 baselines stalled at 13–29%. Was that genuinely Muon-specific, or a general high-momentum effect?
    </p>
    <p>
      To settle this decisively, we ran a controlled <strong>6-optimizer × 4-momentum (β<sub>1</sub> ∈ {0.0, 0.5, 0.9, 0.95}) × 3-seed</strong> matrix (72 full-batch 2,000-step runs on H100, strictly zero weight decay, automated LR bracketing per cell), logging both 1D embedding Top-5 DFT concentration and exact 2D 67×67 logit diagonal Fourier addition circuit purity (Figures 23 &amp; 24). The controlled matrix delivered a nuanced, far richer verdict than our initial single-run surprise:
    </p>
    <div class="surprise">
      <strong>Controlled Verdict — Hyperball-Muon Dominates Zero-WD Grokking Across Momentum &amp; Circuit Purity:</strong>
      (1) Euclidean <strong>GD</strong> (22.1–27.0%) and <strong>Shampoo-2S</strong> (21.8–36.5%) <em>never</em> grok at any β<sub>1</sub>.
      (2) Zero-WD grokking at extreme momentum (β<sub>1</sub> = 0.95) is <em>not</em> exclusively Muon-only: <strong>RMSProp (95.8%)</strong>, <strong>SOAP (97.7%)</strong>, and <strong>Muon (89.4%)</strong> all grok at β<sub>1</sub> = 0.95 — but RMSProp and SOAP balloon total weight norm to 347–503 with weak 2D Fourier addition purity (3.9% and 6.9%).
      (3) <strong>Hyperball-Muon is in a league of its own:</strong> it groks reliably across <strong>three</strong> momentum settings — <strong>91.5% at β<sub>1</sub> = 0.50</strong>, <strong>99.8% at β<sub>1</sub> = 0.90</strong>, and <strong>100.0% (final 99.6%) at β<sub>1</sub> = 0.95</strong> — while keeping weight norms <strong>4× smaller</strong> (‖<i>W</i>‖<sub>F</sub> = 121–129), riding clean EoS (η·<i>S</i><sub>eff</sub> = 2.07, cos = +0.98), and forging <strong>5–9× purer trigonometric addition circuits</strong> (embedding Top-5 DFT = <strong>74.3%</strong>, 2D logit diagonal Fourier share = <strong>34.2%</strong>!). Spherical Frobenius projection acts as exact geometric norm control without weight decay.
    </div>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.e4_f1 }}" alt="Controlled Zero-WD Grokking 6x4 Heatmap and Trajectories" />
    <figcaption>
      <strong>Figure 23 — Controlled zero-weight-decay grokking matrix on Modular Addition mod 67 (6 optimizers × 4 β<sub>1</sub> × 3 seeds, 2,000 full-batch steps).</strong> Left &amp; center: peak test accuracy and Top-5 embedding DFT circuit sparsity heatmaps show GD and Shampoo-2S failing everywhere, RMSProp/SOAP/Muon grokking only at β<sub>1</sub> = 0.95, and Hyperball-Muon sweeping β<sub>1</sub> ∈ {0.50, 0.90, 0.95} up to 100.0%. Right: 3-seed generalization curves at β<sub>1</sub> = 0.90.
    </figcaption>
  </figure>

  <figure>
    <img src="data:image/png;base64,{{ figs.e4_f2 }}" alt="Mechanistic Anatomy of Zero-WD Grokking" />
    <figcaption>
      <strong>Figure 24 — Mechanistic anatomy of zero-WD grokking.</strong> Left: Hyperball-Muon (lime) and Muon (teal) build far cleaner 2D diagonal Fourier addition circuits (16–34%) than RMSProp (3.9%) and SOAP (6.9%) at matching test accuracy. Center: every grokking run shifts into persistent positive-cosine drift (cos &gt; +0.3 to +0.98). Right: weight norm trajectories at β<sub>1</sub> = 0.90.
    </figcaption>
  </figure>

  <!-- ================================================================== -->
  <!-- CHAPTER 7: UNIFIED SYNTHESIS & PRACTICAL PRINCIPLES                -->
  <!-- ================================================================== -->
  <hr class="sep" />
  <div class="prose">
    <h2 id="ch7"><span class="chap-num">Chapter 7</span>Unified Synthesis: What All Eleven Branches Teach Us</h2>
    <p>
      Stepping back across all three experimental waves — 11 branches spanning exact <code>float64</code> spin glasses, coupled DAE/KKT Central Flows, 60k MNIST/Fashion-MNIST, CIFAR-10, and deep Transformers — a single, crystal-clear geometric framework emerges:
    </p>
    <div class="takeaway">
      <strong>The Five Governing Principles of Non-Euclidean Edge of Stability:</strong><br/>
      (1) <strong>Continuous Manifolds Beat Discrete Frustration:</strong> SignGD optimizes over isolated {±1}<sup><i>d</i></sup> corners and traps in local Max-Cut basins (ρ<sub>basin</sub> ≈ 0.85–0.88), whereas unpinned Muon optimizes over smooth <i>O</i>(<i>r</i>) manifolds (a Burer–Monteiro lift) and only traps when singular vectors are pinned.<br/>
      (2) <strong>Three Memory Regimes &amp; One Universal Control Parameter:</strong> Slow Central Flow (β<sub>2</sub> → 1) and fast Power Iteration (β<sub>2</sub> → 0) are both pure period-2 limit cycles separated by a broadband intermediate coupled-memory regime (β<sub>2</sub> ∈ [0.50, 0.88]); breakdown across (ε, η, β<sub>2</sub>) collapses onto active-subspace Gram swing ‖<i>A</i>‖<sub>F</sub> / ‖<i>V̄</i> + ε<i>I</i>‖<sub>F</sub> (<i>R</i><sup>2</sup> = 0.921).<br/>
      (3) <strong>Flatness Bias Is Optimizer-Specific:</strong> RMSProp and SOAP genuinely lower global raw sharpness (λ<sub>max</sub>, Tr(<i>H</i>), <i>S</i><sub>op</sub>), whereas Muon regulates η·<i>S</i><sub>eff</sub> ≈ 2 via gradient nuclear norm even while raw sharpness grows.<br/>
      (4) <strong>Architecture Shields Real Nets From Spin-Glass Frustration:</strong> Even 500× effective-rank inflation (<i>C</i> = 128 random targets) preserves ρ<sub>basin</sub> = 1.000 via PSD Gauss-Newton structure; only deep chaotic unnormalized networks break ρ<sub>basin</sub> (RMSProp → 0.774), and Muon's shallow No-LN advantage reverses cleanly by depth 10.<br/>
      (5) <strong>Spherical Spectral Geometry Replaces Weight Decay for Grokking:</strong> Hyperball-Muon combines fixed-sphere norm control with persistent momentum-polar drift to hit 100.0% zero-WD grokking and 34.2% 2D Fourier circuit purity across β<sub>1</sub> ∈ {0.50, 0.90, 0.95}.
    </div>
  </div>

  <div class="table-box">
    <table>
      <thead>
        <tr>
          <th>Research Question / Track</th>
          <th>Verdict</th>
          <th>Decisive Quantitative Evidence</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>1. Max-Cut Paradox &amp; Spectral Max-Cut</strong></td>
          <td><span class="badge b-ok">Resolved</span></td>
          <td>SignGD traps on 3-spin glass (ρ<sub>basin</sub> = 0.87); pinning singular vectors flips trapping onto Muon (<strong>0.845–0.882 [0.75–0.97]</strong>); unpinned <i>O</i>(4)<sup>10</sup> escapes via Burer–Monteiro rotations (<strong>0.994</strong>).</td>
        </tr>
        <tr>
          <td><strong>2. Valleys, Imbalance &amp; 60k MNIST Flatness</strong></td>
          <td><span class="badge b-nu">Nuanced</span></td>
          <td>Global flatness bias is optimizer-specific (RMSProp λ<sub>max</sub>: 2.3 → 0.40 vs. Muon → 2.99); on rectangular MNIST, SOAP (532.7) &amp; RMSProp (212.6) — not Shampoo-1S (32.2, 95.0% acc) — grow imbalance.</td>
        </tr>
        <tr>
          <td><strong>3. Central Flow ↔ Intermediate β<sub>2</sub> ↔ Power Iter</strong></td>
          <td><span class="badge b-ok">Proven</span></td>
          <td>Coupled 3×3 KKT hits <strong>0.086–0.095</strong> at β<sub>2</sub> = 0.99; intermediate β<sub>2</sub> ∈ [0.50, 0.88] dips Period-2 power to <strong>29.2%</strong> (entropy 0.78); breakdown collapses onto ‖<i>A</i>‖<sub>F</sub>/‖<i>V̄</i>+ε<i>I</i>‖<sub>F</sub> (<strong><i>R</i><sup>2</sup> = 0.921</strong>).</td>
        </tr>
        <tr>
          <td><strong>4. SOAP Two-Timescale &amp; Gauss-Newton</strong></td>
          <td><span class="badge b-ok">Supported</span></td>
          <td>Slowing SOAP refresh from <i>k</i> = 1 to <i>k</i> = 5–50 cuts drift up to <strong>34,000×</strong> while preserving 70–94% exact Gauss-Newton Kronecker overlap and flat κ<sub>10</sub> ≈ 1.1–1.7.</td>
        </tr>
        <tr>
          <td><strong>5. Real-Net Speedup &amp; Clean MSE vs. CE</strong></td>
          <td><span class="badge b-ok">Supported</span></td>
          <td>MSE tasks pin cleanly at η·<i>S</i><sub>eff</sub> = 1.90–2.26 (SOAP 57× lower loss on CIFAR-MSE, 14.7× faster on ICL); CE post-interpolation sawtooth (Muon at 3.1 × 10<sup>−9</sup>) cleanly separated.</td>
        </tr>
        <tr>
          <td><strong>6. Unconfounded Codesign DiD &amp; Depth Scaling</strong></td>
          <td><span class="badge b-nu">Refined</span></td>
          <td>6-LR × 3-seed DiD busts single-LR Split-QKV artifact, confirms CIFAR No-LN + Res boost for Hyperball (+3.9% DiD) &amp; Muon (+2.0%), and proves Muon's No-LN win reverses by depth 10.</td>
        </tr>
        <tr>
          <td><strong>7. Architectural Boundary of Frustration</strong></td>
          <td><span class="badge b-ok">Pinpointed</span></td>
          <td>Wide-Head <i>C</i> = 128 (eff. rank 6,410) stays at ρ<sub>basin</sub> = 1.000; only Depth-8 Chaotic MLP breaks ρ<sub>basin</sub> (RMSProp → <strong>0.774</strong>) while Muon remains at <strong>0.999</strong>.</td>
        </tr>
        <tr>
          <td><strong>8. Controlled Zero-WD Grokking (Mod 67)</strong></td>
          <td><span class="badge b-ok">Settled</span></td>
          <td>GD &amp; Shampoo-2S never grok; RMSProp (95.8%), SOAP (97.7%), Muon (89.4%) grok at β<sub>1</sub> = 0.95; <strong>Hyperball-Muon sweeps β<sub>1</sub> ∈ {0.5, 0.9, 0.95} (91.5–100.0%)</strong> with 4× smaller norms &amp; 34.2% 2D Fourier purity.</td>
        </tr>
      </tbody>
    </table>
  </div>

  <!-- ================================================================== -->
  <!-- COLLAPSIBLE APPENDICES: FULL TABLES, HEALTH & ANOMALIES            -->
  <!-- ================================================================== -->
  <hr class="sep" />
  <div class="prose">
    <h2 id="appendix"><span class="chap-num">Appendix</span>Full Quantitative Tables, Compute Budget &amp; Anomalies</h2>
    <p style="font-size: 0.95rem; color: #64748b;">
      All exact numbers from every branch are preserved below in collapsible tables so you can verify any claim without cluttering the narrative.
    </p>
  </div>

  <details class="appendix" open>
    <summary>Cross-Tier Master Comparison Table (All 3 Tiers Side-by-Side)</summary>
    <div class="table-box">
      <table>
        <thead><tr>{% for c in synth_table.columns %}<th>{{ c | safe }}</th>{% endfor %}</tr></thead>
        <tbody>{% for r in synth_table.rows %}<tr>{% for cell in r %}<td>{{ cell | safe }}</td>{% endfor %}</tr>{% endfor %}</tbody>
      </table>
    </div>
  </details>

  {% for sec in appendix_sections %}
  <details class="appendix">
    <summary>{{ sec.label | safe }} ({{ sec.tables | length }} tables &middot; {{ "%.2f"|format(sec.wall_min) }} min compute)</summary>
    {% for tbl in sec.tables %}
    <h4 style="margin:16px 0 6px;font-size:0.92rem;color:#334155">{{ tbl.title | safe }}</h4>
    <div class="table-box">
      <table>
        <thead><tr>{% for c in tbl.columns %}<th>{{ c | safe }}</th>{% endfor %}</tr></thead>
        <tbody>{% for r in tbl.rows %}<tr>{% for cell in r %}<td>{{ cell | safe }}</td>{% endfor %}</tr>{% endfor %}</tbody>
      </table>
    </div>
    {% endfor %}
  </details>
  {% endfor %}

  <details class="appendix">
    <summary>Run Health, Stretch Goals &amp; Transparent Anomalies Log ({{ anomalies | length }} logged events)</summary>
    <h4 style="margin:14px 0 6px;font-size:0.92rem;color:#334155">Compute Budget &amp; Stretch Goal Completion</h4>
    <div class="table-box">
      <table>
        <thead><tr><th>Branch</th><th>Status</th><th>Wall Time (min)</th><th>Scope &amp; Stretch Goals</th></tr></thead>
        <tbody>
          {% for h in health_rows %}
          <tr>
            <td><code>{{ h.name }}</code></td>
            <td><span class="badge b-ok">Completed</span></td>
            <td>{{ "%.2f"|format(h.wall_min) }}</td>
            <td>{{ h.notes | safe }}</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </div>
    <h4 style="margin:16px 0 6px;font-size:0.92rem;color:#334155">Diverged / Stiff Runs Logged Transparently</h4>
    <div class="table-box">
      <table>
        <thead><tr><th>Branch</th><th>Context</th><th>Step / Info</th><th>Diagnostic</th></tr></thead>
        <tbody>
          {% for a in anomalies %}
          <tr>
            <td><code>{{ a.branch }}</code></td>
            <td>{{ a.context | safe }}</td>
            <td>{{ a.step }}</td>
            <td>{{ a.detail | safe }}</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </div>
  </details>

</article>
</body>
</html>
"""


def main() -> None:
    reports_dir = os.path.join(REPO_ROOT, "reports")
    b1 = json.load(open(os.path.join(reports_dir, "branch1_summary.json")))
    b2 = json.load(open(os.path.join(reports_dir, "branch2_summary.json")))
    b3 = json.load(open(os.path.join(reports_dir, "branch3_summary.json")))
    b4 = json.load(open(os.path.join(reports_dir, "branch4_summary.json")))
    syn = json.load(open(os.path.join(reports_dir, "synthesis.json")))

    with open(os.path.join(reports_dir, "shampoo-training", "paired-scores.csv")) as stream:
        primary = [row for row in csv.DictReader(stream) if row["refresh"] == "4"]
    midpoint_scores = []
    for beta in ("0.99", "0.5"):
        for dataset, label in (("mnist", "MNIST"), ("fashion-mnist", "Fashion-MNIST")):
            runs = [r for r in primary if (r["beta"], r["dataset"]) == (beta, dataset)]
            midpoint_scores.append((label, beta, mean(float(r["original"]) for r in runs),
                                    mean(float(r["corrected"]) for r in runs)))

    figs = {
        "midpoint_errors": b64_img("reports/shampoo-training/paired-errors.png"),
        "b1_f1": b64_img("reports/figures/branch1/fig1_stability_phase_diagram.png"),
        "b1_f2": b64_img("reports/figures/branch1/fig2_maxcut_alignment.png"),
        "b1_f3": b64_img("reports/figures/branch1/fig3_scaled_vs_unscaled_mechanism.png"),
        "b1_f4": b64_img("reports/figures/branch1/fig4_kronecker_mode_convergence.png"),
        "b2_f1": b64_img("reports/figures/branch2/fig1_river_valley_phase_portraits.png"),
        "b2_f2": b64_img("reports/figures/branch2/fig2_singular_value_learning.png"),
        "b2_f3": b64_img("reports/figures/branch2/fig3_hessian_eigenvalue_evolution.png"),
        "b2_f4": b64_img("reports/figures/branch2/fig4_mode_oscillation_heatmaps.png"),
        "b2_f5": b64_img("reports/figures/branch2/fig5_implicit_bias_hyperball.png"),
        "b3_f1": b64_img("reports/figures/branch3/fig1_central_flow_overlay.png"),
        "b3_f2": b64_img("reports/figures/branch3/fig2_beta2_breakdown_curve.png"),
        "b3_f3": b64_img("reports/figures/branch3/fig3_spectral_flattening.png"),
        "b3_f4": b64_img("reports/figures/branch3/fig4_kronecker_alignment.png"),
        "b4_f3": b64_img("reports/figures/branch4/fig3_lanczos_spectra.png"),
        "b4_f4": b64_img("reports/figures/branch4/fig4_real_maxcut_layerwise.png"),
        "b4_f5": b64_img("reports/figures/branch4/fig5_speedup_attribution.png"),
        # Extension & Follow-Up Sprint Figures
        "e1_f1": b64_img("reports/figures/ext1/fig1_mnist_eigenmodes_heatmaps.png"),
        "e1_f2": b64_img("reports/figures/ext1/fig2_mnist_flatness_and_alignment.png"),
        "e1_f3": b64_img("reports/figures/ext1/fig3_pspin_glass_dynamics.png"),
        "e2_f1": b64_img("reports/figures/ext2/fig1_cf_vs_maxcut_handoff.png"),
        "e2_f3": b64_img("reports/figures/ext2/fig3_soap_refresh_and_gn_kronecker.png"),
        "e3_f1": b64_img("reports/figures/ext3/fig1_frustration_dial.png"),
        "e3_f3": b64_img("reports/figures/ext3/fig3_data_structure_ablation.png"),
        "e4_f1": b64_img("reports/figures/ext4/fig1_grokking_controlled_ablation.png"),
        "e4_f2": b64_img("reports/figures/ext4/fig2_grokking_mechanism.png"),
        "e4_f3": b64_img("reports/figures/ext4/fig3_clean_ch4_mse_vs_ce.png"),
        "e5_f1": b64_img("reports/figures/ext5/fig1_spectral_maxcut_spinglass.png"),
        "fu1_f1": b64_img("reports/figures/fu1/fig1_temporal_fft_and_lags.png"),
        "fu1_f2": b64_img("reports/figures/fu1/fig2_three_residuals_and_coupled_cf.png"),
        "fu1_f3": b64_img("reports/figures/fu1/fig3_universal_breakdown_collapse.png"),
        "fu2_f1": b64_img("reports/figures/fu2/fig1_did_interactions.png"),
        "fu2_f2": b64_img("reports/figures/fu2/fig2_depth_scaling_ln.png"),
        "fu2_f3": b64_img("reports/figures/fu2/fig3_frustration_boundary.png"),
    }

    e1 = json.load(open(os.path.join(reports_dir, "ext1_summary.json")))
    e2 = json.load(open(os.path.join(reports_dir, "ext2_summary.json")))
    e3 = json.load(open(os.path.join(reports_dir, "ext3_summary.json")))
    e4 = json.load(open(os.path.join(reports_dir, "ext4_summary.json")))
    e5 = json.load(open(os.path.join(reports_dir, "ext5_summary.json")))
    fu1 = json.load(open(os.path.join(reports_dir, "fu1_summary.json")))
    fu2 = json.load(open(os.path.join(reports_dir, "fu2_summary.json")))

    # Build crisp appendix tables for branches without pre-built 'tables' lists
    e4_grid = e4["part_a_grokking"]["grid"]
    e4_rows = []
    for oname in e4["part_a_grokking"]["optimizers"]:
        row = [oname]
        for b1k in ("0.00", "0.50", "0.90", "0.95"):
            c = e4_grid[oname][b1k]
            row.append(f"{100*(c['peak_te_acc_mean'] or 0):.1f}% (DFT5 {100*(c['emb_top5_mean'] or 0):.0f}%, 2D {100*(c['diag_f2_mean'] or 0):.1f}%)")
        e4_rows.append(row)
    e4_tables = [{
        "title": "Table E4.1: Controlled Zero-WD Grokking Matrix (Mod 67, 3-Seed Mean Peak Test Acc, Top-5 DFT & 2D Fourier Share)",
        "columns": ["Optimizer", "β_1 = 0.00", "β_1 = 0.50", "β_1 = 0.90", "β_1 = 0.95"],
        "rows": e4_rows,
    }]

    e5_rows = []
    for cname, label in [("fixed_quad", "Spectral Max-Cut (Fixed)"), ("changing_3spin", "Spectral Max-Cut (3-Spin)")]:
        for oname in ("gd", "signgd_unscaled", "muon_scaled", "muon_unscaled"):
            r = e5["model1_spectral_maxcut"]["part_1a"][cname][oname]
            e5_rows.append([
                label, oname, f"{r['eta_seff_mean']:.2f}", f"{r['rho_loc_mean']:.3f}",
                f"{r['rho_basin_mean']:.3f} [{r['rho_basin_range'][0]:.2f}–{r['rho_basin_range'][1]:.2f}]",
                f"{r['rho_align_mean']:.3f}", f"{r['sdp_gap_mean']:.3f}",
            ])
    for oname in ("gd", "signgd_unscaled", "muon_scaled", "muon_unscaled"):
        r = e5["model2_nonabelian_o4"]["optimizers"][oname]
        e5_rows.append([
            "Non-Abelian O(4)<sup>10</sup> (3-Body)", oname, f"{r['eta_seff_mean']:.2f}", f"{r['rho_loc_mean']:.3f}",
            f"{r['rho_basin_mean']:.3f} [{r['rho_basin_range'][0]:.2f}–{r['rho_basin_range'][1]:.2f}]",
            f"{r['rho_align_mean']:.3f}", "—",
        ])
    e5_tables = [{
        "title": "Table E5.1: Spectral-Space Max-Cut vs. Non-Abelian O(4)<sup>10</sup> Spin Glass (Exact float64)",
        "columns": ["Model", "Optimizer", "η·S_eff", "ρ_loc", "ρ_basin [min–max]", "ρ_align", "SDP Gap"],
        "rows": e5_rows,
    }]

    fu2_rows = []
    for aname, adata in fu2["part_2c_frustration_boundary"].items():
        for oname in ("signgd_unscaled", "rmsprop", "muon_unscaled"):
            a = adata[oname]
            fu2_rows.append([
                aname, oname, f"{a['eff_rank_mean']:.1f}",
                f"{a['linf_rho_loc_mean']:.2f}", f"{a['linf_rho_basin_mean']:.3f}",
                f"{a['spec_rho_loc_mean']:.2f}", f"{a['spec_rho_basin_mean']:.3f}",
            ])
    fu2_tables = [{
        "title": "Table FU2.1: Architectural Frustration Stress-Test Boundary (3 Seeds Each)",
        "columns": ["Architecture", "Optimizer", "Eff. Rank", "ℓ_∞ ρ_loc", "ℓ_∞ ρ_basin", "Spec ρ_loc", "Spec ρ_basin"],
        "rows": fu2_rows,
    }]

    all_branches = [
        ("exp/maxcut-paradox", "Branch 1 — Tier 1 Exact Quadratics (Max-Cut Paradox)", b1),
        ("exp/river-valley-bias", "Branch 2 — Tier 2 River Valleys & Deep Linear MF", b2),
        ("exp/shampoo-beta2-sweep", "Branch 3 — Shampoo β₂ → 0 Bridge & Central Flow ODE", b3),
        ("exp/real-landscapes", "Branch 4 — Tier 3 Real Neural Networks (CIFAR-10 & Transformers)", b4),
        ("exp/mnist-eigenmodes-and-pspin", "Track 1 — 60k MNIST Eigenmodes, Flatness Bias & Changing 3-Spin Glass", e1),
        ("exp/cf-to-maxcut-handoff", "Track 2 — Central Flow ↔ Max-Cut Handoff & SOAP Refresh Sweep", e2),
        ("exp/codesign-feasibility", "Track 3 — Frustration Dial, Architecture & Data-Structure Codesign", {
            "wall_minutes": e3["elapsed_seconds"] / 60.0,
            "health_notes": "Frustration dial (5 alphas x 5 seeds, float64 d=80) + 37 architecture runs + 24 data-structure runs on H100 (0 anomalies).",
            "tables": [], "anomalies": e3.get("anomalies", []),
        }),
        ("exp/grokking-and-clean-ch4", "Track 4 — Controlled 6×4×3 Zero-WD Grokking & Clean Ch. 4 Separation", {
            "wall_minutes": e4["elapsed_seconds"] / 60.0,
            "health_notes": "72 full-batch 2,000-step Mod-67 zero-WD runs (6 opts x 4 beta1 x 3 seeds) + 20 clean MSE vs CE runs (0 anomalies).",
            "tables": e4_tables, "anomalies": e4.get("anomalies", []),
        }),
        ("exp/spectral-maxcut-spinglass", "Track 5 — Exact Spectral-Space Max-Cut & Non-Abelian O(4)<sup>10</sup> Spin Glass", {
            "wall_minutes": e5["elapsed_seconds"] / 60.0,
            "health_notes": "15-seed Spectral Max-Cut (fixed & changing 3-spin), 6-point c<sub>off</sub> escape dial, and 12-seed Non-Abelian O(4)<sup>10</sup> spin glass (exact float64).",
            "tables": e5_tables, "anomalies": [],
        }),
        ("exp/intermediate-memory-regime", "Follow-Up 1 — Intermediate Coupled-Memory Regime FFT/Lags & Universal Collapse", {
            "wall_minutes": fu1["elapsed_seconds"] / 60.0,
            "health_notes": "144 fine 12-point beta2 runs (MNIST & Fashion-MNIST, 3 seeds, FFT + lags + coupled 3x3 KKT solver) + 36 (eps x eta x beta2) collapse runs.",
            "tables": [], "anomalies": [],
        }),
        ("exp/arch-interaction-and-frustration-boundary", "Follow-Up 2 — Unconfounded 6-LR DiD, Depth 2/6/10 Scaling & Frustration Boundary", {
            "wall_minutes": fu2["elapsed_seconds"] / 60.0,
            "health_notes": "Full 6-LR x 3-seed DiD on ICL & CIFAR-MLP (MSE + Peak-Val-Acc CE), depth 2/6/10 LN scaling, and 5-architecture frustration boundary.",
            "tables": fu2_tables, "anomalies": [],
        }),
    ]

    appendix_sections = []
    health_rows = []
    anomalies = []
    total_wall = 0.0

    for bname, label, bdata in all_branches:
        w = float(bdata.get("wall_minutes", 0.0))
        total_wall += w
        appendix_sections.append(
            {
                "label": label,
                "wall_min": w,
                "tables": [fmt_table(t) for t in bdata.get("tables", [])],
            }
        )
        health_rows.append(
            {
                "name": bname,
                "wall_min": w,
                "notes": format_math_html(bdata.get("health_notes", "")),
            }
        )
        for a in bdata.get("anomalies", []):
            anomalies.append(
                {
                    "branch": bname,
                    "context": format_math_html(a.get("context", "")),
                    "step": a.get("step", ""),
                    "detail": format_math_html(a.get("detail", "")),
                }
            )

    html = Template(NARRATIVE_HTML).render(
        generated_at=datetime.datetime.now().strftime("%Y-%m-%d %H:%M %Z"),
        total_wall_minutes=total_wall,
        figs=figs,
        midpoint_scores=midpoint_scores,
        synth_table=fmt_table(syn["synthesis_table"]),
        appendix_sections=appendix_sections,
        health_rows=health_rows,
        anomalies=anomalies,
    )

    out_path = os.path.join(reports_dir, "index.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Generated narrative report {out_path} ({os.path.getsize(out_path)/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()
