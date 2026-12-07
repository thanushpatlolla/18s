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
    return {
        "title": format_math_html(tbl["title"]),
        "columns": [format_math_html(c) for c in tbl["columns"]],
        "rows": [[format_math_html(str(cell)) for cell in row] for row in tbl["rows"]],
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
      <a href="#ch1">1. Max-Cut Paradox</a>
      <a href="#ch2">2. Inside the Valley</a>
      <a href="#ch3">3. Central Flow → Muon</a>
      <a href="#ch4">4. Real Neural Nets</a>
      <a href="#ch5">5. Conclusions</a>
      <a href="#appendix">Data Tables</a>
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
      <span><strong>Regime:</strong> Strictly full-batch deterministic (float64 Tiers 1–2, float32 + float64 Lanczos Tier 3)</span>
      <span><strong>Total Compute:</strong> {{ "%.1f"|format(total_wall_minutes) }} min (4 branches + both stretch goals)</span>
    </div>
  </div>
</header>

<article>

  <div class="abstract-box">
    <div class="label">Executive Summary</div>
    <p>
      In standard gradient descent (GD), full-batch neural network training follows a now-classic script: curvature grows steadily until the top Hessian eigenvalue reaches 2/η, where weights enter a period-2 back-and-forth oscillation right on the <strong>Edge of Stability (EoS)</strong>. Modern matrix-aware optimizers — <strong>Muon</strong> (exact SVD polar factor), <strong>Shampoo</strong>, and <strong>SOAP</strong> — consistently train networks far faster than GD and Adam, yet their Edge-of-Stability geometry has remained largely mysterious.
    </p>
    <p>
      To understand what actually happens, we designed four connected experiments spanning exact quadratics, curved 2D/3D valleys, deep linear matrix factorization, nonlinear MLPs, CIFAR-10 ConvNets, and Tiny Pre-LN Transformers. Across every tier, we tracked exact directional sharpness, full/Lanczos preconditioned spectra, worst-case non-Euclidean bounds, oscillation modes, and continuous-time Central Flow ODEs. Four clear findings emerge:
    </p>
  </div>

  <div class="stat-strip">
    <div class="stat-card">
      <div class="stat-num">57% → 92%</div>
      <div class="stat-label"><strong>Dynamic Self-Alignment:</strong> Real networks start unaligned like spin-glasses, then self-align to 90–92% of worst-case spectral curvature at EoS.</div>
    </div>
    <div class="stat-card">
      <div class="stat-num">6–15× Faster</div>
      <div class="stat-label"><strong>Spectral Flattening:</strong> SOAP (24 steps) and Muon (53) beat GD (352) on Transformers by flattening preconditioned κ<sub>10</sub> down to 1.2–2.2.</div>
    </div>
    <div class="stat-card">
      <div class="stat-num">0.21 → 0.63</div>
      <div class="stat-label"><strong>Central Flow Breakdown:</strong> Coupled 1-Sided Shampoo ODE tracks discrete training at β<sub>2</sub> ≥ 0.99, then breaks smoothly into Muon as drift surges 200×.</div>
    </div>
    <div class="stat-card">
      <div class="stat-num">88.0% Grok</div>
      <div class="stat-label"><strong>Zero Weight Decay Surprise:</strong> On Modular Addition mod 67, Momentum-Muon stays on a non-reversing edge (cos = +0.79) and groks while baselines stall at 13–29%.</div>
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
      <strong>Chapter 1 Takeaway:</strong> Real neural network Hessians are <em>not</em> nicely aligned at initialization — they start out looking just like frustrated spin-glasses (57–66% alignment). Instead, <strong>Edge-of-Stability dynamics actively rotate gradients into 90–92% alignment with worst-case spectral curvature</strong>, rescuing Islamov et al.'s worst-case sharpness bound in real deep learning.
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

  <!-- ================================================================== -->
  <!-- CHAPTER 4: REAL NEURAL NETWORKS ON H100                            -->
  <!-- ================================================================== -->
  <div class="prose">
    <h2 id="ch4"><span class="chap-num">Chapter 4</span>Real Neural Networks: Speedup, Non-Reversing Edges &amp; a Grokking Breakthrough</h2>
    <p>
      Finally, we brought the entire optimizer suite to real full-batch neural networks on the H100 GPU (47 runs, zero divergences, float32 forward/backward with exact float64 top-20 Lanczos spectra and exact SVD): three CIFAR-10 benchmarks (MLP with MSE, MLP with Cross-Entropy, and a 2-layer ConvNet with Cross-Entropy) plus two 2-layer Pre-LN Transformer tasks — <strong>In-Context Linear Regression</strong> (our primary task, including Hyperball-Muon) and <strong>Modular Addition mod 67</strong> (stretch task, trained with zero weight decay).
    </p>

    <h3>CIFAR-10: textbook EoS pinning and a massive ConvNet win for SOAP &amp; Muon</h3>
    <p>
      On CIFAR-10 MLP with MSE loss (Figure 15, top row), every single optimizer pins cleanly onto η·<i>S</i><sub>eff</sub> = 2.0, and final training loss follows a strict spectral-flattening hierarchy: <strong>SOAP</strong> (0.0004, 22× lower than GD) &gt; <strong>Shampoo-2S</strong> (0.0011) ≈ <strong>Muon</strong> (0.0013) &gt; <strong>Shampoo-1S</strong> (0.0021) &gt; <strong>RMSProp</strong> (0.0053) &gt; <strong>GD</strong> (0.0090) &gt; <strong>SignGD</strong> (0.0187).
    </p>
    <p>
      On the <strong>CIFAR-10 ConvNet</strong> with Cross-Entropy (bottom row), matrix preconditioning delivers a major generalization jump as well: <strong>SOAP</strong> drives training loss to <code>0.0000</code> and reaches <strong>51.8% test accuracy</strong> (+6.9 points over GD at 44.9%, +6.3 points over RMSProp at 45.5%), with Shampoo-1S (49.9%) and Muon (49.0%) close behind. And look closely at the crimson Muon curve on CIFAR MLP-CE (middle row, rightmost column): after dropping loss to 10<sup>−8</sup>, Muon settles onto a completely <strong>non-reversing edge (cos = −0.07)</strong> while SignGD keeps bouncing at −0.87.
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.b4_f1 }}" alt="CIFAR-10 Full-Batch Dashboards" />
    <figcaption>
      <strong>Figure 15 — Full-batch CIFAR-10 dashboards (MLP-MSE, MLP-CE, ConvNet-CE) at β<sub>1</sub> = 0.</strong> Top row (MSE): textbook η·<i>S</i><sub>eff</sub> = 2.0 pinning across all 7 optimizers, with SOAP and Shampoo-2S/Muon cutting loss 7–22× below GD. Middle row (MLP-CE): Muon (crimson) enters a non-reversing edge (cos ≈ −0.07). Bottom row (ConvNet-CE): SOAP (green) drops loss 5 orders of magnitude below baselines and jumps to 51.8% test accuracy in under 200 steps.
    </figcaption>
  </figure>

  <div class="prose">
    <h3>Tiny Pre-LN Transformers: 6–15× speedup, non-reversing edges, and zero-weight-decay grokking</h3>
    <p>
      On <strong>In-Context Linear Regression</strong> (Figure 16, top row), matrix preconditioners leave GD in the dust. To drop training loss by 90%, GD needs <strong>352 steps</strong>; RMSProp needs 82; while <strong>SOAP takes just 24 steps</strong> (14.7× faster; 23 with momentum), Shampoo-1S takes 46, Muon takes 53 (32 with momentum), Shampoo-2S takes 60, and our stretch goal <strong>Hyperball-Muon takes 61 steps</strong> — while improving test MSE over unconstrained Muon (<code>0.333</code> vs <code>0.373</code>) and flattening κ<sub>10</sub> from 2.7 down to 1.8.
    </p>
    <p>
      Look at the top-right panel of Figure 16 (Update Reversal Cosine). On the Transformer, GD, RMSProp, and Shampoo-2S all lock rigidly into period-2 bouncing (cos = −0.93 to −1.00). <strong>Muon (cos = −0.69), Hyperball-Muon (−0.70), and SOAP (−0.78) refuse to bounce straight back</strong> — and with momentum (β<sub>1</sub> = 0.9), Muon sits right at the exact Edge of Stability (η·<i>S</i><sub>eff</sub> = 2.03) with <strong>cos = +0.04</strong> (zero reversal!).
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.b4_f2 }}" alt="Tiny Transformer Dashboards" />
    <figcaption>
      <strong>Figure 16 — Tiny 2-Layer Pre-LN Transformer dashboards: In-Context Linear Regression (top) and Modular Addition mod 67 (bottom).</strong> Top right: GD, RMSProp, and Shampoo-2S lock at cos = −1.00, while Muon, Hyperball-Muon, and SOAP ride significantly less-reversing trajectories at η·<i>S</i><sub>eff</sub> ≈ 2.0–2.3. Bottom right: on Modular Addition, GD/RMSProp/Shampoo-2S collapse to terminal zero-curvature memorization (cos = +1.00, η·<i>S</i><sub>eff</sub> = 0), while Muon stays active (cos = −0.22 at β<sub>1</sub> = 0; +0.79 at β<sub>1</sub> = 0.9).
    </figcaption>
  </figure>

  <div class="prose">
    <div class="surprise">
      <strong>The Overnight Surprise — Grokking Without Weight Decay:</strong> On our stretch task, <strong>Modular Addition (<i>a</i> + <i>b</i>) mod 67</strong> trained for 2,000 full-batch steps with <em>zero</em> weight decay, every β<sub>1</sub> = 0 optimizer memorized the training set to 100%, dropped into the flat zero-curvature softmax tail (η·<i>S</i><sub>eff</sub> ≈ 0), and stalled at <strong>12.9–28.6%</strong> test accuracy. By contrast, <strong>Muon with momentum (β<sub>1</sub> = 0.9)</strong> remained in a persistent, non-reversing Edge-of-Stability state (η·<i>S</i><sub>eff</sub> = 5.27, cos = +0.79) and <strong>grokked all the way to 88.0% test accuracy</strong> — without a single drop of weight decay!
    </div>

    <h3>Closing the loop: proving that spectral flattening drives the speedup</h3>
    <p>
      Why do SOAP, Shampoo-2S, and Muon beat GD so decisively on real networks? Figures 17 and 18 tie the whole story together. Across CIFAR-10 and the Transformer, float64 Lanczos spectra show SOAP and Shampoo-2S maintaining flat top-20 curvature profiles (κ<sub>10</sub> ≈ 1.2–2.0) while SignGD spikes up to κ<sub>10</sub> ≈ 4–39. When we scatter every optimizer across all four real-network tasks (Figure 18), a clean law appears: <strong>every fast-converging run clusters tightly in the low-κ<sub>10</sub>, high-effective-rank corner</strong>.
    </p>
  </div>

  <figure>
    <img src="data:image/png;base64,{{ figs.b4_f3 }}" alt="Top-20 Lanczos Spectra on Real Networks" />
    <figcaption>
      <strong>Figure 17 — Float64 Lanczos top-20 preconditioned spectra across CIFAR-10 and the ICL Transformer.</strong> Top row: SOAP (green) and Shampoo-2S (purple) hold κ<sub>10</sub>(<i>H̃</i>) tightly near 1.2–2.0 throughout training, while SignGD (orange) spikes wildly. Bottom row: final normalized eigenvalue decay curves confirm that matrix preconditioners keep the top 20 curvature directions much flatter than GD.
    </figcaption>
  </figure>

  <figure>
    <img src="data:image/png;base64,{{ figs.b4_f5 }}" alt="Convergence Speedup Attribution" />
    <figcaption>
      <strong>Figure 18 — Speedup attribution across all four core Tier-3 neural network tasks.</strong> Plotting early log-loss reduction rate against preconditioned condition ratio κ<sub>10</sub> (left) and effective rank (right) confirms that matrix preconditioners' 6–15× speedup maps directly onto flatter conditioning (κ<sub>10</sub> ≈ 1.2–2.2) and broader spectral rank (17.5–19.5 out of 20).
    </figcaption>
  </figure>

  <!-- ================================================================== -->
  <!-- CHAPTER 5: SYNTHESIS, LIMITATIONS & NEXT STEPS                     -->
  <!-- ================================================================== -->
  <hr class="sep" />
  <div class="prose">
    <h2 id="ch5"><span class="chap-num">Chapter 5</span>What It All Means &mdash; And What To Do Next</h2>
    <p>
      Stepping back across all four tiers of experiments, a single coherent picture replaces the scattered folklore around modern optimizers:
    </p>
    <div class="takeaway">
      <strong>The Unified Mechanism:</strong> Matrix-aware optimizers accelerate real neural networks for three reinforcing reasons: (1) they align strongly with empirical Hessian row/column blocks (68–97% overlap even on nonlinear nets), flattening κ<sub>10</sub> down to 1.2–2.2; (2) they equalize singular-mode speeds so small features no longer wait behind giant leading modes; and (3) on Transformers, spectral-norm updates escape GD's period-2 back-and-forth trap, gliding along a non-reversing loss-neutral edge while EoS dynamics automatically align gradients to 90–92% of the worst-case spectral bound.
    </div>
  </div>

  <div class="table-box">
    <table>
      <thead>
        <tr>
          <th>Hypothesis</th>
          <th>Verdict</th>
          <th>Core Finding in One Line</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>1. Max-Cut Paradox &amp; Many Edges</strong></td>
          <td><span class="badge b-nu">Nuanced</span></td>
          <td>Spin-Glass alignment drops to 59% (surviving to <strong>1.17×</strong> of 2/<i>S</i><sub>∞</sub> across 25 seeds; non-Kronecker Muon to 1.05×), RMSProp shows a 2× fractal band of "many edges," and <strong>real neural nets self-align to 90–92% at EoS</strong>.</td>
        </tr>
        <tr>
          <td><strong>2. River-Valley Excitation &amp; Implicit Bias</strong></td>
          <td><span class="badge b-ok">Supported</span></td>
          <td>SignGD/RMSProp excite sleeping valley modes 100% (GD damps to 10<sup>−79</sup>); matrix methods invert singular-value ordering; Shampoo-1S breaks layer balance (2.40) while Shampoo-2S beats GD (0.11).</td>
        </tr>
        <tr>
          <td><strong>3. 1-Sided Shampoo Central Flow &amp; β<sub>2</sub> → 0</strong></td>
          <td><span class="badge b-ok">Supported</span></td>
          <td>Coupled <i>d</i>=512 ODE tracks Shampoo-1S smoothly at β<sub>2</sub> ≥ 0.99 (<i>E</i><sub>CF</sub> = 0.215, zero stiffness) and breaks monotonically into Muon (0.627 at β<sub>2</sub> = 0.1) as drift Δ<i>P</i><sub>t</sub> jumps 200×.</td>
        </tr>
        <tr>
          <td><strong>4. Real-Net Flattening &amp; Non-Reversing Edge</strong></td>
          <td><span class="badge b-ok">Supported</span></td>
          <td>6–15× Transformer speedup tracks flat κ<sub>10</sub> (1.2–2.2); Muon rides a non-reversing edge (cos = −0.69 / +0.04 vs GD −1.00) and <strong>groks Mod-Add mod 67 to 88.0% with zero weight decay</strong>.</td>
        </tr>
      </tbody>
    </table>
  </div>

  <div class="prose">
    <h3>Three Sharpest Follow-Up Experiments</h3>
    <ol class="next-steps">
      <li>
        <strong>Dissect Zero-Weight-Decay Grokking under Momentum-Muon:</strong> Sweep β<sub>1</sub> ∈ {0.0, 0.5, 0.9, 0.95} across Muon, Hyperball-Muon, Shampoo-2S, and SOAP on Modular Addition mod 67 with zero weight decay, measuring Fourier circuit sparsity and Hessian nullspace drift to prove whether Muon's non-reversing edge (cos = +0.79) acts as an implicit spectral-norm regularizer that induces grokking.
      </li>
      <li>
        <strong>Implicit Stiff-ODE Central Flow for RMSProp &amp; Two-Sided Shampoo:</strong> Replace explicit RK4 with an L-stable implicit Rosenbrock/Radau solver (eliminating RMSProp's ε = 10<sup>−12</sup> initial coordinate stiffness) and extend Central Flow to coupled Two-Sided Shampoo (evolving <i>L̂</i> and <i>R̂</i> jointly) to derive Shampoo-2S's exact layer-balancing advantage theoretically.
      </li>
      <li>
        <strong>Exact-SVD vs. Newton-Schulz Muon &amp; Mini-Batch Noise:</strong> Compare our exact-SVD Muon against 5-step Newton-Schulz Muon and sweep batch size <i>B</i> ∈ {64, 256, 1024, full} on CIFAR-10 ConvNet and the ICL Transformer to test whether polynomial approximation error or SGD noise disrupts the 90–92% self-alignment and non-reversing edge.
      </li>
    </ol>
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
    <summary>{{ sec.label }} ({{ sec.tables | length }} tables &middot; {{ "%.2f"|format(sec.wall_min) }} min compute)</summary>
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
        "b4_f1": b64_img("reports/figures/branch4/fig1_cifar_dashboards.png"),
        "b4_f2": b64_img("reports/figures/branch4/fig2_transformer_dashboards.png"),
        "b4_f3": b64_img("reports/figures/branch4/fig3_lanczos_spectra.png"),
        "b4_f4": b64_img("reports/figures/branch4/fig4_real_maxcut_layerwise.png"),
        "b4_f5": b64_img("reports/figures/branch4/fig5_speedup_attribution.png"),
    }

    all_branches = [
        ("exp/maxcut-paradox", "Branch 1 — Tier 1 Exact Quadratics (Max-Cut Paradox)", b1),
        ("exp/river-valley-bias", "Branch 2 — Tier 2 River Valleys & Deep Linear MF", b2),
        ("exp/shampoo-beta2-sweep", "Branch 3 — Shampoo β₂ → 0 Bridge & Central Flow ODE", b3),
        ("exp/real-landscapes", "Branch 4 — Tier 3 Real Neural Networks (CIFAR-10 & Transformers)", b4),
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
