"""Self-contained static HTML morning briefing generator (offline-safe formatted math & base64 PNGs)."""

from __future__ import annotations

from typing import Any, Dict, List
import base64
import datetime
import os
import re
from jinja2 import Template


def format_math_html(text: str) -> str:
    """Convert raw ASCII/LaTeX-like math tokens into crisp, offline-safe HTML typography.

    Preserves existing HTML tags (like <code>, <strong>, <em>) and never touches URLs or attributes.
    """
    if not text or not isinstance(text, str):
        return "" if text is None else str(text)

    # Split on existing HTML tags so we only format text segments
    parts = re.split(r"(<[^>]+>)", text)
    out: List[str] = []
    in_code = False
    for part in parts:
        if part.startswith("<") and part.endswith(">"):
            low = part.lower()
            if low.startswith("<code"):
                in_code = True
            elif low.startswith("</code"):
                in_code = False
            out.append(part)
            continue
        if in_code:
            out.append(part)
            continue

        s = part

        # Common multi-character mathematical expressions first
        replacements = [
            # Scientific notation 10^-15, 10^7, 10^37, 10^14
            (r"10\^\{?([−\-+]?\d+)\}?", r"10<sup>\1</sup>"),
            # Norms ||...||_* , ||...||_F , ||...||_1 , ||...||_2
            (r"\|\|([^|]+)\|\|_\{?([A-Za-z0-9*∞]+)\}?", r"‖\1‖<sub>\2</sub>"),
            # Matrix/operator powers: P^{-1/2}, P_t^{-1/2}, P_0^{-1}, H̃_t, etc.
            (r"P_0\^\{-1\}", "<i>P</i><sub>0</sub><sup>−1</sup>"),
            (r"P_t\^\{-1/2\}", "<i>P</i><sub>t</sub><sup>−1/2</sup>"),
            (r"P_t\^\{-1\}", "<i>P</i><sub>t</sub><sup>−1</sup>"),
            (r"P\^\{-1/2\}", "<i>P</i><sup>−1/2</sup>"),
            (r"P\^\{-1\}", "<i>P</i><sup>−1</sup>"),
            # Specific common compound symbols
            (r"S_eff", "<i>S</i><sub>eff</sub>"),
            (r"S_∞", "<i>S</i><sub>∞</sub>"),
            (r"S_op", "<i>S</i><sub>op</sub>"),
            (r"E_CF", "<i>E</i><sub>CF</sub>"),
            (r"ΔP_t", "Δ<i>P</i><sub>t</sub>"),
            (r"ρ_align", "ρ<sub>align</sub>"),
            (r"ρ_linf", "ρ<sub>∞</sub>"),
            (r"ρ_op", "ρ<sub>op</sub>"),
            (r"λ_max", "λ<sub>max</sub>"),
            (r"λ_min", "λ<sub>min</sub>"),
            (r"κ_10", "κ<sub>10</sub>"),
            (r"H_final", "<i>H</i><sub>final</sub>"),
            (r"H_row", "<i>H</i><sub>row</sub>"),
            (r"H_col", "<i>H</i><sub>col</sub>"),
            (r"H_\{22\}", "<i>H</i><sub>22</sub>"),
            (r"H̃_t", "<i>H̃</i><sub>t</sub>"),
            (r"H̃", "<i>H̃</i>"),
            (r"L̂_t", "<i>L̂</i><sub>t</sub>"),
            (r"R̂_t", "<i>R̂</i><sub>t</sub>"),
            (r"L_T", "<i>L</i><sub>T</sub>"),
            (r"L_0", "<i>L</i><sub>0</sub>"),
            (r"W_ODE", "<i>W</i><sub>ODE</sub>"),
            (r"W_1", "<i>W</i><sub>1</sub>"),
            (r"W_2", "<i>W</i><sub>2</sub>"),
            (r"Q_L", "<i>Q</i><sub>L</sub>"),
            (r"Q_R", "<i>Q</i><sub>R</sub>"),
            (r"g_0", "<i>g</i><sub>0</sub>"),
            (r"g_t", "<i>g</i><sub>t</sub>"),
            (r"G_t", "<i>G</i><sub>t</sub>"),
            (r"u_t", "<i>u</i><sub>t</sub>"),
            (r"u_\{t-1\}", "<i>u</i><sub>t−1</sub>"),
            (r"u_\{t−1\}", "<i>u</i><sub>t−1</sub>"),
            (r"δw_t", "δ<i>w</i><sub>t</sub>"),
            (r"v_k", "<i>v</i><sub>k</sub>"),
            (r"σ_init", "σ<sub>init</sub>"),
            (r"t_90%", "<i>t</i><sub>90%</sub>"),
            (r"û\^T", "<i>û</i><sup>T</sup>"),
            (r"W_1\^T", "<i>W</i><sub>1</sub><sup>T</sup>"),
            (r"W_2\^T", "<i>W</i><sub>2</sub><sup>T</sup>"),
            # Generic braced subscripts/superscripts: X_{abc}, X^{abc}
            (r"([A-Za-zα-ωΑ-ΩρλκβησΔ])_\{([^}]+)\}", r"\1<sub>\2</sub>"),
            (r"([A-Za-zα-ωΑ-ΩρλκβησΔ])\^\{([^}]+)\}", r"\1<sup>\2</sup>"),
            # Generic clean single-token subscripts like x_1, y_2, beta_1, t_k
            (r"\b([A-Za-zα-ωΑ-Ωρλκβησ])_([0-9kijn]+)\b", r"\1<sub>\2</sub>"),
            # Clean arrows and minus signs inside math contexts
            (r"->", "→"),
            (r"\|<([^>]+)>\|²", r"|⟨\1⟩|<sup>2</sup>"),
            (r"\|<([^>]+)>\|\^2", r"|⟨\1⟩|<sup>2</sup>"),
            (r"\|\|", "‖"),
            # Clean unicode superscripts/subscripts in labels
            (r"β₁", "β<sub>1</sub>"),
            (r"β₂", "β<sub>2</sub>"),
            (r"κ₁₀", "κ<sub>10</sub>"),
            (r"λ₁", "λ<sub>1</sub>"),
            (r"λ₂", "λ<sub>2</sub>"),
            (r"λ₁₅", "λ<sub>15</sub>"),
            (r"σ₁", "σ<sub>1</sub>"),
            (r"σ₂", "σ<sub>2</sub>"),
            (r"σ₃", "σ<sub>3</sub>"),
            (r"σ₄", "σ<sub>4</sub>"),
            (r"σ₅", "σ<sub>5</sub>"),
            (r"σ₆", "σ<sub>6</sub>"),
            (r"σ₈", "σ<sub>8</sub>"),
            (r"y₁", "<i>y</i><sub>1</sub>"),
            (r"y₂", "<i>y</i><sub>2</sub>"),
            (r"R₀", "<i>R</i><sub>0</sub>"),
            (r"L₀", "<i>L</i><sub>0</sub>"),
            (r"W₁", "<i>W</i><sub>1</sub>"),
            (r"W₂", "<i>W</i><sub>2</sub>"),
        ]
        for pat, rep in replacements:
            s = re.sub(pat, rep, s)
        out.append(s)

    return "".join(out)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Morning Research Briefing — Edge of Stability &amp; Preconditioner Geometry</title>
<style>
  :root {
    --bg: #f8fafc;
    --card: #ffffff;
    --ink: #0f172a;
    --ink-soft: #334155;
    --muted: #64748b;
    --border: #e2e8f0;
    --accent: #2563eb;
    --accent-soft: #eff6ff;
    --ok-bg: #dcfce7;
    --ok-fg: #166534;
    --warn-bg: #fef3c7;
    --warn-fg: #92400e;
    --bad-bg: #fee2e2;
    --bad-fg: #991b1b;
    --pend-bg: #f1f5f9;
    --pend-fg: #64748b;
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.65;
    font-size: 15.5px;
  }
  header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #f8fafc;
    padding: 32px 32px 22px;
    border-bottom: 4px solid var(--accent);
    position: sticky;
    top: 0;
    z-index: 50;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.18);
  }
  .header-inner { max-width: 1240px; margin: 0 auto; }
  header h1 { margin: 0 0 6px; font-size: 1.7rem; letter-spacing: -0.02em; }
  header .subtitle { color: #cbd5e1; font-size: 0.94rem; margin: 0 0 14px; }
  .meta-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 18px;
    font-size: 0.83rem;
    color: #94a3b8;
    margin-bottom: 14px;
  }
  nav { display: flex; flex-wrap: wrap; gap: 8px; }
  nav a {
    color: #e2e8f0;
    text-decoration: none;
    background: rgba(255,255,255,0.10);
    padding: 6px 13px;
    border-radius: 6px;
    font-size: 0.84rem;
    font-weight: 500;
    transition: background 0.15s;
  }
  nav a:hover { background: rgba(255,255,255,0.24); }
  main {
    max-width: 1240px;
    margin: 0 auto;
    padding: 28px 24px 80px;
  }
  section {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 28px 32px;
    margin-bottom: 28px;
    box-shadow: 0 2px 6px rgba(15,23,42,0.04);
    scroll-margin-top: 150px;
  }
  h2 {
    margin: 0 0 16px;
    font-size: 1.42rem;
    border-bottom: 2px solid var(--border);
    padding-bottom: 10px;
    color: #0f172a;
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  h3 { margin: 24px 0 10px; font-size: 1.1rem; color: #1e293b; }
  p { margin: 8px 0 14px; color: var(--ink-soft); }
  sub, sup { font-size: 0.74em; line-height: 0; position: relative; vertical-align: baseline; }
  sup { top: -0.45em; }
  sub { bottom: -0.25em; }
  .badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.01em;
  }
  .badge-supported { background: var(--ok-bg); color: var(--ok-fg); }
  .badge-nuanced { background: var(--warn-bg); color: var(--warn-fg); }
  .badge-refuted { background: var(--bad-bg); color: var(--bad-fg); }
  .badge-pending { background: var(--pend-bg); color: var(--pend-fg); }

  /* Plain-English Story Cards */
  .tldr-box {
    background: linear-gradient(90deg, #eff6ff 0%, #f8fafc 100%);
    border-left: 5px solid var(--accent);
    padding: 16px 20px;
    border-radius: 0 8px 8px 0;
    margin: 14px 0 20px;
  }
  .tldr-label {
    font-size: 0.76rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--accent);
    margin-bottom: 5px;
  }
  .question-line {
    font-size: 1.02rem;
    font-weight: 600;
    color: #0f172a;
    margin: 0 0 12px;
  }
  .findings-list {
    margin: 10px 0 18px;
    padding-left: 22px;
  }
  .findings-list li {
    margin-bottom: 10px;
    color: var(--ink-soft);
  }
  .findings-list li strong { color: #0f172a; }
  .takeaway-pill {
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 12px 0 18px;
    color: #14532d;
    font-size: 0.95rem;
  }

  /* Glossary Grid */
  .glossary-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 12px;
    margin: 14px 0 8px;
  }
  .glossary-card {
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    font-size: 0.88rem;
  }
  .glossary-term {
    font-weight: 700;
    color: #0f172a;
    font-size: 0.94rem;
    margin-bottom: 4px;
  }
  .glossary-desc { color: var(--ink-soft); margin: 0; line-height: 1.48; }

  /* Color Legend */
  .palette-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 12px 0 16px;
    font-size: 0.83rem;
  }
  .swatch {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 6px;
    font-weight: 500;
  }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }

  /* Tables */
  .table-wrap { overflow-x: auto; margin: 12px 0 22px; border: 1px solid var(--border); border-radius: 8px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.88rem; margin: 0; }
  th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { background: #f1f5f9; font-weight: 700; color: #1e293b; white-space: nowrap; }
  tbody tr:nth-child(even) td { background: #fafbfd; }
  tbody tr:hover td { background: #eff6ff; }
  tbody tr:last-child td { border-bottom: none; }

  /* Figures */
  .fig-stack { display: flex; flex-direction: column; gap: 20px; margin: 18px 0; }
  .fig-card {
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    background: #ffffff;
  }
  .fig-card img { width: 100%; height: auto; display: block; border-radius: 6px; }
  .fig-title { font-weight: 700; color: #0f172a; margin-top: 10px; font-size: 0.96rem; }
  .fig-caption { margin-top: 4px; font-size: 0.88rem; color: var(--muted); }

  /* Synthesis Cards */
  .synth-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 16px;
    margin: 16px 0 22px;
  }
  .synth-card {
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px 20px;
  }
  .synth-card h4 { margin: 0 0 8px; color: #0f172a; font-size: 1.02rem; }
  .synth-card p { margin: 0; font-size: 0.92rem; line-height: 1.6; }

  details {
    margin-top: 10px;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 14px;
    background: #f8fafc;
  }
  summary { cursor: pointer; font-weight: 600; color: #1e293b; font-size: 0.92rem; }
  code { background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 0.86em; color: #0f172a; }
  .empty-state {
    color: var(--muted);
    font-style: italic;
    padding: 14px;
    background: #f8fafc;
    border: 1px dashed #cbd5e1;
    border-radius: 6px;
  }
</style>
</head>
<body>
<header>
  <div class="header-inner">
    <h1>Edge of Stability &amp; Preconditioner Geometry Beyond SGD/Adam</h1>
    <div class="subtitle">Overnight Research Briefing — Plain-English Takeaways, Formatted Math &amp; Interactive Evidence</div>
    <div class="meta-bar">
      <span>Generated: {{ generated_at }}</span>
      <span>Branches Completed: {{ completed_branches | length }} / 4</span>
      <span>Total Compute: {{ "%.1f"|format(total_wall_minutes) }} min (H100 + float64)</span>
    </div>
    <nav>
      <a href="#cheat-sheet">0. Quick Guide</a>
      <a href="#executive-summary">1. Executive Summary</a>
      <a href="#branch-1">2.1 Max-Cut Paradox</a>
      <a href="#branch-2">2.2 River Valleys &amp; Deep Linear</a>
      <a href="#branch-3">2.3 Shampoo β<sub>2</sub> &amp; Central Flow</a>
      <a href="#branch-4">2.4 Real Neural Nets</a>
      <a href="#synthesis">3. Big Picture</a>
      <a href="#health">4. Health &amp; Next Steps</a>
    </nav>
  </div>
</header>

<main>
  <section id="cheat-sheet">
    <h2>0. 30-Second Cheat Sheet (How to Read Every Metric)</h2>
    <p>Every experiment compares Euclidean <strong>GD</strong> against coordinate-wise (<strong>SignGD</strong>, <strong>RMSProp</strong>) and matrix-aware optimizers (<strong>Muon</strong>, <strong>Shampoo-1S/2S</strong>, <strong>SOAP</strong>, <strong>Hyperball</strong>) under strictly full-batch deterministic training. Here is what the 6 recurring symbols mean in plain English:</p>
    <div class="glossary-grid">
      <div class="glossary-card">
        <div class="glossary-term">η · <i>S</i><sub>eff</sub> — Effective Sharpness</div>
        <p class="glossary-desc">Measures curvature along the actual update direction, scaled by step size η. When <strong>η · <i>S</i><sub>eff</sub> ≈ 2.0</strong>, the optimizer is sitting right on the <strong>Edge of Stability (EoS)</strong>.</p>
      </div>
      <div class="glossary-card">
        <div class="glossary-term">ρ<sub>align</sub> (ρ<sub>∞</sub> / ρ<sub>op</sub>) — Worst-Case Alignment</div>
        <p class="glossary-desc">A <code>0</code> to <code>1</code> score: how close is the actual curvature hit by the update to the worst-case possible bound? <strong>1.0</strong> = worst-case bound is tight; <strong>0.5</strong> = huge slack.</p>
      </div>
      <div class="glossary-card">
        <div class="glossary-term">cos(<i>u</i><sub>t</sub>, <i>u</i><sub>t−1</sub>) — Update Reversal</div>
        <p class="glossary-desc">Angle between consecutive steps. <strong>−1.0</strong> = bouncing back and forth across a valley wall (period-2 zigzag). Near <strong>0</strong> or <strong>+</strong> = gliding forward without reversing.</p>
      </div>
      <div class="glossary-card">
        <div class="glossary-term">κ<sub>10</sub>(<i>H̃</i><sub>t</sub>) — Spectral Conditioning</div>
        <p class="glossary-desc">Ratio of the 1st to 10th largest curvature eigenvalue after preconditioning (λ<sub>1</sub> / λ<sub>10</sub>). <strong>Closer to 1.0</strong> = rounder, flatter landscape = faster learning.</p>
      </div>
      <div class="glossary-card">
        <div class="glossary-term"><i>E</i><sub>CF</sub>(β<sub>2</sub>) — Central Flow ODE Error</div>
        <p class="glossary-desc">Relative distance between the smooth continuous-time ODE prediction and the real discrete optimizer's average trajectory. <strong>Lower</strong> = smooth ODE theory holds.</p>
      </div>
      <div class="glossary-card">
        <div class="glossary-term">Δ<i>P</i><sub>t</sub> — Preconditioner Drift</div>
        <p class="glossary-desc">How much the preconditioner changes from one step to the next. Tiny (<code>0.02</code>) = slowly varying; huge (<code>&gt; 1</code>) = flickering every step, breaking ODE assumptions.</p>
      </div>
    </div>
    <div class="palette-strip">
      <span class="swatch"><span class="dot" style="background:#475569"></span>GD (Baseline)</span>
      <span class="swatch"><span class="dot" style="background:#ea580c"></span>SignGD</span>
      <span class="swatch"><span class="dot" style="background:#2563eb"></span>RMSProp</span>
      <span class="swatch"><span class="dot" style="background:#dc2626"></span>Muon (Exact SVD)</span>
      <span class="swatch"><span class="dot" style="background:#0d9488"></span>Shampoo-1S</span>
      <span class="swatch"><span class="dot" style="background:#7c3aed"></span>Shampoo-2S</span>
      <span class="swatch"><span class="dot" style="background:#16a34a"></span>SOAP</span>
      <span class="swatch"><span class="dot" style="background:#db2777"></span>Hyperball</span>
    </div>
  </section>

  <section id="executive-summary">
    <h2>1. Executive Summary &amp; Hypothesis Scorecard</h2>
    {% if executive_bullets %}
    <div class="tldr-box">
      <div class="tldr-label">The Overnight Headline — 4 Takeaways in 60 Seconds</div>
      <ul class="findings-list" style="margin-bottom:0">
        {% for b in executive_bullets %}
        <li>{{ b | safe }}</li>
        {% endfor %}
      </ul>
    </div>
    {% elif executive_summary %}
    <div class="tldr-box">{{ executive_summary | safe }}</div>
    {% endif %}

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Hypothesis Tested</th>
            <th>Branch</th>
            <th>Verdict</th>
            <th>Plain-English Result &amp; Numbers</th>
          </tr>
        </thead>
        <tbody>
          {% for row in scorecard %}
          <tr>
            <td><strong>{{ row.hypothesis | safe }}</strong></td>
            <td><code>{{ row.branch }}</code></td>
            <td><span class="badge badge-{{ row.verdict_class }}">{{ row.verdict }}</span></td>
            <td>{{ row.evidence | safe }}</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </div>
  </section>

  {% for b in branches %}
  <section id="{{ b.anchor }}">
    <h2>{{ b.title | safe }} <span class="badge badge-{{ b.status_class }}">{{ b.status_label }}</span></h2>
    {% if b.completed %}
      {% if b.story %}
        <p class="question-line">Question: {{ b.story.question | safe }}</p>
        <div class="tldr-box">
          <div class="tldr-label">Short Answer</div>
          {{ b.story.tldr | safe }}
        </div>
        <ul class="findings-list">
          {% for pt in b.story.bullets %}
          <li>{{ pt | safe }}</li>
          {% endfor %}
        </ul>
        {% if b.story.takeaway %}
        <div class="takeaway-pill"><strong>Why this matters:</strong> {{ b.story.takeaway | safe }}</div>
        {% endif %}
      {% else %}
        <div class="tldr-box">{{ b.interpretation | safe }}</div>
      {% endif %}

      {% if b.figures %}
      <h3>Figures</h3>
      <div class="fig-stack">
        {% for fig in b.figures %}
        <div class="fig-card">
          <img src="data:image/png;base64,{{ fig.b64 }}" alt="{{ fig.title }}" />
          <div class="fig-title">{{ fig.title | safe }}</div>
          <div class="fig-caption">{{ fig.caption | safe }}</div>
        </div>
        {% endfor %}
      </div>
      {% endif %}

      {% for tbl in b.tables %}
      <h3>{{ tbl.title | safe }}</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>{% for col in tbl.columns %}<th>{{ col | safe }}</th>{% endfor %}</tr>
          </thead>
          <tbody>
            {% for r in tbl.rows %}
            <tr>{% for cell in r %}<td>{{ cell | safe }}</td>{% endfor %}</tr>
            {% endfor %}
          </tbody>
        </table>
      </div>
      {% endfor %}
    {% else %}
      <div class="empty-state">Branch <code>{{ b.branch_name }}</code> has not completed yet.</div>
    {% endif %}
  </section>
  {% endfor %}

  <section id="synthesis">
    <h2>3. Putting It All Together: Synthetic Toys → Real Neural Nets</h2>
    {% if synthesis_cards %}
    <div class="synth-grid">
      {% for card in synthesis_cards %}
      <div class="synth-card">
        <h4>{{ card.title | safe }}</h4>
        <p>{{ card.body | safe }}</p>
      </div>
      {% endfor %}
    </div>
    {% elif synthesis_paragraphs %}
      {% for p in synthesis_paragraphs %}<p>{{ p | safe }}</p>{% endfor %}
    {% endif %}

    {% if synthesis_table %}
    <h3>{{ synthesis_table.title | safe }}</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>{% for col in synthesis_table.columns %}<th>{{ col | safe }}</th>{% endfor %}</tr>
        </thead>
        <tbody>
          {% for r in synthesis_table.rows %}
          <tr>{% for cell in r %}<td>{{ cell | safe }}</td>{% endfor %}</tr>
          {% endfor %}
        </tbody>
      </table>
    </div>
    {% endif %}
  </section>

  <section id="health">
    <h2>4. Run Health, Stretch Goals, Anomalies &amp; Next Steps</h2>
    <h3>Compute Budget &amp; Stretch Goals</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Branch</th>
            <th>Status</th>
            <th>Wall Time (min)</th>
            <th>What Ran</th>
          </tr>
        </thead>
        <tbody>
          {% for h in health_rows %}
          <tr>
            <td><code>{{ h.name }}</code></td>
            <td><span class="badge badge-{{ h.status_class }}">{{ h.status }}</span></td>
            <td>{{ "%.2f"|format(h.wall_min) }}</td>
            <td>{{ h.notes | safe }}</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </div>

    <details>
      <summary>Transparent Anomalies &amp; Stiffness Log ({{ anomalies | length }} logged events — click to expand)</summary>
      {% if anomalies %}
      <div class="table-wrap" style="margin-top:12px">
        <table>
          <thead>
            <tr>
              <th>Branch</th>
              <th>Run Context</th>
              <th>Step / Info</th>
              <th>What Happened</th>
            </tr>
          </thead>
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
      {% else %}
      <p>No anomalies logged.</p>
      {% endif %}
    </details>

    {% if followups %}
    <h3>Top 3 Recommended Follow-Up Experiments</h3>
    <ol class="findings-list">
      {% for f in followups %}
      <li><strong>{{ f.title | safe }}:</strong> {{ f.detail | safe }}</li>
      {% endfor %}
    </ol>
    {% endif %}
  </section>
</main>
</body>
</html>
"""


def encode_png_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def _fmt_table(tbl: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "title": format_math_html(tbl["title"]),
        "columns": [format_math_html(c) for c in tbl["columns"]],
        "rows": [[format_math_html(str(cell)) for cell in row] for row in tbl["rows"]],
    }


def render_report(
    manifest: Dict[str, Any],
    output_path: str = "reports/index.html",
) -> str:
    """Render self-contained HTML briefing with crisp offline HTML math formatting."""
    branches_ctx = []
    for b in manifest.get("branches", []):
        b_copy = dict(b)
        b_copy["title"] = format_math_html(b_copy["title"])
        b_copy["interpretation"] = format_math_html(b_copy.get("interpretation", ""))
        if b_copy.get("story"):
            st = b_copy["story"]
            b_copy["story"] = {
                "question": format_math_html(st.get("question", "")),
                "tldr": format_math_html(st.get("tldr", "")),
                "bullets": [format_math_html(x) for x in st.get("bullets", [])],
                "takeaway": format_math_html(st.get("takeaway", "")),
            }
        figs = []
        for fig in b.get("figures", []):
            title_f = format_math_html(fig["title"])
            cap_f = format_math_html(fig.get("caption", ""))
            if "b64" in fig:
                figs.append({"title": title_f, "caption": cap_f, "b64": fig["b64"]})
            elif "path" in fig and os.path.exists(fig["path"]):
                figs.append(
                    {
                        "title": title_f,
                        "caption": cap_f,
                        "b64": encode_png_base64(fig["path"]),
                    }
                )
        b_copy["figures"] = figs
        b_copy["tables"] = [_fmt_table(t) for t in b.get("tables", [])]
        branches_ctx.append(b_copy)

    scorecard_ctx = [
        {
            **row,
            "hypothesis": format_math_html(row["hypothesis"]),
            "evidence": format_math_html(row["evidence"]),
        }
        for row in manifest.get("scorecard", [])
    ]

    synth_cards_ctx = [
        {
            "title": format_math_html(c["title"]),
            "body": format_math_html(c["body"]),
        }
        for c in manifest.get("synthesis_cards", [])
    ]

    health_ctx = [
        {**h, "notes": format_math_html(h["notes"])}
        for h in manifest.get("health_rows", [])
    ]

    anomalies_ctx = [
        {
            **a,
            "context": format_math_html(a["context"]),
            "detail": format_math_html(a["detail"]),
        }
        for a in manifest.get("anomalies", [])
    ]

    followups_ctx = [
        {
            "title": format_math_html(f["title"]),
            "detail": format_math_html(f["detail"]),
        }
        for f in manifest.get("followups", [])
    ]

    synth_tbl = manifest.get("synthesis_table")
    template = Template(HTML_TEMPLATE)
    html = template.render(
        generated_at=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S %Z"),
        completed_branches=[b["branch_name"] for b in branches_ctx if b.get("completed")],
        total_wall_minutes=manifest.get("total_wall_minutes", 0.0),
        executive_summary=format_math_html(manifest.get("executive_summary", "")),
        executive_bullets=[format_math_html(x) for x in manifest.get("executive_bullets", [])],
        scorecard=scorecard_ctx,
        branches=branches_ctx,
        synthesis_cards=synth_cards_ctx,
        synthesis_paragraphs=[format_math_html(p) for p in manifest.get("synthesis_paragraphs", [])],
        synthesis_table=_fmt_table(synth_tbl) if synth_tbl else None,
        health_rows=health_ctx,
        anomalies=anomalies_ctx,
        followups=followups_ctx,
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    return output_path
