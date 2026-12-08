"""The pruned deck: only the slides that survived review. Self-contained; does not touch build_slides.py (another session edits it).

Kept: setup, the expected frozen-vs-real sweep on MNIST, central flow applied to Shampoo with the toy-model points, frozen vs derived on the quadratic.
Cut as weak or uninformative: one-step gain in the middle regime, forecast vs simple guess (32-step horizon), frozen edge ratio offset,
no-memory path, 512-parameter linear network, summary slide.
Usage: python build_final_slides.py  ->  shampoo-final-slides.html, SPEAKER_NOTES_FINAL.md
"""
import csv, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "report"))
from figure_data import arch

A = arch(); BETAS = [0., .25, .5, .75, .9, .99, .999]; NETS = A["order"]
BLUE, RED, INK, GREY, PAPER, CARD = "#4c7a9c", "#c9623f", "#1d1c1a", "#6f6a62", "#ece7de", "#f4f0ea"
bl = lambda b: "0" if b == 0 else ("%g" % b).lstrip("0")
cell = lambda n, b: A["cells"][n]["%g" % b]
col = lambda b, k: [abs(cell(n, b)[k]) for n in NETS]
med = lambda x: float(np.median(x))
fmt = lambda v: f"{v:.0f}" if v >= 10 else f"{v:.1f}" if v >= 2 else f"{v:.2f}"
rng = lambda x: f"{fmt(min(x))}–{fmt(max(x))}"


def chart(w, h, y0, y1, yticks, series, labels, ylabel, xnum=None, linear=False):
    """series: (points, colour, width, opacity); points are (x, y). x is a category index unless xnum = (lo, hi, ticks)."""
    L, R, T, B = 96, 30, 20, 64; X0, X1, Y0, Y1 = L, w - R, h - B, T
    fx = (lambda v: X0 + (X1 - X0) * (v - xnum[0]) / (xnum[1] - xnum[0])) if xnum else (lambda i: X0 + (X1 - X0) * (i + .5) / len(BETAS))
    fy = (lambda v: Y0 + (v - y0) / (y1 - y0) * (Y1 - Y0)) if linear else (lambda v: Y0 + (math.log(min(max(v, y0), y1)) - math.log(y0)) / (math.log(y1) - math.log(y0)) * (Y1 - Y0))
    o = [f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" xmlns="http://www.w3.org/2000/svg" font-family="Avenir Next, Avenir, Helvetica Neue, sans-serif">']
    for t in yticks:
        o.append(f'<line x1="{X0}" x2="{X1}" y1="{fy(t):.1f}" y2="{fy(t):.1f}" stroke="#d9d2c6"/><text x="{X0 - 12}" y="{fy(t) + 7:.1f}" text-anchor="end" font-size="20" fill="{GREY}">{"" if linear else "×"}{t:g}</text>')
    if not linear:
        o.append(f'<line x1="{X0}" x2="{X1}" y1="{fy(1):.1f}" y2="{fy(1):.1f}" stroke="{INK}" stroke-width="2" stroke-dasharray="7 6"/>')
    o.append(f'<line x1="{X0}" x2="{X0}" y1="{Y0}" y2="{Y1}" stroke="{INK}" stroke-width="2"/><line x1="{X0}" x2="{X1}" y1="{Y0}" y2="{Y0}" stroke="{INK}" stroke-width="2"/>')
    for i, t in enumerate(xnum[2] if xnum else BETAS):
        o.append(f'<text x="{fx(t if xnum else i):.1f}" y="{Y0 + 28}" text-anchor="middle" font-size="21" fill="{INK}">{bl(t)}</text>')
    o.append(f'<text x="{(X0 + X1) / 2:.1f}" y="{h - 6}" text-anchor="middle" font-size="20" fill="{GREY}">memory β₂</text>')
    o.append(f'<text transform="translate(24 {(Y0 + Y1) / 2:.1f}) rotate(-90)" text-anchor="middle" font-size="20" fill="{GREY}">{ylabel}</text>')
    for pts, colour, width, opacity in series:
        o.append(f'<polyline points="{" ".join(f"{fx(x):.1f},{fy(y):.1f}" for x, y in pts)}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-opacity="{opacity}" stroke-linejoin="round" stroke-linecap="round"/>')
        if width >= 4:
            o += [f'<circle cx="{fx(x):.1f}" cy="{fy(y):.1f}" r="7" fill="{colour}" stroke="{PAPER}" stroke-width="2.5"/>' for x, y in pts]
    for x, y, text, colour, dx, dy, anchor in labels:
        o.append(f'<text x="{fx(x) + dx:.1f}" y="{fy(y) + dy:.1f}" text-anchor="{anchor}" font-size="22" fill="{colour}">{text}</text>')
    return "".join(o) + "</svg>"


m = lambda t: f'<span class="math">{t}</span>'
ul = lambda items: '<ul class="plain">' + "".join(f"<li>{x}</li>" for x in items) + "</ul>"
frozen = {b: col(b, "frozen") for b in BETAS}; live = {b: col(b, "live_min") for b in BETAS}
thin = lambda k, c: [(list(enumerate(abs(cell(n, b)[k]) for b in BETAS)), c, 1.6, .5) for n in NETS]
bold = lambda d, c: (list(enumerate(med(d[b]) for b in BETAS)), c, 4.5, 1)
agree = max(abs(f / l - 1) for f, l in zip(frozen[.99], live[.99]))
assert agree < .15 and min(frozen[0.]) > 5 and max(live[0.]) < 1.2

TOY = HERE.parents[2] / "optimizer-geometry-eos" / "results" / "damped-boundary"
rows = [r for r in csv.DictReader(open(TOY / "cpu64.csv")) if r["size"] == "1e-05" and r["d"] == "0.0" and r["rotation"] == "0.0" and r["kind"] == "pulse" and float(r["beta"]) >= .35]
qlive = sorted((float(r["beta"]), float(r["shape_gain"])) for r in rows if r["mode"] == "full")
qfrozen = sorted((float(r["beta"]), float(r["shape_gain"])) for r in rows if r["mode"] == "frozen")
worst_live = max(abs(g - (4 * b - 1)**2) for b, g in qlive)
assert len(qlive) == len(qfrozen) == 10 and worst_live < 1e-5 and max(abs(g - 9) for _, g in qfrozen) < 1e-4
dims = list(csv.DictReader(open(TOY / "dimensions.csv"))); worst = max(float(r["eigen_error"]) for r in dims)
assert len(dims) == 105 and worst < 6.1e-7

bands = ("early", "middle", "late")
flow = [float(np.mean([cell(n, b)["bands"][g]["central"] for n in NETS for g in bands])) for b in BETAS]
best = [float(np.mean([min(cell(n, b)["bands"][g]["smooth"], cell(n, b)["bands"][g]["velocity"], 1) for n in NETS for g in bands])) for b in BETAS]
assert flow[3] < best[3] - .1 and flow[5] < best[5] - .1 and flow[1] > best[1] + .2 and flow[0] > best[0] + .5

slides = [
    dict(title="We trained a few small networks on MNIST to see if we can predict how the optimizer behaves",
         body=ul(['Shampoo, one-sided, per layer: ' + m('V<sub>t+1</sub> = β<sub>2</sub>V<sub>t</sub> + (1 − β<sub>2</sub>) G<sub>t</sub>G<sub>t</sub><sup>⊤</sup>, &nbsp; W<sub>t+1</sub> = W<sub>t</sub> − η (V<sub>t+1</sub> + εI)<sup>−1/2</sup> G<sub>t</sub>'),
                  f"We tune β₂, and sweep over several sizes of network (from {min(A['parameters'].values()):,} to {max(A['parameters'].values()):,} parameters) and several values of β₂ (from {bl(min(BETAS))} to {bl(max(BETAS))}).",
                  "β₂ = 0 is Muon without momentum."]),
         say="One-sided Shampoo, full-batch MNIST, 2,048 steps. Nine fully connected networks with one, two and four hidden layers (tanh, SiLU, ReLU), two seeds. "
             "Each β₂ gets the learning rate that makes its first step the same size as at β₂ = .99, so β₂ and learning rate change together."),
    dict(title="Expected: the frozen preconditioner is correct when 1 − β<sub>2</sub> ≪ 1",
         body=chart(1040, 390, .5, 26, [1, 3, 10], thin("frozen", RED) + thin("live_min", BLUE) + [bold(frozen, RED), bold(live, BLUE)],
                    [(2, med(frozen[.5]), "preconditioner frozen", RED, 40, -26, "start"), (3, med(live[.75]), "real optimizer", BLUE, 0, 46, "middle")], "one-step gain")
              + ul(["Assuming the preconditioner is frozen is accurate for high β₂ and inaccurate for low β₂."]),
         say="One-step gain: how much one optimizer step amplifies a small perturbation of the weights, worst direction. Frozen: memory held fixed. Real: exact derivative of the full step on weights and memory. "
             f"Thick lines are medians of nine networks, thin lines each network. At β₂ = .99 frozen and real agree within {agree:.0%} on every network. At β₂ = 0 frozen is ×{rng(frozen[0.])} and real is ×{rng(live[0.])}. Both ends are expected."),
    dict(title="Central flow applied to Shampoo, checked on a toy model",
         body='<div class="formula"><div>½ [(G + D)(G + D)<sup>⊤</sup> + (G − D)(G − D)<sup>⊤</sup>] = GG<sup>⊤</sup> + DD<sup>⊤</sup></div></div>'
              + chart(1040, 270, .1, 14, [.1, 1, 9], [(qfrozen, RED, 4.5, 1), (qlive, BLUE, 4.5, 1)],
                      [(.45, 9, "preconditioner frozen: ×9", RED, 0, 32, "middle"), (.5, .5, "derived and measured: (4β₂ − 1)²", BLUE, 0, 40, "middle")], "growth after one bounce", xnum=(.33, .62, [.35, .4, .45, .5, .55, .6]))
              + ul(["Toy loss landscape: Shampoo's weights bounce between two points while its memory stays constant.",
                    "We derived when a small disturbance shrinks or grows after one bounce. The measurements match.",
                    "Freezing the memory gives the wrong answer (×9 at every β₂), even though the memory is constant on the undisturbed bounce."]),
         say="Identity: the gradient bounces between G + D and G − D; the bounce cancels in the average gradient but stays in the memory. For two-sided Shampoo the column memory gains DᵀD the same way. From Cohen and Damian, central flows, Appendix A.5. "
             "Plot: 2×2 quadratic with curvatures 1 and 2, one-sided Shampoo, zero damping. Same nudge in both curves, a small pulse on the off-diagonal weight followed for two steps (one full bounce). Blue: real optimizer, memory updating. Red: memory held fixed. "
             f"Ten values of β₂ from .35 to .6, float64; measured gain differs from (4β₂ − 1)² by at most {worst_live:.0e}. Rectangular cases 2×4, 3×3, 3×4, 4×2: {len(dims)} checks, largest eigenvalue error {worst:.1e}. "
             "Be precise if asked: the plot is for one-sided Shampoo only, and the gain formula comes from linearizing the two-step update around the bounce, in the same spirit as the central flow analysis but not an output of the flow itself. "
             "It verifies algebra on a model we wrote down. On two MNIST networks the real bounce does not satisfy the toy assumptions once β₂ > 0, so it does not transfer yet."),
    dict(title="On MNIST the forecast helps when memory is long and fails when memory is short",
         body=chart(1040, 340, 0, 1.15, [0, .5, 1], [(list(enumerate(best)), GREY, 4.5, 1), (list(enumerate(flow)), BLUE, 4.5, 1)],
                    [(1, flow[1], "our forecast", BLUE, 0, -18, "middle"), (0, best[0], "best simple guess", GREY, 0, 34, "start")], "forecast error", linear=True)
              + ul(["We ran the forecast on all nine networks. Error = how far the predicted weights are from the real ones, relative to how far the weights moved (0 is perfect).",
                    "The toy bounce does not carry over: once β₂ > 0 the real bounce is larger than the toy model allows and its directions mix."]),
         say="Forecast: the central flow integrated 32 steps ahead from the true state at 24 points in training, nine networks, two seeds; error is the miss divided by the distance the weights actually moved. Our forecast: "
             + ", ".join(f"{bl(b)}: {v:.2f}" for b, v in zip(BETAS, flow)) + ". Best simple guess (best of a straight line through the last 16 steps, the flow without the oscillation term, and no movement, picked after the fact): " + ", ".join(f"{bl(b)}: {v:.2f}" for b, v in zip(BETAS, best))
             + ". Limits to state plainly: 32 steps is short next to the memory time at β₂ = .99; even where the forecast is ahead its error is 0.3 to 0.6; at β₂ = .999 nothing oscillates. "
             "Toy check on MNIST (tanh 16 and tanh 2×64, one seed, three late points): at β₂ = .25 to .99 the largest bounce amplitude is 1.1 to 3.3 times the toy maximum, directions mix by 10–59%, and the toy stability bound calls all 30 first-layer cases unstable although every run trains stably."),
]
CSS = """html { background: #d8d2c7; } body { margin: 0; padding: 24px 0 60px; font-family: "Avenir Next", Avenir, "Helvetica Neue", sans-serif; color: %(INK)s; }
.wrap { width: min(1280px, 96vw); aspect-ratio: 16 / 9; margin: 0 auto 10px; position: relative; overflow: hidden; background: %(PAPER)s; }
.slide { width: 1280px; height: 720px; transform-origin: 0 0; position: absolute; left: 0; top: 0; display: flex; flex-direction: column; align-items: center; padding: 34px 70px 30px; box-sizing: border-box; }
h1 { font-family: Charter, "Iowan Old Style", Georgia, serif; font-weight: 400; font-size: 40px; line-height: 1.15; margin: 0 0 14px; text-align: center; text-wrap: balance; max-width: 1120px; } h1 sub { font-size: .6em; }
.body { flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center; width: 100%%; }
.lead { font-size: 28px; margin: 0 0 14px; } ul.plain { font-size: 23px; line-height: 1.4; max-width: 1020px; margin: 6px 0 0; padding-left: 26px; } ul.plain li { margin-bottom: 9px; }
.math { font-family: Charter, 'Iowan Old Style', Georgia, serif; font-style: italic; white-space: nowrap; }
.formula { border-left: 4px solid %(BLUE)s; background: %(CARD)s; padding: 14px 25px; margin: 0 0 8px; } .formula > div { font: 28px/1.35 Charter, Georgia, serif; }
.notes { width: min(1280px, 96vw); margin: 0 auto 44px; font-size: 15px; line-height: 1.5; color: #3b3832; } .notes b { letter-spacing: .04em; font-size: 13px; }
@page { size: 1280px 720px; margin: 0; }
@media print { html { background: none; } body { padding: 0; } .notes { display: none; } .wrap { width: 1280px; margin: 0; break-after: page; } .slide { transform: none !important; } }""" % dict(INK=INK, PAPER=PAPER, BLUE=BLUE, CARD=CARD)
JS = "const fit = () => document.querySelectorAll('.wrap').forEach(w => { w.firstElementChild.style.transform = 'scale(' + w.clientWidth / 1280 + ')'; }); addEventListener('resize', fit); fit();"
html = ['<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Shampoo: final slides</title><style>' + CSS + "</style></head><body>"]
notes = ["# Speaker notes: Shampoo (final slides)\n"]
for i, s in enumerate(slides, 1):
    html.append(f'<div class="wrap"><section class="slide" id="s{i}"><h1>{s["title"]}</h1><div class="body">{s["body"]}</div></section></div><div class="notes"><b>SAY</b> {s["say"]}</div>')
    notes.append(f"## {i}. {s['title'].replace('<sub>', '').replace('</sub>', '')}\n\nSAY: {s['say']}\n")
html.append("<script>" + JS + "</script></body></html>")
(HERE / "shampoo-final-slides.html").write_text("".join(html)); (HERE / "SPEAKER_NOTES_FINAL.md").write_text("\n".join(notes))
print("wrote", len(slides), "slides")
