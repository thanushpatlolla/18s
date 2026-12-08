# Presentation Story Guide (`slides/narrative.md`)

Welcome! This document explains **the story we want to tell from Slide 1 to Slide 14** so anyone on the team (or any AI agent helping edit the deck) can make the slides sharper, clearer, and more intuitive without losing the thread.

---

## The Big Story in 30 Seconds

In standard Gradient Descent (GD), the **Edge of Stability (EoS)** is simple: training bounces back and forth along the single steepest curvature direction until sharpness settles at $2/\eta$.

Modern deep learning does **not** use plain GD — it uses coordinate-wise adaptive optimizers (**SignGD / RMSProp / Adam**) and matrix optimizers (**Muon / Shampoo / SOAP**). When you change the geometry of the optimizer, **two fascinating puzzles appear**, and our talk connects them into one unified picture:

1. **The Geometry / Max-Cut Puzzle (Slides 2–10):**
   - Finding the steepest curvature for SignGD is literally solving an **NP-hard spin glass (Max-Cut)**!
   - On frustrated spin glasses, SignGD gets trapped on smaller local peaks ("**Many Edges of Stability**"), while Muon escapes using smooth matrix rotations (unless you artificially lock its singular directions).
   - On **real neural networks**, nobody gets trapped — not because of clean data, but because a neural network's Hessian is dominated by a positive sum-of-squares term (**Gauss–Newton** $J^\top J$).
   - Riding EoS gives **optimizer-specific flatness bias** (RMSProp genuinely flattens everything; unscaled Muon balances gradient norm), while **flattening the preconditioned curvature spectrum** is what gives Muon & SOAP a **6–15× speedup**.
2. **The Memory / Central Flow Puzzle (Slides 11–14):**
   - Adaptive optimizers (RMSProp, Shampoo) have a second-moment memory parameter $\beta_2$.
   - When memory is slow ($\beta_2 \to 1$), oscillations average out into a smooth ODE (**Central Flow**).
   - When memory is turned off ($\beta_2 \to 0$), Shampoo becomes **Muon** and RMSProp becomes **SignGD** (discrete Max-Cut / Power Iteration).
   - Right in the middle ($\beta_2 \in [0.50, 0.88]$), **neither limit works**: delayed preconditioner feedback creates a genuinely distinct broadband chaotic regime — governed by one universal scaling ratio ($R^2 = 0.921$).

---

## Style Rules for Editing These Slides

Our audience is a **general ML class seeing these ideas for the first time**. Please keep these guardrails when editing:

- **One clear idea + one big visual per slide.** If a figure has 6 tiny subplots with 8pt labels, do *not* paste it onto a slide — either give it a full slide to breathe, or draw a clean, big-font presentation graphic from the exact numbers in `reports/*_summary.json`.
- **Plain English over internal codewords.** Never drop terms like `rho_basin`, `pinning`, `PSD Gauss-Newton`, or `eigenvector rotation 0.70` onto a slide without immediately showing what they mean in everyday words and a picture.
- **Minimal on-slide text; put deep details in `<aside class="notes">`.** Aim for 1 punchy headline + 1 short subtitle + visual callouts. Let the speaker tell the nuance!
- **No raw LaTeX in `slides/index.html`.** Use clean HTML (`<i>&beta;</i><sub>2</sub>`, `<sup>`, `<sub>`, Unicode symbols) and inside `<svg><text>` always use `<tspan>` (never HTML `<em>` or `<strong>` inside `<svg>`, which breaks SVG parsing).

---

## Slide-by-Slide Storyboard

### Part I · Optimizers & Multi-Mode Oscillations (Slides 1–4)

#### Slide 1 — Title & Roadmap
- **Goal:** Set the stage cleanly in 15 seconds: we're looking beyond SGD/Adam at how matrix optimizers behave at the Edge of Stability through two lenses — *Max-Cut Geometry* and *Central Flows*.

#### Slide 2 — Every Optimizer Is Steepest Descent in a Different Norm Ball
- **Goal:** Give the class the one geometric picture they need for the entire talk.
- **Intuition to communicate:**
  - **GD** steps inside a smooth $\ell_2$ sphere → one unique steepest direction.
  - **SignGD / RMSProp / Adam** step inside an $\ell_\infty$ box → snaps to $2^d$ **sharp discrete corners** ($\pm 1$).
  - **Muon / Shampoo / SOAP** step inside a matrix spectral ball → sets every singular value to $1$ ($UV^\top$), moving on a **smooth manifold of orthogonal rotations** $O(m)$.
  - **The $\beta_2 \to 0$ bridge:** Turning off adaptive memory turns `RMSProp → SignGD` and `Shampoo-1S → Muon` *identically*.
- **Plant a seed for Slide 7:** Point out the shape difference — discrete corners vs. smooth rotations!

#### Slide 3 — Qualitative Picture (1/2): Learning & Oscillations (Figure 7)
- **Visual:** Full-width `reports/figures/branch2/fig2_singular_value_learning.png` (16×16 deep linear matrix factorization).
- **Goal:** Let the class *see* the difference in oscillation behavior with their own eyes.
- **Intuition to communicate:**
  - Look at **GD** (top-left): the largest singular value $\sigma_1$ shoots up and slams into massive vertical oscillations, while $\sigma_2 \dots \sigma_8$ sit slow and staggered.
  - Look at **Muon** (top-right) and **Shampoo / SOAP** (bottom): all singular values rise together in lockstep, with crisp, small, synchronized oscillations across every mode!

#### Slide 4 — Qualitative Picture (2/2): Which Directions Are Oscillating?
- **Visual:** Full-width `reports/figures/branch2/fig4_mode_oscillation_heatmaps.png`.
- **Goal:** Reinforce Slide 3 from an eigenvector view.
- **Intuition to communicate:**
  - **GD** is pitch black everywhere except a single bright yellow laser beam at Mode 1.
  - **SignGD, RMSProp, Shampoo & SOAP** light up 15–30 directions simultaneously because preconditioning equalizes their curvatures.

---

### Part II · Spin Glasses, Max-Cut & Real Neural Networks (Slides 5–10)

#### Slide 5 — Finding Generalized Sharpness Is Literally Solving a Spin Glass (Max-Cut)
- **Goal:** Make the mathematical equivalence unmistakably clear, AND immediately answer *"Wait, why does finding EoS even matter?"*
- **Intuition to communicate:**
  - Put the two formulas right on top of each other:
    - SignGD sharpness: $S_\infty(H) = \max_{v \in \{\pm 1\}^d} v^\top H v$
    - Ising spin-glass energy: $-E(s) = \sum_{i,j} H_{ij}\, s_i s_j$ ($s_i \in \{\pm 1\}$)
  - Negative couplings ($H_{ij} < 0$) want neighbors to have opposite signs. In a triangle, you can't satisfy all three edges (**frustration**) — so finding the worst-case sharpness is **NP-hard Max-Cut**!
  - **Why it matters (Right panel):** Bouncing back and forth along direction $\hat{u}$ creates a 2-step average drift proportional to $-\nabla L(w) - \frac{1}{2}\delta^2 \nabla_w(\hat{u}^\top H(w) \hat{u})$. That is literally gradient descent on curvature along $\hat{u}$ — an **implicit flatness regularizer**! So whichever direction an optimizer oscillates along shapes the flatness of the solution it finds.

#### Slide 6 — What Are "Local Traps" & "Many Edges of Stability"?
- **Goal:** Explain local basins, "Many Edges," and $\rho_{\text{basin}}$ in completely human terms — zero code jargon!
- **Intuition to communicate:**
  - **Left diagram ("One Edge" vs. "Many Edges"):**
    - For **GD**, finding the steepest direction has *one smooth summit* ($\lambda_{\max}$). Every random starting point climbs to the same peak → one sharp stability cliff at $2/\lambda_{\max}$.
    - For **SignGD on a spin glass**, the curvature landscape is a *rugged mountain range* of local peaks. Flipping one sign at a time climbs to the nearest smaller peak (**a local trap**) instead of the global summit. Different starting points land on different peaks → **Many Edges of Stability**! Because SignGD misses the tallest peak, it stays stable at larger step sizes than worst-case theory predicts (`1.17×` past the bound!).
  - **Right chart (defining Global Capture $\rho_{\text{basin}}$):**
    - Define $\rho_{\text{basin}} = \frac{\text{height of local peak reached}}{\text{true global peak}}$ (`100%` = found global edge; `< 100%` = stuck on a smaller local peak).
    - Even when the Hessian *changes every step* (nonlinear 3-spin glass), SignGD **still traps at 87%**!
    - **Cliffhanger:** On that exact same changing spin glass, **Muon hits 99%**! Why didn't Muon get trapped?

#### Slide 7 — Can Muon Get Trapped Too? Locked Directions vs. Free Rotations
- **Goal:** Explain the two matrix spin-glass models intuitively (NO cryptic "pinning" jargon!) and show *why* Muon traps in one and escapes in the other.
- **Intuition to communicate:**
  - **Model A — Locked-Direction Matrix Spin Glass:** Build a $20\times 20$ matrix spin glass whose singular directions never mix, so Muon can *only* flip each singular value between $+1$ and $-1$. Now Muon's problem is identical to SignGD's Max-Cut → **Muon gets trapped at 85%** (range `75–96%`, and `88%` on the changing version)! As soon as you allow directions to mix/rotate, Muon snaps straight to **100%**.
  - **Model B — Free-Rotation 4D Compass Spin Glass ($O(4)^{10}$):** What if frustration is *genuinely basis-free*? Imagine 10 coupled 4D compasses ($4\times 4$ orthogonal matrices) pulled toward conflicting random rotations.
    - **SignGD** can only jump between discrete $\pm 1$ corners → **traps at 87.5%** (`80–93%`).
    - **Muon** can rotate continuously on the smooth manifold $O(4)^{10}$ (a Burer–Monteiro smooth relaxation!) → slides right around discrete barriers to **99.4%** (`98–100%`)!
  - **Why this matters:** Muon's continuous matrix geometry has a real algorithmic advantage over discrete coordinate-wise steps on frustrated landscapes.

#### Slide 8 — Why Real Neural Networks Don't Trap Like Spin Glasses
- **Goal:** Explain **Gauss–Newton structure** in plain English and show how real networks resolve the Max-Cut paradox.
- **Intuition to communicate:**
  - A neural network's Hessian splits into two pieces:
    $$H = \underbrace{J^\top J}_{\text{Gauss–Newton (always } \ge 0\text{)}} + \underbrace{\sum_i r_i \nabla^2 f_i}_{\text{residual curvature (mixed signs)}}$$
  - $J^\top J$ is a **sum of squares** of prediction gradients — positive and non-conflicting, completely unlike a frustrated spin glass!
  - On real CIFAR-10 & Transformers, optimizers start unaligned (`57–66%`) and smoothly self-align to **90–92%** of worst-case sharpness at EoS (`98–99%` global peak capture).
  - **Stress-test surprise:** Even if you destroy all data structure (random labels, Gaussian noise inputs, 500× wider head with effective rank `6,410`), capture stays **100%** because $J^\top J$ still dominates!
  - **True breaking point:** Only a **Depth-8 Chaotic MLP** (no LayerNorm, no skip connections) makes the mixed-sign residual term explode — finally breaking **RMSProp down to 77% (±19%)**, while **Muon still stays at 99.9%**!

#### Slide 9 — What Riding EoS Does on Real Nets (1/2): Flatness Bias Is Optimizer-Specific
- **Goal:** Directly answer *"Does riding EoS always make the solution flatter?"* with a crisp Start → End comparison on 60k MNIST (no tiny spaghetti plots!).
- **Intuition to communicate:**
  - Every optimizer starts at the same initialization ($\lambda_{\max} = 2.3$, $S_{\text{op}} = 14.3$, $S_\infty = 4700$).
  - **RMSProp genuinely flattens everything:** $\lambda_{\max}$ drops `−83%` (`→ 0.40`), $S_{\text{op}}$ drops `−36%` (`→ 9.1`), $S_\infty$ drops `−70%` (`→ 1400`).
  - **Unscaled Muon does the opposite!** Even though Muon locks to **97%** of worst-case $S_{\text{op}}$ right at EoS ($\eta S_{\text{eff}} = 2.22$), raw global $S_{\text{op}}$ climbs **3.2×** (`14.3 → 46.4`)!
  - **Why:** Because unscaled Muon takes fixed-size steps regardless of gradient size, EoS balances curvature against gradient size: $\hat{u}^\top H \hat{u} = \frac{2}{\eta}\|g\|_*$. So riding EoS does **not** automatically mean lower raw sharpness!

#### Slide 10 — What Riding EoS Does on Real Nets (2/2): Why Muon & SOAP Are 6–15× Faster
- **Goal:** Answer the immediate follow-up question: *"If Muon isn't even flatter, why are Muon & SOAP an order of magnitude faster?"*
- **Intuition to communicate:**
  - On our 2-layer In-Context Learning Transformer, **GD** takes `352 steps` to cut loss by 90%, while **Muon** takes `53 steps` (**6.6×**; `32` with momentum), **Shampoo-1S** takes `46` (**7.7×**), and **SOAP** takes `24` (**14.7× faster!**).
  - **Visual mechanism (Spectrum Equalizer):** In GD, Mode 1 is 10–20× steeper than Mode 10, so Mode 1 hits the $2/\eta$ speed limit and bottlenecks everything else. Muon & SOAP collapse the *preconditioned* top-10 condition number $\kappa_{10}$ from `10–20` down to `1.2–2.2` — letting all 10 top directions ride the speed limit in parallel!

---

### Part III · Central Flows & The Intermediate Memory Regime (Slides 11–14)

#### Slide 11 — Shampoo Central Flow & $\beta_2 \to 0$ *(William's Editable Section)*
- **Goal:** Introduce the second theoretical lens: when adaptive memory is slow ($\beta_2 = 0.99$), oscillations average into a smooth ODE (**Central Flow**), which predicts held-out checkpoints accurately (`0.043` on 60k MNIST) — until you drop $\beta_2$ toward `0.50` (where first-order perturbation blows up `17–33×`).
- **Note for William:** Feel free to swap in any of your newly pushed figures in `reports/shampoo-training/` (`matched-edge-forecasts.png`, `forecast-example.png`, `mnist-paired-3089.png`, `independent-seeds.png`) and rewrite the callout in your own voice!

#### Slide 12 — Three Regimes Across $\beta_2$ *(William's Editable Section)*
- **Goal:** Show the full sweep from $\beta_2 = 0.99$ down to $\beta_2 = 0$: smooth Central Flow works at the top, memoryless Power Iteration / 2-cycle works at the bottom, and **both fail in the middle** ($\beta_2 \in [0.50, 0.88]$), while separating instantaneous loss $L(W_t)$ from midpoint/EMA loss $L(\bar{W}_t)$.
- **Note for William:** Feel free to customize the exact breakdown framing and checkpoint audit highlights here.

#### Slide 13 — The Intermediate Coupled-Memory Regime ($\beta_2 \in [0.50, 0.88]$)
- **Visual:** `reports/figures/fu1/fig1_temporal_fft_and_lags.png` + `reports/figures/fu1/fig3_universal_breakdown_collapse.png`.
- **Goal:** Show that the middle is NOT a boring linear blend — it is a genuinely distinct chaotic regime governed by one clean physical law.
- **Intuition to communicate:**
  - **Delayed-spring analogy:** At $\beta_2 \to 1$, the preconditioner is frozen (smooth ODE, clean 2-step bounce). At $\beta_2 \to 0$, it snaps instantaneously (clean 2-step bounce). Right in the middle, its memory timescale (~2–8 steps) matches the 2-step EoS bounce, causing delayed-feedback beating!
  - That creates a sharp **U-shaped dip** in clean period-2 oscillation power (`94% → 66% → 100%` on MNIST; `84% → 29% → 100%` on Fashion-MNIST).
  - Across 36 runs varying damping $\varepsilon$, learning rate $\eta$, and $\beta_2$, breakdown collapses onto one universal ratio — how strongly the preconditioner swings inside the active directions ($\|A\|_F / \|\bar{V} + \varepsilon I\|_F$, **log-log $R^2 = 0.921$**).

#### Slide 14 — Unified Synthesis
- **Goal:** Leave the class with one clean mental map combining both lenses:
  1. Top bar: the **$\beta_2$ phase diagram** (Smooth Central Flow ↔ Coupled-Memory Chaos ↔ Discrete Max-Cut Power Iteration, with $\eta S_{\text{eff}} / 2 \approx 1$ everywhere).
  2. Clean 4-row comparison table across **GD**, **SignGD / RMSProp**, **Shampoo / SOAP**, and **Muon**.
  3. Two crisp takeaways + open research questions (coupled 2-cycle Central Flow for intermediate $\beta_2$, and whether weight decay restores global flatness for Muon).

---

## How to Edit & Recompile `slides/deck.pdf`

1. Edit [`slides/index.html`](index.html) directly (or point your AI agent at this `narrative.md` + `slides/index.html`).
2. Recompile [`slides/deck.pdf`](deck.pdf) in 2 seconds from the repo root on macOS:
   ```bash
   "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
     --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf-no-header \
     --allow-file-access-from-files \
     --print-to-pdf="$(pwd)/slides/deck.pdf" \
     "file://$(pwd)/slides/index.html"
   ```
   *(Or open `slides/index.html` in Chrome and hit `Cmd+P → Save as PDF` with "Background graphics" checked.)*
