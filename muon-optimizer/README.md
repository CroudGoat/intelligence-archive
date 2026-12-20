# Muon — the optimizer behind the first speedrun step-change

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.*

## What Muon is

Muon is an optimizer for the **hidden weight matrices** of a neural
network. The usual split (documented in the Muon repository) is:

- **Hidden layers** (2-D weight matrices: attention projections, MLP
  matrices) → Muon.
- **Embeddings, classifier/`lm_head`, gains and biases** (non-hidden
  parameters) → standard AdamW.

Muon applies Nesterov momentum to the gradient, then **orthogonalizes**
the resulting update matrix before applying it — approximately replacing
a matrix `G` by the orthogonal polar factor `U Vᵀ` from its singular
value decomposition, without computing an SVD.

## How the orthogonalization works

The orthogonalization is a quintic **Newton–Schulz iteration** in
bfloat16: five iterations of a polynomial map (`a·X + (b·A + c·A²)·X`,
with `A = X·Xᵀ`) chosen to push singular values toward 1. The upstream
modded-nanogpt README explains that the coefficients are deliberately
*non-convergent*: they maximize slope at zero so five iterations suffice,
landing singular values in a range of roughly 0.68–1.13 rather than
converging fully to 1 — and that this variance does not matter much in
practice. The iteration traces to Bernstein & Newhouse (2024),
"Old Optimizer, New Norm", who suggested Newton–Schulz iterations for
Shampoo preconditioners and noted that Shampoo without preconditioner
accumulation is equivalent to steepest descent in the spectral norm.
Muon is a second way of smoothing spectral steepest descent, with
different memory and runtime trade-offs than Shampoo.

## Why it matters for speedruns

The speedrun README claims Muon has, for this training scenario:

- **Lower memory usage than Adam** (one momentum buffer instead of two
  moment estimates per parameter),
- **~1.5× better sample-efficiency**,
- **< 2% wall-clock overhead** from the orthogonalization itself.

Record #3 (2024-10-04, "Introduced the Muon optimizer") cut the speedrun
time from 31.4 minutes to **24.9 minutes** — the largest single drop
until the long-context attention changes of November 2024. Muon was
subsequently improved repeatedly: distributed Muon (record #6),
batched Muon (record #20), Polar Express replacing Newton–Schulz
(record #38), NorMuon (record #41), and eventually the ANVIL optimizer
stack in the current record (record #92), which builds on the same
orthogonalization idea. Muon is also a plausible explanation for the
speedrun's character: an optimizer that is *sample-efficient* matters
more than one that is merely fast per step, because the task fixes a
loss threshold rather than a step budget.

## Scaling evidence (independent of the speedrun)

- **Moonlight** (Kimi/Moonshot, arXiv:2502.16982, 2025): Muon scaled to
  a 3B/16B-parameter MoE trained on 5.7T tokens, with weight decay and
  per-parameter update-scale adjustments; reported ~2× compute efficiency
  versus AdamW under compute-optimal training. The paper's two scaling
  fixes: (1) AdamW-style weight decay — without it, weight/output RMS
  grows unboundedly and can overflow bf16; (2) rescaling each update by
  `√max(A,B) × 0.2` so update RMS is shape-independent and AdamW
  learning rates/weight decay transfer. Their distributed Muon uses
  ZeRO-1-partitioned momentum with full-matrix orthogonalization.
- The Muon repository cites Ashish Vaswani's lab (arXiv:2505.02222)
  finding Muon especially effective at large batch sizes.
- Muon also powered a CIFAR-10 speedrun record (94% in 2.6 A100-seconds,
  per the Muon README), where many of its design choices were first
  worked out experimentally.

## Successors inside the speedrun

- **Polar Express** (record #38, 2025-09-29): replaces Newton–Schulz
  with a minimax-optimal polar-decomposition polynomial; Amsel et al.,
  arXiv:2505.16932.
- **NorMuon** (record #41, 2025-10-24): row-wise second-moment
  normalization after orthogonalization; Li et al., arXiv:2510.05491
  (paper claims +11.31% over Muon at 1.1B parameters — the paper's
  claim, not re-measured here).
- **ANVIL** (current record #92): a twin-rail (fast + slow) momentum
  optimizer with cautious decay gated on the slow rail. Documented
  only at README/PR level so far; no external primary paper found.

## Hyperparameters (upstream defaults)

Momentum 0.95, Nesterov on, 5 Newton–Schulz steps; only the learning
rate and weight decay typically need tuning, with the learning rate
using muP-style scaling so it transfers across model sizes. In the
speedrun, Muon learning rates were tuned per record and later combined
with Adam for embeddings/head parameters.

## Practical notes

- Muon was first published as an X thread (2024-10-04) and a writeup at
  <https://kellerjordan.github.io/posts/muon/>; the reference
  implementation is <https://github.com/KellerJordan/Muon> (MIT).
- The current speedrun record no longer uses vanilla Muon: it uses the
  ANVIL stack (see `nanogpt-speedrun-systems`). Treat this folder as the
  explanation of the *original* Muon idea, which the later optimizers
  descend from.
- The speedrun's `records/` directory contains an optimizer comparison
  (AdamW vs Shampoo vs SOAP vs Muon on a 124M transformer) at
  `records/102924_Optimizers` — worth reading before citing sample-
  efficiency numbers.

## Caveats

Sample-efficiency and overhead figures above are upstream claims from
the speedrun README / Muon README, not numbers re-measured for this
archive. The Moonlight efficiency claim is from that paper's abstract;
its full methodology was not re-audited here. Record #3 (Muon, 24.9 min)
has no run log upstream — only the README table and announcement.
