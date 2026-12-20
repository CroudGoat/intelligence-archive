# NanoGPT Slowrun — Language Modeling with Infinite Compute, Fixed Data

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.*

## The idea

The NanoGPT Slowrun inverts the usual speedrun assumption. Instead of
infinite data and a wall-clock budget, it fixes the data — **100M
tokens from FineWeb** — and removes the compute constraint: *lowest
validation loss wins, however long it takes.* The name is deliberate:
"since the goal is to spend as much time with the data as we need to
maximize learning on it."

The contrast is explicit in the upstream README: speedruns like
modded-nanogpt "assume infinite data and optimize for wall-clock time
on fixed hardware," while the Slowrun assumes the opposite. When speed
is not the binding constraint, algorithm classes that a speedrun
filters out — large heavily-regularized models, expensive optimizers,
evolutionary search, ensembles — become fair game.

## Tracks

| Track | Cap | Best at verification |
|---|---|---|
| Tiny | 1× 8×H100 node, 15 min | 3.295 (2026-09-05) |
| Limited | 1× 8×H100 node, 1 hour | 3.183 (2026-09-05) |
| Two-hour | 1× 8×H100 node, 2 hours | 3.139 (2026-07-02) |
| Unlimited | Minimal restrictions (practical upper bound stated upstream: 64 H100s for 7 days) | 2.987 (2026-05-28) |

The baseline (2026-02-26) trains in ~47 minutes on 8×H100 (~$12) and
reaches **3.402** validation loss: a 2.7B-parameter transformer (1.2B
in the trunk, heavy Nanochat-style embeddings), Muon, dropout 0.1,
weight decay 1.6.

## What the baseline taught (upstream findings)

Following Kim et al. (2025), "Pre-training under infinite compute"
(arXiv:2509.14786), the baseline was built in three steps:

1. **Optimizer selection** in the data-limited regime (multiple epochs
   on 100M tokens): Muon beat AdamW, SOAP, and MAGMA.
2. **Scaling up**: without regularization, a 1.4B model beat a 2.7B
   model — diminishing returns from limited data.
3. **Regularization**: heavy weight decay (up to ~30× standard
   practice in the data-constrained regime, per Kim et al.) plus
   dropout restored monotonic improvement with scale.

The upstream authors speculate that large, well-regularized models
have a strong simplicity bias amplified by regularization.

## Record highlights

- **Limited (1h)**: 3.402 → **3.183** in 21 records. Notable steps:
  U-Net architecture (#5), layer repetition for the last epochs
  (#7–#8), exclusive self-attention (#9), SWA (#13), multi-token
  prediction (#16), Interleaved Head Attention (#17), MuonEq-R
  (#18), and first-order meta-gradients on MLP matrices (#21).
- **Unlimited**: 3.402 → **2.987** in 12 records, driven by ensembles
  (8 → 20 models, logit/probability averaging, distillation,
  snapshot ensembles with gradient-based model selection) and longer
  training — the last record used 80 hours on 5 nodes (8×H100).
- **Tiny (15 min)**: 3.428 → **3.295** in 15 records, including 2×
  recurrence (#12) and fp8 MTP + full-layer XSA (#13).
- **Two-hour**: 3.203 → **3.139** in 6 records.

The full tables with per-record scripts (pinned by commit) live in
the upstream README; see `PROVENANCE.md`.

## Relationship to other benchmarks

- Builds on [nanochat](https://github.com/karpathy/nanochat), which
  took many ideas from the modded-nanogpt speedrun.
- The same 100M-token regime is where zeroth-order / no-backprop
  methods (DUST, Noise) become interesting: when data is fixed and
  small, compute-rich search methods are cheap to test. See
  `dust-no-backprop-pretraining` and `noise-no-backprop-benchmark`.
- Unlimited-compute results are **not** comparable to speedrun
  records: different data budget, different objective.

## Caveats

Record times/val losses are upstream-reported; no training was run
for this archive. The unlimited track's practical upper bound
(64 H100s, 7 days) is a stated convention, not a hard rule in the
track description. The baseline's model-size numbers are footnoted
upstream as stale (by 2026-04-08 the 1-hour record used a 1.4B
model).
