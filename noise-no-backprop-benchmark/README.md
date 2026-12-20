# Noise — Speedrun for Pretraining Without Backpropagation

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.*

## What Noise is

Noise (`qlabs-eng/noise`, MIT) is a pretraining speedrun for learning
algorithms that **never run a backward pass**. It was built after
DUST to close the remaining gap to backprop: "better estimators, and
optimizers co-designed for them instead of for backprop gradients."
The model, data, and score are fixed; only the learning algorithm
changes.

## Fixed setup

- **Model**: DUST's 37.7M-parameter transformer (tracks 1–2: final
  weights must load into `utils/model.py` with a strict state-dict
  match; track 3 frees the architecture).
- **Data**: 30M tokens of FineWeb `sample-10BT` (14,648 sequences of
  2,048 predictions), at most one epoch — each training sequence
  feeds at most one update. Batch size and order are free. The first
  4,880 sequences are DUST's `train_10M.pt`. (Until 2026-10-22 the
  training set was 10M tokens; those tracks are archived in
  `archive/10M/`.)
- **Score**: mean next-token cross-entropy over the 1,114,112
  predictions of `data/val.pt`. No checkpoint selection on validation
  loss. Seed 0.

## The no-backprop rule

No autograd (reverse or forward mode) and no hand-written backward
pass. Learning signal comes from evaluating the model forward:
every error signal is measured against a loss by running the model
forward, and may then take **at most one step through a nonlinear
part** of the model. Steps through linear maps don't count, and a
signal that has taken a step cannot take another — credit cannot be
chained back through the network block by block. Entries are judged
by the spirit of the rule: the method should still apply to
non-differentiable networks.

## Tracks and current records

| Track | Objective | Best at verification |
|---|---|---|
| 1. Validation loss | Lowest val loss after one epoch, 8×H100, no time limit | **3.300** in 43 min (#4) |
| 2. Speedrun | Shortest time to val loss **3.5** | **0.88 s** (#11, val loss 3.488) |
| 3. Open architecture | Track 1 with architecture free | **3.211** in 2 h 57 min (#5) |

Track 1's first record was DUST with Adam (24k population, 3.767,
5 h 17 min). Track 2's speedrun went 1 h 43 min → 8 min 20 s →
2 min 3 s → 22.9 s → 15.9 s → 14.2 s → 9.9 s → 7.0 s → 4.1 s →
1.9 s → **0.88 s**, via progressively more aggressive "identity
phase" + "Cut" methods, fused credit kernels, and CUDA graphs.
Track 3's best uses a 12×1024 GPT with hashed n-gram value
embeddings (3.211).

## What backprop gets (same model, data, epoch)

| Optimizer | Val loss |
|---|---|
| Adam with LR cooldown | 3.419 |
| ANVIL II on block matrices, Adam elsewhere | 3.340 |

The stated goal is to beat backprop by a large margin — and by
2026-12-20, Track 1 (3.300) and Track 3 (3.211) already beat both
backprop baselines. The remaining frontier is Track 2's absurd
sub-second times and pushing Track 1 lower.

## Caveats

- Record descriptions in the upstream table are terse shorthand
  ("Boost → Cut", "Cut-lite", "Gluon chain kernels", "roots") for
  methods whose details live only in the linked training scripts
  (pinned by commit). This folder reports the table as written and
  does not invent explanations for those terms.
- All numbers are upstream-reported; no training was run for this
  archive.
