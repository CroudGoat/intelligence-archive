# Noise — Forward-Only Pretraining Benchmark

*Archive note: original synthesis for the Intelligence Archive on 2026-12-20. No upstream code, datasets, weights, or model artifacts are vendored. Sources and third-party notices are in `PROVENANCE.md` and `../THIRD_PARTY_NOTICES.md`.*

## Purpose

Noise evaluates learning algorithms that obtain feedback without running a backward pass. The benchmark fixes the model, data, and score for tracks 1–2 so that changes in the learning algorithm can be compared directly. Track 3 deliberately relaxes the architecture constraint and is not a fixed-model comparison.

## Fixed setup

- **Model:** DUST's 37.7M-parameter transformer for tracks 1–2. Final weights must be compatible with the upstream `utils/model.py` state-dict interface; track 3 permits a different architecture.
- **Data:** 30M tokens of FineWeb `sample-10BT`, divided into 14,648 sequences of 2,048 predictions. Training is limited to one epoch, and each training sequence can contribute at most one update. Batch size and ordering are otherwise free. The first 4,880 sequences are DUST's `train_10M.pt`; the earlier 10M-token tracks are archived under `archive/10M/`.
- **Score:** mean next-token cross-entropy over the 1,114,112 predictions in `data/val.pt`. Checkpoint selection on validation loss is not allowed, and runs use seed 0.

## Forward-only rule

Entries must derive learning signals exclusively from forward evaluations. They may not invoke autograd in either mode or implement a manual backward pass. A signal may cross at most one nonlinear operation; linear maps do not count toward that limit, but credit cannot be chained through successive nonlinear blocks. The intent is to keep the approach meaningful for non-differentiable networks as well as differentiable ones.

## Tracks and reported records

| Track | Objective | Best listed at verification |
|---|---|---|
| 1 — validation loss | Lowest validation loss after one epoch on 8×H100, without a time limit | **3.300** in 43 minutes (#4) |
| 2 — speedrun | Shortest time to validation loss 3.5 | **0.88 s** (#11; validation loss 3.488) |
| 3 — open architecture | Track 1 objective with the architecture constraint removed | **3.211** in 2 h 57 min (#5) |

Track 1 began with DUST using Adam (24k population, 3.767, 5 h 17 min). Track 2 progressed from 1 h 43 min through 8 min 20 s, 2 min 3 s, 22.9 s, 15.9 s, 14.2 s, 9.9 s, 7.0 s, 4.1 s, and 1.9 s to 0.88 s, using increasingly aggressive credit/optimization changes, fused kernels, and CUDA graphs. Track 3's listed best uses a 12×1024 GPT with hashed n-gram value embeddings.

## Fixed-model backprop reference — Track 1 only

For the same 37.7M model, 30M-token data, one-epoch protocol, and seed 0, the upstream README reports:

| Optimizer | Validation loss |
|---|---:|
| Adam with learning-rate cooldown | 3.419 |
| ANVIL II on block matrices, Adam elsewhere | 3.340 |

Track 1's 3.300 is below both reference values. **Track 2 and Track 3 must not be compared with these fixed-model baselines:** Track 2 is a timing track, and Track 3 explicitly permits a different architecture. The 3.211 open-architecture result is therefore not evidence of a same-model improvement over backprop.

## Caveats

- Several upstream record descriptions are shorthand (for example, “Boost → Cut,” “Cut-lite,” and “Gluon chain kernels”). Their detailed implementations are in the linked, commit-pinned training scripts; this note does not invent definitions for those terms.
- All numbers are upstream-reported; no training was run for this archive.
- The upstream README was pinned at commit `6e7b5a92b7d05243fe1f49c306cc419ba850aeba` on 2026-12-16. The full qlabs-eng MIT notice is included in `../THIRD_PARTY_NOTICES.md`.
