# NanoGPT Speedrun — Task Definition and Rules

*Archive note: original synthesis written for the Intelligence Archive on
2026-12-20. No upstream code is vendored here; this folder links to the
primary sources and records what was verified, and what was not.*

## The task in one sentence

Train a language model that reaches **≤ 3.28 mean validation loss on
FineWeb** as fast as possible on **8× NVIDIA H100 GPUs**, without changing
the underlying training or validation token streams.

The 3.28 target was chosen to match Andrej Karpathy's GPT-2 (small)
replication in `llm.c`, which reached about that loss after roughly
45 minutes of training. The speedrun code descends from `llm.c`'s PyTorch
trainer, which itself descends from nanoGPT — hence the name.

## Where the lineage comes from

| Stage | What it is | Source |
|---|---|---|
| **nanoGPT** | Karpathy's "simplest, fastest repository for training/finetuning medium-sized GPTs" — a rewrite of minGPT. Its `train.py` reproduces GPT-2 (124M) on OpenWebText. | <https://github.com/karpathy/nanoGPT> |
| **llm.c** | Karpathy's C/CUDA GPT-2 replication project; discussion #481 reports the GPT-2 (small) run used as the speedrun's reference point. | <https://github.com/karpathy/llm.c/discussions/481> |
| **modded-nanogpt** | The collaborative/competitive speedrun repo: "the fastest algorithm to use 8 NVIDIA H100 GPUs to train a language model that attains 3.28 cross-entropy loss on the FineWeb validation set." | <https://github.com/KellerJordan/modded-nanogpt> |

All three repositories are MIT-licensed (verified via the GitHub API on
2026-12-20; see `PROVENANCE.md`).

## The metric, precisely

The target metric is cross-entropy loss on the FineWeb validation set.
The upstream README phrases it mathematically: the goal is a probability
model assigning probability of at least `exp(-3.28 × 10,485,760)` to the
first 10,485,760 tokens of the FineWeb validation set. Evaluation may use
any sequence length, as long as the result is still a valid probability
model of language.

The current record (Track 1, record #92, 2026-08-30) is reported as
**0.665 minutes — 39.914 ± 0.120 s wall-clock over 18 runs — with final
validation loss 3.27731 ± 0.00099**, i.e. just under the 3.28 target, and
under 330M training tokens (versus 10B for the original `llm.c`
replication). See the companion folder
`nanogpt-speedrun-record-history` for the full progression and the
record's pull request, whose author reported a p-value of 9.4e-10 against
the 3.28 threshold.

## Rules (Track 1, as stated upstream)

New records must:

1. **Not modify the train or validation data pipelines.** Batch size,
   sequence length, and attention structure may change; the underlying
   token streams may not.
2. **Attain ≤ 3.28 mean validation loss**, with enough run logs to show
   statistical significance at p < 0.01 (waived for submissions that only
   optimize systems performance without touching the ML).
3. **Not use extra `torch._inductor.config` or `torch.compile` flags**
   (introduced after record #21; such flags can save seconds but cost
   > 30 minutes of compile time).
4. **Run faster than the prior record on the same hardware.**

The upstream maintainers keep the record roughly 0.001–0.002 below 3.28
as a validation buffer, and may reject changes that degrade code
readability disproportionately to their gain. "Anything and everything is
fair game" otherwise.

## Timing change after record #21

After record #21 (2025-01-26), the timing protocol changed:

- The old 10-step untimed "grace period" for kernel warmup was replaced
  with an explicit untimed kernel-warmup section on dummy data — adding
  ~850 ms from 10 extra timed steps.
- `torch._inductor.config.coordinate_descent_tuning` was banned (saving
  ~25 minutes of untimed pre-run compilation, costing ~3 s of runtime).

Times before and after this change are therefore not perfectly
comparable; the history table in the upstream README re-times record #21
under the new rules (2.997 minutes, 2025-02-01).

## Tracks

| Track | Target | Baseline | Status at verification |
|---|---|---|---|
| **Track 1 (short)** | ≤ 3.28 val loss (GPT-2 small parity) | `llm.c`, 45 min, 2024-05-28 | Record #92: 0.665 min, 2026-08-30 |
| **Track 2 (GPT-2 Medium)** | ≤ 2.92 val loss (GPT-2 medium parity, 350M parameters) | `llm.c`, 5.8 hours, 2024-05-28 | Record #18: 17.35 min, 2025-12-31 ("bulk transfer short track features") |
| **Track 3 (optimization)** | Minimize steps subject to fixed architecture/data/batch size, with unlimited wall-clock budget | — | See upstream `records/track_3_optimization` |

Track 2 allows `torch._inductor.config.coordinate_descent_tuning` after
its record 6.

## How to run the current record (upstream instructions, paraphrased)

Clone `KellerJordan/modded-nanogpt`, install the pinned requirements and
`torch==2.10` (cu128 build), download the first 900M training tokens with
`python data/cached_fineweb10B.py 9`, then run `./run.sh`. The trainer is
`train_gpt.py` plus the `track_1_short/` package; every run log embeds the
full source of both. Note that `torch.compile` adds ~7 minutes of latency
on first run. Official records are timed on 8 H100s provided via
PrimeIntellect. A Docker path is provided upstream for environment
standardization.

## Why this benchmark exists

The upstream FAQ states the official goal as "`gotta go fast`", and
argues the benchmark's value is that it is *competitive*: anyone can
attempt a new record, post it, and be credited — unlike idiosyncratic
paper benchmarks where a better-tuned baseline result has no natural
venue. The README also candidly notes that some speedrun techniques
(e.g. logit softcapping) impose structure unlikely to scale, and that
scaling the 2024-10-18 speedrun version to 1.5B parameters reportedly
reached GPT-2 (1.5B)-level HellaSwag performance at about 2.5× lower
cost than Karpathy's baseline ($233 vs $576) — a claim documented with a
reproducible log in the upstream repo, not re-verified here.

## Related archive folders

- `nanogpt-speedrun-record-history` — the 92-record progression and data.
- `muon-optimizer` — the optimizer that drove the first step-change.
- `nanogpt-speedrun-architecture` — architecture-level techniques.
- `nanogpt-speedrun-systems` — kernels, precision, and distribution tricks.

## Verification status

- Task definition, target, rules, timing change, and track table:
  verified against the upstream README at commit
  `4ea6b937337a4889b8cfe3f38a93d120048d8f71` (2026-09-28).
- Current-record figures: verified against upstream PR #360 (merged
  2026-09-28, merge commit `f9b6266f0b0aa3f4316b86394bce9304c84afdf8`).
- The 1.5B scaling claim is reported as upstream's claim only; it was
  not independently reproduced for this archive.
