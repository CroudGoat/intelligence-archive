---
id: mid-training-annealing-cooldown
name: Mid-Training / Annealing Stage (High-Quality Data Shift During LR Cooldown)
category: data-mixing-curriculum
modalities:
  - text
  - multimodal
era: 2024
summary: "Reserves the final 5%-15% of pre-training tokens—synchronized with WSD learning-rate decay—to sharply upweight pristine math, code, textbook, reasoning, and long-context data, yielding disproportionately large downstream lifts and cheap multi-branch data ablation."
optimizes:
  - downstream-inference
  - sample-efficiency
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Annealing
  - Mid-Training
  - Cooldown Data Mix
  - Dolmino Mix
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: data-pipeline
symptoms_addressed:
  - late-stage-plateau
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - wsd-schedule
    - checkpoint-averaging-wsm
    - model-based-quality-filtering
    - synthetic-textbook-rephrasing
    - sequence-length-curriculum
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "The Llama 3 Herd of Models (Meta — 40M-40B Annealing)"
    date: "2024-07"
    scale:
      params_total: "8B / 70B / 405B"
      tokens: "Final 40M-40B tokens of 15.6T run"
      precision: "bf16"
    outcome: positive
    metric: "gsm8k_math_and_data_eval"
    delta: "Annealing 8B on upsampled math/code lifted GSM8K by +24.0% and MATH by +6.4% (with smaller but strong lifts at 405B); also served as a cheap 40B-token oracle for measuring marginal value of any new dataset!"
    notes: "Revealed the dual power of annealing: both boosting final capabilities AND acting as a fast, low-cost data-value probe on a mature checkpoint."
    source_url: "https://arxiv.org/abs/2407.21783"
    locator: "Section 3.4.3"
  - source_label: "2 OLMo 2 Furious (AllenAI — Dolmino Mid-Training)"
    date: "2025-01"
    scale:
      params_total: "7B / 13B / 32B"
      tokens: "50B-300B cooldown tokens"
      precision: "bf16"
    outcome: positive
    metric: "downstream_benchmark_average"
    delta: "Linearly decaying LR to 0 over a curated high-quality Dolmino mix (50% filtered web + 50% STEM/math/code/synthetic QA/Flan) plus souping 3 branches produced massive gains across MMLU, GSM8K, ARC, and BBH"
    notes: "Demonstrated that keeping ~40%-50% diverse general web text in the annealing mix prevents catastrophic forgetting of broad world knowledge!"
    source_url: "https://arxiv.org/abs/2501.00656"
    locator: "Section 4, Table 5-6"
sources:
  - title: "The Llama 3 Herd of Models"
    url: "https://arxiv.org/abs/2407.21783"
    kind: report
  - title: "2 OLMo 2 Furious"
    url: "https://arxiv.org/abs/2501.00656"
    kind: report
---

## Mechanism

During the high-LR stable phase of `wsd-schedule`, the model absorbs massive broad web statistics (`10T+` tokens) into its weights, while high step noise prevents fine-grained convergence on scarce, high-density reasoning/math/code corpora. During **Mid-Training / Annealing**, you shift the data distribution simultaneously with the final LR cooldown (`lr_max -> 0`):
1. **Upsample ultra-high-signal domains** (`model-based-quality-filtering` top tier, math derivations, clean repositories, `synthetic-textbook-rephrasing`, long-context documents, and gentle instruction/QA formats).
2. **Retain a diverse web anchor (`~40%–50%`)** so general language modeling, trivia, and non-STEM capabilities do not regress via catastrophic forgetting.
3. **Branch & Soup:** Because `wsd-schedule` freezes the pre-cooldown checkpoint cleanly, you can launch 3–5 cheap annealing branches with slightly different mixes or seeds and merge the best ones via `checkpoint-averaging-wsm`!

## Minimal Clean-Room Pseudocode

```python
# Typical 2-stage WSD + Mid-Training Data Mix Transition
STAGE_1_MIX = {"web_general": 0.72, "web_edu": 0.12, "code": 0.12, "math_synth": 0.04}
STAGE_2_ANNEAL_MIX = {"web_general": 0.25, "web_edu": 0.25, "code": 0.20, "math_synth": 0.20, "qa_longctx": 0.10}
```

## Hyperparameter Knobs & Safe Defaults

- **Duration:** `5%–15%` of total tokens (e.g., `50B–300B` tokens for a `4T–6T` run, or `500B–1T` for a `15T` run).
- **Decaying LR all the way to `0.0`** (linear or `1 - sqrt(t)` decay) consistently beats stopping at `0.1 * lr_max` during annealing!
- **Avoid hard-overfitting SFT formatting too early:** Keep QA/instruction data under `~5–10%` of the annealing mix (and diverse in format) so the base model remains cleanly steerable during post-training RL/SFT.

## 100-Step Smoke Test

- Verify **both** target STEM/code benchmarks AND a held-out general web/trivia BPB benchmark at 25%, 50%, and 100% through annealing: if general web BPB spikes sharply while GSM8K climbs, increase the general web anchor fraction immediately!

## Tradeoffs, Failure Modes & Scale Behavior

- **Over-annealing trap:** Pushing too aggressively on narrow synthetic Q&A during annealing can inflate base-model MMLU/GSM8K while **hurting post-training RL headroom** (reducing exploration entropy!). Frontier labs increasingly test annealing checkpoints by running a fast downstream SFT/RL probe on them—not just base-model few-shot scores.
