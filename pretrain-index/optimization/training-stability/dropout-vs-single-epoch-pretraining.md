---
id: dropout-vs-single-epoch-pretraining
name: Dropout vs Zero-Dropout Single-Epoch Pre-training (and Multi-Epoch Revival)
category: training-stability
modalities:
  - modality-agnostic
era: 2012
summary: "Explains why modern 1-epoch web-scale LLM pre-training universally sets dropout=0.0 (avoiding underfitting and activation-memory overhead), AND identifies the multi-epoch data-constrained threshold (>4 epochs) where re-enabling dropout=0.05-0.1 becomes beneficial again."
optimizes:
  - sample-efficiency
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - Dropout
  - Zero Dropout Pre-training
  - Multi-Epoch Dropout Revival
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: regime-dependent
trades_off: []
blast_radius: config-only
symptoms_addressed:
  - slow-convergence
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - data-constrained-epoch-scaling
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Improving Neural Networks by Preventing Co-Adaptation / Dropout (Hinton / Srivastava et al.)"
    date: "2012-07"
    scale:
      params_total: "Multi-epoch supervised benchmarks"
      precision: "fp32"
    outcome: positive
    metric: "generalization_error"
    delta: "Randomly zeroing hidden units with probability p=0.1-0.5 prevented co-adaptation and dramatically cut overfitting on repeated datasets"
    notes: "Standard default in BERT, GPT-2, and T5 (p=0.1), before being disabled in 1-epoch multi-trillion LLMs (Llama 1-3, DeepSeek-V3, Qwen3, OLMo 2)."
    source_url: "https://arxiv.org/abs/1207.0580"
    locator: "Section 2-4"
  - source_label: "To Repeat or Not To Repeat: Insights from Scaling LLM under Token-Crisis (Xue et al., NeurIPS 2023)"
    date: "2023-05"
    scale:
      params_total: "1B-13B (1 to 10+ epochs)"
      precision: "bf16"
    outcome: positive
    metric: "multi_epoch_overfitting_mitigation"
    delta: "Confirmed dropout=0.0 beats dropout=0.1 in single-epoch pre-training (more effective capacity & faster convergence), while re-enabling dropout=0.1 in multi-epoch (>4 epochs) data-constrained runs significantly reduced overfitting and validation loss degradation"
    notes: "Classic regime-dependent rule: single-epoch -> dropout=0.0; heavily repeated niche/multi-epoch -> dropout=0.05-0.1."
    source_url: "https://doi.org/10.52202/075280-2590"
    locator: "Section 4-5, Figure 5-6"
sources:
  - title: "To Repeat or Not To Repeat: Insights from Scaling LLM under Token-Crisis"
    url: "https://doi.org/10.52202/075280-2590"
    kind: paper
  - title: "Improving neural networks by preventing co-adaptation of feature detectors"
    url: "https://arxiv.org/abs/1207.0580"
    kind: paper
---

## Mechanism

During **single-epoch** pre-training (`1T–36T` fresh unique tokens), the model sees each document once—there is zero classical train/test overfitting! Turning on `dropout = 0.1` in single-epoch pre-training:
1. Destroys `10%` of effective model capacity per step (hurting IsoFLOP sample efficiency).
2. Forces storing dropout RNG masks in HBM and adds extra kernel overhead inside FlashAttention and residual adds.
3. Consequently, **Llama 1–3, DeepSeek-V2/V3, Qwen2/3, OLMo 2, and `modded-nanogpt` all set `dropout = 0.0`!**

**When Dropout comes back to life:** In **data-constrained / multi-epoch** regimes (`>4` epochs on a specialized domain, small code/bio/scientific corpus, or SFT), the model begins memorizing verbatim sequences (`data-constrained-epoch-scaling`). Xue et al. (2023) proved that re-enabling `dropout = 0.1` (often applied late or across the whole multi-epoch run) rescues generalization cleanly—even in MoEs, where expert dropout prevents memorizing sparse routing assignments!

## Minimal Clean-Room Pseudocode

```python
def recommended_pretrain_dropout(expected_epochs: float) -> float:
    # Single-epoch web pre-training -> 0.0; heavy multi-epoch data-constrained (>4 epochs) -> 0.05-0.10
    return 0.0 if expected_epochs <= 4.0 else 0.1
```

## Hyperparameter Knobs & Safe Defaults

- **Standard web-scale LLM (`<= 4 epochs`):** `attn_dropout = 0.0`, `resid_dropout = 0.0`, `embed_dropout = 0.0`.
- **Token-starved specialized domain (`> 4 epochs`):** `resid_dropout = 0.1`, `attn_dropout = 0.0–0.1` (keep `attn_dropout = 0.0` if using FlashAttention-3 paths that optimize zero-dropout kernels).

## 100-Step Smoke Test

- Verify `dropout = 0.0` is actually set in your config (many legacy HuggingFace/nanoGPT templates still default `dropout = 0.1`, silently hurting single-epoch efficiency and costing extra HBM for dropout masks).

## Tradeoffs, Failure Modes & Scale Behavior

- **Subtle training-vs-eval gap:** If you ever enable dropout during multi-epoch pre-training, training loss will look higher than validation loss (`model.eval()`); always compare `model.eval()` validation BPB!
