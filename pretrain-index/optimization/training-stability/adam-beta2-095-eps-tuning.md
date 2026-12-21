---
id: adam-beta2-095-eps-tuning
name: Lowering Adam β2 to 0.95 (and Tuning ε) Above 1B Scale
category: training-stability
modalities:
  - modality-agnostic
era: 2022
summary: "Overrides PyTorch's default AdamW beta2=0.999 with beta2=0.95 (and carefully chosen epsilon) for models above ~1B parameters so the second-moment variance estimate adapts rapidly to transient gradient spikes instead of lagging and destabilizing training."
optimizes:
  - stability
evidence_tier: T4_practitioner_lore
aliases:
  - Adam beta2 0.95
  - Fast Second-Moment Adaptation
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: large-scale-only
trades_off: []
blast_radius: config-only
symptoms_addressed:
  - loss-spike
  - grad-norm-explosion
edges:
  requires:
    - adamw-decoupled
  synergizes_with:
    - qk-norm
    - z-loss
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "2 OLMo 2 Furious (AdamW beta2=0.95 Stability Practice)"
    date: "2025-01"
    scale:
      params_total: "7B-32B"
      tokens: "4T-6T"
      precision: "bf16"
    outcome: positive
    metric: "spike_recovery"
    delta: "Used beta1=0.9, beta2=0.95, eps=1e-8 across OLMo 2 runs; the same setting is widely adopted in DeepSeek-V3 and other frontier LLMs"
    notes: "Tagged T4 practitioner lore because exact controlled beta2=0.95 vs 0.999 multi-trillion ablations are rarely isolated in public reports."
    source_url: "https://arxiv.org/abs/2501.00656"
    locator: "Section 3.1, Table 3"
  - source_label: "DeepSeek-V3 Technical Report (AdamW Hyperparameters)"
    date: "2024-12"
    scale:
      params_total: "671B MoE (37B active)"
      tokens: "14.8T"
      precision: "fp8"
    outcome: positive
    metric: "training_stability"
    delta: "Trained 14.8T tokens with AdamW beta1=0.9, beta2=0.95"
    notes: "Corroborates OLMo 2's beta2=0.95 default at frontier MoE scale."
    source_url: "https://arxiv.org/abs/2412.19437"
    locator: "Section 4.2 (Hyper-Parameters)"
sources:
  - title: "2 OLMo 2 Furious"
    url: "https://arxiv.org/abs/2501.00656"
    kind: report
  - title: "DeepSeek-V3 Technical Report"
    url: "https://arxiv.org/abs/2412.19437"
    kind: report
---

## Mechanism

PyTorch's default `beta2 = 0.999` gives Adam's second-moment buffer `v_t` a half-life of ~693 steps. When a large-batch LLM hits a sudden gradient regime shift or outlier batch, `v_t` lags behind `m_t`, causing `m_hat / sqrt(v_hat)` to overshoot violently and trigger a loss spike. Dropping `beta2` to `0.95` shrinks the variance half-life to ~14 steps, letting the adaptive denominator immediately damp transient gradient bursts.

## Minimal Clean-Room Pseudocode

```python
optimizer = torch.optim.AdamW(
    param_groups,
    lr=3e-4,
    betas=(0.9, 0.95),  # NOT PyTorch default (0.9, 0.999)
    eps=1e-8,           # Some ultra-large runs test 1e-15 when grads are tiny; monitor underflow
    weight_decay=0.1,
    fused=True,
)
```

## Hyperparameter Knobs & Safe Defaults

- **Small batch / `<500M` speedruns**: `beta2 = 0.95` can be slightly noisier on very small batch sizes (`<128K` tokens); `0.98` or `0.99` is sometimes preferred at tiny batch sizes.
- **Large batch / `>=1B` runs**: `beta2 = 0.95` is the near-universal frontier default.

## 100-Step Smoke Test

- Verify optimizer state config dumps `betas: [0.9, 0.95]` and check gradient-norm spike duration: spikes should decay back to baseline within 5–20 steps rather than oscillating.

## Tradeoffs, Failure Modes & Scale Behavior

- Classic example of a **scale-dependent default trap**: copying PyTorch's default `AdamW(lr=...)` silently leaves `beta2=0.999`, which looks fine at 100M/10B and silently increases divergence risk at 7B+/1T+.
