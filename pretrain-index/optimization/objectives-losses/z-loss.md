---
id: z-loss
name: Output Softmax z-Loss Regularization
category: objectives-losses
modalities:
  - text
  - multimodal
era: 2022
summary: "Adds a small quadratic penalty on log(Z) = logsumexp(logits) to the cross-entropy loss so output logits stay centered near zero and avoid BF16 softmax drift and divergence at scale."
optimizes:
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - output-z-loss
  - auxiliary-z-loss
  - softmax-z-loss
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: large-scale-only
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - loss-spike
  - logit-explosion
edges:
  requires: []
  synergizes_with:
    - qk-norm
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "ST-MoE (Zoph et al.)"
    date: "2022-02"
    scale:
      params_total: "269B MoE"
      precision: "bf16"
    outcome: positive
    metric: "training_stability"
    delta: "Stabilized BF16 router and output softmax with zero quality degradation"
    notes: "Introduced router z-loss and popularized output z-loss across PaLM and downstream LLMs."
    source_url: "https://arxiv.org/abs/2202.08906"
    locator: "Section 3.3"
  - source_label: "2 OLMo 2 Furious (AllenAI)"
    date: "2025-01"
    scale:
      params_total: "7B-32B"
      tokens: "4T-6T"
      precision: "bf16"
    outcome: positive
    metric: "logit_drift"
    delta: "Prevented final logit baseline drift over multi-trillion tokens with coeff 1e-5"
    notes: "Neutral at tiny scale but consistently protective over multi-T horizons; 10x smaller than PaLM's 1e-4 output z-loss."
    source_url: "https://arxiv.org/abs/2501.00656"
    locator: "Section 3.1"
  - source_label: "Chameleon: Mixed-Modal Early-Fusion Foundation Models (Meta)"
    date: "2024-05"
    scale:
      params_total: "7B & 34B"
      precision: "bf16"
    outcome: positive
    metric: "logit_drift_and_stability"
    delta: "Applied output softmax z-loss with coeff 1e-5 (alone on 34B, with dropout on 7B) to prevent mixed-modal logit divergence"
    notes: "Matches OLMo 2's 1e-5 output z-loss coefficient."
    source_url: "https://arxiv.org/abs/2405.09818"
    locator: "Section 2.2 (Stability)"
sources:
  - title: "ST-MoE: Designing Stable and Transferable Sparse Expert Models"
    url: "https://arxiv.org/abs/2202.08906"
    kind: paper
  - title: "2 OLMo 2 Furious"
    url: "https://arxiv.org/abs/2501.00656"
    kind: report
  - title: "Chameleon: Mixed-Modal Early-Fusion Foundation Models"
    url: "https://arxiv.org/abs/2405.09818"
    kind: paper
---

## Mechanism

Cross-entropy loss is shift-invariant to adding a constant `c` to every vocabulary logit (`softmax(z + c) == softmax(z)`). Over hundreds of thousands of BF16 steps, unregularized logits can drift to large positive or negative offsets, degrading mantissa precision in the softmax normalizer `Z = sum_i exp(z_i)`. Adding `alpha * (log Z)^2` anchors `log Z` near `0` without distorting relative class probabilities.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn.functional as F

def cross_entropy_with_z_loss(logits: torch.Tensor, targets: torch.Tensor, z_coeff: float = 1e-4):
    # logits: [N, V] in fp32 for reduction stability
    logits_f32 = logits.float()
    ce = F.cross_entropy(logits_f32, targets)
    log_z = torch.logsumexp(logits_f32, dim=-1)
    z_loss = z_coeff * log_z.pow(2).mean()
    return ce + z_loss
```

## Hyperparameter Knobs & Safe Defaults

- Output vocabulary `z_coeff`: `1e-5` (OLMo 2, Chameleon) to `1e-4` (PaLM).
- MoE router z-loss (distinct from output-vocabulary z-loss; applied to gating logits): `1e-3` to `1e-2`.

## 100-Step Smoke Test

- Log `mean(logsumexp(logits, dim=-1)^2)` alongside CE; confirm `z_loss` stays `< 1%` of total loss while preventing monotonic `log_z` drift.

## Tradeoffs, Failure Modes & Scale Behavior

- Typically neutral (`~0.000` delta) in `<500M` short runs, so speedruns often omit it.
- Setting `z_coeff` too high (`>= 1e-2` on output vocab logits) artificially flattens predictions and hurts perplexity.
