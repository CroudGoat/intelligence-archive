---
id: cascade-distillation-multi-hop-pruning
name: Cascade Distillation (Iterative Multi-Hop Prune-Distill-Repeat)
category: model-growth-transfer
modalities:
  - text
  - multimodal
era: 2025
summary: "Compresses a large parent model down a multi-step ladder (`24B -> 14B -> 8B -> 3B`) by iteratively pruning and distilling each stepping stone into the next smaller target, avoiding severe 'knowledge shock' from aggressive single-hop pruning and recovering each model in ~1-3T tokens."
optimizes:
  - compute-efficiency
  - sample-efficiency
  - downstream-inference
evidence_tier: T3_production_adopted
aliases:
  - Cascade Distillation
  - Ministral 3 Multi-Hop Distillation
secondary_categories:
  - scaling-laws
scale_regimes:
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - pretraining-logit-distillation
    - mid-training-annealing-cooldown
  conflicts_with: []
  evolved_from:
    - minitron-structured-pruning-distillation
    - pretraining-logit-distillation
observations:
  - source_label: "Ministral 3 (Mistral AI)"
    date: "2026-01"
    scale:
      params_total: "24B -> 14B -> 8B -> 3B"
      tokens: "1T-3T per child stage"
      seq_len: 262144
      precision: "bf16"
    outcome: positive
    metric: "compressed_family_training_compute"
    delta: "Produced competitive 14B, 8B, and 3B multimodal models from Mistral Small 3.1 (24B) in 1-3T tokens per stage while retaining vision capability and 256K Base/Instruct (128K Reasoning) context"
    notes: "Released Dec 2025 under Apache 2.0 (paper Jan 2026). Step-down hops prevent severe knowledge shock observed in direct 24B -> 3B pruning."
    source_url: "https://arxiv.org/abs/2601.08584"
    locator: "Abstract / Cascade Distillation Overview"
  - source_label: "Minitron Baseline (Single-Hop Reference)"
    date: "2024-07"
    scale:
      params_total: "15B -> 8B / 4B"
      precision: "bf16"
    outcome: positive
    metric: "tokens_to_recover"
    delta: "Single-hop activation pruning + logit KD recovered compressed models in <3% of from-scratch training tokens"
    notes: "Cascade Distillation generalizes this single-hop workflow into sequential multi-hop stepping stones for >3x total compression."
    source_url: "https://arxiv.org/abs/2407.14679"
    locator: "Abstract / Method Overview"
assumptions:
  relies_on:
    - "A strong, already-pretrained parent checkpoint and fast teacher logit serving/forwarding during each recovery stage."
    - "You actually want a ladder of deployable intermediate sizes (e.g., 14B, 8B, 3B) rather than a single tiny target."
  why_it_stalled: "Direct one-shot pruning beyond ~2x-3x destroys cross-layer representations faster than short logit-distillation recovery can rebuild them—a phenomenon Mistral terms 'knowledge shock'."
sources:
  - title: "Ministral 3"
    url: "https://arxiv.org/abs/2601.08584"
    kind: report
  - title: "Compact Language Models via Pruning and Knowledge Distillation"
    url: "https://arxiv.org/abs/2407.14679"
    kind: paper
---

## Mechanism

When building an entire family of dense models (e.g., `14B`, `8B`, `3B`), training every size from scratch wastes compute rediscovering the same world knowledge across `10T+` tokens each. Conversely, single-hop pruning from `24B -> 3B` (`8x` compression) cuts so much depth and width at once that residual alignment collapses (**knowledge shock**), forcing expensive recovery runs that still trail smaller models.

**Cascade Distillation** turns pruning + distillation into a gentle **iterative step-down ladder** where each hop removes roughly `~40%–60%` of the current model's parameters:

1. Start from the converged parent checkpoint `M_0` (e.g., `Mistral Small 3.1`, `24B`).
2. For each stage `s = 1, ..., S`:
   - **Importance Scoring:** Score transformer layers (e.g., smallest cosine/L2 input-to-output change) and width channels (attention heads / FFN hidden dims / embedding width) on a calibration corpus.
   - **Structured Pruning:** Remove the least impactful layers and narrow hidden/FFN dimensions to obtain student `M_s` (e.g., `24B -> 14B`, then `14B -> 8B`, then `8B -> 3B`).
   - **Logit Distillation Recovery:** Distill `M_s` from its **immediate predecessor** `M_{s-1}` (combining forward/reverse KL logit loss + next-token cross-entropy) over `1–3T` tokens, preserving multimodal adapters and long-context capability before launching the next hop.

Because every intermediate model is both a **shippable product** and the **smoother teacher** for the next smaller rung, total family FLOPs drop dramatically vs independent overtraining.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn.functional as F

def score_layer_redundancy(hidden_inputs: list[torch.Tensor], hidden_outputs: list[torch.Tensor]) -> list[float]:
    # Lower angular distance => layer changes representation less => safer to prune first
    scores = []
    for h_in, h_out in zip(hidden_inputs, hidden_outputs):
        cos = F.cosine_similarity(h_in.float().flatten(0, -2), h_out.float().flatten(0, -2), dim=-1).mean()
        scores.append(1.0 - cos.item())
    return scores  # prune lowest scores

def cascade_kd_loss(
    student_logits: torch.Tensor,  # [B, T, V]
    teacher_logits: torch.Tensor,  # [B, T, V] (immediate parent M_{s-1})
    targets: torch.Tensor,         # [B, T]
    alpha_kd: float = 0.5,
    temperature: float = 1.0,
) -> torch.Tensor:
    vocab = student_logits.size(-1)
    ce = F.cross_entropy(student_logits.view(-1, vocab), targets.view(-1))
    # Flatten [B, T, V] -> [B*T, V] so reduction="batchmean" divides by B*T (matching ce)
    s_logp = F.log_softmax(student_logits.view(-1, vocab).float() / temperature, dim=-1)
    t_prob = F.softmax(teacher_logits.detach().view(-1, vocab).float() / temperature, dim=-1)
    kd = F.kl_div(s_logp, t_prob, reduction="batchmean") * (temperature ** 2)
    return (1.0 - alpha_kd) * ce + alpha_kd * kd
```

## Hyperparameter Knobs & Safe Defaults

- **Compression ratio per hop:** Keep each hop around **`0.5x–0.65x`** of the current teacher's parameter count (`24B -> 14B -> 8B -> 3B` stays near `0.38x–0.58x`). Larger jumps increase knowledge shock.
- **Recovery token budget:** **`1T–3T` tokens per hop** on high-quality curated mixes (substantially cheaper than `11T+` from-scratch small-model overtraining).
- **Teacher pairing:** Always distill each rung from its **immediate predecessor** `M_{s-1}` rather than jumping back to `M_0`, matching representation geometry and shrinking the capacity gap.
- **Multimodal preservation:** Keep the vision encoder architecture intact and include multimodal batches during recovery so image/document alignment does not drift.

## 100-Step Smoke Test

- Immediately after structured pruning (step `0`, before KD recovery), verify forward logits remain finite and check perplexity degradation vs `M_{s-1}`. If loss explodes into gibberish (`>10x` CE spike), reduce pruning step size or revisit layer importance scores.
- Over the first `100` KD steps, confirm **both** `kd_loss` and `ce_loss` decrease monotonically and verify teacher weights have `requires_grad=False`.
- Confirm long-context RoPE buffers and vision projector shapes stay aligned after width slicing.

## Tradeoffs, Failure Modes & Scale Behavior

- **Sequential dependency:** Each rung waits for the previous rung to recover, adding wall-clock serial latency compared to launching `14B`/`8B`/`3B` from-scratch jobs in parallel.
- **Inherited biases & blind spots:** Every child inherits the tokenizer, architectural bottlenecks, and knowledge cutoff/blind spots of `M_0`.
- **Teacher-forwarding overhead:** Distilling full `[B, T, V]` logits incurs extra teacher forward compute and memory; use top-`k` / sampled logit distillation (`pretraining-logit-distillation`) when `V` is large (`>=128K`).
