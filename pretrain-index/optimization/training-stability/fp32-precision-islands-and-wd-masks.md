---
id: fp32-precision-islands-and-wd-masks
name: FP32 Precision Islands & Parameter-Group Weight-Decay Exclusion Masks
category: training-stability
modalities:
  - modality-agnostic
era: 2022
summary: "Practitioner code-level checklist rarely written in paper equations: forces FP32 computation for RMSNorm, RoPE frequencies, MoE routers, cross-entropy reductions, and DP gradient reductions while strictly excluding 1D norms, biases, and often embeddings from weight decay."
optimizes:
  - stability
  - sample-efficiency
evidence_tier: T4_practitioner_lore
aliases:
  - FP32 Precision Islands
  - Weight Decay Exclusion Mask
  - Code-vs-Paper Precision Hygiene
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: optimizer-loop
symptoms_addressed:
  - loss-spike
  - fp8-fp4-underflow-nan
  - long-context-degradation
  - moe-router-collapse
edges:
  requires: []
  synergizes_with:
    - bf16-master-weights-stochastic-rounding
    - fp8-blockwise-training
    - pre-ln-rmsnorm
    - rope-and-context-extension
  conflicts_with:
    - bf16-cross-entropy-training-cast
  evolved_from: []
observations:
  - source_label: "DeepSeek-V3 Technical Report (FP32 Accumulation & Precision Islands)"
    date: "2024-12"
    scale:
      params_total: "671B MoE (37B active)"
      tokens: "14.8T"
      precision: "bf16 / fp8"
    outcome: positive
    metric: "silent_bug_prevention"
    delta: "Kept embeddings, output head, gating modules, norm operators, and optimizer states in higher precision (FP32/BF16) and accumulated FP8 GEMMs into FP32"
    notes: "Tagged T4 practitioner lore for the generalized 7-island checklist across open codebases (OLMo-core, Megatron-LM, TorchTitan, and SSM recipes such as A_log/dt_bias)."
    source_url: "https://arxiv.org/abs/2412.19437"
    locator: "Section 3.3.2-3.3.3"
  - source_label: "2 OLMo 2 Furious (Weight Decay on Embeddings vs 1D Params)"
    date: "2025-01"
    scale:
      params_total: "7B-32B"
      tokens: "4T-6T"
      precision: "bf16"
    outcome: positive
    metric: "stability_and_embedding_norm"
    delta: "OLMo 2 explicitly excluded 1D norm/bias params AND token embeddings from weight decay (after observing embedding norm collapse when WD was applied to sparse embeddings under AdamW)"
    notes: "Note: some recipes (Llama/GPT-3) DO apply WD to embeddings while almost ZERO frontier recipes apply WD to 1D RMSNorm gamma weights!"
    source_url: "https://arxiv.org/abs/2501.00656"
    locator: "Section 3.1, Table 3"
sources:
  - title: "DeepSeek-V3 Technical Report"
    url: "https://arxiv.org/abs/2412.19437"
    kind: report
  - title: "2 OLMo 2 Furious"
    url: "https://arxiv.org/abs/2501.00656"
    kind: report
---

## Mechanism

One of the largest sources of "my reproduction trails the paper by 0.05 loss or spikes at step 15k" is blindly wrapping an entire model in `torch.bfloat16` or passing `model.parameters()` as one flat list to `AdamW(weight_decay=0.1)`.

**The 7 Mandatory FP32 Precision Islands (even in BF16 / FP8 / FP4 runs):**
1. **RMSNorm / LayerNorm variance reduction** (`x.float().pow(2).mean(...)` before casting back).
2. **RoPE `inv_freq`, `position_ids`, `cos`, `sin` generation** (BF16 rounds integer positions above `256` and wrecks `>16K` context!).
3. **Final Cross-Entropy & `z-loss` `logsumexp` reduction** (always cast logits to FP32 inside chunked CE).
4. **MoE Router gating logits, softmax/sigmoid, and dynamic load biases** (`aux-loss-free-moe-balancing`).
5. **Distributed DP/FSDP Gradient Reduce-Scatter / All-Reduce** (`reduce_dtype=torch.float32`, especially at `DP >= 64`).
6. **Master weights (or stochastic rounding) & Adam `v_t` second moment** (unless explicitly using DeepSeek-V3's validated BF16 moment recipe).
7. **Residual stream / Sinkhorn-Knopp / SSM `A_log` & `dt_bias`** (exponential decay parameters explode or freeze if truncated to BF16).

**The Weight-Decay Exclusion Mask:**
- **`wd = 0.0` ALWAYS:** all 1D parameters (`p.ndim < 2`: RMSNorm `gamma`, biases, scalar mixing lambdas, SSM `A_log`/`dt_bias`, MoE routing biases). Decaying `RMSNorm.weight` toward `0` shrinks sublayer outputs and fights residual scaling!
- **`wd = 0.0` OFTEN (test for your scale):** token embeddings (OLMo 2 / `modded-nanogpt` exclude embeddings because rare tokens receive decayed shrink every step without receiving matching gradient updates!).

## Minimal Clean-Room Pseudocode

```python
def split_decay_param_groups(model, weight_decay: float = 0.1, decay_embeddings: bool = False):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_emb = "embed" in name or "wte" in name or "tok_embeddings" in name
        if p.ndim < 2 or name.endswith(".bias") or (is_emb and not decay_embeddings):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
```

## Hyperparameter Knobs & Safe Defaults

- Print the exact list of parameter names in `decay` vs `no_decay` at startup and assert **zero** `norm` or `bias` parameters appear in `decay`!

## 100-Step Smoke Test

- Inspect `RMSNorm.weight.mean()` after 1,000 steps: it should stay centered near `1.0` (if it decays steadily toward `0.7` or `0.5`, a norm weight accidentally landed in the `decay` param group!).

## Tradeoffs, Failure Modes & Scale Behavior

- Keeping these 7 scalar/reduction islands in FP32 costs **<1%–2% total FLOPs** while preventing the vast majority of silent numerical regressions across `124M` through `1T` runs.
