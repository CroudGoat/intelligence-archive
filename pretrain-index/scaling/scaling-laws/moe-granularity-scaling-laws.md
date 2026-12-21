---
id: moe-granularity-scaling-laws
name: Fine-Grained MoE Scaling Laws (Expert Granularity, Sparsity & Shared Experts)
category: scaling-laws
modalities:
  - text
  - multimodal
era: 2024
summary: "Establishes that splitting coarse MoE FFNs into many small fine-grained experts (high granularity G = d_ff_dense / d_ff_expert, e.g. 64-384 experts with 6-8 active plus 1-2 shared experts) strictly improves the IsoFLOP loss frontier over coarse 8xTop2 MoEs and dense Transformers."
optimizes:
  - compute-efficiency
  - sample-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Fine-Grained MoE Scaling
  - MoE Granularity Law
  - Shared + Fine-Grained Experts
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - aux-loss-free-moe-balancing
    - expert-parallelism-deepep
  conflicts_with: []
  evolved_from:
    - chinchilla-isoflop-scaling
observations:
  - source_label: "Scaling Laws for Fine-Grained Mixture of Experts (Krajewski et al., ICML 2024)"
    date: "2024-02"
    scale:
      params_total: "Up to 10B+ MoE sweep across compute budgets"
      precision: "bf16"
    outcome: positive
    metric: "isoflop_val_loss"
    delta: "Higher expert granularity G consistently beat coarse MoE (G=1, Mixtral 8x2 style) and dense Transformers at every compute budget, with optimal G growing smoothly with total training FLOPs"
    notes: "Showed combinatorial expert richness (C(N_exp, k)) drives MoE representational efficiency at fixed active FLOPs."
    source_url: "https://arxiv.org/abs/2402.07871"
    locator: "Section 3-5, Figure 1-4"
  - source_label: "DeepSeek-V2 / V3 & Kimi K2 Production Granularity"
    date: "2024-12"
    scale:
      params_total: "671B (256 routed + 1 shared, top-8) / 1T (384 routed + 1 shared, top-8)"
      tokens: "14.8T-15.5T"
      precision: "fp8/bf16"
    outcome: positive
    metric: "active_to_total_param_efficiency"
    delta: "Fine-grained sparsity (~5%-6% active params, 256-384 tiny experts + 1 always-on shared expert) achieved dense-400B+ quality at ~1/10th the training FLOPs per token"
    notes: "Shared always-on expert captures common syntactic/world knowledge so routed experts don't waste redundant parameters duplicating basic knowledge."
    source_url: "https://arxiv.org/abs/2412.19437"
    locator: "Section 2.1.2"
sources:
  - title: "Scaling Laws for Fine-Grained Mixture of Experts"
    url: "https://arxiv.org/abs/2402.07871"
    kind: paper
  - title: "DeepSeek-V3 Technical Report"
    url: "https://arxiv.org/abs/2412.19437"
    kind: report
  - title: "Kimi K2: Open Agentic Intelligence"
    url: "https://arxiv.org/abs/2507.20534"
    kind: report
---

## Mechanism

Early MoEs (Switch Transformer, Mixtral 8×7B) used **coarse experts** where each expert FFN had the full dense hidden width (`granularity G = 1`, `top-1` or `top-2`). **Fine-Grained MoE** slices every FFN into `G` thinner experts (`d_expert = d_ff_dense / G`) and activates `G ×` more experts per token (e.g., `256` experts with `top-8` active instead of `64` experts with `top-2` active—identical total params and identical active FLOPs!).

Why does higher granularity win?
1. **Combinatorial specialization:** `C(256, 8) ≈ 4.1 × 10^14` unique expert combinations vs `C(8, 2) = 28`, letting each token compose fine-grained domain/syntactic features without redundancy.
2. **Shared Expert Isolation:** Dedicating `1–2` always-active **shared experts** absorbs universal linguistic knowledge (grammar, formatting, common facts) so routed experts specialize cleanly!
3. **Hardware-bound ceiling:** Pushing `d_expert` too small (`< 512–1024`) eventually hurts GPU Tensor Core utilization inside Grouped GEMMs and multiplies `All-to-All` dispatch overhead (`expert-parallelism-deepep`).

## Minimal Clean-Room Pseudocode

```python
# Iso-FLOP & Iso-Param Fine-Grained MoE dimension calculation (accounting for n_shared)
def fine_grained_moe_dims(d_ff_dense: int, expansion_ratio: int = 8, granularity: int = 4, top_k_base: int = 2, n_shared: int = 1):
    d_expert = d_ff_dense // granularity
    n_active_routed = top_k_base * granularity - n_shared
    n_routed_total = expansion_ratio * granularity * top_k_base - n_shared
    return {"d_expert": d_expert, "n_shared": n_shared, "n_routed": n_routed_total, "top_k": n_active_routed}
```

## Hyperparameter Knobs & Safe Defaults

- **Sweet-spot active ratio (`N_active / N_total`):** `~5%–15%` (`1/8` to `1/20` sparsity, e.g., `64–384` routed experts with `top-6` to `top-8` active).
- **Minimum `d_expert` for GPU efficiency:** Keep `d_expert >= 768–1024` (and multiple of `128` for FP8 tiles) so Grouped GEMMs stay compute-bound rather than memory-bound.
- **Dense first 1–3 layers (critical DeepSeek-V3 / Qwen3 trick!):** Keep the first `1–3` Transformer layers **dense** (non-MoE) because very early layers exhibit severe token-frequency load skew that destabilizes MoE routing!

## 100-Step Smoke Test

- Compare a `1B total / 250M active` fine-grained MoE (`64 experts, top-6 + 2 shared`) against a `250M` dense baseline at identical wall-clock FLOPs: the MoE should beat the dense baseline decisively within the first `5B` tokens while maintaining `max/mean` expert load `< 1.15` under `aux-loss-free-moe-balancing`.

## Tradeoffs, Failure Modes & Scale Behavior

- Trades dramatically lower training/inference FLOPs per token for **much larger total weight HBM footprint** (harder to serve on single-GPU setups, unbeatable on multi-GPU batched clusters).
- **Overfitting at small token budgets:** Total parameter count `N_total` still needs enough unique tokens to avoid memorizing—pair sparse MoEs with massive deduplicated corpora (`>= 1T–15T` tokens).
