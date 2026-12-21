---
id: dense-to-moe-upcycling
name: Sparse Upcycling (Initializing MoE Experts from a Pre-trained Dense Checkpoint)
category: model-growth-transfer
modalities:
  - text
  - vision
  - multimodal
era: 2022
summary: "Converts an existing pre-trained dense Transformer into a sparse MoE by replicating (or partitioning + partially re-initializing) its FFN weights into E experts and adding a freshly initialized router, reclaiming 40%-60% of dense training compute for rapid MoE convergence."
optimizes:
  - compute-efficiency
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Sparse Upcycling
  - Dense-to-MoE Conversion
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: regime-dependent
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - aux-loss-free-moe-balancing
    - moe-granularity-scaling-laws
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Sparse Upcycling (Komatsuzaki et al., Google, ICLR 2023)"
    date: "2022-12"
    scale:
      params_total: "T5 & ViT Base/Large/XL"
      precision: "bf16"
    outcome: positive
    metric: "compute_savings_vs_from_scratch"
    delta: "Outperformed from-scratch MoE and continued dense training while requiring <50% of the compute budget of training an MoE from scratch"
    notes: "Copies attention, norms, and embeddings directly; replicates dense FFN into every expert and normalizes top-k weights so step-0 function is preserved."
    source_url: "https://arxiv.org/abs/2212.05055"
    locator: "Section 3-4, Figure 1-4"
  - source_label: "Qwen1.5-MoE-A2.7B Release (Alibaba Qwen Team — Fine-Grained Shared-Expert Upcycling)"
    date: "2024-03"
    scale:
      params_total: "1.8B dense -> 14.3B total / 2.7B active MoE"
      precision: "bf16"
    outcome: positive
    metric: "training_cost_and_inference_speed"
    delta: "Upcycled dense Qwen-1.8B into a 14.3B/2.7B-active fine-grained MoE matching 7B dense models (Qwen1.5-7B / Mistral 7B) with ~25% of training resources and ~1.74x faster inference"
    notes: "Demonstrated strong savings at moderate continual compute budgets by combining fine-grained experts with always-on shared experts."
    source_url: "https://qwenlm.github.io/blog/qwen-moe/"
    locator: "Qwen1.5-MoE Release Blog (Upcycling & Architecture)"
  - source_label: "Drop-Upcycling & Frontier Long-Horizon Tradeoff"
    date: "2025-02"
    scale:
      params_total: "multi-B dense-to-MoE upcycling"
      precision: "bf16"
    outcome: mixed
    metric: "long_horizon_specialization"
    delta: "Exact weight cloning slows expert symmetry-breaking during longer continual pre-training; partially re-initializing duplicated expert weights (Drop-Upcycling) accelerates specialization and outperforms vanilla upcycling"
    notes: "For ultra-long 10T+ frontier runs (e.g., DeepSeek-V3 671B), training sparse MoEs from scratch avoids symmetry-breaking drag altogether."
    source_url: "https://arxiv.org/abs/2502.19261"
    locator: "Abstract & Method (Drop-Upcycling)"
sources:
  - title: "Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints"
    url: "https://arxiv.org/abs/2212.05055"
    kind: paper
  - title: "Qwen1.5-MoE: Matching 7B Model Performance with 1/3 Activated Parameters"
    url: "https://qwenlm.github.io/blog/qwen-moe/"
    kind: blog
  - title: "Drop-Upcycling: Training Sparse Mixture of Experts with Partial Re-initialization"
    url: "https://arxiv.org/abs/2502.19261"
    kind: paper
---

## Mechanism

When you already paid to pre-train a strong dense Transformer (e.g., `7B` or `14B`), **Sparse Upcycling** turns it into a sparse MoE without starting from random noise:
1. Copy embeddings, attention layers, and norms directly from the dense checkpoint.
2. Convert each dense FFN into `E` experts—either by cloning the dense FFN (coarse upcycling) or slicing its hidden neurons into `G` fine-grained chunks (`moe-granularity-scaling-laws`) and tiling/re-initializing a fraction (`Drop-Upcycling`) to break symmetry immediately.
3. Initialize the router `W_router` with small variance (`std ~ 0.01–0.02`) and normalize top-`k` gating weights to sum to `1.0` so at step 0 the MoE approximates the exact dense model output (near-zero initial loss shock!).

## Minimal Clean-Room Pseudocode

```python
import torch

@torch.no_grad()
def upcycle_dense_ffn_to_fine_experts(w_dense: torch.Tensor, n_experts: int, granularity: int, reinit_frac: float = 0.25):
    # w_dense: [d_ff, d_model]; slice into `granularity` chunks, tile to `n_experts`, reinit fraction for symmetry breaking
    chunks = w_dense.chunk(granularity, dim=0)
    experts = torch.stack([chunks[i % granularity].clone() for i in range(n_experts)], dim=0)
    if reinit_frac > 0:
        mask = torch.rand(n_experts, chunks[0].size(0), 1, device=w_dense.device) < reinit_frac
        noise = torch.randn_like(experts) * w_dense.std()
        experts = torch.where(mask, noise, experts)
    return experts
```

## Hyperparameter Knobs & Safe Defaults

- **LR re-warmup:** Re-warm LR from `0` to a moderate peak (`~0.3×–0.5×` of scratch peak LR, higher for the newly initialized router!) over `1,000–2,000` steps so fresh router gradients don't corrupt pre-trained attention weights.
- **Symmetry breaking:** Pure identical cloning delays expert divergence; slicing dense FFN neurons across experts (`Qwen1.5-MoE` / `Drop-Upcycling`) accelerates specialization dramatically.

## 100-Step Smoke Test

- Verify step-0 validation loss of the upcycled MoE is within `+0.05` nats of the source dense checkpoint (if loss jumps to `>5.0`, your top-k routing weights aren't normalized to preserve dense output scale!), and track pairwise cosine similarity between expert weights over the first `2,000` steps to confirm experts are actually diverging.

## Tradeoffs, Failure Modes & Scale Behavior

- **When to upcycle vs train from scratch:** Upcycling dominates when you have a fixed/moderate compute budget (`< 2T` tokens) and an existing strong dense checkpoint. When training a brand-new `10T–15T` frontier model (like DeepSeek-V3 or Kimi K2), training the MoE **from scratch** avoids symmetry-breaking drag and matches or beats upcycling cleanly.
