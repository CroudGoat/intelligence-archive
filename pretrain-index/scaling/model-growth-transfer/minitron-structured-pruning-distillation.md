---
id: minitron-structured-pruning-distillation
name: "Minitron: Structured Pruning + Distillation with Teacher Correction"
category: model-growth-transfer
modalities:
  - text
  - multimodal
era: 2024
summary: "Produces compact high-accuracy LLM families (e.g., 15B -> 8B / 4B) by structurally pruning width and depth of a strong larger checkpoint using activation-based importance scores, then recovering performance via short continued pre-training with logit distillation—using Teacher Correction (fine-tuning the teacher briefly on the recovery data) to align distributions."
optimizes:
  - compute-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Minitron
  - Structured Pruning + Distillation
  - Teacher Correction Minitron
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - sample-efficiency
blast_radius: optimizer-loop
symptoms_addressed:
  - val-downstream-mismatch
  - slow-convergence
edges:
  requires:
    - pretraining-logit-distillation
  synergizes_with:
    - overtraining-inference-optimal-scaling
    - late-stage-qat-paretoq-cooldown
  conflicts_with: []
  evolved_from:
    - pretraining-logit-distillation
observations:
  - source_label: "Muralidharan et al. (Compact LMs via Pruning & Distillation)"
    date: "2024-07"
    scale:
      params_total: "15B -> 8B / 4B"
    outcome: positive
    metric: "accuracy_and_token_savings_vs_scratch"
    delta: "Compressing a 15B checkpoint via activation-guided structured pruning + distillation matched or beat from-scratch models using dramatically fewer tokens (e.g., ~40x fewer training tokens reported for the pruned recovery vs full pre-training)"
    notes: "Showed pruning + logit distillation massively outperforms training smaller models from scratch when a strong larger parent checkpoint already exists."
    source_url: "https://arxiv.org/abs/2407.14679"
    locator: "Abstract & Pruning + KD Results"
  - source_label: "Sreenivas et al. (The Minitron Approach: Teacher Correction)"
    date: "2024-08"
    scale:
      params_total: "Llama 3.1 8B -> 4B & Mistral NeMo 12B -> 8B"
    outcome: positive
    metric: "recovery_efficiency_and_teacher_correction"
    delta: "Introduced Teacher Correction (briefly fine-tuning the unpruned teacher on the distillation dataset when distribution shifts exist) and practical guidelines for width vs depth pruning"
    notes: "Showed depth pruning is often easier to tune when targeting throughput/latency, while width pruning tends to preserve slightly higher accuracy depending on target architecture."
    source_url: "https://arxiv.org/abs/2408.11796"
    locator: "Abstract, Best Practices & Teacher Correction Section"
assumptions:
  relies_on:
    - "A strong, already-trained larger teacher checkpoint sharing the exact same tokenizer as the target compact model"
    - "Calibration corpus representative of target domains for scoring layer/channel/head importance"
    - "Recovery token budget for logit-distillation retraining (~tens to ~100B tokens depending on compression ratio)"
  why_it_stalled: "Requires caching/serving full-vocab teacher logits (memory/compute overhead during recovery) and still underperforms multi-trillion-token overtrained standalone small models if pushed to extreme compression ratios (> 2x–3x) without adequate recovery tokens."
sources:
  - title: "Compact Language Models via Pruning and Knowledge Distillation"
    url: "https://arxiv.org/abs/2407.14679"
    kind: paper
  - title: "LLM Pruning and Distillation in Practice: The Minitron Approach"
    url: "https://arxiv.org/abs/2408.11796"
    kind: paper
---

## Problem & Motivation

When building a ladder of model sizes (e.g., `15B → 8B → 4B`, or `12B → 8B`), training every single tier independently from scratch burns immense compute re-learning the same world knowledge repeatedly. Naive unstructured sparsity (`2:4` or magnitude pruning) fails to yield clean dense hardware speedups, while naive **structured pruning alone** destroys accuracy irreversibly.

**Minitron** (NVIDIA, 2024) provides the canonical production recipe for deriving compact **dense** models from a flagship parent: rank width/depth components via simple **activation-based importance scoring** on a small calibration set, physically slice out the weakest channels/heads/layers, and heal the pruned student rapidly via **logit distillation** from the unpruned parent (with **Teacher Correction** whenever the recovery dataset differs from the parent's original training mix!).

## Mechanism & Clean-Room Architecture

1. **Importance Scoring (Forward-only, zero gradients needed)**: Pass a small representative calibration batch (e.g., `~1K` samples) through the unpruned parent model and score:
   - **Hidden embedding dim `j`**: `I_emb(j) = mean(|h_{:,:,j}|)` (L2/mean-abs norm across tokens & layers).
   - **MLP intermediate neuron `k`**: `I_mlp(k) = mean(|act_{:,:,k}|)` (measured inside SwiGLU/FFN before `W_down`).
   - **Attention head `h`**: `I_head(h) = mean(||attn_out_h||_2)` (per-head output norm).
   - **Entire Transformer layer `l`**: **Block-Influence / angular-distance** or **perplexity sensitivity** (how much dropping layer `l` raises calibration loss or changes hidden state `cos_sim(x_l, x_{l+1})`).
2. **Physical Structured Pruning**: Sort scores globally (or per-layer, rounding widths to Tensor-Core-friendly multiples like `128` or `256`!), and physically slice weight tensors to produce a standard contiguous dense checkpoint.
3. **Teacher Correction (optional, crucial under data shift!)**: If the recovery dataset is newer/different from the teacher's original pre-training data, briefly fine-tune the *unpruned teacher* on that recovery dataset first so teacher logits aren't stale or miscalibrated.
4. **Distillation Recovery (`KL` + optional `CE`)**: Train the pruned student with forward KL distillation against teacher logits (`L = KL(p_T || p_S)` often dominates pure CE!).

```python
import torch
import torch.nn.functional as F

@torch.no_grad()
def score_mlp_channels_l2(mlp_acts: torch.Tensor) -> torch.Tensor:
    """mlp_acts: [N_calib, T, d_ff] -> channel importance [d_ff] via L2 norm across tokens."""
    # Minitron-style activation-based importance (simple forward-only metric)
    return mlp_acts.float().pow(2).mean(dim=(0, 1)).sqrt()

def structured_prune_swiglu(w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor, keep_idx: torch.Tensor):
    """Physically slice SwiGLU projections along kept intermediate indices (sorted)."""
    keep_idx = keep_idx.sort().values
    return (
        w_gate[keep_idx, :].contiguous(),
        w_up[keep_idx, :].contiguous(),
        w_down[:, keep_idx].contiguous(),
    )

def minitron_recovery_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    """Forward KL distillation loss (Minitron often uses pure logit KL during recovery)."""
    # Flatten [B, T, V] -> [B*T, V] so reduction="batchmean" divides by B*T (matching F.cross_entropy)
    vocab = student_logits.size(-1)
    p_t = F.softmax(teacher_logits.detach().view(-1, vocab).float() / temp, dim=-1)
    log_p_s = F.log_softmax(student_logits.view(-1, vocab).float() / temp, dim=-1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * (temp ** 2)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Width vs Depth pruning trade-off**: Prune **width** (`d_model`, `d_ff`, heads) when optimizing peak accuracy per parameter; prune **depth** (whole layers) when optimizing *inference latency* on small batches (fewer sequential kernel launches!). Don't forget GQA constraints when pruning attention heads (prune entire KV-head *groups* together so `n_q_heads % n_kv_heads == 0` stays valid).
- **Skipping Teacher Correction on shifted recovery data**: If you prune an older flagship model and distill it on a *newer* curated/multilingual/code corpus without briefly adapting the teacher, the teacher injects stale, low-confidence probabilities on new concepts and caps student recovery!
- **Tensor Core alignment bugs**: Pruning an MLP width from `14336` to `9123` ruins GEMM throughput on Hopper/Blackwell; always round kept counts to clean multiples of `64`/`128` (and divisible by `TP` size).
- **Don't forget LayerNorm / RMSNorm symmetry**: When pruning `d_model`, apply the *same* global `keep_idx` mask identically across embeddings, **all** RMSNorm/LayerNorm weights, residual projections, `lm_head`, and linear inputs/outputs—or residual stream shapes mismatch immediately.
- **Hidden teacher-compute cost**: Serving full-precision teacher forward passes during distillation recovery costs ~`33%` extra FLOPs (no teacher backward needed), and full-vocab `[B*T, V]` teacher logits consume massive HBM—use **top-K sparse logit distillation** or fused online KL kernels.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `prune_ratio` | `~1.3× – 2×` compression | Beyond `2.5×–3×`, accuracy gap widens rapidly vs standalone |
| `importance_metric` | L2/mean-abs activation norm (width) / PPL drop (depth) | Only `~1K` calibration sequences needed |
| `teacher_correction` | On when recovery data != teacher data | Short SFT/CPT of teacher before distillation |
| `distill_loss` | Pure forward `KL` (often beats `KL + CE`) | Verify `KL` vs `KL + α*CE` on a 500-step check |
| `alignment_multiple` | `128` (or `256`) | Keeps pruned GEMMs fast on Tensor Cores |

## 100-Step Smoke Test

- Verify **physical shapes & Tensor Core alignment** after pruning (`config.hidden_size`, `intermediate_size`, `num_attention_heads`, `num_key_value_heads`, `num_hidden_layers`) and confirm the pruned checkpoint loads standalone in standard inference engines with zero wrapper code.
- Run 200 recovery steps comparing **pure CE** vs **KL distillation**: KL distillation should pull validation loss down dramatically faster and smoother than CE alone.

## When NOT to Use

- When you have **no** larger pre-trained parent model with the same tokenizer (you must train from scratch).
- When you need extreme **10×** compression (e.g., `70B → 7B`): iterative step-down pruning (`70B → 30B → 8B`) or direct multi-trillion-token small-model training beats one-shot pruning.
- When targeting **elastic many-in-one deployment** before training starts—compare with `nested-elastic-supernet-pretraining`.
