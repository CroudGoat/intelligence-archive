---
id: hypercloning-width-expansion
name: "HyperCloning: Exact Function-Preserving LLM Width Expansion"
category: model-growth-transfer
modalities:
  - text
  - multimodal
era: 2024
summary: "Expands the hidden width (embeddings, RMSNorm/LayerNorm, attention heads, and MLP dimensions) of a pre-trained LLM into a wider target architecture such that the expanded model produces the exact same next-token probability distribution prior to continued pre-training. Eliminates the initial expansion loss spike while requiring symmetry-breaking noise and careful optimizer handling."
optimizes:
  - compute-efficiency
  - stability
evidence_tier: T2_single_ablation
aliases:
  - HyperCloning
  - Exact Function-Preserving Width Expansion
  - Scaling Smart
scale_regimes:
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - stability
blast_radius: local-module
symptoms_addressed:
  - loss-spike
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - ligo-linear-growth-operator
    - solar-depth-up-scaling
  conflicts_with: []
  evolved_from:
    - progressive-depth-width-growth
observations:
  - source_label: "HyperCloning (Samragh et al., Apple ML)"
    date: "2024-09"
    scale:
      params_total: "multi-B LLM width expansion"
    outcome: positive
    metric: "step_0_loss_preservation_and_training_speedup"
    delta: "Preserved exact step-0 next-token output distribution upon expanding LLM width across embeddings, norms, attention, and MLPs, accelerating pre-training versus random initialization and heuristic expansion"
    notes: "Handles exact scaling factors across RMSNorm/LayerNorm, residual projections, GQA/MHA heads, and SwiGLU/MLP dimensions so outputs match bit-near-exactly before continued pre-training."
    source_url: "https://arxiv.org/abs/2409.12903"
    locator: "Abstract & HyperCloning Expansion Analysis"
  - source_label: "apple/ml-hypercloning Official Repo"
    date: "2024"
    scale:
      params_total: "LLM width expansion utilities"
    outcome: positive
    metric: "open_source_implementation"
    delta: "Provides reference PyTorch implementation for exact function-preserving width cloning of Transformer LLMs"
    source_url: "https://github.com/apple/ml-hypercloning"
    locator: "Repository README"
assumptions:
  relies_on:
    - "Integer (or structured SNR-preserving) width expansion factor k across hidden dimension, FFN width, and attention head count"
    - "Exact accounting of normalization (RMSNorm/LayerNorm) variance preservation and down-projection scaling"
    - "Symmetry-breaking mechanism (tiny noise, dropout, or stochastic data differences) so cloned neurons diverge during continued pre-training"
  why_it_stalled: "Purely exact cloning keeps duplicated channels mathematically symmetric—without careful symmetry-breaking noise (and fresh AdamW moment handling), duplicated weights receive identical gradients and effectively waste the added width capacity."
sources:
  - title: "Scaling Smart: Accelerating Large Language Model Pre-training with Small Model Initialization"
    url: "https://arxiv.org/abs/2409.12903"
    kind: paper
  - title: "apple/ml-hypercloning"
    url: "https://github.com/apple/ml-hypercloning"
    kind: repository
---

## Problem & Motivation

Expanding a pre-trained LLM's **width** (`d_model` and `d_ff`) naively—by zero-padding, random-filling, or blindly copying matrix blocks—breaks **RMSNorm/LayerNorm** scaling, changes attention dot-product magnitudes, and triggers a severe loss spike that wastes billions of tokens just recovering the small model's accuracy.

**HyperCloning** (Samragh et al., Apple ML, 2024) derives exact algebraic replication and rescaling rules across **every** component of a modern decoder-only LLM (token embeddings, RMSNorm/LayerNorm, Q/K/V/O attention including RoPE & GQA, SwiGLU/MLP, residual connections, and `lm_head`) so that for **integer expansion factor `k`** (e.g., `2×` width), the expanded model computes the **exact same logits and loss** on every input token at step `0`!

## Mechanism & Clean-Room Architecture

For integer width multiplier `k` (`d_new = k * d_old`, keeping `d_head` fixed and multiplying `n_heads` by `k`):
1. **Token embeddings (`E ∈ R^{V × d}`)**: Repeat along the embedding axis `k` times (`[e, e, ..., e]`). Notice that for every vector `v`, repeating it `k` times keeps its **RMS identical**: `rms([v, v]) == rms(v)`!
2. **RMSNorm / LayerNorm weights (`γ ∈ R^d`)**: Repeat `γ` `k` times. Since input hidden vectors consist of `k` identical copies, `RMSNorm([x, x]) * [γ, γ]` equals `[RMSNorm(x)*γ, ..., RMSNorm(x)*γ]` **exactly**.
3. **Linear projections (`W ∈ R^{out × in}`)**: Tile `W` into a `k × k` block matrix (or copy `W` across output blocks), and **divide by `k` along the input-repetition axis** so summing `k` identical input copies produces the exact original output in each output copy: `W_new = (1 / k) * tile(W, (k, k))`.
   - *Key detail for attention*: Keep `head_dim` fixed and clone entire attention heads `k` times (`Q, K, V` projections scale input by `1/k`, preserving per-head RoPE and attention scores identically!). Then `W_O` divides by `k` across the `k` duplicated head outputs.
4. **Unembedding (`lm_head ∈ R^{V × d}`)**: Repeat along input dim `k` times and **divide by `k`** so logits match identically: `([h, h] @ [U/k, U/k]^T) == h @ U^T`.
5. **Symmetry Breaking**: Add **exact-preserving** (zero-sum across cloned copies, or small balanced) noise—otherwise duplicated copies receive identical gradients forever!

```python
import torch

def hyperclone_embedding(emb: torch.Tensor, k: int) -> torch.Tensor:
    """emb: [V, d] -> [V, k*d] preserving RMS exactly."""
    return emb.repeat(1, k)

def hyperclone_norm(gamma: torch.Tensor, k: int) -> torch.Tensor:
    """gamma: [d] -> [k*d]."""
    return gamma.repeat(k)

def hyperclone_linear(w: torch.Tensor, k_out: int, k_in: int, noise_std: float = 0.0) -> torch.Tensor:
    """Clean-room HyperCloning replication for W: [out, in].

    Divides by k_in so summing k_in identical input copies preserves exact outputs.
    Optional zero-sum symmetry-breaking noise across the k_in input-copy blocks keeps
    step-0 outputs mathematically unchanged while breaking cloned neuron symmetry.
    """
    w_exp = w.repeat(k_out, k_in) / float(k_in)
    if noise_std > 0.0 and k_in >= 2:
        # Subtract mean along the k_in repetition axis so identical input copies cancel the noise
        noise = torch.randn(k_out * w.shape[0], k_in, w.shape[1], device=w.device, dtype=w.dtype)
        noise = noise - noise.mean(dim=1, keepdim=True)
        w_exp = w_exp + noise_std * noise.reshape_as(w_exp)
    return w_exp

def hyperclone_lm_head(u: torch.Tensor, k_in: int) -> torch.Tensor:
    """u: [V, d] -> [V, k*d] preserving output logits identically."""
    return u.repeat(1, k_in) / float(k_in)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Forgetting zero-sum symmetry breaking destroys capacity**: If you clone with `noise_std = 0.0` (exact symmetry) and train with deterministic AdamW without dropout, every duplicated neuron stays **mathematically identical forever**—you pay `k^2×` FLOPs to train `k` copies of the exact same small model! Add small symmetry-breaking noise (or zero-mean anti-symmetric noise on `W_new`, which preserves step-0 output *exactly* when paired across input copies, or tune noise in `apple/ml-hypercloning`).
- **Tied embeddings vs untied `lm_head` conflict**: Notice `hyperclone_embedding` does *not* divide by `k`, whereas `hyperclone_lm_head` *does* divide by `k`! If your source model ties `embed_tokens` and `lm_head`, you must either **untie** them upon expansion or insert an explicit `1/k` logit scale factor (or rescale embedding/norm norms cleanly).
- **Non-integer expansion factors & SNR**: When target width isn't an exact multiple of source width (e.g., `1.5×`), exact block replication requires careful partial-tile scaling / projection to preserve signal-to-noise ratio (handled specifically in `apple/ml-hypercloning`).
- **Scale-down of weights interacts with AdamW `eps` and Weight Decay**: Dividing `W` by `k` shrinks absolute parameter magnitudes—if your optimizer uses a large `eps` or unscaled WD, small entries behave differently right after expansion. Check initial grad norms and LR warmup!
- **Width cloning does not add depth**: Pair with `solar-depth-up-scaling` or `ligo-linear-growth-operator` if expanding both width and depth.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `expansion_factor (k)` | `2` (integer cleanest) | Non-integer requires partial-channel rescaling (`ml-hypercloning`) |
| `symmetry_noise` | Small balanced/anti-symmetric | Verify step-0 loss bump stays minimal while gradients diverge |
| `tied_embeddings` | Untie on expand (or scale logits by `1/k`) | Mandatory to avoid `k×` logit explosion on step 0 |
| `lr_warmup_post_expand` | Brief warmup + tuned peak | Heals transition from cloned to diverged subspace |

## 100-Step Smoke Test

- **Exact parity check (Step 0, `noise_std = 0`):** Feed a random token batch `[B, T]` through both source model and expanded model in FP32. Verify `max(|logits_exp - logits_src|) < 1e-4`! Any larger discrepancy reveals a missed `1/k` factor, RoPE/GQA head shuffle bug, or tied-embedding bug.
- **Divergence check (Steps 1–100 with symmetry breaking):** Verify cosine similarity between cloned neuron pairs drops smoothly away from `1.0` over the first 100 steps while validation loss strictly decreases below the source model.

## When NOT to Use

- If you only need to scale **depth** (number of layers)—`solar-depth-up-scaling` preserves tensor shapes and embedding tying cleanly with far simpler code.
- If your serving stack requires drastically different `head_dim` or tokenizer between source and target models (changing `head_dim` breaks exact RoPE preservation).
