---
id: rope-and-context-extension
name: Rotary Position Embedding (RoPE) & Long-Context Scaling (ABF / YaRN)
category: positional-encoding
modalities:
  - text
  - vision
  - video
  - audio
  - multimodal
era: 2021
summary: "Encodes relative token distance directly inside Q and K dot products via orthogonal 2D plane rotations, scaled cleanly from 4K to 128K-1M+ contexts via high-base frequency scaling (ABF) and NTK-by-parts frequency interpolation (YaRN)."
optimizes:
  - downstream-inference
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - RoPE
  - YaRN
  - ABF RoPE
  - RoPE Base Scaling
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - long-context-degradation
edges:
  requires: []
  synergizes_with:
    - grouped-query-attention
    - multi-head-latent-attention
    - qk-norm
  conflicts_with:
    - absolute-sinusoidal-and-learned-pe
    - alibi-linear-position-biases
    - t5-relative-position-bias
  evolved_from: []
observations:
  - source_label: "RoFormer (Su et al.)"
    date: "2021-04"
    scale:
      params_total: "110M-340M+"
      precision: "fp32/fp16"
    outcome: positive
    metric: "perplexity_and_length_generalization"
    delta: "Outperformed learned and sinusoidal absolute positional embeddings while remaining compatible with linear-memory attention"
    notes: "Became the near-universal positional encoding backbone of 2022-2026 LLMs and 2D/3D multimodal transformers (mRoPE)."
    source_url: "https://arxiv.org/abs/2104.09864"
    locator: "Section 3-4, Table 1-3"
  - source_label: "YaRN: Efficient Context Window Extension (Peng et al.)"
    date: "2023-08"
    scale:
      params_total: "7B / 13B Llama 2"
      seq_len: 131072
      precision: "bf16"
    outcome: positive
    metric: "long_context_perplexity"
    delta: "Extended 4K base models to 64K-128K using 10x fewer tokens than naive position interpolation by partitioning high vs low frequencies and scaling attention temperature"
    notes: "Adopted inside DeepSeek-V2/V3 (with MLA decoupled RoPE) and modded-nanogpt's progressive window warmup."
    source_url: "https://arxiv.org/abs/2309.00071"
    locator: "Section 3-4, Table 1-2"
  - source_label: "The Llama 3 Herd of Models (Meta)"
    date: "2024-07"
    scale:
      params_total: "8B / 70B / 405B"
      tokens: "15.6T"
      seq_len: 131072
      precision: "bf16"
    outcome: positive
    metric: "long_context_retrieval"
    delta: "Raised RoPE base theta from 10,000 to 500,000 (plus staged context extension 8K -> 128K over ~800B tokens) achieving near-100% 128K needle-in-a-haystack retrieval"
    notes: "Demonstrated that raising theta early (or in staged mid-training) avoids out-of-distribution rotation angles at long distances."
    source_url: "https://arxiv.org/abs/2407.21783"
    locator: "Section 3.4"
sources:
  - title: "RoFormer: Enhanced Transformer with Rotary Position Embedding"
    url: "https://arxiv.org/abs/2104.09864"
    kind: paper
  - title: "YaRN: Efficient Context Window Extension of Large Language Models"
    url: "https://arxiv.org/abs/2309.00071"
    kind: paper
  - title: "The Llama 3 Herd of Models"
    url: "https://arxiv.org/abs/2407.21783"
    kind: report
---

## Mechanism

RoPE rotates adjacent feature pairs `(x_{2i}, x_{2i+1})` in `Q` and `K` by angle `m * theta_i`, where `theta_i = base^(-2i / d_head)` and `m` is token position. Because `R_m^T R_n = R_{n - m}`, the dot product `q_m · k_n` depends strictly on relative distance `n - m`.

**Why naive `base = 10,000` fails past 8K:** Low-frequency dimensions complete less than one full cycle during 4K pre-training and extrapolate poorly when unseen distances appear. Modern pre-training solves this via:
1. **ABF / Base Frequency Scaling (Llama 3 / Qwen):** Increase `base` from `10,000` → `500,000` or `1,000,000+` during long-context mid-training (or from step 0!).
2. **YaRN (NTK-by-parts + Temperature):** Leaves high-frequency (local syntax) dimensions untouched, interpolates low-frequency (long-range) dimensions linearly, blends the middle smoothly, and scales `Q` and `K` by `mscale = sqrt(1 / t) = 0.1 * ln(s) + 1` (equivalently multiplying pre-softmax logits by `1 / t = (0.1 * ln(s) + 1)^2`, or dividing logits by temperature `t = 1 / (0.1 * ln(s) + 1)^2 < 1`) to preserve softmax entropy.

## Minimal Clean-Room Pseudocode

```python
import torch

def build_rope_cache(seq_len: int, head_dim: int, base: float = 500_000.0, device="cuda"):
    # CRITICAL: Always compute inv_freq and trig tables in FP32 (BF16 loses angle precision at >16K!)
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [S, head_dim // 2]
    return freqs.cos(), freqs.sin()

def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, S, H, D]; rotate in FP32 or cast cos/sin cleanly
    x1, x2 = x[..., ::2], x[..., 1::2]
    c, s = cos[None, :x.size(1), None, :].to(x.dtype), sin[None, :x.size(1), None, :].to(x.dtype)
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)
```

## Hyperparameter Knobs & Safe Defaults

- **FP32 frequency bug (notorious code-only pitfall!):** Computing `pos * inv_freq` in BF16 silently rounds position indices above `256` and destroys long-context retrieval beyond `8K–16K`. Always build `inv_freq`, `cos`, and `sin` in **FP32** (or FP64 for `>1M` contexts).
- **Base `theta`:** Use `500_000` (for 128K target) or `1_000_000` (for 256K–1M target), OR start at `10_000` / `500_000` and step up with YaRN during staged context extension.

## 100-Step Smoke Test

- Verify `pos` and `inv_freq` are `torch.float32` (never `bfloat16`), confirm `apply_rope` preserves vector norm (`||apply_rope(q)|| == ||q||` to `<1e-5`), and verify document-packed sequences reset position IDs to `0` at every document boundary!

## Tradeoffs, Failure Modes & Scale Behavior

- **Interleaved vs split-half RoPE convention:** HuggingFace `rotate_half` splits `[0:D/2, D/2:D]` while original RoFormer/Llama pairs `(2i, 2i+1)`. Both are mathematically isomorphic during training from scratch, but mixing conventions when loading checkpoints silently destroys perplexity.
- For multimodal 2D/3D inputs (images/video), extend via **M-RoPE** (partitioning head dims into temporal, height, and width rotary slices).
