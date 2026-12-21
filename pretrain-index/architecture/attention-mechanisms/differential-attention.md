---
id: differential-attention
name: "Differential Transformer (DiffAttn)"
category: attention-mechanisms
modalities:
  - text
  - multimodal
era: 2024
summary: "Splits each attention head's queries and keys into two maps and subtracts them with a learnable per-layer scalar lambda (softmax(Q1 K1^T) - lambda * softmax(Q2 K2^T)), followed by per-head RMSNorm to cancel common-mode attention noise, sharpen long-context retrieval, and suppress massive activation outliers."
optimizes:
  - sample-efficiency
  - downstream-inference
  - stability
evidence_tier: T2_single_ablation
aliases:
  - DiffAttn
  - Differential Attention
  - Diff Transformer
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
blast_radius: distributed-kernel
symptoms_addressed:
  - long-context-degradation
  - logit-explosion
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
    - qk-norm
    - rope-and-context-extension
    - massive-activations-outlier-kurtosis
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Differential Transformer (Ye et al., Microsoft Research, 2024)"
    date: "2024-10"
    scale:
      params_total: "3B-13B"
      tokens: "1T (3B primary scaling)"
      seq_len: 65536
      precision: "bf16"
    outcome: positive
    metric: "loss_and_needle_in_haystack"
    delta: "Matched standard Transformer language modeling loss with ~65% of the model size or training tokens while improving 64K multi-needle retrieval and sharply reducing attention noise and activation outliers"
    notes: "Requires per-head GroupNorm (RMSNorm) scaled by (1 - lambda_init) to keep sublayer output statistics aligned with standard attention."
    source_url: "https://arxiv.org/abs/2410.05258"
    locator: "Section 3-4, Figure 1-5, Table 1-4"
assumptions:
  relies_on:
    - "Dedicated FlashDiffAttention kernel to avoid running two un-fused FlashAttention passes with extra HBM traffic"
    - "Depth-dependent initialization of lambda_init = 0.8 - 0.6 * exp(-0.3 * (layer_idx - 1))"
  why_it_stalled: "While retrieval and outlier reductions replicate cleanly, standard FlashAttention-3/4 and production serving engines (vLLM/SGLang) lack native single-kernel DiffAttn support, adding step-time friction compared to simpler QK-Norm + gated-attention baselines at frontier scale."
sources:
  - title: "Differential Transformer"
    url: "https://arxiv.org/abs/2410.05258"
    kind: paper
---

## Problem & Motivation

Standard softmax attention frequently allocates small, non-zero weights to dozens of irrelevant context tokens ("attention noise"), burying the true needle token beneath common-mode background activations. As sequence length grows, this noise floor accumulates, degrading multi-needle retrieval, in-context learning, and hallucination resistance while producing sharp outlier activations in hidden states.

Inspired by differential amplifiers in electrical engineering and noise-canceling headphones, **Differential Attention** computes two independent softmax attention maps and subtracts them so shared irrelevant context cancels out.

## Mechanism & Clean-Room Architecture

For each differential head, `Q` and `K` are split into two halves `(Q1, Q2)` and `(K1, K2)` each of dimension `d_head // 2` (so total `Q, K, V` parameter count stays identical to a standard Transformer with half the number of heads `H_diff = H_std / 2`, keeping `V` dimension at `2 * d_head`). It computes:

`DiffAttn(Q, K, V) = (softmax(Q1 K1^T / sqrt(d)) - lambda * softmax(Q2 K2^T / sqrt(d))) V`

The scalar `lambda` is parameterized per layer as:
`lambda = exp(lambda_q1 . lambda_k1) - exp(lambda_q2 . lambda_k2) + lambda_init`
where `lambda_q1, lambda_k1, lambda_q2, lambda_k2` are learnable vectors of shape `(d,)` initialized around zero, and `lambda_init = 0.8 - 0.6 * exp(-0.3 * (layer_idx - 1))` (with 1-indexed `layer_idx`).

Crucially, each differential head output is normalized independently by RMSNorm (`GroupNorm` across heads, with a learnable head-shared affine parameter) and multiplied by `(1 - lambda_init)` before concatenation and `W_O`. This compensates for the smaller variance of a difference of two sparse distributions and keeps gradient magnitudes consistent across depth.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class DifferentialAttention(nn.Module):
    def __init__(self, d_model: int, num_diff_heads: int, layer_idx: int, eps: float = 1e-5):
        super().__init__()
        self.h = num_diff_heads
        # Each diff head uses 2 * d_half for Q, K and 2 * d_half for V
        self.d_half = d_model // (2 * num_diff_heads)
        self.scale = self.d_half ** -0.5

        self.wq = nn.Linear(d_model, 2 * self.h * self.d_half, bias=False)
        self.wk = nn.Linear(d_model, 2 * self.h * self.d_half, bias=False)
        self.wv = nn.Linear(d_model, 2 * self.h * self.d_half, bias=False)
        self.wo = nn.Linear(2 * self.h * self.d_half, d_model, bias=False)

        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * layer_idx)  # 0-indexed -> exp(-0.3 * (l-1)) variant
        self.lambda_q1 = nn.Parameter(torch.zeros(self.d_half).normal_(0.0, 0.1))
        self.lambda_k1 = nn.Parameter(torch.zeros(self.d_half).normal_(0.0, 0.1))
        self.lambda_q2 = nn.Parameter(torch.zeros(self.d_half).normal_(0.0, 0.1))
        self.lambda_k2 = nn.Parameter(torch.zeros(self.d_half).normal_(0.0, 0.1))
        self.subln = nn.RMSNorm(2 * self.d_half, eps=eps)

    def forward(self, x: torch.Tensor):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.h, 2, self.d_half).permute(3, 0, 2, 1, 4)  # [2, B, H, T, d]
        k = self.wk(x).view(B, T, self.h, 2, self.d_half).permute(3, 0, 2, 1, 4)
        v = self.wv(x).view(B, T, self.h, 2 * self.d_half).transpose(1, 2)        # [B, H, T, 2d]

        # In production use a fused FlashDiffAttention kernel to avoid 2x HBM round-trips
        a1 = F.scaled_dot_product_attention(q[0], k[0], v, is_causal=True)
        a2 = F.scaled_dot_product_attention(q[1], k[1], v, is_causal=True)

        l1 = torch.exp((self.lambda_q1 * self.lambda_k1).sum(dim=-1).float())
        l2 = torch.exp((self.lambda_q2 * self.lambda_k2).sum(dim=-1).float())
        lam = (l1 - l2 + self.lambda_init).to(a1.dtype)

        out = self.subln(a1 - lam * a2) * (1.0 - self.lambda_init)
        return self.wo(out.transpose(1, 2).contiguous().view(B, T, -1))
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Do NOT drop the `(1 - lambda_init)` post-norm scale:** Without it, early layers (smaller `lambda_init`) and deep layers (larger `lambda_init`) drift sharply in gradient norm and convergence stalls or diverges at higher learning rates.
- **Per-head norm (`GroupNorm`) vs whole-tensor norm:** Normalizing across the flattened `[H * 2d]` vector lets one high-amplitude head suppress all others. You MUST normalize each head independently over its `2 * d_half` channels.
- **Throughput reality without custom kernels:** Calling `scaled_dot_product_attention` twice doubles memory bandwidth traffic for `V` reads and kernel launches, causing a ~10–30% step-time slowdown unless you use the fused FlashDiffAttention kernel.
- **RoPE application:** Apply RoPE separately to `q[0], k[0]` and `q[1], k[1]` with head dim `d_half` (NOT across the concatenated `2 * d_half` vector). Forgetting this breaks positional matching between the two subtracted maps.
- **Weight decay on `lambda_*`:** Applying heavy weight decay pushes `lambda_q1, lambda_k1, lambda_q2, lambda_k2` to 0, silently pinning `lambda = lambda_init` forever. Exempt `lambda_*` vectors from weight decay.
- **GQA pairing:** To combine DiffAttn with GQA, share `k[0], k[1], v` across query groups identically to standard GQA; watch `d_half` so Tensor Core alignment (`d_half >= 32` or `64`) is preserved.

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| `num_diff_heads` | `H_std / 2` | `H_std / 2` | Preserves FLOPs and param count relative to standard Transformer |
| `lambda_init` | `0.8 - 0.6 * exp(-0.3 * (l - 1))` | `0.2` (layer 1) to `~0.8` (deep) | 1-indexed `l`; deeper layers start with stronger subtraction |
| `lambda_q/k` init std | `0.1` | `0.0` to `0.1` | Exempt from weight decay |
| Post-diff norm | Per-head `RMSNorm` * `(1 - lambda_init)` | Required | Use `eps=1e-5` in FP32 accumulation |
| `d_half` | `64` | `32` to `128` | Must stay aligned to FlashAttention kernel head dims |

## 100-Step Smoke Test

1. **Lambda drift check:** Verify `lambda` evolves smoothly away from `lambda_init` and stays bounded (typically `0.1–1.2`); an exploding `exp(lambda_q1 . lambda_k1)` indicates excessive LR or missing FP32 math.
2. **Gradient norm parity:** Compare per-layer `wq/wk/wv/wo` gradient norms against an iso-param standard Transformer over steps 10–100; with `(1 - lambda_init)` scaling, norms should stay within ~0.5x–2x of baseline.
3. **Attention sparsity check:** Confirm `a1 - lam * a2` exhibits sharply lower background mass on irrelevant prefix tokens than standard softmax by step 100.

## When NOT to Use

- Compute-bound frontier runs where no fused FlashDiffAttention kernel is validated for your GPU generation (e.g., Blackwell/Hopper FP8) and step-time overhead outweighs retrieval gains.
- Ultra-tiny heads (`d_model / num_heads <= 32`): halving `d_half` to `<= 16` hurts Tensor Core efficiency and positional resolution under RoPE.
