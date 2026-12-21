---
id: attention-sinks-and-quiet-softmax
name: "Attention Sinks, StreamingLLM & Quiet Softmax (softmax1 / Learned Sink Bias)"
category: attention-mechanisms
modalities:
  - text
  - multimodal
era: 2023
summary: "Standard softmax forces attention weights to sum to 1, compelling heads to dump idle probability mass onto initial tokens ('attention sinks'). Adding a constant 1 (softmax1) or a learned per-head denominator sink logit (as in OpenAI gpt-oss-120b/20b) lets heads abstain cleanly without polluting token norms or exploding streaming perplexity."
optimizes:
  - stability
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Attention Sinks
  - StreamingLLM
  - Quiet Softmax
  - softmax1
  - Off-by-One Softmax
  - Learnable Attention Sink Logits
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: distributed-kernel
symptoms_addressed:
  - logit-explosion
  - long-context-degradation
edges:
  requires: []
  synergizes_with:
    - sliding-window-and-hybrid-local-global-attention
    - massive-activations-outlier-kurtosis
    - gated-attention
    - qk-norm
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "StreamingLLM (Xiao et al., 2023)"
    date: "2023-09"
    scale:
      params_total: "7B-65B"
      seq_len: "4M+ streaming"
    outcome: positive
    metric: "streaming_sliding_window_perplexity"
    delta: "Retaining the first few initial 'sink' tokens alongside the sliding window prevented perplexity explosion when evicting older KV cache entries"
    notes: "Showed unmodified pretrained LLMs spontaneously allocate disproportionate attention mass to token 0 regardless of semantic content."
    source_url: "https://arxiv.org/abs/2309.17453"
    locator: "Section 2-4, Figure 2-4"
  - source_label: "Attention Is Off By One (Evan Miller, 2023)"
    date: "2023-07"
    outcome: positive
    metric: "idle_attention_mass_and_outliers"
    delta: "Replacing standard softmax with softmax1 (adding +1 to the denominator) provides an explicit zero-value abstention slot and reduces extreme activation outliers"
    source_url: "https://www.evanmiller.org/attention-is-off-by-one.html"
    locator: "Derivation and softmax1 analysis"
  - source_label: "gpt-oss-120b & gpt-oss-20b Model Card (OpenAI, 2025)"
    date: "2025-08"
    scale:
      params_total: "20B-120B MoE"
      seq_len: 131072
    outcome: positive
    metric: "frontier_production_adoption"
    delta: "Shipped learned per-head attention sink logits directly in the softmax denominator across 1:1 alternating dense and locally banded sliding-window (W = 128) GQA layers"
    notes: "Demonstrates that learned sink logits are preferred over a fixed constant 1 when training frontier MoEs with sliding windows."
    source_url: "https://arxiv.org/abs/2508.10925"
    locator: "Architecture / Attention specification"
assumptions:
  relies_on:
    - "Custom fused attention kernel support for an extra virtual logit or log-sum-exp term in the softmax denominator"
    - "FP32 accumulation for the online softmax max/normalizer update"
  why_it_stalled: "Standard FlashAttention implementations assume exact sum-to-1 softmax normalization over real keys; fixed or learned sink logits required custom kernel forks (until Triton/FlexAttention and FlashAttention updates popularized sink-logit parameters), leading many 2023-2024 teams to rely on explicit <BOS> retention or gated-attention instead."
sources:
  - title: "Efficient Streaming Language Models with Attention Sinks"
    url: "https://arxiv.org/abs/2309.17453"
    kind: paper
  - title: "Attention Is Off By One"
    url: "https://www.evanmiller.org/attention-is-off-by-one.html"
    kind: blog
  - title: "gpt-oss-120b & gpt-oss-20b Model Card"
    url: "https://arxiv.org/abs/2508.10925"
    kind: paper
---

## Problem & Motivation

Standard scaled dot-product attention computes `softmax(q_i^T K_j / sqrt(d))` over causal keys `j <= i`, forcing every attention head's weights to sum strictly to `1.0`—even when the current token has no relevant context to retrieve. Because a head cannot emit an all-zero attention distribution under standard softmax, pretrained Transformers spontaneously repurpose the earliest token(s) in the sequence (typically `<BOS>` or initial punctuation) as a garbage bin for unused probability mass ("attention sinks").

This creates two concrete failures:
1. **Streaming / sliding-window collapse:** During long-context inference or sliding-window attention, evicting the initial sink token removes the denominator anchor, causing sudden entropy shifts and catastrophic perplexity explosion.
2. **Massive activations & quantization pain:** Anchoring huge sink probabilities onto token 0 encourages massive hidden-state outlier channels (see `massive-activations-outlier-kurtosis`), complicating low-precision FP8/INT8/FP4 quantization and training stability.

## Mechanism & Clean-Room Architecture

There are three closely related ways to resolve sink pressure:
1. **StreamingLLM Sink Retention (inference/training heuristic):** Permanently pin the first `s_init` KV slots (often 1–4 tokens) in the cache alongside the sliding window `W`—zero retraining required.
2. **Quiet Softmax (`softmax1`):** Append a fixed constant `1 = exp(0)` to the softmax denominator so each head can route arbitrary mass to an implicit zero value vector:
   `w_j = exp(z_j) / (1 + sum_k exp(z_k))`.
3. **Learned Per-Head Sink Logit (frontier form, e.g. `gpt-oss`):** Introduce one learnable scalar `s_h` per attention head as a virtual key logit paired with a zero value vector:
   `w_j = exp(z_j) / (exp(s_h) + sum_k exp(z_k))`.
   Equivalently, in online FlashAttention log-sum-exp form, initialize the running max `m = s_h` and running normalizer `l = 1.0` (with zero output accumulator `o = 0`).

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class QuietSinkAttention(nn.Module):
    """Reference attention with either fixed softmax1 (s_h=0) or learned per-head sink logit."""
    def __init__(self, num_heads: int, learned_sink: bool = True, init_sink: float = 0.0):
        super().__init__()
        self.learned_sink = learned_sink
        if learned_sink:
            # FP32 scalar per head; one parameter per head adds negligible memory
            self.sink_logits = nn.Parameter(torch.full((num_heads,), init_sink, dtype=torch.float32))
        else:
            self.register_buffer("sink_logits", torch.zeros(num_heads, dtype=torch.float32))

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool = True):
        # q, k, v: [B, H, T, D]
        scale = q.shape[-1] ** -0.5
        logits = torch.matmul(q, k.transpose(-2, -1)).float() * scale  # [B, H, T, T]
        if is_causal:
            t = q.shape[-2]
            causal = torch.ones((t, t), dtype=torch.bool, device=q.device).triu(diagonal=1)
            logits = logits.masked_fill(causal, float("-inf"))

        # Append virtual sink column [B, H, T, 1] with zero value contribution
        sink = self.sink_logits.view(1, -1, 1, 1).expand(q.shape[0], -1, q.shape[2], 1)
        logits_with_sink = torch.cat([logits, sink], dim=-1)
        probs = F.softmax(logits_with_sink, dim=-1)[..., :-1]  # Drop sink mass (maps to v=0)
        return torch.matmul(probs.to(v.dtype), v)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Kernel compatibility & silent throughput cliffs:** Standard cuDNN/FlashAttention-2 kernels do not expose a sink-logit argument. Naively materializing `[B, H, T, T]` to append a sink logit obliterates FlashAttention's `O(T)` HBM savings. In production, implement the sink via a fused Triton kernel (initializing `m_i = sink_h, l_i = 1.0` in online softmax) or a native `sink` parameter in FlashAttention/FlexAttention/serving engines (vLLM/SGLang).
- **Train/serve denominator mismatch:** If you train with learned sink logits, verify the serving engine actually reads and applies `sink_logits` in FP32. Dropping or casting the sink parameter to 0 silently shifts every head's output magnitude and ruins long-context accuracy.
- **Weight decay hazard:** Never apply weight decay to `sink_logits`; decaying the sink bias toward `0.0` arbitrarily locks the abstention threshold at `exp(0) = 1`.
- **BF16/FP32 accumulation:** Compute `max(m_i, sink_h)` and `exp(sink_h - m_i)` strictly in FP32. When a head learns a strongly negative sink logit (always attend) or strongly positive sink logit (mostly abstain), BF16 subtraction can underflow gradients cleanly to zero.
- **Interaction with `gated-attention`:** Both mechanisms allow heads to suppress output. Per-head sink logits are far cheaper (1 scalar/head) and cleaner for denominator stability, whereas output sigmoid gating adds input-dependent `O(D)` expressivity.

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| Sink mode | Learned per-head logit | Fixed `0` (`softmax1`) vs learned `s_h` | Fixed `softmax1` is zero-param; learned `s_h` lets layers/heads specialize |
| `init_sink` | `0.0` | `-2.0` to `+2.0` | `0.0` matches `softmax1` at step 0; too positive mutes early gradients |
| Weight decay on `sink_logits` | `0.0` | Always `0.0` | Exempt alongside RMSNorm gains and biases |
| StreamingLLM `s_init` | `4` tokens | `1` to `16` | For unmodified pretrained checkpoints without sink logits |
| Sink precision | `fp32` | `fp32` | Required in both parameter storage and online softmax LSE accumulation |

## 100-Step Smoke Test

1. **Exact reference parity:** Compare your fused Triton/CUDA kernel against the FP32 `torch.cat` reference above over random `(q, k, v, sink_logits)` including extreme values (`sink_h = -20, 0, +20`); forward output and `d_sink` gradients must match within `< 1e-3` (BF16) / `< 1e-5` (FP32).
2. **Probability mass check:** Log `sink_mass = 1 - probs.sum(dim=-1)` per layer/head at step 100. Healthy heads exhibit diverse abstention rates (some near `0`, syntactic/idle heads `0.1-0.8`), rather than all saturated at `0.0` or `1.0`.
3. **Token-0 attention share:** Verify token-0 attention share drops dramatically relative to a vanilla softmax baseline over the same 100 steps.

## When NOT to Use

- Short-context runs using off-the-shelf unmodified FlashAttention libraries where adding a custom kernel creates unacceptable engineering blast radius—keeping an explicit `<BOS>` token or using `gated-attention` is simpler.
- Checkpoints already pretrained with standard softmax if you only need inference streaming: use StreamingLLM sink-token caching instead of blindly injecting `softmax1` at inference without continued training.
