---
id: hyena-and-shortconv-hybrids
name: "Gated Convolution & ShortConv Hybrids (Hyena, StripedHyena & LFM2)"
category: subquadratic-hybrids
modalities:
  - text
  - audio
  - bio-scientific
  - multimodal
era: 2023
summary: "Replaces most quadratic attention layers with multiplicatively gated depthwise causal convolutions—spanning FFT-based implicit long convolutions (Hyena / StripedHyena) to ultra-fast edge-optimized double-gated short convolutions (ShortConv / LIV conv) interleaved with GQA in Liquid AI's LFM2 family (350M-8.3B)."
optimizes:
  - systems-throughput
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Hyena
  - StripedHyena
  - ShortConv
  - LFM2
  - Gated Convolution Hybrid
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - downstream-inference
blast_radius: local-module
symptoms_addressed:
  - low-mfu
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - grouped-query-attention
    - hybrid-ssm-transformer-interleaving
    - swiglu-and-gated-ffns
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Hyena Hierarchy: Towards Larger Convolutional Language Models (Poli et al., ICML 2023)"
    date: "2023-02"
    scale:
      params_total: "155M-355M (and genomics/long-ctx)"
      seq_len: "Up to 131K"
    outcome: positive
    metric: "long_context_speedup_and_lm_quality"
    delta: "Matched GPT-style Transformer perplexity with subquadratic O(N log N) implicit long gated convolutions, delivering massive speedups at long sequences (later used in StripedHyena and genomics models like Evo)"
    source_url: "https://arxiv.org/abs/2302.10866"
    locator: "Section 3-4, Table 1-4"
  - source_label: "Together AI StripedHyena Repository"
    date: "2023-12"
    scale:
      params_total: "7B (StripedHyena-Hessian/Nous)"
      seq_len: "32K"
    outcome: positive
    metric: "hybrid_long_context_deployment"
    delta: "Interleaving gated long convolutions with rotary attention layers closed the associative recall gap of pure convolutional models while drastically reducing KV cache memory"
    source_url: "https://github.com/togethercomputer/stripedhyena"
    locator: "README and architecture config"
  - source_label: "LFM2 Technical Report (Liquid AI, 2025)"
    date: "2025-11"
    scale:
      params_total: "350M-8.3B (dense + MoE)"
      tokens: "Multi-T"
      seq_len: "32K"
    outcome: positive
    metric: "edge_cpu_prefill_and_decode_speedup"
    delta: "Interleaving double-gated ShortConv blocks (depthwise causal conv, zero FFT needed!) with GQA layers achieved up to 2x faster prefill/decode on CPUs/edge devices than pure Transformers while matching or exceeding quality"
    source_url: "https://arxiv.org/abs/2511.23404"
    locator: "Section 2-4, Table 1-5"
assumptions:
  relies_on:
    - "Interleaving periodic GQA/full softmax attention layers to handle long-range associative recall"
    - "Careful causal left-padding (or FlashFFTConv / Triton short-conv kernels) to prevent future token leakage and FFT wrap-around artifacts"
  why_it_stalled: "Pure long-FFT Hyena convolutions trail DeltaNet/attention hybrids on exact verbatim retrieval and suffer FP16 FFT precision issues; modern 2025-2026 gated conv hybrids (like LFM2 ShortConv) therefore drop FFT completely and pair tiny ultra-fast local convs with GQA."
sources:
  - title: "Hyena Hierarchy: Towards Larger Convolutional Language Models"
    url: "https://arxiv.org/abs/2302.10866"
    kind: paper
  - title: "togethercomputer/stripedhyena GitHub Repository"
    url: "https://github.com/togethercomputer/stripedhyena"
    kind: repository
  - title: "LFM2 Technical Report"
    url: "https://arxiv.org/abs/2511.23404"
    kind: paper
---

## Problem & Motivation

During inference on edge devices, CPUs, or long-context prompts, even linear attention's `D × D` matrix-state updates can carry significant overhead—and standard full self-attention dominates KV cache and quadratic prefill FLOPs. Yet inspection of trained Transformers consistently shows that **a large fraction of layers only perform local n-gram / short-window mixing**.

**Gated Convolution Hybrids** replace those local mixing layers with **multiplicatively gated causal depthwise convolutions**—either *long* implicit FFT convolutions (`Hyena` / `StripedHyena`) or *tiny* hardware-friendly kernel-size-3/4 double-gated convolutions (`ShortConv` in **LFM2**)—saving global associative recall for a compact minority of GQA attention layers.

## Mechanism & Clean-Room Architecture

- **Hyena / StripedHyena (Long Gated Conv):** Projects input `x` into `(v, x_1, ..., x_N)` (typically order `N = 2` giving `q, k, v` analogue), applies a short depthwise `conv1d`, and alternates elementwise multiplicative gating with **long causal convolutions** `h_n` parameterized by a small coordinate MLP + exponential decay window (executed in `O(L log L)` via FFT or FlashFFTConv). StripedHyena interleaves these gated conv blocks with rotary GQA attention layers.
- **LFM2 Double-Gated ShortConv (Edge-Optimal):** Drops FFT and implicit MLPs completely! Projects `x -> [B, C, x_proj] = W_in x`, gates once (`B * x_proj`), applies a tiny **causal depthwise `conv1d`** (`kernel_size = 3`), gates again (`C * conv_out`), and projects out via `W_out`:
  `y = W_out( C * DepthwiseCausalConv1d(B * x_proj) )`
  During decode, a `ShortConv` layer maintains **only a `kernel_size - 1` ring buffer** (e.g., 2 tokens!)—practically zero cache memory and pure SIMD/SRAM compute!

```python
import torch
import torch.nn as nn

class DoubleGatedShortConv(nn.Module):
    """LFM2-style double-gated causal depthwise ShortConv (zero FFT, O(1) ring-buffer cache)."""
    def __init__(self, d_model: int, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = kernel_size
        self.in_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            groups=d_model,
            padding=kernel_size - 1,  # Causal left-pad; slice off trailing kernel_size-1!
            bias=False,
        )
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        B, T, D = x.shape
        gate_b, gate_c, x_proj = self.in_proj(x).chunk(3, dim=-1)
        bx = (gate_b * x_proj).transpose(1, 2)               # [B, D, T]
        # Strictly causal slice: retain first T steps after left-padding
        conv_out = self.conv(bx)[:, :, :T].transpose(1, 2)   # [B, T, D]
        return self.out_proj(gate_c * conv_out)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **FFT precision & wrap-around bug (Hyena):** Standard `torch.fft.rfft` requires **FP32** (BF16/FP16 cuFFT fails or loses precision catastrophically on `L >= 4K`) and **zero-padding to length `2 * L`** before multiplying spectra. Forgetting `2 * L` padding triggers circular wrap-around where the **end of the sequence leaks causally into token 0!**
- **Causal slice bug in `Conv1d`:** `nn.Conv1d(..., padding=k-1)` pads *both* sides symmetrically! You must slice `[:, :, :T]` (never `[:, :, k-1:]`!) so output `t` sees `[t - (k-1), ..., t]`. Double-check by perturbing token `t + 1`.
- **Document packing boundary leak:** Just like short convs in Mamba/GDN, a `ShortConv` or long `Hyena` conv blurs across packed document boundaries unless you pass document reset masks (`cu_seqlens` / zeroing padded tokens between docs) into a custom packed-conv kernel.
- **Layer ratio tuning (ShortConv vs GQA):** Pure `ShortConv` cannot look beyond `kernel_size * num_layers` tokens. LFM2 uses hardware-in-the-loop architecture search yielding ~10 ShortConv : 6 GQA layers (e.g., placing GQA strategically across depth, never starving the upper layers!).
- **Weight decay on depthwise conv kernels:** Exempt tiny depthwise filter weights (or keep small WD) depending on stability; standard `conv1d` weights have tiny parameter count relative to `in_proj/out_proj`.

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| `kernel_size` (`ShortConv`) | `3` | `3` to `7` | Ring-buffer cache is only `k - 1` tokens per layer! |
| Hybrid ratio (LFM2-class) | `~60-70%` Conv : `30-40%` GQA | `1:1` to `3:1` | Tunes edge speedup vs long-context recall |
| FFT padding (Hyena) | `2 * L` (FP32) | Mandatory | Prevents circular causal leakage |
| Packing isolation | Reset conv state at `<EOS>` | Required | Stops cross-document n-gram bleed |

## 100-Step Smoke Test

1. **Strict causality test:** Perturb token `t + 1` in the input and assert `out[:, t]` is bit-identical (catches `padding` slice bugs and FFT wrap-around instantly!).
2. **Decode ring-buffer parity:** Compare parallel `forward(x[:, :T])` against token-by-token ring-buffer decode; max diff must stay `< 1e-4`.
3. **Device throughput check:** Benchmark prefill + decode latency against a pure GQA baseline on your *actual target hardware* (CPU/edge benefits from ShortConv even more dramatically than H100!).

## When NOT to Use

- Pure H100/B200 frontier runs chasing maximum needle-in-1M-haystack recall per FLOP where `kimi-delta-attention-kda` or `deepseek-sparse-attention-dsa` extracts far more expressive state capacity per layer.
- Pure Hyena FFT models when `L <= 4K` (FFT launch/precision overhead loses to FlashAttention or `ShortConv`).
