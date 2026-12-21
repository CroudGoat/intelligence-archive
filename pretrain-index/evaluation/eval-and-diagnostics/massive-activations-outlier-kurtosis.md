---
id: massive-activations-outlier-kurtosis
name: "Activation Outlier Kurtosis & Massive-Activation Diagnostics"
category: eval-and-diagnostics
modalities:
  - text
  - vision
  - multimodal
era: 2024
summary: "Tracks per-layer activation kurtosis, max-to-median magnitude ratios, and sparse token-position massive activations (10,000×-100,000× median acting as implicit bias terms and attention sinks) throughout pre-training to distinguish benign sink formation from real divergence and catch FP8/FP4/INT4 quantization collapse early."
optimizes:
  - stability
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Massive Activations
  - Outlier Kurtosis
  - Activation Max-to-Median Ratio
  - Quantization Outlier Telemetry
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - fp8-fp4-underflow-nan
  - logit-explosion
  - loss-spike
edges:
  requires: []
  synergizes_with:
    - training-telemetry-rank-entropy-update-norm
    - attention-sinks-and-quiet-softmax
    - gated-attention
    - smooth-swiglu-fp8-outlier-mitigation
    - qk-norm
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Massive Activations in Large Language Models (Sun et al., CMU, COLM 2024)"
    date: "2024-02"
    scale:
      params_total: "Llama-2 7B-70B, Mistral, Phi-2, ViT/DINOv2"
      precision: "fp16/bf16/int8/int4"
    outcome: positive
    metric: "outlier_magnitude_ratio_and_bias_role"
    delta: "Identified a tiny handful of input-independent hidden-state channels reaching 10,000×-100,000× the median magnitude—anchored at initial/delimiter tokens—acting as implicit constant bias terms and attention sinks; naively clipping them destroyed perplexity"
    notes: "Showed adding explicit learned attention sink / bias tokens eliminates massive activations cleanly without loss degradation."
    source_url: "https://arxiv.org/abs/2402.17762"
    locator: "Section 2-5, Figure 1-4, Table 1-3"
  - source_label: "Scaling FP8 Training to Trillion-Token LLMs (Fishman et al., 2024)"
    date: "2024-09"
    scale:
      params_total: "7B dense (up to 2T tokens)"
      tokens: "2T"
      precision: "fp8"
    outcome: positive
    metric: "late_stage_outlier_amplification"
    delta: "Demonstrated that correlated SwiGLU projections drive delayed activation outlier growth emerging past 200B+ tokens, blowing up FP8 delayed-scaling dynamic ranges unless tracked and mitigated (Smooth-SwiGLU)"
    notes: "BF16 training loss looks completely healthy while quantization-hostile heavy tails silently compound."
    source_url: "https://arxiv.org/abs/2409.12517"
    locator: "Section 3-4, Figure 2-4"
assumptions:
  relies_on:
    - "Per-layer, per-channel max/median/kurtosis instrumentation on residual stream and FFN/attention inputs (not global averages)"
    - "Distinguishing position-invariant/token-0 massive activations from transient random batch spikes"
  why_it_stalled: "Aggregate tensor norms (L2 norm, mean abs) completely dilute 1-3 extreme scalar entries inside a 10M-element activation tensor, leaving teams blindsided until FP8 NaN divergence or downstream INT4/FP4 quantization collapse hits post-training."
sources:
  - title: "Massive Activations in Large Language Models"
    url: "https://arxiv.org/abs/2402.17762"
    kind: paper
  - title: "Scaling FP8 Training to Trillion-Token LLMs"
    url: "https://arxiv.org/abs/2409.12517"
    kind: paper
---

## Problem & Motivation

Standard training loss curves—and even layer-level L2 activation norms—are **dangerously blind to heavy-tailed outliers**. In LLMs (and ViTs), a *tiny handful* (often 2–4 out of `4,096` channels on just 1–2 tokens, usually token `0` / `<BOS>` or initial delimiters) spontaneously grow to **10,000×–100,000× the median activation magnitude**!

Tracking these outliers distinguishes **two completely different phenomena** that teams routinely misdiagnose:
1. **Benign Massive Activations (Implicit Biases / Sinks):** Constant magnitude across unrelated prompts, anchored on `<BOS>` / delimiter tokens. **Do NOT clip them** post-hoc—doing so destroys perplexity! Instead, fix the *root cause* from step 0 (`attention-sinks-and-quiet-softmax`, `gated-attention`).
2. **Quantization-Hostile Drift (Late-Stage Divergence):** Rapidly growing kurtosis or non-BOS channel spikes inside SwiGLU/linear inputs (e.g., past 200B+ tokens in FP8) that silently crush effective mantissa resolution under FP8/FP4/INT4 scaling (`smooth-swiglu-fp8-outlier-mitigation`).

## Mechanism & Clean-Room Architecture

Attach lightweight read-only diagnostic hooks every `K = 200–1,000` steps on a fixed small diagnostic probe batch (never inside the hot compiled step!) to record **four per-layer outlier statistics**:

1. **Max-to-Median Ratio (`R_max/med`):** `abs_x.max() / (abs_x.median() + 1e-12)`. Flags classic massive activations immediately (`R > 100` mild, `R > 1,000` massive, `R > 10,000` extreme!).
2. **Excess Kurtosis (`κ`):** `E[(x - μ)^4] / σ^4 - 3` (Gaussian = `0`, Laplace = `3`, heavy-tailed LLM outliers = `50–10,000+`). Sensitive to emerging heavy tails *before* single-scalar max spikes explode.
3. **Top-1 Token Anchor & Cross-Batch Variance:** Check *which token position* owns the max (`pos == 0` / `<BOS>`?) and measure the std-dev of that outlier scalar across distinct prompts. Low variance + `pos == 0` = benign implicit sink bias; high variance + mid-sequence random tokens = genuine instability!
4. **Separate `BOS`-Excluded Stats:** Always report kurtosis and `R_max/med` **both with and without token 0** (`x[:, 1:]`) so a single benign BOS sink never hides secondary late-stage outliers growing on content tokens!

```python
import torch

@torch.no_grad()
def activation_outlier_metrics(x: torch.Tensor, sink_mask: torch.Tensor | None = None) -> dict:
    """Compute per-layer massive-activation & excess-kurtosis diagnostics.
    Args:
        x: Activation tensor of shape [B, S, D].
        sink_mask: Optional bool tensor [B, S] marking ALL <BOS>/doc-start sink tokens
            in packed batches. If omitted, excludes only sequence position 0.
    """
    xf = x.detach().float()
    abs_x = xf.abs()

    def _stats(t: torch.Tensor, at: torch.Tensor):
        med = at.median().clamp_min(1e-8)
        mx = at.max()
        mean = t.mean()
        centered = t - mean
        var = (centered * centered).mean().clamp_min(1e-12)
        kurt = (centered ** 4).mean() / (var * var) - 3.0
        return (mx / med).item(), kurt.item(), mx.item()

    all_ratio, all_kurt, all_max = _stats(xf, abs_x)
    # Exclude token 0 (and mid-pack <BOS>/delimiter sinks when sink_mask is supplied!)
    if sink_mask is not None:
        keep = ~sink_mask.bool()
        body_ratio, body_kurt, body_max = _stats(xf[keep], abs_x[keep])
    else:
        body_ratio, body_kurt, body_max = _stats(xf[:, 1:], abs_x[:, 1:])

    # Check if top outlier is pinned to token position 0 across batch items
    tok_max = abs_x.amax(dim=-1)  # [B, S]
    top_pos = tok_max.argmax(dim=-1)  # [B]
    frac_pos0 = (top_pos == 0).float().mean().item()

    return {
        "max_to_med_all": all_ratio,
        "kurtosis_all": all_kurt,
        "max_abs_all": all_max,
        "max_to_med_no_bos": body_ratio,
        "kurtosis_no_bos": body_kurt,
        "max_abs_no_bos": body_max,
        "frac_max_at_pos0": frac_pos0,
    }
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Confusing Benign Sinks With Divergence:** Seeing `max_abs = 3,500` in layer 2 residual streams panics teams into raising gradient clipping or lowering LR—even when `frac_max_at_pos0 == 1.0` and perplexity is spotless. Always check `no_bos` stats separately!
- **Computing `median()` Inside Hot Training Loop:** Calling `torch.median()` on a `[B, S, D]` tensor triggers a huge GPU sort + stall every step. Run hooks **strictly on a tiny fixed 4–8 sequence probe batch** (e.g., inside your periodic eval callback every 500–2,000 steps) and move only scalar summaries to CPU.
- **FP8/INT4 Deployment Blindspot:** A model trained cleanly in BF16 can have `max_to_med_no_bos > 500` inside SwiGLU down-proj inputs—looking great in BF16 val loss yet collapsing completely during post-training INT4/FP8 quantization! Tracking `kurtosis_no_bos` during pre-training acts as an early quantization-readiness canary.
- **Forgetting Layer-Wise Separation:** Averaging kurtosis across all layers hides the 1–2 middle/early bottleneck layers where massive activations actually live (often layers `1–4` and `L-2`). Always log per-layer maxima or heatmaps (`layer_0..layer_L`).
- **Missing Residual Stream vs Linear Input Distinction:** Massive activations sit prominently in the **residual stream and SwiGLU/down-proj inputs**, *after* RMSNorm cancels some scale spikes—instrument both residual output and pre-down-proj MLP activation!

## Knobs & Hyperparameters

| Knob | Typical Range | Effect & Tuning Rule |
|---|---|---|
| `probe_interval_steps` | `200 – 1,000` steps | Cheap diagnostic cadence catching onset of heavy tails before NaNs hit. |
| `probe_batch_tokens` | `4 × 2048` fixed tokens | Fixed prompts let you track cross-prompt variance of specific outlier channels. |
| `alert_ratio_no_bos` | `> 100` (warn) / `> 1,000` (alert) | Signals quantization-hostile content-token outliers requiring Smooth-SwiGLU/sinks/gates. |
| `alert_kurtosis_no_bos` | `> 50` (watch) / `> 500` (alert) | Catches emerging heavy tails earlier than peak max value alone. |
| `log_top_channel_ids` | Top-3 `(layer, dim)` indices | Confirms whether the same fixed channels grow monotonically across checkpoints. |

## 100-Step Smoke Test

1. Attach `activation_outlier_metrics` hooks to residual outputs and MLP `down_proj` inputs on a tiny model (or first 100 steps of a real run) at steps `0, 25, 50, 100`.
2. Confirm step-0 baseline reads healthy Gaussian-like numbers (`kurtosis_all < 10`, `max_to_med_all < 20`), and verify zero slowdown during normal un-hooked steps (`99/100` steps untouched).
3. Deliberately inject a synthetic `1000.0` spike at `x[:, 0, 7]` on layer 2 in a unit test and confirm `frac_max_at_pos0 == 1.0`, `max_to_med_all` flags cleanly, while `max_to_med_no_bos` remains normal!

## When NOT to Use

- Do **not** run full-tensor kurtosis/`median()` calculations on every training step inside `torch.compile` regions (causes severe graph breaks and sync stalls).
- Do **not** trigger automatic emergency clipping solely because `max_to_med_all` rises on `<BOS>` (`frac_max_at_pos0 == 1.0`)—pair with `no_bos` stats and actual loss/grad-norm telemetry first.
