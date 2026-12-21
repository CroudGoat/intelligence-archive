---
id: test-time-and-speculative-scaling-laws
name: "Joint Train-to-Test (T²) & Speculative Decoding Scaling Laws"
category: scaling-laws
modalities:
  - text
  - multimodal
era: 2025
summary: "Couples pre-training (N, D) allocation directly to modern inference strategies: Train-to-Test (T²) scaling laws show heavy test-time compute (search, Best-of-N, repeated sampling) pushes compute-optimal pre-training further toward overtraining smaller models, while Speculative Decoding Scaling Laws (SDSL) link draft/target pre-training hyperparameters and perplexity directly to acceptance rate and throughput."
optimizes:
  - downstream-inference
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - Train-to-Test Scaling Laws
  - T2 Scaling Laws
  - Speculative Decoding Scaling Laws
  - SDSL
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: regime-dependent
trades_off:
  - sample-efficiency
blast_radius: config-only
symptoms_addressed:
  - val-downstream-mismatch
  - low-mfu
edges:
  requires:
    - chinchilla-isoflop-scaling
    - overtraining-inference-optimal-scaling
  synergizes_with:
    - nested-elastic-supernet-pretraining
    - precision-aware-scaling-laws
  conflicts_with: []
  evolved_from:
    - overtraining-inference-optimal-scaling
observations:
  - source_label: "Roberts et al. (Test-Time Scaling Makes Overtraining Compute-Optimal)"
    date: "2026-04"
    scale:
      params_total: "scaling law analysis"
    outcome: positive
    metric: "joint_train_test_compute_optimality"
    delta: "Showed that allocating significant test-time compute (repeated sampling / search / Best-of-N) pushes the compute-optimal pre-training frontier even further toward overtraining smaller models"
    notes: "Extends inference-optimal overtraining laws by incorporating test-time compute amplification per query alongside query volume."
    source_url: "https://arxiv.org/abs/2604.01411"
    locator: "Abstract & T^2 Scaling Law Derivation"
  - source_label: "Scaling Laws for Speculative Decoding (2025)"
    date: "2025-05"
    scale:
      params_total: "draft + target pairs"
    outcome: positive
    metric: "acceptance_rate_vs_draft_pretraining"
    delta: "Modeled speculative decoding acceptance rate and speedup as predictable scaling functions of draft/target model capacity and pre-training tokens"
    source_url: "https://arxiv.org/abs/2505.07858"
    locator: "Abstract & Acceptance Rate Scaling Experiments"
  - source_label: "SDSL (Speculative Decoding Scaling Laws, 2026)"
    date: "2026-03"
    scale:
      params_total: "draft + target throughput optimization"
    outcome: positive
    metric: "end_to_end_serving_throughput"
    delta: "Linked draft/target pre-training hyperparameters and perplexity directly to speculative acceptance rate and serving throughput optimization"
    source_url: "https://arxiv.org/abs/2603.11053"
    locator: "Abstract & Throughput Optimization Formulation"
assumptions:
  relies_on:
    - "Known or bounded deployment regime (expected query volume, test-time sampling multiplier K, verifier cost, and target latency hardware)"
    - "Shared tokenizer and aligned training distribution between draft and target models (for speculative decoding laws)"
  why_it_stalled: "Optimal (N, D) shifts sharply with deployment assumptions (query volume, verifier availability, RL/SFT post-training gains, and batch-size arithmetic intensity during serving), so teams often fall back on simpler rules of thumb when deployment shapes are uncertain at pre-training launch."
sources:
  - title: "Test-Time Scaling Makes Overtraining Compute-Optimal"
    url: "https://arxiv.org/abs/2604.01411"
    kind: paper
  - title: "Scaling Laws for Speculative Decoding"
    url: "https://arxiv.org/abs/2505.07858"
    kind: paper
  - title: "Speculative Decoding Scaling Laws (SDSL): Throughput Optimization Made Simple"
    url: "https://arxiv.org/abs/2603.11053"
    kind: paper
---

## Problem & Motivation

Classic `chinchilla-isoflop-scaling` optimizes pre-training loss per **training FLOP** (`6ND`), ignoring inference entirely. First-generation `overtraining-inference-optimal-scaling` added total deployment query volume (`Q` queries of average length `L_q`), shifting compute toward smaller, overtrained models—but still assumed **one greedy/single pass per query**.

Modern frontier serving breaks that assumption in two directions:
1. **Heavy test-time compute (`T²`)**: Generating `K` samples / Best-of-N / tree search / long reasoning chains multiplies inference FLOPs per query by `K×–100×`, dramatically amplifying the value of every parameter shaved off `N`—even if you spend more pre-training tokens `D` to make the smaller model sharper.
2. **Speculative decoding (`SDSL`)**: When pairing a large target model `(N_t, D_t)` with a fast draft model `(N_d, D_d)`, total serving throughput depends jointly on draft latency, target verification latency, and the **token acceptance rate `α`**—which scales predictably with draft/target pre-training quality and loss gap!

## Mechanism & Clean-Room Architecture

**1. Joint Train-to-Test (`T²`) Total Compute Model**:
Minimize task error `Err(N, D, K)` subject to total lifecycle compute:

$$
C_{\text{total}} = \underbrace{6 N D}_{\text{pre-training}} + \underbrace{Q \cdot K \cdot (2 N L_{\text{out}} + c_{\text{verify}})}_{\text{test-time inference}}
$$

Even at moderate `Q`, multiplying by the test-time budget factor `K` increases the marginal cost of `N` relative to `D`, driving the optimal `(N*, D*)` steeply further into the **overtrained regime** (`D*/N* >> 20`).

**2. Speculative Decoding Throughput Model (`SDSL`)**:
Given speculative block length `γ`, per-step draft cost `t_d(N_d)`, target parallel verification cost `t_t(N_t, γ)`, and expected per-token acceptance probability `α(N_d, D_d; N_t, D_t)` (estimated as a monotone decreasing function of draft-target loss/KL gap), expected accepted tokens per cycle is:

$$
E[\text{tokens}] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}
$$

Effective tokens per second is therefore `E[tokens] / (γ * t_d + t_t)`. Under SDSL, spending a small slice of FLOPs to **overtrain a tiny aligned draft model** (matching the target tokenizer and data diet) often maximizes overall system throughput far more than scaling a slightly larger under-trained draft model.

```python
def speculative_expected_speedup(
    alpha: float,
    gamma: int,
    draft_step_ms: float,
    target_verify_ms: float,
    target_baseline_ms: float,
) -> float:
    """Clean-room speculative decoding speedup estimator (expected tokens / cycle time)."""
    if abs(1.0 - alpha) < 1e-6:
        expected_tokens = float(gamma + 1)
    else:
        expected_tokens = (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)
    cycle_ms = gamma * draft_step_ms + target_verify_ms
    return (expected_tokens / cycle_ms) * target_baseline_ms

def total_t2_flops(N: float, D: float, queries: float, test_samples_k: float, tokens_per_sample: float) -> float:
    """Total lifecycle FLOPs coupling pre-training (6ND) with test-time sampling (2N * tokens)."""
    return 6.0 * N * D + queries * test_samples_k * (2.0 * N * tokens_per_sample)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Draft-model tokenizer / data mismatch tanks `α`**: SDSL's clean acceptance-rate scaling assumes the draft and target share the exact same tokenizer and strongly aligned pre-training/annealing distributions. Pairing an off-the-shelf draft trained on different web data collapses `α` even at matching perplexity!
- **Latency vs FLOPs at high batch size**: Speculative decoding shines in **memory-bandwidth-bound** low-batch decoding (`t_t(γ) ≈ t_t(1)`). At very high serving batch sizes where target verification becomes compute-bound, `t_t(γ)` grows linearly with `γ`, sharply shifting SDSL's optimum downward (or favoring smaller `γ = 1–2` / MTP heads).
- **Sensitivity to `Q` and `K`**: If actual deployment query volume `Q` turns out 10× smaller than projected—or post-training RLVR dramatically alters test-time pass@K curvature—an aggressively overtrained model can waste pre-training compute relative to a larger model.
- **Hidden cost of verifier imperfections**: In `T²` scaling, Best-of-N / search only beats single-shot scaling of `N` when the verifier/reward signal has low false-positive rates; noisy verifiers flatten the `K` curve early.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `test_samples_k` | Task/product dependent (`1–64+`) | Drives `D*/N*` higher as `K` grows |
| `draft_target_ratio` | Often `~1:10` to `1:50` (up to `~1:200` per SDSL) | SDSL (`arXiv:2603.11053`) finds throughput-optimal drafts can be ~200× smaller than the target; overtrain the draft aggressively on target-aligned data |
| `spec_gamma (γ)` | `3–8` (low batch) | Shrink toward `1–3` as serving batch size rises |
| `acceptance_alpha (α)` | Target `>= 0.7–0.85` | Sensitive to domain shift (code vs chat vs math) |

## 100-Step Smoke Test

- Measure **real on-hardware** `draft_step_ms` and `target_verify_ms` across `γ = 1..8` at your actual serving batch size and context length (do not estimate latency purely from param ratios).
- Check empirical `α` on `~200` prompts spanning your real domain mix (code, prose, math) using a cheap draft checkpoint before budgeting a full draft pre-training run.

## When NOT to Use

- For one-off frontier research runs with negligible serving volume (`Q` tiny, `K = 1`), where classic `chinchilla-isoflop-scaling` directly minimizes research loss per GPU-hour.
- When `draft` and `target` models already live inside the same supernet/MTP head (`multi-token-prediction` or `nested-elastic-supernet-pretraining`), which eliminates separate draft pre-training budgeting.
