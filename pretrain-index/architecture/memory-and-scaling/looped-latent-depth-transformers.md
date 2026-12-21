---
id: looped-latent-depth-transformers
name: Recurrent-Depth & Looped Latent-Reasoning Pre-training (Huginn / LoopLM)
category: memory-and-scaling
modalities:
  - text
  - multimodal
era: 2025
summary: "Pre-trains a weight-tied core Transformer block unrolled for a randomized number of recurrent iterations per forward pass, decoupling compute depth from parameter count so models scale reasoning compute silently in latent space at test time."
optimizes:
  - compute-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - Recurrent Depth
  - Huginn
  - Looped Transformer
  - Ouro LoopLM
scale_regimes:
  - small-mid
  - large
scaling_verdict: untested-at-scale
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
    - qk-norm
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Scaling up Test-Time Compute with Latent Reasoning (Geiping et al., UMD, NeurIPS 2025)"
    date: "2025-02"
    scale:
      params_total: "3.5B (Huginn-0125)"
      tokens: "800B"
      precision: "bf16"
    outcome: positive
    metric: "test_time_reasoning_scaling"
    delta: "Matched or approached ~10B-30B-class reasoning accuracy by unrolling the 4-layer recurrent core up to 32+ latent steps at inference, trained with randomized log-normal recurrence counts and truncated BPTT"
    notes: "Key training trick: randomize loop count r per step and backpropagate through only the final k steps (e.g. k=8) to cap memory and prevent vanishing/exploding recurrent gradients."
    source_url: "https://doi.org/10.52202/085713-1380"
    locator: "Section 2-4, Figure 1-5"
  - source_label: "Reasoning with Latent Thoughts / Looped Transformers (Saunshi et al., ICLR 2025)"
    date: "2025-02"
    scale:
      params_total: "small-to-mid Transformer ablations"
      precision: "bf16"
    outcome: positive
    metric: "effective_depth_and_reasoning"
    delta: "Demonstrated that looping a k-layer block L times matches much deeper non-looped Transformers on multi-hop algorithmic and reasoning tasks while using a fraction of the parameters"
    notes: "Also corroborated at 7.7T-token scale by Ouro-1.4B/2.6B LoopLMs with entropy-regularized adaptive exit."
    source_url: "https://arxiv.org/abs/2502.17416"
    locator: "Section 3-5"
sources:
  - title: "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach"
    url: "https://doi.org/10.52202/085713-1380"
    kind: paper
  - title: "Reasoning with Latent Thoughts: On the Power of Looped Transformers"
    url: "https://arxiv.org/abs/2502.17416"
    kind: paper
---

## Mechanism

Standard Transformers lock every token into the exact same fixed depth `L`, tying parameter count linearly to FLOPs per token. **Recurrent-Depth / Looped Transformers** split the model into three stages:
1. **Prelude** (`P` layers): embeds input tokens into initial latent state `e`.
2. **Recurrent Core** (`R` layers, weight-tied): iteratively refines hidden state `s_t = Core(s_{t-1}, e)` for `r` steps (`r` sampled randomly during training, e.g. Poisson/log-normal with mean `16–32`, and scalable at test time!). Crucially, injecting the original prelude state `e` at every step (via concat+adapter or residual anchor) prevents the loop from forgetting the input token!
3. **Coda** (`C` layers): decodes `s_r` to vocabulary logits.

To keep activation memory bounded and training stable during pre-training, **Truncated BPTT** detaches gradients during the first `r - k` warm-up iterations and backpropagates strictly through the final `k` iterations (e.g., `k = 8`).

## Minimal Clean-Room Pseudocode

```python
import torch

def recurrent_depth_forward(prelude, core, adapter, coda, x, num_iters: int, bptt_window: int = 8):
    e = prelude(x)
    s = torch.randn_like(e) * 0.02  # or learned/zero init; prelude `e` anchors every step
    no_grad_steps = max(0, num_iters - bptt_window)
    with torch.no_grad():
        for _ in range(no_grad_steps):
            s = core(adapter(torch.cat([s, e], dim=-1)))
    s = s.detach()
    for _ in range(num_iters - no_grad_steps):
        s = core(adapter(torch.cat([s, e], dim=-1)))
    return coda(s)
```

## Hyperparameter Knobs & Safe Defaults

- **Prelude re-injection (`adapter([s, e])`):** Essential! Without feeding `e` back at every iteration, looped states collapse into fixed points and lose token fidelity after ~4–8 loops.
- **Sandwich normalization:** Use `pre-ln-rmsnorm` + post-sublayer RMSNorm inside `core` so repeated application does not explode activation norms.
- **Randomized loop count during training:** Sample `r` per step (never fix `r = const`) so the model learns an iterative convergent refinement trajectory that generalizes to arbitrary test-time `r`.

## 100-Step Smoke Test

- Evaluate validation perplexity on the **same** trained checkpoint at `r = 1, 2, 4, 8, 16, 32`: a healthy looped model must show strictly monotonic perplexity improvement as `r` increases! If `r = 16` is worse than `r = 8`, normalization or prelude re-injection is misconfigured.

## Tradeoffs, Failure Modes & Scale Behavior

- **Memory vs Compute tradeoff:** Trades extra FLOPs per parameter for dramatically smaller model weights (high knowledge/reasoning per GB), though per-token KV cache still grows with `r` unless KV states are reused or updated in-place across loops.
- Not yet proven at `100B+` frontier scale against sparse MoE (`untested-at-scale`); highest leverage today in parameter-constrained (`1B–8B`) reasoning models.
