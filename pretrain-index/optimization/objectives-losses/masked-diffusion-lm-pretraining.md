---
id: masked-diffusion-lm-pretraining
name: Masked Diffusion Language Model Pre-training (MDLM / LLaDA)
category: objectives-losses
modalities:
  - text
  - multimodal
  - bio-scientific
era: 2024
summary: "Replaces causal next-token prediction with continuous-time masked discrete diffusion over bidirectional Transformers—sampling random masking ratios t ~ U(0,1) per sequence and weighting cross-entropy by 1/t—scaling cleanly to 8B/2.3T+ tokens (LLaDA) while eliminating the autoregressive reversal curse."
optimizes:
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - LLaDA
  - MDLM
  - Masked Diffusion LM
  - Discrete Diffusion Pre-training
scale_regimes:
  - small-mid
  - large
scaling_verdict: untested-at-scale
trades_off:
  - compute-efficiency
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
    - rope-and-context-extension
  conflicts_with:
    - multi-token-prediction
  evolved_from: []
observations:
  - source_label: "Simple and Effective Masked Diffusion Language Models: MDLM (Sahoo et al., Cornell, NeurIPS 2024)"
    date: "2024-06"
    scale:
      params_total: "170M"
      precision: "bf16"
    outcome: positive
    metric: "negative_elbo_perplexity"
    delta: "Simplified discrete diffusion into a clean Rao-Blackwellized 1/t-weighted masked cross-entropy objective, closing the gap toward autoregressive perplexity while supporting parallel iterative decoding"
    notes: "Showed SUBS parameterization (zeroing probability on [MASK] and carrying unmasked tokens unchanged) is critical for tight ELBO bounds."
    source_url: "https://doi.org/10.52202/079017-4135"
    locator: "Section 3-4, Table 1-2"
  - source_label: "Large Language Diffusion Models: LLaDA 8B (Nie et al., NeurIPS 2025)"
    date: "2025-02"
    scale:
      params_total: "8B"
      tokens: "2.3T"
      precision: "bf16"
    outcome: positive
    metric: "zeroshot_reasoning_and_reversal_curse"
    delta: "First 8B masked diffusion LLM pre-trained from scratch; matched Llama 3 8B competitively on MMLU/GSM8K/HumanEval while decisively solving the autoregressive 'reversal curse' and enabling parallel block/confidence-based decoding"
    notes: "Uses completely standard bidirectional Transformer (no causal mask!) with RoPE, RMSNorm, SwiGLU, and GQA."
    source_url: "https://doi.org/10.52202/085713-1689"
    locator: "Section 2-4, Table 1-4"
sources:
  - title: "Large Language Diffusion Models"
    url: "https://doi.org/10.52202/085713-1689"
    kind: paper
  - title: "Simple and Effective Masked Diffusion Language Models"
    url: "https://doi.org/10.52202/079017-4135"
    kind: paper
---

## Mechanism

Unlike BERT (which fixes masking at `15%` and cannot generate coherent long text cleanly), **Masked Diffusion LMs (MDLM / LLaDA)** sample a **continuous masking rate `t ~ Uniform(eps, 1.0)` independently per training sequence**, replace each token independently with `[MASK]` with probability `t`, pass the sequence through a **bidirectional Transformer** (no causal mask!), and minimize the exact variational upper bound on negative log-likelihood:

```
L(theta) = E_{t ~ U(0,1)} [ (1 / t) * sum_{i: x_i masked} -log p_theta(x_0^i | x_t) ]
```

Because `t` spans the entire range from `0.01` (1 token masked) to `1.0` (all tokens masked), the exact same bidirectional network learns to denoise from pure `[MASK]` sequences all the way to fluent multi-paragraph completions! At inference, **lowest-confidence remasking** iteratively locks in the highest-confidence predicted tokens in parallel blocks.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn.functional as F

def masked_diffusion_loss(model, x0: torch.Tensor, mask_token_id: int, eps: float = 1e-3):
    # x0: [B, S] clean token IDs; model uses BIDIRECTIONAL attention (is_causal=False)
    B, S = x0.shape
    t = torch.rand(B, 1, device=x0.device) * (1.0 - eps) + eps  # [B, 1] in [eps, 1]
    masked = torch.rand(B, S, device=x0.device) < t
    xt = torch.where(masked, mask_token_id, x0)
    logits = model(xt)  # [B, S, V]
    per_tok = F.cross_entropy(logits.float().transpose(1, 2), x0, reduction="none")  # [B, S]
    # Weight each masked token by 1/t (exact continuous-time ELBO weight!)
    weights = masked.float() / t
    return (per_tok * weights).sum() / (B * S)
```

## Hyperparameter Knobs & Safe Defaults

- **Antithetic / low-discrepancy `t` sampling (critical variance reduction!):** Instead of independent `rand(B)`, stratify `t` uniformly across the batch (`(arange(B) + rand(B)) / B`)—cuts gradient variance dramatically without changing the unbiased ELBO!
- **Random sequence length truncation (LLaDA trick):** Occasionally sample shorter variable sequence lengths (1% of batches) so the model learns clean `<EOS>` placement when generating variable-length responses.

## 100-Step Smoke Test

- Verify **bidirectional attention (`is_causal=False`)** is enabled, confirm unmasked tokens contribute `0` to the loss, and check that Monte-Carlo NLL estimate decreases smoothly across stratified `t` bins (`0.1, 0.3, 0.5, 0.7, 0.9`).

## Tradeoffs, Failure Modes & Scale Behavior

- **Compute efficiency gap vs AR:** Because each step only supervises the masked fraction `t` (average 50% of tokens) and lacks standard causal KV-cache reuse across global bidirectional diffusion steps, pure masked diffusion currently requires somewhat more pre-training FLOPs than AR to match likelihood—motivating **Block Diffusion** hybrids (causal across blocks of 32–64 tokens, bidirectional diffusion inside each block!) for exact KV-cache compatibility.
