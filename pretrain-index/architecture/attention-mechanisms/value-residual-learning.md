---
id: value-residual-learning
name: Value Residual Learning (ResFormer / Value Embeddings)
category: attention-mechanisms
modalities:
  - text
  - multimodal
era: 2024
summary: "Mixes the first layer's Value tensor (or dedicated token-level value embeddings) directly into every deeper attention layer's Value vectors via learnable per-layer scalars, combating deep over-smoothing and improving parameter and data efficiency."
optimizes:
  - sample-efficiency
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - ResFormer
  - Value Embeddings
  - SVFormer
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - muon-optimizer
    - qk-norm
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Value Residual Learning (Zhou et al., ACL 2025)"
    date: "2024-10"
    scale:
      params_total: "80M-1.1B"
      tokens: "20B-100B"
      precision: "bf16"
    outcome: positive
    metric: "parameter_and_data_efficiency"
    delta: "Matched baseline Transformer val loss using ~13%-16% fewer parameters and ~15%-20% fewer training tokens at negligible FLOP overhead"
    notes: "Also introduced SVFormer (sharing v_1 across all layers) to cut KV cache nearly in half with small loss tradeoff."
    source_url: "https://arxiv.org/abs/2410.17897"
    locator: "Section 4, Table 1-2"
  - source_label: "modded-nanogpt speedrun (Keller Jordan et al.)"
    date: "2024-11"
    scale:
      params_total: "124M"
      tokens: "<1B"
      seq_len: 1024
      precision: "bf16"
    outcome: positive
    metric: "wall_clock_to_3.28_val_loss"
    delta: "Core speedrun primitive: mixing v_1 (and later separate gated token value embeddings) into layers accelerated 3.28 FineWeb convergence substantially"
    notes: "Later speedrun iterations replaced/augmented v_1 reuse with dedicated token value embedding tables gated per layer."
    source_url: "https://github.com/KellerJordan/modded-nanogpt"
    locator: "README techniques list"
sources:
  - title: "Value Residual Learning"
    url: "https://arxiv.org/abs/2410.17897"
    kind: paper
  - title: "modded-nanogpt"
    url: "https://github.com/KellerJordan/modded-nanogpt"
    kind: repository
---

## Mechanism

Standard Transformers preserve low-level features across depth via hidden-state residual connections (`x_l`), yet deep attention layers suffer from representation over-smoothing where token-identity signals become diluted inside Value projections `V_l`. Value Residual Learning adds a direct shortcut from layer 1's value tensor `V_1` into each subsequent layer `l >= 2`:

```
V_l' = lambda_1 * V_l + lambda_2 * V_1
```

(typically initialized at `lambda_1 = 0.5, lambda_2 = 0.5` or `1 - alpha, alpha` per layer/head). A related speedrun variant (`modded-nanogpt`) bypasses `V_1` entirely by learning sparse token-level value embedding tables added into select layers' `V_l`.

## Minimal Clean-Room Pseudocode

```python
import torch

def apply_value_residual(v_curr: torch.Tensor, v_first: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    # lam: learnable scalar (or per-head tensor); initialize lam = 0.0 so sigmoid(lam) = 0.5
    alpha = torch.sigmoid(lam)
    return (1.0 - alpha) * v_curr + alpha * v_first
```

## Hyperparameter Knobs & Safe Defaults

- Initialize `alpha` near `0.5` (or small `0.1–0.2` if retrofitting onto a deep model) so early gradients flow smoothly into `W_V` of layer 1.
- Exclude scalar mixing weights `lam` from weight decay and apply AdamW (not Muon) to them.

## 100-Step Smoke Test

- Verify `v_first` is NOT detached (gradients from deep layers must flow back into layer 1's `W_V`) and confirm `alpha` moves away from initialization across layers (middle and final layers typically learn distinct mixing weights).

## Tradeoffs, Failure Modes & Scale Behavior

- **Pipeline Parallelism (PP) friction (important frontier caveat):** Carrying `V_1` from layer 0 to layer `L-1` creates a long-range cross-stage activation dependency in Pipeline Parallel clusters (`PP > 1`), requiring either extra inter-stage communication or restricting value residuals to local PP stages / dedicated token value embeddings!
- Strongest controlled ablations exist up to `~1B–3B` scale (`regime-dependent` / less publicly verified at `100B+` PP frontier scale).
