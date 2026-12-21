---
id: timestep-moe-video-diffusion
name: Timestep-Routed MoE Flow Matching (High-Noise / Low-Noise Video Experts)
category: video-world-models
modalities:
  - video
era: 2025
summary: "Splits the diffusion denoising trajectory by signal-to-noise ratio (timestep boundary) across two specialized full-size DiT experts—a high-noise expert for global layout/motion and a low-noise expert for texture/detail—doubling total model capacity while holding per-step active FLOPs constant."
optimizes:
  - compute-efficiency
  - downstream-inference
evidence_tier: T3_production_adopted
aliases:
  - Wan 2.2 Timestep MoE
  - High-Noise Low-Noise Diffusion MoE
secondary_categories:
  - diffusion-flow-matching
scale_regimes:
  - large
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: optimizer-loop
symptoms_addressed:
  - late-stage-plateau
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - causal-3d-spatiotemporal-vae
    - rectified-flow-and-logit-normal-sampling
  conflicts_with: []
  evolved_from:
    - dit-and-mmdit-adaln-zero
    - rectified-flow-and-logit-normal-sampling
observations:
  - source_label: "Wan 2.2 Official Repository (Alibaba)"
    date: "2025"
    scale:
      params_total: "27B total (2 x 14B experts)"
      params_active: "14B active per step"
      precision: "bf16"
    outcome: positive
    metric: "capacity_per_active_flop_in_video_flow_matching"
    delta: "Doubled video DiT parameter capacity (14B -> 27B total) with identical per-step active compute (14B) by routing timesteps across a high-noise structural expert and a low-noise detail expert"
    notes: "Boundary grounded around ~50% SNR split; official sigma boundaries are 0.875 for T2V-A14B and 0.900 for I2V-A14B."
    source_url: "https://github.com/Wan-Video/Wan2.2"
    locator: "README / Model Configs (T2V-A14B & I2V-A14B)"
  - source_label: "Wan 2.1 Technical Report (Dense Predecessor)"
    date: "2025-03"
    scale:
      params_total: "1.3B / 14B dense"
      precision: "bf16"
    outcome: positive
    metric: "dense_flow_matching_baseline"
    delta: "Established Wan-VAE + UMT5 + dense 14B flow-matching DiT foundation that Wan 2.2 splits into two timestep-specialized experts"
    notes: "Wan 2.2 keeps per-step denoising compute equal to Wan 2.1 14B."
    source_url: "https://arxiv.org/abs/2503.20314"
    locator: "Abstract / Architecture Overview"
assumptions:
  relies_on:
    - "Diffusion/flow-matching denoising naturally decomposes into distinct high-noise layout/motion and low-noise texture/detail phases."
    - "Serving deployment can hold both experts in HBM or quickly swap/offload experts once per trajectory at the single boundary crossing."
  why_it_stalled: "Standard token-routed MoE introduces AllToAll dispatch overhead and unstable routing inside dense spatiotemporal video attention; routing coarsely by denoising timestep eliminates token-level routing overhead completely."
sources:
  - title: "Wan 2.2 Official Repository"
    url: "https://github.com/Wan-Video/Wan2.2"
    kind: repository
  - title: "Wan: Open and Advanced Large-Scale Video Generative Models"
    url: "https://arxiv.org/abs/2503.20314"
    kind: report
  - title: "Wan-S2V: Audio-Driven Cinematic Video Generation"
    url: "https://arxiv.org/abs/2508.18621"
    kind: report
---

## Mechanism

Unlike autoregressive LLMs (where token-level sparse MoE routes individual tokens across hundreds of FFN experts inside every layer), **video diffusion / flow-matching** models solve fundamentally different sub-tasks across the **denoising timestep axis**:

- **High-noise regime (`sigma >= sigma_boundary`):** Establishes global camera motion, scene composition, physics, and object trajectories from near-pure noise.
- **Low-noise regime (`sigma < sigma_boundary`):** Refines crisp surface textures, lighting, edges, and identity consistency once structure is fixed.

Forcing a single dense `14B` DiT backbone to share weights across both regimes wastes capacity balancing conflicting low-frequency vs high-frequency gradients. **Timestep-Routed MoE Flow Matching** (`Wan 2.2 A14B`) instead instantiates **two full DiT experts** (`27B` total parameters, `14B` active per step) partitioned by a single scalar **SNR-derived timestep boundary `t_moe`**:

- Samples/steps with `sigma >= sigma_boundary` execute strictly on the **high-noise expert**.
- Samples/steps with `sigma < sigma_boundary` execute strictly on the **low-noise expert**.

Because every token in a denoising step shares the **same** noise level `sigma`, routing requires **zero `AllToAll` token shuffling**, zero auxiliary load-balancing losses, and switches experts **at most once** during the entire inference sampling trajectory!

## Minimal Clean-Room Pseudocode

```python
import torch

class TimestepMoEVideoDiT:
    def __init__(self, high_noise_expert, low_noise_expert, sigma_boundary: float = 0.875):
        self.high_noise_expert = high_noise_expert
        self.low_noise_expert = low_noise_expert
        self.sigma_boundary = sigma_boundary  # T2V-A14B: 0.875 | I2V-A14B: 0.900

    def train_step_forward(self, x_noisy: torch.Tensor, sigma: torch.Tensor, cond: dict):
        # sigma: [B] scalar noise level per video clip in batch
        high_mask = sigma >= self.sigma_boundary
        low_mask = ~high_mask
        out = torch.empty_like(x_noisy)
        if high_mask.any():
            out[high_mask] = self.high_noise_expert(x_noisy[high_mask], sigma[high_mask], {k: v[high_mask] for k, v in cond.items()})
        if low_mask.any():
            out[low_mask] = self.low_noise_expert(x_noisy[low_mask], sigma[low_mask], {k: v[low_mask] for k, v in cond.items()})
        return out

    @torch.no_grad()
    def select_inference_expert(self, sigma_scalar: float):
        # Switch model weights ONCE per video generation when sigma crosses sigma_boundary
        return self.high_noise_expert if sigma_scalar >= self.sigma_boundary else self.low_noise_expert
```

## Hyperparameter Knobs & Safe Defaults

- **SNR-derived boundary (`sigma_boundary`):** Ground the split near **`~50%` SNR** on your flow schedule. Official Wan 2.2 values: **`0.875`** for `T2V-A14B` and **`0.900`** for `I2V-A14B` (higher for I2V because image conditioning anchors structure earlier).
- **Initialization:** Start both experts from the **same** converged dense checkpoint (`Wan 2.1` style) before specializing them on their respective timestep intervals, cutting specialization compute sharply.
- **Training batch balance:** Ensure your timestep sampler (`rectified-flow-and-logit-normal-sampling`) visits both `>= sigma_boundary` and `< sigma_boundary` heavily—or route entire ranks/micro-batches to one expert each to avoid straggler imbalance across DP ranks.
- **Single-expert fine-tuning / LoRAs:** Fine-tune or attach separate LoRAs on `[sigma_boundary, 1.0]` vs `[0.0, sigma_boundary)` matching the exact boundary used during pre-training.

## 100-Step Smoke Test

- Verify **zero cross-boundary artifact** at `sigma == sigma_boundary`: run inference across a short clip and log velocity prediction norm `||v_pred||` across the exact step where execution switches from high-noise to low-noise expert; there should be no sudden discontinuity spike.
- Confirm that during training, **both** experts receive non-zero gradient norms and that total FLOPs/step match a single dense `14B` model.
- Check that switching experts occurs **exactly once** per descending sampling schedule.

## Tradeoffs, Failure Modes & Scale Behavior

- **2x VRAM footprint:** Serving requires storing `27B` weights total (or swapping `14B` weights once between CPU RAM and GPU HBM at the boundary crossing, adding a one-time PCIe stall).
- **Boundary mismatch risk:** Evaluating or fine-tuning with a shifted flow schedule / incorrect `sigma_boundary` sends latent states into an out-of-distribution expert, causing sudden texture smearing or motion flicker.
- **When dense suffices:** At small video budgets (`<=2B`) or short step counts where total parameter memory is tight, a single dense DiT trained with `min-snr-gamma-loss-weighting` avoids weight-swapping complexity.
