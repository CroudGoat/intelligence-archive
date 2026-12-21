---
id: mar-masked-autoregressive-diffusion-loss
name: "Masked Autoregressive Image Generation with Diffusion Loss (MAR)"
category: vision-multimodal
modalities:
  - vision
  - multimodal
era: 2024
summary: "Removes discrete vector quantization from autoregressive/masked image generation by running an autoregressive Transformer over continuous VAE latent tokens and attaching a tiny per-token MLP Diffusion Loss head conditioned on each hidden vector—achieving sub-2 ImageNet-256 FID cleanly in continuous space."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - MAR
  - Masked Autoregressive Diffusion Loss
  - Diffusion Loss AR
scale_regimes:
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - val-downstream-mismatch
  - late-stage-plateau
edges:
  requires:
    - latent-diffusion-and-vae-kl-bottleneck
    - ddpm-and-score-based-diffusion
  synergizes_with:
    - classifier-free-guidance-and-conditioning-dropout
    - masked-autoencoders-mae
  conflicts_with:
    - discrete-visual-tokenizers-vqgan-lfq-fsq
    - var-next-scale-autoregressive-vision
  evolved_from:
    - masked-autoencoders-mae
    - ddpm-and-score-based-diffusion
observations:
  - source_label: "Autoregressive Image Generation without Vector Quantization / MAR (Li et al., MIT CSAIL, NeurIPS 2024)"
    date: "2024-06"
    scale:
      params_total: "208M (B) -> 479M (L) -> 943M (H), ImageNet-256, KL-16 VAE"
    outcome: positive
    metric: "imagenet_256_fid_continuous_ar"
    delta: "Replacing discrete VQ + cross-entropy softmax with a lightweight per-token MLP diffusion denoising head pushed continuous-latent masked autoregressive models below 2.0 FID (MAR-H reaching ~1.55 FID with CFG) while eliminating codebook collapse and VQ quantization bottlenecks"
    notes: "Later adopted/extended across unified continuous multimodal models (including Fluid for T2I scaling and hybrid AR+diffusion heads)."
    source_url: "https://arxiv.org/abs/2406.11838"
    locator: "Section 3-5, Table 1-4"
assumptions:
  relies_on:
    - "A continuous KL-regularized autoencoder (e.g., KL-16 VAE emitting 16x16=256 continuous tokens for 256px images) normalized to near unit variance."
    - "A lightweight per-token MLP diffusion head (3-6 residual AdaLN MLP blocks) predicting noise/velocity for each masked position independently given its Transformer conditioning vector z_i."
    - "Random-order bidirectional MAE-style masked token prediction (or causal random-order AR) so all unmasked context guides masked positions."
  why_it_stalled: "Although the per-token MLP diffusion head is tiny relative to the Transformer, inference still runs a nested loop: ~64 outer AR masking steps x ~100 inner MLP denoising steps per token batch (though inner MLP steps are cheap). Sampling speed lags 1-step/20-step parallel DiT or MeanFlow models."
sources:
  - title: "Autoregressive Image Generation without Vector Quantization (MAR)"
    url: "https://arxiv.org/abs/2406.11838"
    kind: paper
---

## Problem & Motivation

For years, autoregressive image generation assumed discrete tokens were mandatory because the standard next-token output distribution (`softmax` cross-entropy) requires a finite vocabulary. Yet discrete vector quantization (`VQ-VAE`/`VQGAN`) creates an immediate quality bottleneck, suffers dead-code collapse, and makes continuous representations harder to align with diffusion or VLM encoders.

**MAR (Masked Autoregressive Models with Diffusion Loss)** asks: *what is the essential property of a token loss head?* It simply needs to model an arbitrary **per-token conditional probability distribution `p(x_i | z_i)`** and allow sampling from it! Replacing the categorical `softmax` head with a **tiny conditional Diffusion MLP** conditioned on the Transformer's hidden vector `z_i` makes autoregressive modeling **100% continuous**—no codebook, no commitment loss, no discrete tokenizer retraining.

## Mechanism & Clean-Room Architecture

1. **Continuous Tokenization & Random Masking:** Encode the image with a continuous `KL-16` VAE into `N` tokens `x ∈ R^{N × D_x}`. Sample a mask ratio `r` from a truncated Gaussian skewed toward heavy masking (e.g., `r ∈ [0.7, 1.0]`, mean `1.0`, std `0.25`) and mask out a random subset of tokens.
2. **MAE-Style Encoder-Decoder Transformer:**
   - **Encoder** attends **bidirectionally** over *only the visible tokens* (plus prepended buffer/class tokens—saving huge compute at high mask ratios!).
   - **Decoder** fills in learned `[MASK]` tokens at masked positions and runs bidirectional attention over the full sequence to produce conditioning vectors `z_i ∈ R^{D_z}` for every masked position `i`.
3. **Per-Token Diffusion Loss Head (`DiffLoss`):**
   - For each masked token `i` (replicated `diffusion_batch_mul = 4` times with independent random noise `eps` and timesteps `t` to lower variance at near-zero Transformer cost!), run a tiny residual AdaLN MLP (`~3–6` blocks, width `1024–1536`) predicting `eps_pred = f_MLP(x_{i,t}, t, z_i)` under standard DDPM/flow MSE loss.
4. **Inference:** Start from all `[MASK]` tokens and unmask tokens in random order over `T_ar` iterations (`~64` steps with cosine mask schedule), running `T_diff` reverse denoising steps (`~100` cheap MLP calls) on the newly revealed subset at each iteration, with temperature `tau` scaling the injected Langevin/DDPM noise!

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlockAdaLN(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 3 * width))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada(c).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        return x + gate * self.mlp(h)

class PerTokenDiffLoss(nn.Module):
    """Lightweight MAR per-token MLP denoising head conditioned on Transformer vector z_i."""
    def __init__(self, token_dim: int, cond_dim: int, width: int = 1024, depth: int = 3):
        super().__init__()
        self.in_proj = nn.Linear(token_dim, width)
        self.cond_proj = nn.Linear(cond_dim, width)
        self.time_mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([ResBlockAdaLN(width) for _ in range(depth)])
        self.out_proj = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, token_dim))

    def forward(self, x_target: torch.Tensor, z_cond: torch.Tensor, batch_mul: int = 4,
                t_embed_fn=None, alpha_bar_fn=None) -> torch.Tensor:
        # Repeat masked tokens batch_mul times to amortize Transformer cost across noise samples!
        x = x_target.repeat_interleave(batch_mul, dim=0)   # [M*mul, Dx]
        z = self.cond_proj(z_cond.repeat_interleave(batch_mul, dim=0))
        t = torch.randint(0, 1000, (x.size(0),), device=x.device)
        ab = alpha_bar_fn(t).unsqueeze(-1).float()
        eps = torch.randn_like(x, dtype=torch.float32)
        xt = ab.sqrt() * x.float() + (1.0 - ab).sqrt() * eps
        c = z + self.time_mlp(t_embed_fn(t))
        h = self.in_proj(xt.to(z.dtype))
        for blk in self.blocks:
            h = blk(h, c)
        pred = self.out_proj(h).float()
        return F.mse_loss(pred, eps)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **`diffusion_batch_mul = 4` is crucial for throughput & variance:** Running the diffusion MLP **4×** per Transformer forward pass with different `(t, eps)` noise samples costs `< 10%` extra wall-clock time because the MLP sees single token vectors (no attention!), while slashing gradient variance dramatically and cutting training epochs needed to hit low FID.
- **Mask-ratio distribution must stay heavily masked:** Unlike MAE representation learning (fixed `75%`), MAR samples `r` from a **truncated Gaussian (`mean=1.0, std=0.25, range=[0.7, 1.0]`)** so the model learns to generate from *zero* visible tokens (`r = 1.0`, matching step 0 of inference!). Fixed `0.75` fails completely when starting generation from an empty canvas.
- **Inference temperature `tau` controls diversity vs. quality:** Just like softmax temperature in discrete AR, MAR scales reverse-diffusion noise by `tau` (often `tau = 0.9–1.0` without CFG, or tuned carefully with linear CFG ramp across AR iterations). Leaving `tau = 1.0` with high CFG can over-sharpen or blow out colors.
- **Latent scaling factor bug:** Raw KL-VAE latents rarely have unit variance across channels; forgetting to multiply by `scaling_factor` (e.g., `0.2325` for KL-16, or exact empirical `1/std`) throws off the diffusion noise SNR schedule and ruins generation.
- **Loss reduction over masked tokens only:** Make sure the Diffusion Loss receives **only masked positions**—computing denoising loss on *visible* unmasked tokens teaches trivial identity copying through the encoder skip!
- **Buffer tokens (`64` prepended class/cond copies):** MAR prepends `64` copies of the class/condition embedding (with learnable positional offsets) as global buffer tokens so even at `r = 1.0` (zero visible image tokens) the encoder still has a healthy non-empty sequence!

## Knobs & Hyperparameters

| Knob | Safe Default | Effect / Regime Notes |
|---|---|---|
| `diffusion_batch_mul` | `4` | Multiplies noise/timestep samples per token without re-running Transformer |
| Mask ratio `r` | Truncated Normal(`1.0, 0.25`), `[0.7, 1.0]` | Guarantees training covers fully masked step-0 generation |
| DiffLoss MLP size | `depth=3`, `width=1024–1536` | Larger width helps complex high-dim latents; diminishing returns past `6` layers |
| Buffer tokens | `64` copies of class/cond embedding | Prevents empty encoder sequences at `100%` mask ratio |
| AR sampling steps | `64` (cosine unmasking schedule) | Down to `16–32` steps works with minor FID cost |
| Inner diffusion steps | `100` (with DDIM/flow acceleration possible) | Cheap per-token MLP, though dominates wall-clock if batch is tiny |

## 100-Step Smoke Test

- **Unit-variance latent check:** Assert encoded training latents after scaling have `std ∈ [0.95, 1.05]` and `mean ∈ [-0.05, 0.05]` before launching MAR training.
- **No-leakage visible-token test:** Verify the loss mask strictly selects *masked* positions (`mask == 1`); confirm perturbing target pixel `x_i` for a masked token causes **zero change** in encoder output `z_i`.
- **Single-batch overfit:** At `r = 1.0` (all masked) over 1 fixed class image, confirm the `PerTokenDiffLoss` MLP drops sharply within 100 steps and reconstructing from `z_i` via 50 DDPM steps yields a recognizable image!

## When NOT to Use

- **Strict real-time / 1-4 NFE synthesis latency:** Nested outer AR (`64` steps) × inner diffusion (`50–100` steps) is much slower at inference than single-pass DiT/Rectified Flow (`rectified-flow-and-logit-normal-sampling`) or `meanflow-one-step-generation`.
- **Unified text+image cross-entropy-only stacks:** If your serving stack expects pure discrete vocabulary logits and KV-cached token decoding without an auxiliary MLP denoiser, use `janus-decoupled-visual-encoding` or `discrete-visual-tokenizers-vqgan-lfq-fsq`.
- **High-resolution dense pixel synthesis with full-image spatial priors:** Parallel continuous MMDiT/SiT/Flux excels at coherent 1024px–4K global lighting and rendered text without random-order unmasking artifacts.
