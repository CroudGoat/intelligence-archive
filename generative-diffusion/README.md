# Generative image models and diffusion

*Archive topic, synthesized from primary diffusion literature and official documentation on 2026-12-20. Source links, verification depth, and reuse notes are in [PROVENANCE.md](PROVENANCE.md).*

## Overview

A generative image system is not one algorithm with many synonymous names. Its **training target**, **noise or probability path**, **representation space**, **network backbone**, **sampler**, and **conditioning mechanism** can be chosen separately. DDPM and score-based models learn to denoise or estimate a score; flow matching learns a velocity along a chosen path; consistency models learn an endpoint map on a probability-flow trajectory. Latent diffusion changes the space in which the iterative model operates, while a Diffusion Transformer (DiT) changes its backbone. These choices are composable, and each has a cost that must be measured at the target resolution.

## Training objectives: denoising and scores

For clean data \(x_0\), DDPM uses a fixed Gaussian forward process. With \(\alpha_t=1-\beta_t\) and \(\bar\alpha_t=\prod_{s=1}^{t}\alpha_s\),

\[
q(x_t\mid x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I).
\]

A training example can therefore be constructed directly as

\[
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad \epsilon\sim\mathcal N(0,I).
\]

The simplified DDPM objective regresses the known noise, \(\mathbb E\|\epsilon-\epsilon_\theta(x_t,t)\|^2\), rather than requiring a normalized density estimate **[S1]**. A model with 1,000 diffusion timesteps does not perform 1,000 reverse network evaluations for every training example: training samples a noise level, while the long reverse chain is primarily an inference procedure.

Score-based generative modeling instead learns a time-dependent approximation to \(\nabla_x\log p_t(x)\). Denoising score matching supplies a tractable target from a known Gaussian perturbation kernel **[S2]**. The score-SDE framework connects discrete diffusion and continuous-time sampling through a reverse SDE and a deterministic probability-flow ODE **[S3]**. The choice between stochastic and deterministic sampling affects diversity, solver error, and—in some formulations—the ability to compute likelihoods.

## Noise schedules and samplers

The variance schedule controls how quickly signal is removed and how much noise is present at each training time. The original DDPM experiments used 1,000 steps and a linear schedule from \(10^{-4}\) to \(0.02\); Improved DDPM also examined a cosine schedule and learned reverse variances **[S1,S4]**. Neither choice is a universal optimum. It is useful to distinguish the **training diffusion grid** from the **inference solver grid**: a scheduler can be trained with one set of timesteps and sampled with another, provided the checkpoint and scheduler are compatible.

| Sampler or family | What it does | Practical trade-off |
|---|---|---|
| DDPM ancestral sampling | Draws from learned reverse Markov transitions | Natural probabilistic sampling, but often many sequential denoiser calls **[S1]**. |
| DDIM | Uses a non-Markovian/implicit formulation; `eta=0` gives deterministic sampling | Can reduce the step count. The DDIM paper reported comparable quality within roughly 20–100 steps in its own experiments, not a guaranteed speedup for every model **[S5]**. |
| Score SDE | Integrates a reverse SDE or probability-flow ODE, optionally with correctors | Solver choice affects discretization error, diversity, and likelihood options **[S3]**. |
| Flow matching / rectified flow | Integrates a learned velocity field | Training can avoid simulating the generative ODE, but inference generally still needs multiple evaluations **[S8,S9]**. |
| Consistency models | Maps points on a probability-flow trajectory toward one endpoint | One or a few evaluations are possible by design; distillation, boundary conditions, and low-step quality need validation **[S10]**. |

### Flow matching, rectified flow, and consistency

Flow matching regresses vector fields for fixed conditional probability paths, so training does not require simulating the full generative ODE **[S8]**. Rectified flow encourages transport between two empirical distributions along straight paths; its reflow procedure generates new endpoint pairs and fine-tunes on them, and optional distillation can reduce inference steps further **[S9]**. Those extra training stages are part of the total cost, not a free way to obtain few-step generation.

A consistency model approximates a map \(f(x_t,t)\rightarrow x_\epsilon\) with the boundary condition \(f(x_\epsilon,\epsilon)=x_\epsilon\). Points on the same probability-flow ODE trajectory should map to the same endpoint. It can be distilled from a teacher diffusion model or trained in isolation **[S10]**. One-step inference is attractive for latency-sensitive applications, but teacher dependencies, training cost, diversity, and quality at low step counts remain empirical questions.

## Latent space and backbone are separate choices

Latent diffusion (LDM) trains or reuses an autoencoder and runs the generative model in a compact latent space, followed by decoding to pixels **[S6]**. This can reduce the cost of the iterative denoiser, but it also adds autoencoder pretraining, encode/decode passes, memory, and reconstruction constraints. A spatial downsampling factor does not imply a universal \(1/f^2\) end-to-end speedup because channels, attention, architecture, and decoding all matter.

DiT replaces a commonly used UNet backbone with a transformer over image-latent patches **[S7]**. It examines in-context conditioning tokens, cross-attention, and adaptive layer normalization (adaLN/adaLN-Zero). The paper found adaLN-Zero best in its tested conditioning comparison; its roughly 15% Gflops overhead for cross-attention is setup-specific. Full self-attention grows quadratically with the number of tokens, so higher resolution or smaller patches can make a DiT expensive. Scaling potential is not the same as automatic compute savings.

## Text conditioning and classifier-free guidance

Text or other conditions can be injected through cross-attention, in-context tokens, or adaptive normalization, depending on the backbone. A pretrained text encoder is common in text-to-image systems but is not a defining requirement of diffusion. Stable Diffusion v1-4 is one concrete implementation: its model card describes a fixed CLIP ViT-L/14 text encoder, cross-attention into the UNet, a noise-reconstruction loss, and conditioning dropout during fine-tuning **[S19]**.

Classifier-free guidance (CFG) jointly trains conditional and unconditional behavior by randomly dropping the condition during training **[S11]**. Using the CFG paper's Algorithm 2 convention, the guided noise prediction is

\[
\tilde\epsilon=(1+w)\epsilon_\theta(x_t,c)-w\epsilon_\theta(x_t)
=\epsilon_\theta(x_t,c)+w[\epsilon_\theta(x_t,c)-\epsilon_\theta(x_t)].
\]

Both branches come from the same jointly trained model; no separate image classifier is required. The original paper notes two diffusion-model forward passes per sampling step. Batching them can improve hardware utilization but does not eliminate their approximately doubled denoiser work. Libraries may use a different guidance-scale convention, so numerical values should not be compared without checking the API formula. Stronger guidance can improve prompt adherence while reducing diversity or causing saturation and other artifacts; it is not a substitute for more sampler steps or a better model **[S17]**.

## Training versus inference compute

Let \(C_{\mathrm{net}}\) be the cost of one denoiser, score, or velocity evaluation at the generation resolution, \(S\) the number of sampler iterations, \(G\) the number of guidance branches, and \(D\) the decoder cost. Ignoring solver stages and caching, a schematic serving cost is

\[
\text{inference per image}\approx S\,G\,C_{\mathrm{net}}+D
\]

plus any required text encoding or latent encoding. Training normally includes forward and backward passes at sampled noise levels, multiplied by the number of optimizer steps and batch size, plus autoencoder, text-encoder, teacher, reflow, or distillation work. Multi-stage ODE solvers can require several evaluations per iteration. This is an accounting framework, not a benchmark: published GPU-day and step-count figures depend on model, data, resolution, and sampler and should not be treated as controlled comparisons **[S4–S6,S13]**.

## Comparison with JEPA

I-JEPA is a useful contrast because it also predicts a target from a context, but the target is different **[S13]**:

| Dimension | Diffusion / flow / consistency generation | I-JEPA representation learning |
|---|---|---|
| Prediction target | Noise, score, vector field, or an ODE endpoint in data/latent space | Representations of target image blocks in embedding space, not pixels |
| Training signal | Known corruption, a chosen probability path, or trajectory pairs | Predict target-block representations from a context block; I-JEPA is non-contrastive and non-generative |
| Sampling | Reverse diffusion, Langevin dynamics, ODE integration, or an endpoint map | No diffusion-style iterative sampler is needed for representation learning |
| Typical use | Image generation, editing, conditional synthesis | Semantic features for downstream tasks such as classification and transfer |
| Main limitation | Iterative inference and pipeline complexity | Representation prediction does not itself provide an image decoder |

I-JEPA's masking strategy matters: large semantic target blocks and an informative, spatially distributed context are part of the method **[S13]**. A JEPA encoder could become a component of a larger generative system, but that would be an additional design. The word “latent” also refers to three different things here: DDPM's noise variables, LDM's autoencoder representation, and JEPA's embedding-space target.

## Practical selection checklist

1. Choose the objective first: DDPM/score for a probabilistic denoising formulation, flow matching for a chosen probability path, or consistency for an explicit few-step goal.
2. Choose representation space and backbone separately; latent diffusion and DiT solve different problems and have different costs.
3. Tune sampler steps and guidance together, checking compatibility with the checkpoint rather than assuming schedulers are interchangeable.
4. Include autoencoders, text encoders, decoders, teachers, reflow, and distillation in whole-pipeline cost estimates.
5. Measure image quality, prompt alignment, diversity, artifacts, latency, memory, and energy at the target resolution.
6. Use JEPA for representation learning and downstream features; do not treat it as direct pixel generation without a separate decoder.

## Offline example

[`examples/ddpm_noise_demo.py`](examples/ddpm_noise_demo.py) is **original archive code**. It uses only the Python standard library and seeded synthetic vectors—no downloads, datasets, weights, or model artifacts. It demonstrates closed-form DDPM forward noising, a synthetic noise predictor and one DDPM posterior-mean reverse step, and classifier-free guidance using the paper's \(w\) convention. It is an algebra and mechanics demonstration, not a trained image generator or a reimplementation of an upstream project.

Run it offline from this directory with:

```sh
python examples/ddpm_noise_demo.py
```
