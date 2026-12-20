# Latent feedback for language models

*Consolidated original synthesis for the Intelligence Archive, 2026-12-20, combining the overview, scaling/decoding notes, and original toy implementation from submissions #33, #34, and #35. No upstream code, datasets, weights, checkpoints, figures, or model artifacts are vendored. See `PROVENANCE.md` for exact source versions, commit pins, licenses, and verification limits.*

## Scope and terminology

Here **latent feedback** means feeding a continuous hidden state from one autoregressive position into the computation of a later position. It is an architecture, training, and serving family—not one standardized algorithm. The papers use related but different recurrence and fusion rules.

This term should not be confused with:

- **RLHF/RLAIF or preference feedback:** feedback from people or a reward model used to optimize a policy.
- **Activation steering:** adding or modifying a direction in a model's residual stream; see [Activation Steering](../activation-steering/README.md).
- **Energy-based fine-tuning:** feature matching and on-policy rollouts; see [Energy-Based Fine-Tuning](../energy-based-fine-tuning/README.md).
- **Latent reward modeling:** learning a reward or preference signal in a representation space. That is a different problem from recurrent hidden-state feedback.

The phrase also has unrelated uses in control systems, communications, and robotics. This note is scoped to transformer language models.

## Core recurrence and the full-bandwidth fusion

A standard decoder samples a token from its top-layer state. The next position receives the embedding of that sampled token; the previous top-layer state is not normally fed back into the bottom of the stack.

The *Full-bandwidth transformer* paper (arXiv:2608.08888v2) writes the recurrence as

```text
h_t^L = f_theta(e_t ⊗ h_(t-1)^L; C)

e_t ⊗ h_(t-1)^L = W^H h_(t-1)^L ⊙ σ(W^G e_t)
```

where `e_t` is the embedding of the token decoded from the preceding top state, `C` is the preceding context/KV cache, and `W^H` and `W^G` are `D × D` matrices. The hidden state occupies the value pathway, while the token embedding enters through a multiplicative gate. This is the paper's specific gated fusion, not a universal definition of latent feedback.

At inference, the preceding top state has already been computed. The paper reports that the additional work is two `D × D` matrix multiplications, less than 1% of a forward pass in its setup, and that the ordinary transformer stack and language-modeling objective are retained. That claim does **not** make the mechanism free in memory or automatically supported by every serving system: the previous top state still needs to be stored and managed.

Training is a separate issue. The full-bandwidth paper uses a scheduled multi-pass objective, introduces feedback late in pretraining, and mixes deeper feedback passes for stability. Simply adding the recurrence to a model is not the same training recipe.

## Related recurrent architectures

The related-work scope also includes Fan et al.'s *Addressing Some Limitations of Transformers with Feedback Memory* (Feedback Transformer, [arXiv:2002.09402v3](https://arxiv.org/abs/2002.09402v3)), which exposes previous representations to future ones across layers and timesteps; Huang et al.'s *Latent Recurrent Transformer* ([arXiv:2605.26797v2](https://arxiv.org/abs/2605.26797v2)), which reuses a previous-token high-level source-layer state while preserving one forward per generated token and introduces interleaved parallel training; and Cai et al.'s *T²MLR: Transformer with Temporal Middle-Layer Recurrence* ([arXiv:2607.15178v2](https://arxiv.org/abs/2607.15178v2)), which caches a previous-token middle-layer representation and fuses it into an earlier layer of the current position, including a retrofit setting. These abstract-level distinctions inform the terminology but do not make these designs interchangeable with the top-state GLU, additive multi-pass, temporal-residual, or ALF mechanisms below.

## Recent variants and reported evidence

The following are **authors' reported preprint results**, not independent replications performed for this archive. Model sizes, data, training schedules, and evaluation protocols differ; the numbers should not be treated as a controlled leaderboard.

| Paper | Mechanism | Reported result to retain with its qualifications |
|---|---|---|
| *Full-bandwidth transformer* (2608.08888v2) | GLU fusion of the previous top state and next token embedding | 1B models trained on up to 400B tokens; reports improved validation loss, 5-shot language modeling, math/coding and instruction-tuned performance, and matching or approaching a standard transformer trained with roughly 1.5× more tokens. |
| *Latent Feedback Is a Compute and Data Amplifier* (2611.20404v1) | Additive projected/RMSNorm feedback with a multi-pass training schedule | The model ladder and reported compute/data maxima are detailed below; the scarce-unique-data exception applies. |
| *Feedback Shortcut* (2611.28227v1) | MTP-head stand-ins plus pipelined correction for speculative decoding | The 135M/780M decoding results and exact-decoding quality ceiling are detailed below. |
| *The Temporal Residual* (2611.29843v1) | A second residual stream, read and written by every sublayer and carried across tokens | Adds 2,752 parameters to a 4.2B model; reports benchmark gains after retrofitting to Qwen3.5-4B-Base and a specific filler-training GSM8K result (21% to 40% with no visible reasoning). |
| *Attention Latent Feedback* (2611.31154v2) | Every sublayer attends to deeper outputs of the previous position, with an input-injection path | Across MoE models up to 4.0B, reports 0.022–0.024 nats lower held-out loss and about 1.1% decoding FLOP overhead; on MoE-4.0B reports average downstream accuracy from 45.1% to 47.0% over 17 benchmarks. |

The exact pins and license notices for all eight papers and the linked implementations are recorded in `PROVENANCE.md`.

## Compute and unique-data comparison

The *Latent Feedback Is a Compute and Data Amplifier* paper uses an additive, projected-state recurrence. In its notation, pass `p` produces

```text
u_t^(p+1) = e_t + W · rms(h_(t-1)^(p))
h_(t-1)^(p) = f(u_(t-1)^(p))
```

The first pass has no feedback, `u_t^(1) = e_t`. During training, the loss and gradient are computed only on the last pass. This is different from the full-bandwidth paper's gated linear fusion of a previous top state with the next token embedding. The equations, parameter costs, and training schedules should be reported separately.

The scaling study compares a standard transformer with a latent-feedback transformer across model sizes, unique-data amounts, and repetition budgets. Its reported configuration uses `p = 0.15`, where `p` is the probability of taking the one-pass update; it is not a feedback strength. The paper reports an additional training-cost factor of approximately `c = 1.20–1.27` across its four sizes.

The authors' main findings are:

- With unique data fixed, latent feedback reaches a standard transformer's loss with less compute in the evaluated regime.
- With epochs fixed, it reaches that loss with less unique data.
- Both savings grow with unique data per parameter and with repetition.
- There is an explicit exception when unique data is scarce relative to model size; the claimed amplification should not be applied unconditionally.
- At most, the paper reports **48% compute savings** and **47% unique-data savings** in its grid. These are maxima for the studied settings, not guaranteed savings for other models or datasets.
- A law fitted on models from 60M to 271M parameters is reported to predict losses at a held-out 778M size within 0.3% and the gap between the models within 0.05%. That is a scaling-law prediction/check, not a universal law or an independent replication.

The paper also describes a standard-transformer KV cache plus one additional vector per token for the feedback state. Prompt prefill can require additional passes even though autoregressive decoding already has the preceding top state. Memory and prefill costs therefore belong in any comparison.

## Speculative decoding and Feedback Shortcut

Standard speculative decoding drafts several tokens and verifies them in one parallel forward call. With latent feedback, a drafted position needs the preceding position's **top-layer state**. That state is computed sequentially, so it is not available for every drafted position in the same parallel call. A stand-in is required, and training or inference with that stand-in can change the quality served.

This is a different issue from simply caching more state. The general background on speculative and multi-token decoding is in [Inference systems](../inference-systems/README.md); the latent-feedback-specific dependency is the reason the usual verification assumption needs modification.

*Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers* (arXiv:2611.28227v1) proposes two mechanisms:

1. **State alignment:** train a lightweight projection from multi-token-prediction head states to stand-ins, leaving the base model training untouched.
2. **Pipelined correction:** re-evaluate each proposed token using its predecessor's newly computed state, with the correction placed inside the verification pass of subsequent drafts in speculative decoding.

The paper defines an exact-decoding quality ceiling and separates the quality gap caused by stand-ins from other approximation effects. Its reported results at 135M and 780M scales are:

- within `10^-4` bits per byte of the exact-decoding ceiling on Paloma;
- **2.4–2.8×** decoding acceleration with about **2%** additional training compute;
- at large batch sizes, skipping correction still preserves transformer speed and over **80%** of latent feedback's gains.

These are the authors' results for their models and protocol. They do not establish a universal speedup, do not make an approximate stand-in equivalent to exact decoding, and do not verify support in a particular production engine.

## What the evidence does not establish

- It does not establish a universal compute, data, or quality advantage. The scaling paper itself finds a regime where unique data is scarce relative to model size and the advantage does not apply as claimed.
- It does not establish that all latent-feedback variants are interchangeable. The GLU fusion, additive projected state, temporal residual, ALF read paths, Feedback Transformer, LRT, and T²MLR have different read paths, parameter costs, and serving costs.
- The temporal-residual GSM8K result is specific to its filler-token training and carried-state intervention. It is not evidence that every language model performs hidden reasoning, and it is not a claim about consciousness or sentience.
- The related-work paragraph is an abstract-level scope statement, not a controlled comparison of the three earlier architectures.
- No independent replication was run for these papers. The linked upstream repositories are recorded in `PROVENANCE.md` rather than copied into this archive.

## Serving and evaluation questions

A latent-feedback implementation should explicitly answer:

1. What is the exact recurrence, and does it match the full-bandwidth, additive, temporal-residual, ALF, Feedback Transformer, LRT, or T²MLR design?
2. What are the model size, unique tokens, epochs, total training FLOPs, and feedback-pass schedule?
3. Where is the previous top-layer state cached, what additional memory does it require per sequence, and what prompt-prefill cost results?
4. Are training and inference using the same feedback path and pass schedule?
5. If speculative decoding is used, what stand-in replaces a not-yet-computed preceding state, and what quality is served relative to exact decoding?
6. Are speedups measured at a reported batch size, hardware configuration, proposal length, correction depth, and acceptance policy against a matched standard-transformer baseline tuned under the same data and compute rules?
7. Does the serving engine have a version-pinned implementation, or is this only a research prototype?

## Implementation references and original toy sample

| Implementation | What it provides | Important qualification |
|---|---|---|
| [xjxyys/ALF](https://github.com/xjxyys/ALF) | JAX training and evaluation code for Attention Latent Feedback on mixture-of-experts transformers | This is the ALF authors' repository, not a drop-in implementation of every latent-feedback variant. Its README and third-party notices remain upstream. |
| [lucidrains/x-transformers](https://github.com/lucidrains/x-transformers) | Third-party transformer implementation containing `x_transformers/full_bandwidth.py` | This is a third-party implementation, not represented here as the full-bandwidth paper authors' official release. No code from it is copied into this folder. |
| [xidulu/Full-bandwidth-transformer](https://github.com/xidulu/Full-bandwidth-transformer) | Paper-linked, Nanochat-based open-source reproduction and fork | The exact commit, fork relationship, README identification, and MIT license notice are audited in `PROVENANCE.md`. No upstream code, checkpoints, datasets, result files, weights, or model artifacts are vendored. |

`examples/latent_feedback.py` implements the full-bandwidth paper's gated fusion equation directly:

```text
fused = W^H previous_hidden ⊙ sigmoid(W^G token_embedding)
```

The function uses row vectors, so `previous_hidden @ value_weight.T` is the row-vector equivalent of the paper's `W^H @ previous_hidden` notation. `ToyLatentFeedbackRecurrence` then applies a small `tanh` projection as a stand-in block and carries the resulting state to the next step.

This is intentionally a **toy recurrence**, not a complete language model:

- it has no tokenizer, transformer blocks, language-modeling loss, or training loop;
- it does not implement the papers' multi-pass training schedules or ALF read paths;
- it does not provide a KV cache, checkpoint loading, or speculative decoding;
- because the value pathway multiplies the previous state, a purely zero initial state stays zero in this minimal block. The demo supplies a nonzero initial state.

### Run and test

From this consolidated `latent-feedback/` directory:

```bash
python -m pip install -r examples/requirements.txt
python -B examples/latent_feedback.py
python -B -m unittest discover -s examples -p "test_*.py" -v
```

The tests check the manual fusion equation, the zero-value-path case, manual first- and second-step recurrence calculations with state hand-off, and shape validation. They do not certify a pretrained model or reproduce any paper benchmark. The exact test environment and output are recorded in `PROVENANCE.md`.
