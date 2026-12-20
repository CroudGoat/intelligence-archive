# JEPA: self-supervised predictive representation learning

*Archive topic, prepared 2026-12-20 from primary JEPA literature and official documentation. Exact source links, version pins, verification depth, and license limitations are recorded in [PROVENANCE.md](PROVENANCE.md). No upstream code, data, weights, checkpoints, or model artifacts are vendored.*

## Scope: predict a representation, not a reconstruction

A joint-embedding predictive architecture (JEPA) learns by making one part of an input useful for predicting another part **in learned latent space**. The input supplies a context; a target encoder supplies a representation of the target; and a predictor attempts to infer that representation from the context plus information about the transformation between them. The reusable object is normally the context encoder, rather than a pixel generator.

This folder treats image and video JEPAs as one connected design family: I-JEPA, the original V-JEPA, V-JEPA 2 and its action-conditioned variant, and the later V-JEPA 2.1 direction. It also separates latent prediction from the two important comparison objectives: contrastive learning and masked pixel reconstruction. Reported results are upstream claims, not a new training run or independent reproduction.

## 1. The prediction geometry and component roles

Write the context input as \(x\), the target input as \(y\), and the information describing their relationship as \(z\). A generic JEPA step can be summarized as

\[
c = E_\theta(x), \qquad
t = \operatorname{stopgrad}(E_{\bar\theta}(y)), \qquad
\hat t = P_\phi(c,z), \qquad
\mathcal L = \operatorname{distance}(\hat t,t).
\]

Here \(z\) can encode mask locations, positional information, or—in an action-conditioned variant—actions and proprioceptive state. The target is detached from the gradient in the reviewed EMA-target recipes; the context encoder and predictor receive the learning signal.

| Component | Practical role | A useful distinction |
|---|---|---|
| **Context encoder** \(E_\theta\) | Encodes visible patches or video tubelets and produces contextual latents. | This is usually the representation reused for downstream tasks. |
| **Target encoder** \(E_{\bar\theta}\) | Produces latents for the target input, often from a separate or EMA copy of the encoder. | Its output is a learned target, not necessarily a copy of input pixels. |
| **Predictor** \(P_\phi\) | Maps context latents and \(z\) to the target latents. | It is a pretraining head, not automatically the downstream classifier or projector. |
| **Projector** | Optionally maps an encoder representation to a loss or another interface. | A contrastive or vision-language projector is not interchangeable with a JEPA predictor. |
| **Decoder** | Reconstructs an input signal when generation is the objective. | MAE needs a pixel decoder for pretraining; a JEPA does not need one for its canonical latent loss. |

The target/context asymmetry is important: the context encoder can process only visible tokens, while the target encoder can contextualize the complete target input. A narrow predictor can then fill in missing target latents using mask tokens, positions, or other conditioning. Diagrams that reuse the word “projection” for different heads should be read carefully.

## 2. One family, several objectives

### I-JEPA: image latent prediction with structured masks

I-JEPA (arXiv:2301.08243) samples a large spatial context block and several target blocks—typically four in the reviewed recipe. The context encoder sees the visible context, while the target encoder produces patch representations for the whole image. A narrow predictor uses learned mask tokens and positional embeddings to predict target latents. The reviewed loss is an averaged squared L2 distance, and the target encoder is updated by exponential moving average (EMA).

Masking is therefore part of the learning problem, not just an input corruption. The target blocks must be large enough to require semantic inference, while the context must remain informative enough to make prediction nontrivial. The paper's masking ablations are more informative than a blanket statement that “more masking is better.” The main experiments use ImageNet-1K, with later scaling experiments also using ImageNet-22K. The reviewed recipe uses AdamW and a particular warmup/cosine, weight-decay, and EMA schedule; those settings should not be treated as universal JEPA defaults.

### V-JEPA: spatiotemporal feature prediction

The original V-JEPA (arXiv:2404.08471) extends the idea to video. It divides video into spatiotemporal tubelets and uses multi-block masks; spatial target blocks are repeated across the temporal dimension to reduce leakage from redundant adjacent frames. The reviewed recipe uses L1 latent regression rather than I-JEPA's L2, with stop-gradient and EMA targets. Its data pipeline combines approximately two million videos, and its inputs use crops and flips in addition to masking.

V-JEPA also makes the evaluation head part of the design question. Frozen attentive probing—a cross-attention pooling block followed by a classifier while the encoder stays fixed—can expose information that average pooling misses. In the paper's matched ViT-L/16 pixels-versus-features ablation, feature targets improved frozen Kinetics-400 from 68.6 to 73.7, Something-Something-v2 from 66.0 to 66.2, and ImageNet from 73.3 to 74.8. Kinetics-400 fine-tuning was nearly unchanged (85.4 versus 85.6). That is evidence for a feature-target advantage in those frozen settings, not a claim that every downstream task improves.

### V-JEPA 2 and the action-conditioned stage

V-JEPA 2 (arXiv:2506.09985) scales video pretraining and retains the broad masked-latent, EMA-target, L1 pattern while adding design changes such as 3D rotary position embeddings. Its action-free objective and its action-conditioned world-model stage should not be conflated. V-JEPA 2-AC freezes the video encoder and trains a block-causal predictor using robot video together with end-effector states/actions. Teacher-forced and rollout losses, followed by latent-space planning search, address a different problem from action-free masked prediction.

Action-free JEPA pretraining alone therefore does not establish causal action understanding or planning ability. Those claims require the additional action/data/objective stage and its own evaluation protocol.

### V-JEPA 2.1: a dense-feature direction

V-JEPA 2.1 (arXiv:2603.14482) is included as a later related variant, not as a drop-in replacement for the original V-JEPA recipe. At the high level reviewed for this folder, it combines dense prediction on visible as well as masked tokens, deep self-supervision at intermediate encoder layers, multimodal tokenizers, and scaling. The motivation is better spatially grounded dense features while retaining global scene understanding.

**Explicit research gaps:**

- **V-JEPA 2 optimizer:** the primary report did not verify the pretraining optimizer name in the sections reviewed. It confirmed a warmup–constant–cooldown schedule and other hyperparameters, but the optimizer should remain unspecified until a pinned full appendix, configuration, or implementation is inspected. AdamW from an earlier JEPA recipe must not be inferred automatically.
- **V-JEPA 2.1 recipe:** only abstract/introduction-level material was reviewed. Detailed optimization, augmentation, masking, tokenizer, and evaluation settings remain a follow-up item; high-level claims are not a reproducible recipe.

## 3. Masking and collapse are active design concerns

Mask geometry changes what the predictor must infer. Large, spatially distributed target blocks can discourage trivial local copying; poorly chosen context/target overlap can instead leak the answer. Video adds temporal redundancy, so the placement and repetition of masks matter as well as the nominal mask ratio. A high random masking rate is not equivalent to the structured multi-block strategies used by I-JEPA and V-JEPA.

Collapse is also an active training concern. The reviewed JEPA recipes use combinations of an EMA target encoder, stop-gradient, and asymmetric context/target or predictor paths. The canonical I-JEPA objective does not require SimCLR-style negative examples or a VICReg/Barlow-Twins-style variance/covariance penalty. These are empirical and architectural controls, not a proof that every JEPA configuration is collapse-proof.

A practical training check should therefore include more than a falling prediction loss: inspect target representation variance or rank, track the EMA lag, and evaluate downstream readouts. The accompanying toy example prints a simple target-spread diagnostic to make this idea concrete without claiming to solve collapse.

## 4. Latent prediction, contrastive learning, and MAE

| Objective | Training target and signal | Views, negatives, and heads | Practical implication |
|---|---|---|---|
| **JEPA (I-/V-JEPA)** | Predict a learned latent target from context, conditioned on mask/position/action information. | Usually one input with context/target masking; canonical JEPA does not require in-batch negatives. Uses a predictor and often an EMA target; no pixel decoder is required. | Can favor semantic or motion representations, but learned targets may discard detail needed for dense or pixel tasks and still require collapse monitoring. |
| **Contrastive (SimCLR)** | Make two augmented views similar while pushing different examples apart with NT-Xent. | Two or more augmentation-defined views and explicit in-batch negatives; a nonlinear projection head sits between representation and loss. | Strong augmentation-driven invariance, but results depend on augmentations, batch composition, and which representation is evaluated. |
| **MAE** | Reconstruct missing pixels with MSE, normally only on masked patches. | One corrupted input and a fixed pixel target; a visible-patch encoder and lightweight decoder are used, with the decoder discarded after pretraining. | A strong pixel-reconstruction and fine-tuning baseline, but capacity is spent on low-level detail; masking alone does not create a JEPA objective. |

These are different objectives, not a simple quality ranking. JEPA is not merely contrastive learning with a predictor, and MAE is not merely JEPA with pixels substituted for latents. The choice should follow the desired representation: semantic content, motion, action dynamics, dense localization, or pixel detail.

## 5. Downstream evaluation and comparisons

Evaluate both frozen and adapted representations. Useful readouts include linear probes, attentive probes, low-shot adaptation, full or partial fine-tuning, local tasks such as counting and depth, dense tasks such as segmentation or tracking, and video motion or action-anticipation tasks. Pooling matters: I-JEPA's lack of a CLS token leads to average-pooled patch representations in the reviewed evaluation, while V-JEPA reports gains from attentive pooling.

Always report the dataset, model size, resolution, training budget, probe, and compute alongside the number. For example, the I-JEPA paper reports 79.3% ImageNet-1K linear accuracy for ViT-H/14 versus 77.2% for MAE ViT-H/14, but architectures, epochs, and compute differ; that cross-paper comparison is not a controlled algorithm-only result. Prefer within-paper ablations when drawing design conclusions, and check whether a gain persists under fine-tuning as well as frozen probing.

## 6. Practical takeaways

1. **Choose the target before choosing the architecture.** Semantic, pixel, motion, dense, and action-conditioned objectives demand different representations and evaluations.
2. **Treat mask geometry and leakage as part of the objective.** Large informative targets and sufficient context are more deliberate choices than an arbitrary high masking ratio.
3. **Keep heads straight.** The reusable encoder is not automatically the projector, predictor, or decoder; evaluate pretraining-only heads separately.
4. **Monitor collapse.** EMA, stop-gradient, and asymmetry are useful controls, but variance/rank and downstream checks are still needed.
5. **Evaluate frozen and adapted readouts.** Linear/attentive probes, low-shot adaptation, fine-tuning, dense/local tasks, and motion tasks can rank methods differently.
6. **Separate action-free prediction from action-conditioned planning.** The latter adds actions, proprioception, rollout training, and planning evaluation.
7. **Resolve the open recipe gaps before reproduction.** In particular, do not invent the V-JEPA 2 optimizer or treat the V-JEPA 2.1 abstract as a complete training recipe.

## Offline example

[`examples/latent_prediction_demo.py`](examples/latent_prediction_demo.py) is **original archive code**, written for this folder. It uses only the Python standard library and deterministic synthetic vectors; it does not copy an upstream implementation or use an upstream dataset, weights, or model artifact. The toy defines context, target, and predictor matrices, trains a latent MSE predictor with stop-gradient targets, updates an EMA target, and reports a simple representation-spread diagnostic. It is a conceptual illustration, not a full JEPA or a vision benchmark.

Run it from this directory with:

```sh
python -B examples/latent_prediction_demo.py
```

A verification run on 2026-12-20 completed successfully with initial latent MSE `0.048251`, final latent MSE `0.002693`, target spread `0.168797`, and EMA target lag `0.009272`. See [PROVENANCE.md](PROVENANCE.md) for the code provenance and verification notes.
