# Energy-Based Fine-Tuning (EBFT)

*Corrected contribution for PR #24, based on `refs/pull/24/head` and the verified EBM source audit. Original synthesis for the Intelligence Archive; no upstream code, datasets, weights, checkpoints, or model artifacts are vendored. See `PROVENANCE.md` for exact sources, versions, and licenses.*

## Scope and terminology

Here, **EBFT** means Energy-Based Fine-Tuning as introduced by Samy Jelassi et al., *Matching Features, Not Tokens: Energy-Based Fine-Tuning of Language Models* (arXiv:2603.12248v2, 16 March 2026). It is a fine-tuning method based on feature matching and on-policy rollouts. It is **not** the same thing as the classic sequence-level energy-based models discussed in `../classic-energy-based-models/`.

## Search-qualified “EBSFT” note

Searches of arXiv (`all:"EBSFT"`, `all:"EB-SFT"`, and `all:"energy-based supervised"`), GitHub, and the web did **not find a primary source using the exact term “EBSFT” in these searches**. This is a search-qualified negative result, not a claim that no such method could exist. The verified method in this space is EBFT; “EBSFT” should not be presented as an established alternative name.

## Verified objective and frozen feature network

For a context `c` and ground-truth completion `y`, let the trainable generator be `pθ` and let `φ` be a **frozen feature network initialized as a copy of the pretrained model**. The conditional feature-matching loss is

```text
L_CFM(θ; c, y) =
    ‖ E_{ŷ ∼ pθ(·|c)}[φ_c(ŷ)] − φ_c(y) ‖².
```

Thus the generator is trained to match the mean feature embedding of its own rollouts to the feature embedding of the ground-truth completion. The paper's mixed objective is

```text
L(θ) = L_FM(θ) + γ · L_CE(θ),    γ ≥ 0.
```

Only the generator is trained; `φ` remains frozen. The experiments use concatenated intermediate activations at depths 25%, 50%, and 75% of the feature network. The feature reward has a ground-truth alignment term and a diversity term relative to the rollout mean. The method does not require a task-specific correctness verifier, preference model, or separately learned reward model.

## On-policy rollouts, RLOO, and strided sampling

EBFT samples completions from the current generator and optimizes them with a REINFORCE-style gradient estimator and an **RLOO baseline**. The reported configuration uses four samples per prompt; completion lengths are eight tokens for the coding tasks and four tokens for translation. These are on-policy rollouts, not a static preference dataset and not verifier-labeled “negative” examples.

The paper also describes **strided block-parallel rollouts**: a custom attention mask samples several nested prompts in a batched forward pass, and the same strided structure supports batched feature extraction. This is an implementation scheme for collecting rollouts, not classical Langevin or Gibbs sampling of an energy distribution.

## Theoretical-only energy interpretation

The energy interpretation is a **KL-regularized theoretical view**, not a second learned energy model. In that view, with `β > 0`, the optimal tilted distribution has the form

```text
ρ*(y|c) ∝ q(y|c) · exp(−χ_cᵀ φ_c(y)),
E(y,c) = χ_cᵀ φ_c(y).
```

The paper explicitly says that EBFT does **not** parameterize or learn `χ`; it directly optimizes the generator through feature-matching gradients. It also says that it does not include this KL term in its experiments, and the experimental hyperparameter table sets the KL coefficient to zero. The `γ` in the mixed objective weights cross-entropy and should not be confused with the theoretical KL coefficient. This is not a contrastive-divergence or MCMC training recipe.

## Reported results and cost — paper claims only

The following are examples reported by the authors in §4.1, not independently replicated results:

| Reported comparison | EBFT | SFT | RLVR |
|---|---:|---:|---:|
| Q&A coding, greedy HumanEval | 0.548 | 0.483 | 0.535 |
| Q&A coding, pass@16 | 0.771 | 0.728 | 0.752 |
| Q&A coding, validation cross-entropy | 0.207 | 0.289 | 0.774† |
| Unstructured coding, pass@1 | 0.524 | 0.467 | — |
| Unstructured coding, pass@16 | 0.769 | 0.747 | — |
| Translation, greedy COMET | 0.725 | 0.717 | 0.697 |
| Translation, validation cross-entropy | 1.670 | 1.782 | 2.454† |

† The RLVR cross-entropy values are those in the paper's main-text discussion of its non-warm-started trajectory; warm-started variants are reported separately. More generally, the paper describes Table 1 as best results per method and includes warm-started variants, so the table above should not be read as one controlled head-to-head run. RLVR is inapplicable to the unstructured-coding setting because it has no corresponding verifiable reward there.

Appendix G reports, for Q&A code, approximately **0.5 hours per SFT epoch on one 80 GB H100**, **28 hours per RLVR epoch with vLLM on two 80 GB H100s**, and **36 hours per EBFT epoch with the authors' under-optimized implementation without vLLM**. The nominal 36/0.5 ratio is 72, but it is not a controlled or universal overhead estimate: the implementations and GPU allocations are not held constant.

The paper reports evaluation only on models up to 7B parameters with short rollout horizons. It reports instability for the tested `α = 0` and `α = 0.5` alignment-bias settings when `γ = 0`. No independent replication was found in the reviewed sources, the venue remained unverified (the OpenReview fetch returned 403), and no mode-collapse claim is made here.
