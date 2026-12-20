# Energy-Based Methods — EBFT and Energy-Based Modeling for Language

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.*

## First, a correction: "EBSFT" does not exist

Searches of arXiv (`all:"EBSFT"`, `all:"EB-SFT"`,
`all:"energy-based supervised"`), GitHub, and the web found **no
primary source** using the term "EBSFT". The verified method in
this space is **EBFT — Energy-Based Fine-Tuning** (Jelassi et al.,
arXiv:2603.12248v2, March 2026; code `sjelassi/ebft_openrlhf`).
"EBSFT" appears to be a conflation of EBFT with SFT. (Two
unrelated "EBFT" acronyms also exist: Egalitarian BFT and a
sparse-LLM block fine-tuning method — neither is this.)

## What EBFT actually is

EBFT's objective is **feature matching, not a learned energy**:
match mean φ-embeddings of on-policy rollouts to ground truth,
`L = L_FM + γ·L_CE`, with φ a frozen copy of the pretrained
model (25/50/75% of layers). The "energy"
`E(y,c) = χ_cᵀ φ_c(y)` exists **only theoretically** under a
KL-regularized optimum; the paper states χ is not
parameterized/learned and the KL coefficient is 0 in all
experiments. There is no contrastive divergence and no
Langevin/Gibbs sampling at inference.

- **Positives**: one ground-truth completion. **"Negatives"**:
  other on-policy rollouts via a diversity penalty in a
  REINFORCE/RLOO reward (n=4, 4–8-token rollouts, strided
  block-parallel sampling).
- **No verifier, preference model, or reward model** — unlike
  SFT (teacher forcing), RLHF, DPO, and RLVR (scalar verifier
  rewards). It targets sequence-level statistics of the
  completion distribution with dense semantic feedback.
- **Results (paper claims only, not independently replicated)**:
  across Q&A coding, unstructured coding, and translation, EBFT
  matches RLVR and outperforms SFT on downstream accuracy while
  achieving lower validation cross-entropy than both (e.g.
  Q&A coding greedy 0.548 vs. SFT 0.483 / RLVR 0.535; CE 0.207
  vs. 0.289/0.774). Caveats: ≤7B models, short horizons,
  "best per method" reporting, and cost ~36 h/epoch (EBFT) vs.
  0.5 h (SFT) on H100s. Venue unverified (OpenReview fetch
  blocked).

## The broader energy-based landscape

- **EBMs for text** (Du & Mordatch; Dawid & LeCun survey):
  discriminative energy models over sequences, trained with
  contrastive divergence / MCMC.
- **Residual EBMs for Text** (Bakhtin et al.): energy model as
  a residual correction on top of a pretrained LM.
- **COLD** (Du et al.): Langevin decoding — sampling from an
  energy-tilted distribution at generation time.
- **Mix-and-Match / energy-based reranking**: combine models
  or rerank candidates with energy scores.
- **EDLM, faithful MCMC** (Du et al.): diffusion-style and
  MCMC-faithfulness work on energy-based text generation.
- **Energy-based preference/reward models** (Hong et al.;
  EBRM; Electric): energy functions as reward models rather
  than generators.

## Documented limitations

- **Intractable partition function / slow Gibbs sampling** —
  the classic EBM cost, still the central obstacle for
  generative (vs. fine-tuning) uses.
- **MCMC unfaithfulness**: Langevin/Gibbs samples may not come
  from the intended distribution.
- **EBFT instability** when the CE anchor is removed (α < 1
  regime) and **rollout cost** (~72× SFT epoch time in the
  paper's accounting).
- Mode collapse for EBFT/text EBMs was **not verified** in any
  fetched primary source — flagged, not asserted.

## How EBFT differs from neighbours

| | Supervision | Sampling | Verifier/reward model |
|---|---|---|---|
| SFT | Next-token CE, teacher forcing | None | No |
| RLHF / DPO | Human preferences | Rollouts | Yes (reward/preference model) |
| RLVR | Verifiable scalar reward | Rollouts | Yes (verifier) |
| **EBFT** | Feature matching + CE anchor | On-policy rollouts | **No** |
| Classic EBM | Energy / contrastive divergence | MCMC (Gibbs/Langevin) | Energy function itself |

EBFT's distinctive bet: dense *semantic* feedback from a frozen
feature extractor can substitute for both token-level
teacher forcing and scalar verifiers — at a large compute cost
and with the energy interpretation remaining theoretical.
