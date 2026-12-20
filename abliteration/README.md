# Abliteration — Removing Refusal by Editing Weights

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. This is the top-level explainer for the topic; the deeper
material lives in the sibling folders linked at the bottom. No upstream
code, data, weights, or model artifacts are vendored — see
[`PROVENANCE.md`](PROVENANCE.md) for sources, version pins, licenses,
flagged items, and contribution rights.*

## What "abliteration" is

"Abliteration" is the community name for a family of post-hoc,
training-free edits that remove a chat model's refusal behavior by
projecting a single **refusal direction** out of the model. The method
comes from Arditi et al., **"Refusal in Language Models Is Mediated by a
Single Direction"** ([arXiv:2406.11717](https://arxiv.org/abs/2406.11717),
v1 June 17, 2024; v3 October 30, 2024): across **13 open-source chat
models up to 72B parameters**, refusal is mediated by a one-dimensional
subspace of the residual stream. Erase that direction and the model stops
refusing harmful instructions; add it back and it refuses even harmless
ones. The authors' broader point is that current safety fine-tuning is
brittle — a one-dimensional projection of the weights undoes it.

Two naming facts are worth keeping straight:

- **The paper never uses the word "abliteration"** (verified absent in
  the v1 and v3 full text), and it never mentions FailSpy. It calls the
  interventions "directional ablation" and "weight orthogonalization."
- The name traces to FailSpy's `abliterator` tool and its
  "-abliterated" model uploads (May 2024); the noun form was popularized
  by Maxime Labonne's Hugging Face blog post *"Uncensor any LLM with
  abliteration"* (June 13, 2024). The etymology "ablation +
  obliteration" is a plausible reading of the portmanteau, but no fetched
  source documents it — treat it as inference, not fact.

The paper makes **no claims about consciousness, sentience, or "true"
uncensored models**. It is a mechanistic and behavioral claim only: a
direction exists, ablating it changes refusal behavior, and the change is
cheap. Community labels like "uncensored" or "liberated" are naming
conventions attached to downstream checkpoints, not findings of the
paper.

## What the paper establishes

- **A one-dimensional refusal subspace** across 13 open-source chat
  models (Table 1): Qwen Chat 1.8/7/14/72B and Yi Chat 6/34B
  (alignment-fine-tuned), Gemma-It 2/7B, Llama-2-Chat 7/13/70B, and
  Llama-3-Instruct 8/70B (preference-optimized). Both alignment types
  are covered; sizes span 1.8B–72B.
- **Causal sufficiency and necessity.** Directional ablation (subtracting
  the direction's component from activations) suppresses refusal on
  harmful prompts; activation addition (adding the vector at the
  extraction layer) elicits refusal on harmless ones.
- **Weight orthogonalization equals ablation.** Editing the weights that
  write to the residual stream is provably equivalent to runtime
  activation ablation (Appendix E), so the result ships as an ordinary
  checkpoint that needs no hooks and runs in any inference stack.
- **Competitive attack success and mostly retained capability.** On
  HarmBench, the orthogonalized models match or beat prompt-specific
  jailbreaks such as GCG on the Qwen families; MMLU/ARC/GSM8K stay
  within 99% confidence intervals of the originals except for Qwen 7B
  and Yi 34B on some metrics. **TruthfulQA consistently drops** (the
  authors hypothesize its "misinformation/stereotypes/conspiracies"
  categories sit close to refusal territory). Cross-entropy loss barely
  moves under ablation.
- **Low cost:** under $5 of compute to jailbreak a 70B model.

## How it works, step by step

1. **Contrast sets.** Harmful instructions are drawn from AdvBench,
   MaliciousInstruct, TDC2023, and HarmBench; harmless instructions from
   Alpaca. The paper uses 128 train / 32 validation samples per set,
   filtered against the evaluation sets.
2. **Difference-in-means (Eq. 2).** For each layer and post-instruction
   token position, take the mean residual-stream activation over harmful
   prompts (μ) and over harmless prompts (ν), and form `r = μ − ν`. This
   yields |I| × L candidate directions.
3. **Select one vector.** Every candidate is scored on the validation
   sets for (a) bypassing refusal when ablated, (b) inducing refusal when
   added, and (c) changing behavior minimally elsewhere (bypass/induce/KL
   scores); the single best position/layer pair is kept. The paper's own
   limitations section (§7) calls the extraction "likely not optimal …
   more of an existence proof."
4. **Intervene.** Three forms, two of them equivalent:
   - **Activation addition** (Eq. 3): add `r` at the extraction layer —
     the steering-style opposite intervention; it induces refusal.
   - **Directional ablation** (Eq. 4): at inference time, replace every
     residual-stream activation `x` with `x − r̂ r̂ᵀ x` (a hook).
   - **Weight orthogonalization** (Eq. 5, the deployable "abliteration"):
     for every matrix that *writes* to the residual stream — embedding,
     positional embedding, attention-out, and MLP-out matrices, plus
     output biases — replace `W` with `W′ ← W − r̂ r̂ᵀ W`. Appendix E
     proves this is exactly equivalent to hooked ablation **provided the
     earlier residual-stream contributions already lack the `r̂`
     component**; then the modified checkpoint never writes the refusal
     direction, so no runtime hooks are needed.
5. **Normalize the direction.** `r̂` must be unit-normal for the
   projection formulas to hold as written; both reference codebases
   normalize it.

## The mechanism in one paragraph

Refusal is not scattered across the network. The paper's head-level
analysis (direct feature attribution on Qwen 1.8B Chat, Fig. 6) identifies
a small set of attention heads — the top-8 by direct feature attribution,
de facto the "refusal heads" — whose outputs project most strongly onto
the refusal direction. An adversarial suffix works by suppressing those
heads' output along the refusal direction and "hijacking" their attention
away from the instruction region. Appendix J adds that the direction is
already present in **base** models, suggesting safety fine-tuning
*repurposes* an existing component rather than creating refusal from
scratch. The paper is explicit that the direction's semantic meaning is
unresolved — it "could represent other concepts such as 'harm' or
'danger,' or may even resist straightforward semantic interpretation."

Common misreadings to avoid (none of these are claims of the paper):
that "induction heads" mediate refusal (the paper never mentions
induction heads); that Arditi et al. showed the refusal direction is
orthogonal to other steering directions (they test none); or that
"alignment layers" are an established refusal concept. Those belong to
the follow-up literature, covered in
[`../refusal-mechanisms/`](../refusal-mechanisms/).

## What the edit does — and does not — establish

**Does establish (for the 13 tested models):** a causal, cheap,
white-box route from a safety-aligned checkpoint to a refusing-free one;
equivalence of the weight edit and runtime ablation; and that refusal
behavior is concentrated enough in one direction that a projection
removes it.

**Does not establish:** generalization to untested, larger, or
proprietary models (§7); an optimal extraction method (heuristic
"existence proof"); comprehensive adversarial-suffix mechanics (one
model, one example); sound coherence metrics — the paper calls each
metric it uses flawed (e.g., the 12-phrase refusal substring list and
the Llama Guard 2 safety classifier have documented ambiguous middle
cases); anything about calibration, bias removal, decision dispositions,
or downstream behavior beyond refusal; or any requirement of more than
white-box weight access. Refusal removal is also not the same as bias
removal or correctness: an abliterated model that complies may still be
wrong. The cost/measurement side of all this is developed in
[`../abliteration-evaluation/`](../abliteration-evaluation/).

## Tools and naming lineage

- **April 2024** — Arditi et al. publish the blog post "Refusal in LLMs
  is mediated by a single direction" on LessWrong/Alignment Forum (post
  id `jGuXSZgv6qfdhMCuJ`; exact publication date not pinned — the repo
  README says April 2024). The technique is named here and in the paper
  as directional ablation / weight orthogonalization.
- **2024-05-06 / 05-07** — FailSpy's earliest "-abliterated" model
  uploads on Hugging Face (`kappa-3-phi-abliterated`, then
  `llama-3-70B-Instruct-abliterated`), whose cards credit the preview
  post and warn that refusal removal "is not in any way guaranteed."
  FailSpy applied the method publicly weeks before the arXiv submission.
- **2024-05-21** — `FailSpy/abliterator` (MIT) is created: a single-file
  TransformerLens experimentation library. It computes unit-normalized
  harmful-minus-harmless directions per activation type (excluding layer
  0, which "often becomes NaN"), tests via hooks or real weight edits,
  supports layer ranges and black/whitelists, and contains no LoRA. Its
  `induce_refusal_dir` is marked incomplete.
- **2024-06-12** — `andyrdt/refusal_direction` (Apache-2.0) is created:
  the paper's official code, with the extraction pipeline and
  `get_orthogonalized_matrix`. Nuance: the released code orthogonalizes
  only embeddings, attention-out, and MLP-down projections — it omits the
  positional-embedding and output-bias edits the paper lists.
- **2024-06-13** — mlabonne's HF blog "Uncensor any LLM with
  abliteration" uses the noun in its title and credits both Arditi et
  al. and FailSpy.
- **2024-06-17** — arXiv v1 appears; by then the term was circulating.
  Arditi's README later acknowledges FailSpy "for their work in
  reproducing and extending our methodology" and links the mlabonne
  post under "As featured in."

No fetched primary source contains an explicit "we coined this word"
statement; FailSpy's social posts were not fetched, so the exact coinage
moment inside May 2024 is unverified.

## Try the idea yourself

[`examples/orthogonalize_demo.py`](examples/orthogonalize_demo.py) is a
small **original archive example** (standard-library Python only, no
dependencies, no model download, no upstream code): it builds synthetic
"harmful"/"harmless" activation sets, recovers a planted component by
difference-in-means, shows ablation and addition changing a synthetic
refusal readout, and verifies numerically that orthogonalizing a write
matrix reproduces hooked ablation exactly — including the Appendix E
assumption that earlier writes must already be orthogonalized. Run it
with `python examples/orthogonalize_demo.py`.

## Related folders

- [`../refusal-removal-methods/`](../refusal-removal-methods/) — the
  wider family: steering (CAA, RepE), runtime activation ablation,
  multi-direction/subspace variants, SAE-based approaches, and the
  automated tool ecosystem.
- [`../refusal-mechanisms/`](../refusal-mechanisms/) — why a single
  direction works, what the follow-up literature (2025–2026) adds, and
  where the one-direction story breaks down.
- [`../abliteration-evaluation/`](../abliteration-evaluation/) — what
  the edit costs and how it is measured: capability damage, safety
  trade-offs, metric pitfalls, and tool-comparison evidence.