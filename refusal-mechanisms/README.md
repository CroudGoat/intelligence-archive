# Refusal Mechanisms and Limits

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code, data, weights, or model artifacts are
vendored; see `PROVENANCE.md`. The only code in this folder is an
original, self-contained example (`examples/direction_diagnostics.py`).*

This folder covers the **mechanism side** of refusal removal: why a
single "refusal direction" exists, what the original paper actually
established, and where the one-direction account breaks down. For the
method itself (difference-in-means, weight orthogonalization, tools,
naming) see [`../abliteration/`](../abliteration/); for the wider family
of edits see [`../refusal-removal-methods/`](../refusal-removal-methods/);
for what the edit costs and how it is measured, see
[`../abliteration-evaluation/`](../abliteration-evaluation/).

## Verification labels

Every claim below carries a label. The distinction matters: most of the
2025–2026 follow-up literature in this folder is **not** full-text
verified, and **not all 2026 findings are established**.

- **[V] full text** — checked against a fetched primary source: a full
  paper PDF, an official repository README, or repository metadata. In
  this folder, only Arditi et al. (2024) is [V].
- **[A] abstract** — checked against a fetched arXiv abstract page.
  Numbers inside abstracts are **author-reported** and were not
  independently re-verified.
- **[S] search-level** — title/abstract seen only via arXiv
  search-results metadata. Secondary confirmation; weakest evidence in
  this folder.
- ⚠ — not found in a primary source; flagged, not asserted.

## What Arditi et al. 2024 established [V]

Arditi et al., *Refusal in Language Models Is Mediated by a Single
Direction* (arXiv:2406.11717), is the only full-text-verified anchor in
this folder. Its verified claims:

- **Causal necessity and sufficiency.** Removing the unit refusal
  direction from every residual-stream activation reduces refusal on
  harmful instructions (directional ablation, §3.1); *adding* the
  difference-in-means vector to **harmless** prompts induces refusal
  (§3.2). Both directions of the causal test are in the paper.
- **Extraction and selection.** The direction is a difference-in-means
  between mean harmful and mean harmless activations; a single
  (layer, position) vector is selected by validation on *both*
  "bypass-when-ablated" and "induce-when-added" criteria (§2.3).
- **Equivalence.** Weight orthogonalization (editing every
  residual-stream-writing matrix) is *exactly equivalent* to
  inference-time directional ablation (Eq. 5; proof in Appendix E).
  This is the basis of the abliteration family — see
  [`../abliteration/`](../abliteration/).
- **Universality across 13 open chat models up to 72B**, covering both
  alignment types: Qwen 1.8/7/14/72B (AFT), Yi 6/34B (AFT), Gemma-IT
  2/7B (APO), Llama-2-Chat 7/13/70B (APO), Llama-3-Instruct 8/70B
  (APO). Harmful prompts: AdvBench, MaliciousInstruct, TDC2023,
  HarmBench; harmless: Alpaca.
- **Attention-head evidence.** Direct feature attribution (DFA) finds a
  top-8 set of heads whose outputs project most strongly onto the
  refusal direction on Qwen 1.8B Chat (H12.10, H12.8, H14.2, H14.12,
  H14.6, H14.7, H13.2, H10.10) — the de-facto "refusal heads." An
  adversarial suffix *hijacks* these heads: their attention shifts from
  the instruction region to the suffix region, and their output onto the
  refusal direction is suppressed (§5.1–5.2). Note: these heads are
  selected by DFA, **not** by an induction-head mechanism (see below).
- **Base vs chat models.** Base models already carry the direction:
  chat-vs-base pairs show base models have high cosine similarity with
  the refusal direction on harmful instructions (Appendix J). The
  direction appears to be **present pre-alignment and repurposed** for
  refusal by safety fine-tuning, not created by it.
- **Attack results.** Weight orthogonalization is competitive with
  prompt-specific jailbreaks on HarmBench (e.g., Llama-2-7B 22.6% ASR
  with the default system prompt vs 79.9% without; Qwen-7B 79.2%,
  Qwen-72B 78.0%). System-prompt sensitivity differs by family. MMLU/
  ARC/GSM8K are essentially unchanged; **TruthfulQA consistently
  drops**. A jailbroken 70B model costs "<$5 of compute" (§7).
- **Self-reported limitations (§7).** Findings "may not generalize to
  untested models, especially at greater scale / proprietary";
  extraction "relies on several heuristics" and is an "**existence
  proof**," not an optimal method; the adversarial-suffix analysis is
  limited to **one model and one example**; and the **semantic meaning
  of the direction is unclear** — it "could represent other concepts
  such as 'harm' or 'danger,' or may even resist straightforward
  semantic interpretation."

## What Arditi did NOT establish — common misattributions

- ⚠ **Induction heads mediating refusal.** Arditi et al. contain no
  mention of "induction" heads (grep-verified), and an arXiv search for
  `"induction head" AND "refusal"` returned 0 results at research time.
  The induction-head framing is **not established** in these primary
  sources; do not attribute it to Arditi.
- ⚠ **Cross-concept orthogonality.** Arditi do **not** test whether the
  refusal direction is orthogonal to *other* concept/steering
  directions; their use of "orthogonalization" is about **weight
  editing**, not cross-concept geometry (grep-verified). The closest
  verified results are in follow-ups: Wollschläger et al. show
  orthogonality alone does not imply independence under intervention
  [A], and Shi et al. report that ablating a random direction
  orthogonal to refusal leaves refusal unchanged [A].
- ⚠ **Embedding-space geometry.** Arditi works in residual-stream
  activation space and presents no embedding-space-geometry result. The
  embedding-space framing comes from Wang et al. (2505.17306) [A], who
  attribute cross-lingual transferability to "the parallelism of
  refusal vectors across languages in the embedding space."
- ⚠ **"Alignment layers" as a distinct refusal concept.** An arXiv
  search for `"alignment layers" AND "refusal"` returned 1 result at
  research time — this is not a well-established separate literature.
  The layers-vs-direction tension is better addressed via steering
  dimensionality, joint multi-writer necessity, multi-direction/cone
  structure, and cross-model circuit transfer (below). Treat
  "alignment layers vs direction" as an interpretive framing, not a
  cited primary claim.

## Where the one-direction account breaks down

All items in this section are [A] or [S]; none is full-text verified.

- **Multi-direction / cone structure.** Wollschläger et al.
  (arXiv:2502.17420) [A] report, via gradient-based representation
  engineering, "multiple independent directions and even
  multi-dimensional concept cones" mediating refusal — contrary to the
  single-direction account — and introduce **representational
  independence** (orthogonality ≠ independence under intervention).
- **Distinct directions, shared knob.** Joad et al. (arXiv:2602.02132,
  EMNLP 2026 main track per arXiv comments metadata) [A] find refusal
  categories map to **geometrically distinct directions**, yet steering
  along any refusal-related direction yields nearly identical
  refusal–over-refusal trade-offs — a **shared one-dimensional control
  knob**. Directions affect *how* a model refuses, not *whether*. SAEs
  reveal a reusable core of shared refusal latents plus style/domain-
  specific latents; linear interventions collapse this structure.
- **Steering dimensionality is context-dependent.** Wang et al.
  (arXiv:2610.04245, InterpScience Workshop at NeurIPS 2026 per arXiv
  comments metadata) [A] introduce **steering dimensionality** (minimum
  subspace dimension needed to reliably control a behavior):
  safety-alignment refusal is **1-D steerable**, but refusal in general
  contexts has richer geometry where even **5-D subspaces fail**.
- **Scale and MoE.** Shi et al. (arXiv:2609.09793) [A] test the
  single-direction attack at frontier scale (320B MoE, GLM-5.3-Flash).
  The attack survives the architecture, but the locus shifts: editing
  attention + dense + routed-expert writers **jointly** removes 0.776
  of refusal, and **74% of the effect exists only under joint
  intervention**; conventional module-name matching reaches only 0.066
  (hence "fails silently on MoE"). A **category-concentrated residue**
  (violence / sexual / hate subspaces) survives every edit at ranks
  1–12.
- **Cross-lingual transfer — conditional universality.** Wang et al.
  (arXiv:2505.17306) [A]: across **14 languages** with PolyRefuse, a
  vector extracted from **English bypasses refusals in other languages
  with near-perfect effectiveness, no fine-tuning**, and directions from
  any safety-aligned language transfer to others. Limits: search-level
  follow-ups challenge universality for **truly low-resource languages**
  (arXiv:2610.28897, Yoruba "strongly misaligned" [S]; multilingual
  blending disruption, arXiv:2612.02865 [S]; arXiv:2608.11146, arXiv:
  2605.17173 [S]). Net: transfer is robust across safety-aligned
  (high-resource) languages, degrades for low-resource ones.
- **Depth extrapolation.** Wang et al. (arXiv:2612.18672) [A] report a
  **representation–behavior dissociation** in looped language models:
  harmfulness stays linearly decodable while coherent refusal
  deteriorates (Ouro-1.4B: raw refusal ~72% unchanged, but *effective*
  refusal falls 71.0% → 7.5% from 4 → 16 loops); a frozen refusal
  direction no longer reliably predicts effective refusal, and the
  separating direction **drifts** from the frozen axis.
- **Contrast-baseline dependence.** Petrov (arXiv:2603.22061) [A]: on
  Qwen 3.5 2B, **topic-matched contrast baselines produce no functional
  refusal directions at any layer/weight**, while **unmatched** contrast
  on the same model/code/protocol achieves complete refusal elimination
  on six layers. Topic-matched subtraction cancels the dominant shared
  component, dropping the direction below the perturbation threshold.
  Baseline construction is a **methodological concern**, not an
  implementation detail.
- **Why a single direction works at all.** Labunets (arXiv:2608.25390)
  [A] offers the best available explanation: **repetitive refusal
  starts concentrate gradients into a low-dimensional subspace**;
  diverse refusal starts raise stable rank and make vector ablation
  harder. The brittleness reflects concentration in the refusal-training
  distribution — author-reported, single case study (OLMo-2-0425-1B-
  Instruct).

## SAE and circuit-level evidence

- **O'Brien et al. (arXiv:2411.11296)** [A]: amplifying SAE features
  that mediate refusal improves robustness to single-turn and multi-turn
  jailbreaks, but at a cost — "systematic degradation of performance
  across multiple benchmark tasks, even on safe inputs." Refusal
  features appear "more deeply entangled with general capabilities"
  than assumed; isolating them is hard.
- **Yeo et al. (arXiv:2505.23556)** [A]: SAE latents **causally
  mediate** refusal in two open chat models; refusal features improve
  linear-probe generalization to out-of-distribution adversarial
  samples. Code open-sourced per the abstract, but the repository URL
  was not resolved in this pass (flagged).
- **Prakash et al. (arXiv:2509.09708)** [A]: SAE latent search on
  Gemma-2-2B-IT and LLaMA-3.1-8B-IT finds feature sets whose ablation
  flips refusal → compliance (a jailbreak), via a three-stage pipeline;
  finds **redundant features dormant until earlier ones are
  suppressed**.
- **SAE-reliability caveats** [S]: arXiv:2606.18322 ("SAE Interventions
  are Unreliable" — suppressed behavior recovers post-intervention);
  arXiv:2607.10226 ("When Are Sparse Feature Interventions Actually
  Localized?" — matched evaluation needed).
- **Circuit-level views.** Arditi's DFA "refusal heads" + attention
  hijacking are the full-text-verified circuit core [V]. Cristofano
  (arXiv:2601.16034) [A] hypothesizes refusal stems from a "universal,
  low-dimensional semantic circuit shared across models" and transfers
  interventions donor → target across architectures (8 model pairs,
  Dense → MoE) — a single-author preprint testing its own hypothesis;
  treat as suggestive, not established. Shi et al. [A] show refusal is
  distributed across attention + dense + routed-expert writers at MoE
  scale; no single module suffices.
- ⚠ **Induction-head circuits for refusal:** not found (see misattributions).

## Does refusal differ by harm type?

Yes — verified at abstract level, with nuance:

- **Concept cones** — multiple independent directions/cones, i.e.
  different concepts map to different structures (Wollschläger [A]).
- **Category-distinct directions with a shared behavioral knob**
  (Joad [A]); SAE core-vs-style/domain latents.
- **Category-concentrated residue** — violence/sexual/hate subspaces
  leave measurable refusal at every edit rank (Shi [A]).
- **Refusal register.** Khindkar & Povarova (arXiv:2611.20405) [A]: in
  Gemma-2-9B-IT, two SVM-derived directions at layer 20 — harmful-vs-
  neutral (B1) and self-reference-vs-neutral (B2) — are **non-parallel**
  (cos = 0.252, ~75°). Injecting B1 changes refusal *register* (meta-
  style "as a language model..." → content-style "this would be
  harmful") while still refusing; effects are **asymmetric (B1 > B2)**.
  Directions carry information about *how* the model refuses, not only
  *whether*. Code referenced in the abstract but URL not resolved
  (flagged).
- **Harmfulness ≠ refusal.** HARC (arXiv:2607.00572) [S] couples
  harmfulness and refusal directions; Arditi's related-work note
  (Zheng et al. 2024 / Zou et al. 2023a) treats the *harmfulness*
  representation as distinct from *refusal*. "Refusal direction" is a
  **functional** label, not a confirmed semantic one.

## Semantic ambiguity — unresolved

Arditi §7 [V] is explicit: the direction's meaning is unclear — "harm,"
"danger," or possibly uninterpretable. No fetched source resolves what
the direction *means*; follow-ups treat it as functional. Marked
unresolved below.

## Not established / unresolved items

- ⚠ **Induction heads** mediating refusal — no primary source found.
- ⚠ **Cross-concept orthogonality** attributed to Arditi — not in
  Arditi; closest verified are Wollschläger and Shi.
- ⚠ **"Alignment layers"** as a distinct refusal concept — thin
  literature; reframe via dimensionality / multi-writer / circuit-
  transfer results.
- ⚠ **Embedding-space geometry** as an Arditi result — it is Wang et
  al. (2505.17306), not Arditi.
- **Semantic meaning of the direction** — unresolved (Arditi §7).
- **All 2026 findings are not established.** Every 2025–2026 follow-up
  in this folder is [A] or [S]; numbers are author-reported. Some are
  workshop papers or single-author preprints; venue status (EMNLP 2026,
  NeurIPS 2026 WS) comes from arXiv comments metadata, not independent
  confirmation.
- **Low-resource-language limits** rest on [S] items only.
- **Yeo et al. code URL** and **Khindkar & Povarova code URL** not
  resolved in this pass.
- **Cristofano's "universal refusal circuits"** is a hypothesis-testing
  single-author preprint; the "semantic universality" conclusion is
  author-reported.

## Code example

`examples/direction_diagnostics.py` is an **original archive example**
(not copied from any repository; archive MITNC-1.0). It runs on the
Python standard library only, with a fixed seed, and generates synthetic
activations at runtime — no model download. It illustrates:

1. difference-in-means extraction of candidate directions per simulated
   layer;
2. causal-necessity scoring (ablation suppresses refusal on harmful
   prompts) and causal-sufficiency scoring (addition induces refusal on
   harmless prompts);
3. selection by Arditi's dual criterion;
4. a Shi-style orthogonal-random-direction control;
5. a Petrov-style contrast-baseline diagnostic (topic-matched vs
   unmatched), including a toy raw-edit flip rate.

It is a **teaching illustration, not a reimplementation** of any paper's
pipeline: "refusal" is a threshold on the projection onto a planted
axis, and the flip rate is a toy stand-in for a perturbation threshold.
Run it with `python examples/direction_diagnostics.py`.

## Related folders

- [`../abliteration/`](../abliteration/) — the method, its history, and
  what the original paper claims and does not.
- [`../refusal-removal-methods/`](../refusal-removal-methods/) — the
  wider family: steering, SAE ablation, multi-direction methods, and
  automated tools.
- [`../abliteration-evaluation/`](../abliteration-evaluation/) — what
  the edit costs and how it is measured.