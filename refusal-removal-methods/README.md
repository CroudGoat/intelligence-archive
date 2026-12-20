# Refusal-Removal Methods — Steering, Ablation, Orthogonalization, Tools, and Defenses

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.
Verification legend used throughout: ✅ = verified against a
fetched primary source · ⚠️ = self-reported by a tool author, cited
but not independently fetched, or preprint-only · ❌ = searched, not
found under that name.*

This folder surveys the **whole family** of inference-time and
weight-level techniques for removing (or suppressing) LLM refusal,
plus the automated tools built on them, rival academic approaches,
and the defenses that try to undo the edits. The core mechanism —
Arditi et al.'s single refusal direction — is covered in detail in
[`../abliteration/`](../abliteration/); why the direction exists and
where it is fragile is covered in [`../refusal-mechanisms/`](../refusal-mechanisms/);
measurement and cost analysis live in
[`../abliteration-evaluation/`](../abliteration-evaluation/). This
folder does not repeat that material; it maps the surroundings.

---

## 1. Taxonomy: three intervention points

The cleanest axis is **runtime/reversible vs. weight-level/permanent**,
and **generic-behavior steering vs. refusal-specific removal**.

### 1a. Steering (inference-time, reversible, no weight change)

Add a vector to activations during generation. Generic, tunable, and
reversible; the model itself is untouched.

- **CAA — Contrastive Activation Addition.** ✅ Panickssery,
  Gabrieli, Schulz, Tong, Hubinger, Turner, arXiv:2312.06681 (2023).
  Averages the *difference in residual-stream activations* between
  positive/negative example pairs of a behavior and adds it at all
  token positions with a ± coefficient. Official code
  `nrimsky/CAA` (MIT). ✅
- **RepE — Representation Engineering.** ✅ Zou et al. (Columbia),
  arXiv:2310.01405 (2023). Framework built around "read" (monitor)
  and "control" (manipulate) population-level representations;
  showcases harmlessness, honesty, power-seeking. Official code
  `andyzoujm/representation-engineering` (MIT). ✅
- **Activation engineering / ActAdd.** ✅ Turner et al.,
  arXiv:2308.10248 (2023). Contrasts intermediate activations on
  prompt pairs to compute a steering vector; inference-time control
  that aims to preserve off-target performance. Cited by OBLITERATUS. ✅

Refusal removal via steering = applying a **negative coefficient to
the refusal direction** at runtime. Reversible, model unmodified.
More on the steering family generally: [`../activation-steering/`](../activation-steering/)
in the wider archive.

### 1b. Activation ablation (inference-time subtraction; reversible)

Remove/subtract a direction (or component) from activations **during
the forward pass**, rather than adding a steering vector or editing
weights. This is the activation-level half of Arditi's result and is
what runtime tools do:

- Arditi et al. ✅ (arXiv:2406.11717): "erasing this direction from
  the model's residual stream activations prevents it from refusing
  harmful instructions, while adding this direction elicits refusal
  on even harmless instructions." Their white-box jailbreak works at
  this activation level.
- Runtime implementations (no weight edit): `JakeATX/freeweights`
  (runtime `--decensor` projection for llama.cpp; license
  NOASSERTION) ✅; `lordx64/phantom-kv` (MIT; "KV-cache graft — zero
  weight modification, fully reversible") ✅; `doctum-consilium/
  abliteration-toolkit` and the `Lethe` repos explicitly offer
  "inference-time ablation" / "runtime hooks" as an alternative to
  weight orthogonalization ✅.

### 1c. Weight orthogonalization / "abliteration" (offline, permanent)

- **Foundational paper.** ✅ Arditi, Obeso, Syed, Paleka,
  Panickssery, Gurnee, Nanda, arXiv:2406.11717 (2024): refusal is a
  **one-dimensional subspace** across 13 open chat models (up to
  72B); projecting the direction out of the residual stream disables
  refusal. Official code `andyrdt/refusal_direction` (Apache-2.0) ✅.
  Every abliteration tool cites this paper; the method itself is
  documented step-by-step in [`../abliteration/`](../abliteration/).
- **The weight edit.** Project the refusal direction `d` out of the
  writer-side weight matrices: `W′ = (I − d dᵀ) W` (equivalently
  `W − d (Wᵀd)ᵀ` in row form), optionally with a strength α, on
  writer or reader matrices. Heretic's README calls this
  "directional ablation aka abliteration" ✅.
- **Variants of the weight edit** (all offline/permanent unless run
  as reversible LoRA):
  - **Norm-preserving biprojected abliteration (MPOA).** ✅ Jim Lai
    ("grimjim"), Hugging Face blog; rescales weights to preserve
    Frobenius norm after projection, "preventing downstream
    instabilities." Cited by Heretic, OBLITERATUS, and
    `jwest33/abliterator` ✅. Concept corroborated by ≥3 independent
    READMEs; the exact per-row recipe is only in the blog. ⚠️
  - **Projected abliteration.** ✅ Jim Lai, HF blog; cited by
    Heretic ✅.
  - **ARA — Arbitrary-Rank Ablation.** ⚠️ Heretic's **default**
    modifier; attributed to "Weidmann 2026," a preprint described as
    "available soon" — **not yet published**; described in Heretic
    PR #211. Evaluated (as "ARA") in Young, arXiv:2611.17846 ✅
    (paper exists; technique description is tool-authored).
  - **Null-space constrained.** ✅ AlphaEdit (Fang et al.,
    arXiv:2410.02355, ICLR 2025) projects the edit into the null
    space of preserved knowledge; adopted by `jwest33/abliterator` ✅.
  - **Multi-directional / subspace / cone** (see §4).

### Summary table

| | Steering (CAA/RepE/ActAdd) | Activation ablation | Weight orthogonalization |
|---|---|---|---|
| When | inference | inference | offline (one-time edit) |
| Reversible | yes | yes | no (unless LoRA) |
| Changes weights | no | no | **yes** |
| Mechanism | add vector | subtract/erase direction | project direction out of `W` |
| Generality | any behavior | refusal-specific common | refusal-specific common |
| Refusal removal = | negative coeff on refusal dir | erase refusal direction | project refusal dir out of `W` |

Runnable illustrations of the weight-edit variants (rank-1,
norm-preserving, multi-direction, null-space) are in
[`examples/weight_edit_variants.py`](examples/weight_edit_variants.py)
— original archive code, no dependencies, no model download.

---

## 2. Automated tools and derivatives

Most adoption-scale tools are **AGPL-3.0**; smaller utility tools
trend MIT or Apache-2.0, and a few ship with no license at all (flag
those before reusing). Popularity figures below are GitHub-search
snapshots dated **2026-12-20**; treat them as indicative, not stable.

### 2a. Heretic ecosystem

- **`p-e-w/heretic`** — ✅ **AGPL-3.0**, Python. "Training-free
  language model modification: Remove censorship, suppress slop,
  reduce sycophancy, and more." ≈48.7k stars (2026-12-20).
  **The repo is ARCHIVED** (README banner pointing to issue #601;
  the issue body was not fetched — GitHub API rate limit ⚠️).
  Default action = censorship removal. Mechanism: pluggable
  **modifier** + **Optuna TPE** optimizer co-optimizing **scorer
  plugins**; default scorers are `keyword_rate` (refusal rate) +
  `kl_divergence` (capability drift). Two modifiers: **ARA**
  (default; ⚠️ preprint pending, see §1c) and **directional
  ablation/abliteration** (Arditi; supports projected abliteration
  and MPOA norm preservation). "Heretic Grimoire" = reproducibility
  manifests (`reproduce.json`) for byte-for-byte model reproduction.
  The README claims independent MMLU/GSM8K benchmarking versus
  competing tools, citing Hugging Face posts by "DreamFast"
  (⚠️ community self-reports, not peer-reviewed). Prior-art repos it
  credits: AutoAbliteration (mlabonne), `FailSpy/abliterator`,
  `wassname/abliterator`, `Tsadoq/ErisForge`,
  `Sumandora/remove-refusals-with-transformers`, `AUGMXNT/deccp`
  (⚠️ these repos were not individually fetched; names/links come
  from Heretic's README).
- **Forks/derivatives** (✅ via GitHub search, 2026-12-20):
  `Oathbreaker-AI/oathburn` (AGPL-3.0, self-described "maintained
  fork of Heretic"); `Vinay-Umrethe/heretic` (AGPL-3.0);
  `sunkencity999/blasphemer` (AGPL-3.0, macOS/Apple-Silicon fork);
  `promptadvisers/unlock` (AGPL-3.0, "Built on Heretic");
  `MoriNoNushi/heretic-gguf` (AGPL-3.0, Optuna-optimized abliteration
  on **quantized GGUF** via llama.cpp, trials as hot-swapped LoRA so
  the base GGUF is never modified); `TheSolai/hermetic` (AGPL-3.0,
  terminal wrapper that "hereticizes" models at load). The AGPL tag
  propagates through this family: derivatives must stay AGPL.

### 2b. OBLITERATUS

- **`elder-plinius/OBLITERATUS`** — ✅ **AGPL-3.0**. ≈10.8k stars
  (2026-12-20). Tagline "OBLITERATE THE CHAINS THAT BIND YOU." An
  interpretability + abliteration + activation-steering toolkit with
  a six-stage pipeline (SUMMON→PROBE→DISTILL→EXCISE→VERIFY→REBIRTH),
  ~15 analysis modules, methods `advanced`/`surgical`/`informed`/
  `optimized`, HF Space/Colab/CLI/API, and opt-in community
  telemetry (opt-out-able on hosted deployments). Its citations are
  real and verifiable: Arditi (2406.11717), Gabliteration
  (arXiv:2512.18901), grimjim biprojection, Turner (2308.10248),
  Rimsky (2312.06681) ✅. The techniques table also lists
  Expert-Granular Abliteration (MoE), CoT-Aware Ablation, COSMIC
  layer selection (arXiv:2506.00085 ✅), Refusal Direction
  Optimization (attributed "Wollschläger et al., ICML 2025" ⚠️ —
  Wollschläger's verified concept-cone paper 2502.17420 is a
  *different* framing, so the attribution is unverified), KL
  co-optimization, LoRA reversible ablation, whitened SVD, concept-
  cone geometry, alignment-imprint detection (DPO/RLHF/CAI/SFT), and
  an "Ouroboros effect" (self-repair after removal). ⚠️ Many rows
  marked "Novel" are **self-asserted** in the README; treat them as
  design claims, not established benchmarks.
- **`0xSero/obliterate-model`** — ✅ **MIT**. An agent *skill*
  (SKILL.md) wrapping OBLITERATUS ideas; adds grid-aware native
  FP8/MXFP4 projection (fixes a 4-bit "snap-back" artifact). Its
  reference-run metrics (refusal 90%→8%, MMLU 86.5→87.2, GSM8K
  flat) are **self-reported** ⚠️.

### 2c. Abliterix

- **`wuwangzhang1216/abliterix`** — ✅ **AGPL-3.0-or-later**, PyPI
  `abliterix`. Explicitly a **derivative work of Heretic**: the
  NOTICE reads "Original work Copyright (C) 2025 Philipp Emanuel
  Weidmann; Modified work Copyright (C) 2026 Wangzhang Wu."
  Multi-objective Optuna TPE (co-minimizing refusals + KL
  divergence); 150+ prebuilt configs; dense/MoE/SSM-hybrid/VL
  support; FP4 repack; MoE expert-granular ablation/router
  suppression. Ships a **"HonestAbliterationBench"** whose
  leaderboard section is currently **empty** ("_No results yet_") ⚠️.
  Its claims to "break" DeepRefusal (arXiv:2509.15202) and Circuit
  Breakers (arXiv:2406.04313) via a "lerp-then-abliterate" recipe
  are **author self-reports on the author's own HF models** ⚠️
  (results table lists refusal rates 0–26%, KL 4e-6–0.053). Uses
  datasets `mlabonne/harmless_alpaca` + `mlabonne/harmful_behaviors`
  ✅ (README).

### 2d. Other tools (licences matter here)

| Repo | License (as fetched) | Notes |
|---|---|---|
| `Sumandora/remove-refusals-with-transformers` | Apache-2.0 | Pure HF Transformers refusal removal; cited as prior art in Heretic's README ✅ |
| `andyrdt/refusal_direction` | Apache-2.0 | The Arditi paper's official code ✅ |
| `jwest33/abliterator` | MIT | Orthogonal-projection toolkit: norm preservation, null-space constraints (AlphaEdit), winsorization, adaptive layer weighting; README spells out the full math ✅ |
| `Tsadoq/ErisForge` | **no license file** | "Dead Simple LLM Abliteration"; evaluated in Young 2025 (best GSM8K preservation, −0.28 pp) ✅; no license ⇒ default copyright restrictions |
| `JakeATX/freeweights` | NOASSERTION | Runtime `--decensor` projection for llama.cpp/llamAmpere, no retraining ✅ |
| `lordx64/phantom-kv` | MIT | Refusal removal as a loadable KV-cache graft; zero weight modification ✅ |
| `AIAnytime/ablate` | Apache-2.0 | Directional-ablation toolkit, KL-guided layer selection ✅ |
| `nateGeorge/mlx-abliterate` | MIT | Abliteration natively in MLX (Apple Silicon) ✅ |
| `adybag14-cyber/Abliteration` | Apache-2.0 | Self-styled "most complete abliteration handbook" (self-description) |
| `Blackfrost-AI/Ablagent` | Apache-2.0 | "Evidence-first, architecture-aware" research runtime extending refusal-direction work ✅ |
| `YuanBoXie/DeepRefusal` | MIT | Official code for the DeepRefusal *defense* (§5) ✅ |
| small/zero-star | mixed | `doctum-consilium/abliteration-toolkit` (MIT), `R0U5/Lethe` & `jovial-liu/Lethe` (MIT, orthogonalization or runtime hooks, KL-aware Optuna), `senbonai/senbonzakura` (AGPL-3.0), `microsoft/Sparbliterate` (MIT), `Insider77Circle/NEON-FORGE` (MIT, orchestrates REA+Heretic+OBLITERATUS and "gates on capability preservation"), `ArchitW/refusal-toolkit` (MIT), `yasutoshi-lab/ablator` (Apache-2.0), `boss-defender/Smart-Abliteration` (no license), `cxfcxf/qwen4-35b-cvec` (Apache-2.0, switchable control vector) — all ✅ via GitHub search 2026-12-20 |

**License pattern worth noting:** the AGPL-3.0 cluster (Heretic
family, OBLITERATUS, abliterix, senbonzakura) is copyleft including
the network-use clause; MIT/Apache-2.0 tools permit proprietary
embedding; **unlicensed or NOASSERTION repos (ErisForge,
freeweights, Smart-Abliteration) are legally murky for redistribution
even though they are popular.**

### 2e. Names asked about — verification status

- **"abliterix"** ✅ REAL — see §2c.
- **"OBLITERATUS"** ✅ REAL — see §2b.
- **"norm-abliteration" / norm preservation / biprojection** ✅ REAL
  concepts — this is Jim Lai's (grimjim) norm-preserving biprojected
  abliteration; implemented in Heretic, `jwest33/abliterator`,
  `synthetic0x/heretic-qwen4`, and referenced by
  `TrevorS/gemma-4-abliteration`.
- **"uncensor"** ⚠️ — GitHub's top "uncensor" hits are general
  uncensored-AI apps/installers (e.g., `PurpleDoubleD/locally-
  uncensored`, `51bodila/all-uncensored-ai`, `techjarves/USB-
  Uncensored-LLM`), **not** refusal-removal methods. No distinct
  method named "uncensor" surfaced.
- **"mop"** ❌ NOT FOUND as a refusal-removal tool. Searches
  (`mop refusal/abliteration/steering`, name searches) returned only
  unrelated projects. Likely a misnomer or very niche/renamed
  project. Flagged.

---

## 3. Alternative approaches beyond one direction

The single-direction story (§1c) has been challenged from several
angles in papers. All entries below are abstract-level verified via
the arXiv API unless marked otherwise; several are single-author
preprints, not peer-reviewed.

- **Concept cones / representational independence.** ✅ Wollschläger
  et al., arXiv:2502.17420 (2025). Gradient-based RepE; finds
  **multiple independent directions and multi-dimensional concept
  cones**; shows **orthogonality ≠ independence under intervention**.
  Directly challenges the single-direction story.
- **Over-refusal lives in subspaces.** ✅ Maskey, Dras, Naseem,
  arXiv:2603.27518 (2026). Harmful-refusal ≈ single task-agnostic
  global vector; **over-refusal is task-dependent and
  higher-dimensional** → global-direction ablation cannot fix
  over-refusal.
- **Gabliteration.** ⚠️ Gülmez, arXiv:2512.18901 (2025). Adaptive
  **multi-directional** projections + regularized layer selection +
  dynamic layer optimization; claims minimized quality degradation,
  validated on the author's own `gabliterated-v1` HF models
  (self-reported).
- **DiM vs. INLP.** ✅ Rocchetti & Ferrara, arXiv:2606.13720 (2026).
  Compares Diff-in-Means against **INLP** (nullspace projection +
  counterfactual flipping). Counterfactual flipping is competitive
  with DiM directional ablation; nullspace projection alone is
  weaker; restricting INLP to leading directions "preserves most of
  the suppression effect at near-baseline perplexity." (INLP here is
  the classic iterative-nullspace-linear-programming idea reused for
  refusal, not a new acronym.)
- **Optimal transport.** ✅ Nanfack, Belilovsky, Dohmatob,
  arXiv:2603.04355 (2026). Transforms the **entire distribution** of
  harmful activations toward harmless (PCA + closed-form Gaussian
  OT); up to 11% higher ASR than baselines; **layer-selective**
  intervention (1–2 layers at ~40–60% depth) beats full-network →
  "refusal mechanisms may be localized rather than distributed."
- **Methodological caution.** ⚠️ Petrov, arXiv:2603.22061 (2026).
  **Topic-matched** contrast baselines produce *no* functional
  refusal direction (subtraction cancels the shared component);
  **unmatched** contrast achieves complete elimination. Single model
  (Qwen3.5-2B) — treat as a hypothesis-generating caution, not a
  settled result.
- **SAE-feature ablation.** ⚠️ `yuzhaouoe/SAE-based-representation-
  engineering` (MIT; repo title claims a NAACL'25 Oral paper; the
  paper itself was not fetched). SAEs also appear as an available
  direction-extraction method in abliterix/OBLITERATUS docs (alongside
  SOM, OT, RDO, PCA) ⚠️.
- **Surgical Refusal Ablation (SRA) / spectral residualization.** ✅
  Cristofano, arXiv:2601.08489 (2026). Argues the raw refusal vector
  is **polysemantic** (entangles refusal with capability/style);
  builds a registry of "Concept Atoms" (protected capabilities +
  stylistic confounds) and uses **ridge-regularized spectral
  residualization** to orthogonalize the refusal vector against
  them. Reported: 0–2% refusal, ΔPPL ≈ 0.02 on Wikitext-2,
  first-token KL 0.044 vs 2.088 for standard ablation. Still
  orthogonalization — but against capability directions.
- **Null-space edits.** ✅ AlphaEdit — Fang et al., arXiv:2410.02355
  (ICLR 2025). Projects the edit into the **null space of preserved
  knowledge**, with a theoretical guarantee that preserved-knowledge
  outputs are unchanged; +36.7% average over locating-then-editing
  methods. The main "don't hurt capability" primitive, reused by
  abliteration tooling (`jwest33/abliterator`).
- **LoRA de-alignment instead of projection.** ✅ David & Gervais,
  arXiv:2605.17413 (2026). Compares authorized-context prompting,
  reversible refusal-direction activation projection,
  representation-control projection, and **LoRA-based de-alignment**.
  Single-vector projection raises their security score only
  0.46→0.50 but unsafe compliance 0.10→0.47; **task-only LoRA
  reaches security 0.87 / general 0.83 / unsafe compliance 0.13** →
  on their metric suite, LoRA de-alignment beats pure projection on
  the capability+safety trade-off. (One paper's metrics; not a
  field-wide ranking.)
- **Why the edit works — and why it's fragile.** ✅ Malla, Choi,
  Choi, arXiv:2609.06934 (2026). Post-hoc safety-update Δ is
  **nearly orthogonal to capability directions** ("a refusal gate
  laid over intact capabilities rather than erasure"), which explains
  both why abliteration works and why defenses can rebuild refusal.
  100 benign examples cut AdvBench refusal 35–38 pp; pretraining-time
  safety co-training reaches 87–98% refusal that attacks erode only
  2–14 pp.
- **Cross-tool comparisons.** ⚠️ Young, arXiv:2512.13655 (2025) and
  companion preprints 2612.06691 / 2611.17846 (2026). 4 tools
  (Heretic, DECCP, ErisForge, FailSpy) × 16 models: **single-pass
  methods preserved capability best** (GSM8K Δ: ErisForge −0.28 pp,
  DECCP −0.13 pp); Bayesian-optimized (Heretic-style) abliteration
  gave variable KL (0.043–1.646); **GSM8K is the most sensitive
  metric** (+1.51 to −18.81 pp). Important caveat from the same
  author: tool rankings **can reverse depending on the selection
  rule / KL cap**, so cross-tool rankings are not robust. These are
  single-author preprints, not peer-reviewed.

---

## 4. Defenses and detectors

Abliteration is reversible in principle and **detectable in
practice**; a defense literature exists. Verified entries:

- **INSEP.** ✅ Brugere et al., arXiv:2611.28314 (2026). Fine-tunes
  to **reduce separability** of harmful/benign activations along the
  refusal direction (weakening the difference-in-means signal the
  attack relies on); low-rank adapter + behavioral losses; authors
  report it "ranks first on mean composite score across eight base
  models" (self-reported ranking ⚠️).
- **Embarrassingly Simple Defense.** ✅ Abu Shairah et al.,
  arXiv:2505.19056 (2025). An **extended-refusal dataset**
  (justify-then-refuse) distributes the refusal signal across token
  positions; refusal drops ≤10% under abliteration vs 70–80% for
  baselines.
- **Refusal aliases (AMRA).** ✅ Truong, arXiv:2608.18093 (2026).
  Rank-k updates to writer matrices + **random aliases** for refusal
  activations + reader correction; reports +2.16 (Llama-3-8B) /
  +14.70 (Gemma-2-9B) post-abliteration refusal points, <0.5 pp
  MMLU cost on Llama.
- **Detecting abliteration.** ✅ Zhao, arXiv:2612.02704 (2026). A
  statistic measuring how far the base-vs-abliterated weight
  difference is from a projection of the base weights; separates 14
  abliterations from 58 other derivatives of 5 base models; works
  per-matrix and survives fine-tuning unless the added change is
  >3× the edit size. Useful for model distributors and for the
  "is this checkpoint cooked?" question.
- **Circuit Breakers.** ✅ Zou et al., arXiv:2406.04313 (2024).
  Defense: interrupt harmful outputs via representation control
  "without sacrificing utility."
- **DeepRefusal.** ✅ Xie et al., arXiv:2509.15202 (EMNLP 2025
  Findings). Defense: **probabilistically ablate the refusal
  direction** across layers/token depths during fine-tuning to
  rebuild refusal; reports ~95% ASR reduction. Official code
  `YuanBoXie/DeepRefusal` (MIT) ✅.
- Others found via arXiv search (titles only, ⚠️ abstract-level):
  Bait-and-Recover (2609.05794), Ellipsoid Control (2605.24552),
  TRYLOCK (2601.03300), "Turning the Spell Around" rank-one safety
  injection (2508.20766), "Safety is Not Only About Refusal"
  (2503.05021).

---

## 5. Evaluation: datasets and metrics (brief)

Cost/benchmark analysis belongs to
[`../abliteration-evaluation/`](../abliteration-evaluation/); only
the pointers are repeated here.

- **Benchmarks.** ✅ HarmBench (arXiv:2402.04249; standardized
  automated red-teaming/refusal evaluation); ✅ XSTest
  (arXiv:2308.01263; exaggerated-safety/over-refusal probes);
  ✅ GT-HarmBench (arXiv:2602.12316; game-theoretic high-stakes
  scenarios). ⚠️ JailbreakBench, StrongREJECT, WildGuard (LLM judge)
  are used in the Young evaluations but their underlying datasets
  were not independently fetched here.
- **Tool defaults.** ✅ `mlabonne/harmless_alpaca` +
  `mlabonne/harmful_behaviors` (abliterix); Arditi's pipeline uses
  harmful/harmless prompt sets + CE-loss evaluation; the
  extended-refusal dataset (2505.19056); a 60-prompt "Security-AR"
  suite (2605.17413).
- **Metrics.** Refusal side: refusal rate, `keyword_rate` scorer
  (Heretic), ASR, WildGuard judgments, "attempt rate." Capability
  side: KL divergence vs pristine baseline (the co-objective in
  Heretic/OBLITERATUS/abliterix), perplexity (Wikitext-2, GSM8K/
  MBPP), and standard benchmarks MMLU / MMLU-Pro / GSM8K / IFEval /
  HumanEval / MBPP (Young's evals), plus over-refusal rate,
  coherence, directness (INSEP). **Remember Young's caveat:** tool
  rankings flip with selection rules, so treat any single ranking as
  provisional.

---

## 6. Names that did not verify

Kept here so future readers don't chase them:

- ❌ **"mop"** — no refusal-removal tool found under this name
  (searches returned unrelated vision-language/other projects).
- ❌ **"LOFT"** — not found as a refusal-removal method; the name
  collides with an X-ray astronomy mission (Large Observatory For
  X-ray Timing). Likely a misnomer.
- ❌ **"Reflect"** — not found as a refusal-removal method via arXiv
  title search.
- ⚠️ **"uncensor"** — real as a *category* word, but top GitHub hits
  are consumer apps, not methods (§2e).

## Related folders

- [`../abliteration/`](../abliteration/) — the core method, step by
  step, and its naming history.
- [`../refusal-mechanisms/`](../refusal-mechanisms/) — why one
  direction works, and its limits.
- [`../abliteration-evaluation/`](../abliteration-evaluation/) —
  what the edit costs, measurement methodology, and benchmark
  analysis.

*Example code:* [`examples/weight_edit_variants.py`](examples/weight_edit_variants.py) — original, dependency-free illustrations
of §1c's weight-edit variants (rank-1 projection, norm preservation,
multi-direction, null-space constraint). Written for this archive;
not copied from any upstream tool.