# Provenance — `refusal-mechanisms`

Original synthesis for the Intelligence Archive, prepared **2026-12-20**
from the primary-source research pass (working notes, fetched pages, and
`REPORT.md` from that pass). No upstream source code, datasets, weights,
checkpoints, or model artifacts are vendored. The only code in this
folder is `examples/direction_diagnostics.py`, which is **original
archive code** written for this topic folder (see below).

## Sources and verification depth

Verification depths: **[V] full text** (fetched PDF / official repo
metadata), **[A] abstract** (arXiv abstract page fetched; numbers are
author-reported), **[S] search-level** (arXiv search-results metadata
only).

| Claim area | Source | Link / pin | Depth |
|---|---|---|---|
| Causal sufficiency + necessity; difference-in-means extraction; dual-criterion selection; weight-orthogonalization ≡ ablation equivalence (Eq. 5, App. E); 13-model universality (Table 1); DFA "refusal heads" + adversarial-suffix attention hijacking (§5); base-model presence (App. J); HarmBench ASR + system-prompt sensitivity; TruthfulQA drop; <\$5 compute; self-reported limitations (§7) | Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*, arXiv:2406.11717 (v1 Jun 2024; v3 Oct 2024 — version record carried from the sibling `abliteration` provenance pass) | <https://arxiv.org/abs/2406.11717> ; PDF <https://arxiv.org/pdf/2406.11717> | **[V]** full PDF read |
| Official code repo; README matches paper; Apache-2.0 license label; latest commit on `main` at fetch time | github.com/andyrdt/refusal_direction | commit `9d852fae1a9121c78b29142de733cb1340770cc3` ("Merge pull request #7"); commits feed last updated 2024-10-01T13:39:31Z; <https://github.com/andyrdt/refusal_direction> | **[V]** repo metadata |
| Multi-direction / concept cones; representational independence (orthogonality ≠ independence) | Wollschläger et al., *The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence*, arXiv:2502.17420 | <https://arxiv.org/abs/2502.17420> | **[A]** abstract |
| Geometrically distinct directions per category; shared one-dimensional control knob; SAE core vs style/domain latents | Joad et al., *There Is More to Refusal in Large Language Models than a Single Direction*, arXiv:2602.02132 (EMNLP 2026 main track per arXiv comments metadata) | <https://arxiv.org/abs/2602.02132> | **[A]** abstract |
| Cross-lingual universality across 14 safety-aligned languages; PolyRefuse; embedding-space parallelism | Wang et al., *Refusal Direction is Universal Across Safety-Aligned Languages*, arXiv:2505.17306 | <https://arxiv.org/abs/2505.17306> | **[A]** abstract |
| SAE latents causally mediate refusal; OOD probe generalization; code open-sourced (URL unresolved) | Yeo et al., *Understanding Refusal in Language Models with Sparse Autoencoders*, arXiv:2505.23556 | <https://arxiv.org/abs/2505.23556> | **[A]** abstract |
| SAE refusal steering improves jailbreak robustness but degrades general capability, even on safe inputs | O'Brien et al., *Steering Language Model Refusal with Sparse Autoencoders*, arXiv:2411.11296 | <https://arxiv.org/abs/2411.11296> | **[A]** abstract |
| Steering dimensionality; safety-alignment refusal 1-D steerable; general-context refusal resists 5-D | Wang et al., *On the Steering Dimensionality of Refusal in Language Models*, arXiv:2610.04245 (InterpScience Workshop at NeurIPS 2026 per arXiv comments metadata) | <https://arxiv.org/abs/2610.04245> | **[A]** abstract |
| SAE latent search for jailbreak-critical feature sets; redundant dormant features | Prakash et al., *Beyond I'm Sorry, I Can't: Dissecting Large Language Model Refusal*, arXiv:2509.09708 | <https://arxiv.org/abs/2509.09708> | **[A]** abstract |
| Representation–behavior dissociation in looped LMs; frozen direction drift; Ouro-1.4B effective-refusal collapse | Wang et al., *Refusal Beyond Training Depth*, arXiv:2612.18672 | <https://arxiv.org/abs/2612.18672> | **[A]** abstract |
| Refusal register; B1/B2 non-parallel directions (cos 0.252); asymmetric register injection in Gemma-2-9B-IT; code referenced, URL unresolved | Khindkar & Povarova, *Refusal Register is Causally Steerable*, arXiv:2611.20405 | <https://arxiv.org/abs/2611.20405> | **[A]** abstract |
| Topic-matched contrast baselines fail; unmatched contrast achieves complete refusal elimination on Qwen 3.5 2B | Petrov, *On the Failure of Topic-Matched Contrast Baselines in Multi-Directional Refusal Abliteration*, arXiv:2603.22061 | <https://arxiv.org/abs/2603.22061> | **[A]** abstract |
| Frontier-scale MoE limits: joint multi-writer necessity (0.776; 74% joint-only; 0.066 module-name); random orthogonal direction ineffective; category-concentrated residue at ranks 1–12 | Shi, Chen, Shen, *How Fragile Is Safety Alignment at Frontier Scale? A Single-Direction Attack on a 320B MoE*, arXiv:2609.09793 | <https://arxiv.org/abs/2609.09793> | **[A]** abstract |
| Hypothesized universal low-dimensional refusal circuit; donor→target transfer across 8 model pairs (single-author preprint) | Cristofano, *Universal Refusal Circuits Across LLMs*, arXiv:2601.16034 | <https://arxiv.org/abs/2601.16034> | **[A]** abstract |
| Repetitive refusal starts concentrate gradients (low-dimensional brittleness); diverse refusal starts raise stable rank | Labunets, *Refusal geometry reflects refusal training*, arXiv:2608.25390 | <https://arxiv.org/abs/2608.25390> | **[A]** abstract |
| Low-resource-language limits (Yoruba "strongly misaligned") | *Is Refusal Direction Universal across Low-Resourced Languages?*, arXiv:2610.28897 | <https://arxiv.org/abs/2610.28897> | **[S]** search metadata |
| Multilingual blending disrupts harmful-intent recognition | *Revisiting the Universal Refusal Direction under Multilingual Blending*, arXiv:2612.02865 | <https://arxiv.org/abs/2612.02865> | **[S]** search metadata |
| Multi-directional refusal suppression ("SOM Directions are Better than One") | arXiv:2511.08379 | <https://arxiv.org/abs/2511.08379> | **[S]** search metadata |
| Harmfulness and refusal directions coupled/separable (HARC) | arXiv:2607.00572 | <https://arxiv.org/abs/2607.00572> | **[S]** search metadata |
| Cross-lingual follow-up (no title recorded in research notes) | arXiv:2611.35741 | <https://arxiv.org/abs/2611.35741> | **[S]** search metadata |
| "The Illusion of Cross-Lingual Safety in Low-Resource Languages" | arXiv:2608.11146 | <https://arxiv.org/abs/2608.11146> | **[S]** search metadata |
| "Why Do Safety Guardrails Degrade Across Languages?" | arXiv:2605.17173 | <https://arxiv.org/abs/2605.17173> | **[S]** search metadata |
| "SAE Interventions are Unreliable" (suppressed behavior recovers) | arXiv:2606.18322 | <https://arxiv.org/abs/2606.18322> | **[S]** search metadata |
| "When Are Sparse Feature Interventions Actually Localized?" (matched evaluation) | arXiv:2607.10226 | <https://arxiv.org/abs/2607.10226> | **[S]** search metadata |

Version note for the [A] and [S] rows: the fetched arXiv abstract pages
and search-result pages did not record version suffixes; the links above
resolve to the latest version at fetch time (2026-12-20). Where a
version matters, re-pin before relying on a number.

## Code example provenance

`examples/direction_diagnostics.py` is **original archive code** written
for this folder. It copies no upstream implementation: the difference-in-
means, ablation, addition, orthogonal-control, and contrast-baseline
checks are re-expressed from scratch in pure Python on synthetic,
runtime-generated data (fixed seed). It is a teaching illustration, not a
reimplementation of Arditi et al. or any follow-up. Licensed under the
archive's MITNC-1.0; no model, weights, or dataset artifacts are involved.

## Verification notes / flagged items

- **GitHub API rate limit** was hit during the research pass; the commit
  hash for `andyrdt/refusal_direction` was obtained from the repository's
  commits Atom feed instead of the REST API.
- **Repo license**: the Apache-2.0 label was observed on the fetched
  repository HTML page and is consistent with the sibling `abliteration`
  provenance record; the LICENSE file itself was not separately fetched.
- **Venue status** (EMNLP 2026 main track for arXiv:2602.02132;
  InterpScience Workshop at NeurIPS 2026 for arXiv:2610.04245) comes
  from arXiv comments-field metadata — author-reported, not independently
  confirmed.
- **No 2025–2026 follow-up was full-text verified.** All such claims are
  abstract-level (author-reported numbers) or search-level. Not all 2026
  findings are established.
- ⚠ **Induction heads**: absent from Arditi (grep-verified); arXiv search
  `"induction head" AND "refusal"` returned 0 results at research time.
  Not asserted anywhere in this folder.
- ⚠ **Cross-concept orthogonality**: not a claim in Arditi; attributed
  here only to Wollschläger (orthogonality ≠ independence) and Shi
  (random orthogonal direction ineffective).
- ⚠ **"Alignment layers"**: arXiv search `"alignment layers" AND
  "refusal"` returned 1 result; treated as interpretive framing, not a
  cited primary claim.
- ⚠ **Embedding-space geometry**: attributed to Wang et al.
  (arXiv:2505.17306), not Arditi (residual-stream space).
- **Unresolved code URLs**: Yeo et al. (arXiv:2505.23556) and Khindkar &
  Povarova (arXiv:2611.20405) both reference code via "this https URL"
  in their abstracts; the URLs were not resolved in this pass.
- **Semantic meaning of the refusal direction** remains unresolved
  (Arditi §7); the folder reports it as open, not settled.

## Upstream license limitations

- Linked papers and repositories remain under their original licenses
  and are **not relicensed** by MITNC-1.0. ArXiv open access is not
  treated as a reuse license.
- `andyrdt/refusal_direction` is Apache-2.0 (label on the fetched repo
  page); it is linked, not vendored. `FailSpy/abliterator` (MIT) is
  covered in the sibling `abliteration` folder, not this one.
- No code, data, weights, checkpoints, or model artifacts from upstream
  are vendored. The single code file in this folder is original archive
  code (see above).

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.