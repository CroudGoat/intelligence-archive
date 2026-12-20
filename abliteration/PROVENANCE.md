# Provenance — `abliteration/` (topic overview)

Original synthesis for the Intelligence Archive, verified against
primary, openly available sources on **2026-12-20**. No upstream source
code, datasets, weights, checkpoints, or model artifacts are vendored;
this folder contributes original prose plus one original example script.
Version pins and license notes below are stated only where verified;
uncertain items are flagged in the notes section rather than asserted.

## Sources

| What this folder relies on | Primary source | Pins / license |
|---|---|---|
| Core method and claims: one-dimensional refusal subspace; 13 chat models 1.8B–72B (Table 1); contrast sets §2.2 (AdvBench, MaliciousInstruct, TDC2023, HarmBench; Alpaca; 128/32 splits); difference-in-means Eq. 2; candidate selection (App. C); activation addition Eq. 3; directional ablation Eq. 4; weight orthogonalization Eq. 5 (embedding, positional embedding, attention-out, MLP-out, output biases); Appendix E equivalence; top-8 DFA attention heads and suffix hijacking (§5.2, Fig. 6); HarmBench ASR (Table 2); capability results and TruthfulQA drop (Table 3); Limitations §7; Appendix J (direction present in base models); ethics note (<$5 for 70B) | Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee, Nanda, "Refusal in Language Models Is Mediated by a Single Direction" | arXiv:2406.11717 — v1 2024-06-17, v2 2024-07-15, v3 2024-10-30. <https://arxiv.org/abs/2406.11717>. arXiv non-exclusive distribution license (per the abstract page); full text of v1 and v3 fetched and read |
| Reference implementation: extraction pipeline, `get_orthogonalized_matrix`, per-family `orthogonalize_*_weights`; "As featured in" acknowledgment of FailSpy and link to the mlabonne post | github.com/andyrdt/refusal_direction | Created 2024-06-12 (GitHub API); last push 2025-06-13 (API); `main` at commit `9d852fae1a9121c78b29142de733cb1340770cc3` (recorded via GitHub API during the 2026-12-20 mechanisms research session). **Apache-2.0** (LICENSE file verified) |
| Naming/tool lineage: single-file TransformerLens library; unit-normalized directions; layer-0 exclusion; hooks vs. weight edits; layer ranges and black/whitelists; no LoRA; `induce_refusal_dir` marked incomplete | github.com/FailSpy/abliterator | Created 2024-05-21, last push 2024-06-11 (GitHub API). **MIT** ("Copyright (c) 2024 FailSpy"; LICENSE file verified) |
| Earliest "-abliterated" model names (2024-05-06, 2024-05-07); card text crediting the preview post and warning refusal removal "is not in any way guaranteed" | Hugging Face: `failspy/kappa-3-phi-abliterated`; `failspy/llama-3-70B-Instruct-abliterated` | Upload dates via HF author listing (2026-12-20); card text fetched. Per-model card licenses not individually verified |
| Noun "abliteration" in print, crediting Arditi et al. and FailSpy | Maxime Labonne, "Uncensor any LLM with abliteration" (HF community blog) | 2024-06-13. <https://huggingface.co/blog/mlabonne/abliteration> |
| Method's first public description (April 2024) | Arditi et al. blog post, "Refusal in LLMs is mediated by a single direction" | LessWrong post id `jGuXSZgv6qfdhMCuJ`: <https://www.lesswrong.com/posts/jGuXSZgv6qfdhMCuJ/refusal-in-llms-is-mediated-by-a-single-direction> (same id on Alignment Forum, which the FailSpy model card links). Exact publication date not pinned; the repo README states April 2024 and the page shows late-April 2024 dates |
| `examples/orthogonalize_demo.py` | Original archive code written for this folder | Synthetic tensors only; standard-library Python; no upstream code copied; illustrates Eqs. 2/4/5 and the Appendix E equivalence assumption. Contributed under MITNC-1.0 |

## Verification notes / flagged items

- **The paper never uses the word "abliteration"** and never mentions
  FailSpy — both verified absent in the fetched v1 and v3 full text.
  This folder states that explicitly rather than implying the paper
  coined or endorsed the term.
- **Paper vs. released code mismatch:** paper §4.1 lists positional-
  embedding matrices and output biases in the orthogonalization set;
  `andyrdt/refusal_direction` orthogonalizes only embeddings,
  attention-out, and MLP-down projections. Unreconciled; flagged, not
  silently resolved.
- **Etymology** "abliteration = ablation + obliteration" is an inference,
  not documented in any fetched source. **No explicit coinage statement
  found**; FailSpy's X/Twitter posts were not fetched (JS-rendered), so a
  coinage statement may exist there.
- **"Earliest '-abliterated' model"** claims hold only within the first
  1,000 results of Hugging Face's search API sorted by creation date;
  older non-matching models could exist.
- **Paper license:** the arXiv abstract page shows the standard arXiv
  non-exclusive distribution license. No separate reuse license was
  found; arXiv open access is not treated as a reuse license.
- **Version pins:** v1/v2/v3 dates come from the arXiv abstract page;
  abstract and Eq. 5 confirmed identical between v1 and v3, but a full
  textual diff was not performed. Appendix J's body was read in the
  full-PDF session; one earlier session verified it at title level only.
- **Repository snapshots** were taken 2026-12-20 via codeload zips of
  `main`; the commit pin above was captured via the GitHub API in a
  later session the same day. Star/fork counts vary by fetch and are not
  load-bearing here.
- **Misattributions to avoid** (checked against the mechanisms review):
  "induction heads" mediating refusal (absent from the paper; no
  supporting arXiv hits found); "the refusal direction is orthogonal to
  other steering directions" (not tested by Arditi et al.); "alignment
  layers" as an established refusal concept (no dedicated literature
  surfaced); embedding-space geometry as an Arditi result (the paper
  works in residual-stream space; embedding-space parallelism is a
  follow-up result, e.g. arXiv:2505.17306).
- **Scope of this overview:** it rests on the 2024 primary source plus
  verified repository/HF metadata. The 2025–2026 follow-up literature
  (multi-direction geometry, capability-cost studies, tool comparisons)
  is cited at abstract level in the sibling folders and is marked there
  as preprint/abstract-only; nothing from that wave is asserted here.
- **No consciousness/anthropomorphic claims:** the paper claims a
  mechanistic direction and behavioral effects only. This folder does
  not attribute consciousness, "true uncensoring," or similar framing to
  the paper or its authors.

## Upstream license notes

- `andyrdt/refusal_direction`: **Apache-2.0** (LICENSE verified).
- `FailSpy/abliterator`: **MIT**, "Copyright (c) 2024 FailSpy"
  (LICENSE verified).
- Arditi et al. paper: arXiv non-exclusive distribution license per the
  abstract page; no standard open-content reuse license identified.
- Hugging Face blog post and model cards: community content under their
  own terms; per-model card licenses not individually verified.
- All upstream materials are **linked, not vendored**, and remain under
  their original licenses; nothing here is relicensed by MITNC-1.0.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.