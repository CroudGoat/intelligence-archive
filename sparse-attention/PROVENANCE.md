# Provenance and verification

Verification timestamp: **2026-12-21T00:46:25Z**. Local validation results are recorded in the final section.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** this new original sparse-attention research contribution is authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and an original standard-library example/test. No upstream source code, substantial text, figures, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, model assets, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
- The archive license is **MIT + NO CLAUDE License (MITNC-1.0)**. Its terms and exclusions remain applicable; this contribution does not alter them or any third-party rights.

## Archive and overlap scope

- The read-only archive checkout was confirmed at `origin/main` commit `124b653a2f84495d8a0f58dc4a9707856666239f`. It was not modified, and no commit, push, PR, or other git mutation was performed.
- The existing `yoco/` topic was inspected for overlap. It contains a brief HySparse2 table entry; this topic provides the broader sparse-family mechanism and evaluation detail without copying that prose.
- All new content is confined to the sparse-attention topic directory. External material was inspected in memory; no upstream artifacts were downloaded into the topic.

## Primary paper versions and licenses

Each abstract page was fetched and its version and license link inspected. Eleven versioned HTML papers were inspected directly. *Periodic Weak Spots* had no versioned HTML at verification, so its versioned PDF was read with an in-memory PDF parser.

| ID | Exact paper version | Verified paper license | Inspection note |
| --- | --- | --- | --- |
| S1 | [2502.11089v2](https://arxiv.org/abs/2502.11089v2) | [arXiv non-exclusive distribution 1.0](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) | Versioned HTML inspected. |
| S2 | [2512.02556v1](https://arxiv.org/abs/2512.02556v1) | [arXiv non-exclusive distribution 1.0](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) | Versioned HTML inspected. |
| S3 | [2606.19348v1](https://arxiv.org/abs/2606.19348v1) | [arXiv non-exclusive distribution 1.0](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) | Versioned HTML inspected. |
| S4 | [2609.19969v1](https://arxiv.org/abs/2609.19969v1) | [arXiv non-exclusive distribution 1.0](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) | Versioned HTML inspected. |
| S5 | [2606.13392v2](https://arxiv.org/abs/2606.13392v2) | [arXiv non-exclusive distribution 1.0](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) | Versioned HTML inspected. |
| S6 | [2612.07395v1](https://arxiv.org/abs/2612.07395v1) | [arXiv non-exclusive distribution 1.0](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) | Versioned HTML inspected. |
| S7 | [2602.03560v1](https://arxiv.org/abs/2602.03560v1) | [arXiv non-exclusive distribution 1.0](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) | Versioned HTML inspected. |
| S8 | [2609.26368v1](https://arxiv.org/abs/2609.26368v1) | [arXiv non-exclusive distribution 1.0](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) | Versioned HTML inspected. |
| S9 | [2603.28458v5](https://arxiv.org/abs/2603.28458v5) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Versioned HTML v5 inspected. |
| S10 | [2609.36322v1](https://arxiv.org/abs/2609.36322v1) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Versioned PDF inspected because HTML was unavailable. |
| S11 | [2611.39147v1](https://arxiv.org/abs/2611.39147v1) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Versioned HTML inspected. |
| S12 | [2407.02490v2](https://arxiv.org/abs/2407.02490v2) | [arXiv non-exclusive distribution 1.0](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) | Versioned HTML inspected. |

The two common paper-license texts were inspected directly:

- The arXiv non-exclusive page records the submitter's grant of a perpetual, non-exclusive license **to arXiv.org to distribute the article**. It is not a general open-reuse license.
- The Creative Commons legal code is **Attribution 4.0 International (CC BY 4.0)**. CC BY applies to the paper, not automatically to linked code, weights, datasets, or other assets.

## Repository and model-asset pins

### GitHub repositories

| Repository and exact commit | What was inspected | License verification |
| --- | --- | --- |
| [MiniMax-AI/MSA](https://github.com/MiniMax-AI/MSA/tree/3418b9cf6811c501b75efb6a399c42713d65a8f8), `3418b9cf6811c501b75efb6a399c42713d65a8f8` (main, 2026-12-07) | README, MSA SM100 implementation description, root license, and NOTICE | [Root LICENSE](https://raw.githubusercontent.com/MiniMax-AI/MSA/3418b9cf6811c501b75efb6a399c42713d65a8f8/LICENSE): MIT. [NOTICE](https://raw.githubusercontent.com/MiniMax-AI/MSA/3418b9cf6811c501b75efb6a399c42713d65a8f8/NOTICE): bundled CUTLASS BSD-3-Clause and FlashInfer/TensorRT-LLM/NAVER Apache-2.0 notices remain distinct. |
| [MiniMax-AI/MSA `nv_dev`](https://github.com/MiniMax-AI/MSA/tree/0fb4f84eba9a36a244f8952d6d89dbc33085c121), `0fb4f84eba9a36a244f8952d6d89dbc33085c121` | Branch README and MSA2 paper path | [Root LICENSE](https://raw.githubusercontent.com/MiniMax-AI/MSA/0fb4f84eba9a36a244f8952d6d89dbc33085c121/LICENSE): MIT. The README has no MSA2 reference and the expected MSA2 PDF path returns 404, so this is an unresolved implementation lead, not a verified MSA2 release. |
| [MiniMax-AI/MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4/tree/d9eb072eccf724f68ad96c53d0a57cd887d4843c), `d9eb072eccf724f68ad96c53d0a57cd887d4843c` | README only | The README says weights will be released later. Root `LICENSE` and `LICENSE.md` both returned 404; no M4 code or weights license is claimed. |
| [microsoft/MInference](https://github.com/microsoft/MInference/tree/eaa226e211caf3ae2d523e5abc3805b354b2770f), `eaa226e211caf3ae2d523e5abc3805b354b2770f` (main, 2026-11-18) | README and root license | [Root LICENSE](https://raw.githubusercontent.com/microsoft/MInference/eaa226e211caf3ae2d523e5abc3805b354b2770f/LICENSE): MIT, Microsoft Corporation. |
| [tile-ai/tilelang](https://github.com/tile-ai/tilelang/tree/fcbec6accad82c514718d30ff7382c652704e980/examples/dsa_hisa), `fcbec6accad82c514718d30ff7382c652704e980` (main, 2026-12-20) | `examples/dsa_hisa/README.md` and root license | [Root LICENSE](https://raw.githubusercontent.com/tile-ai/tilelang/fcbec6accad82c514718d30ff7382c652704e980/LICENSE): MIT with additional collaboration terms for 2024-12-01 through 2025-03-14. |
| [MuLabPKU/TransArch](https://github.com/MuLabPKU/TransArch/tree/815ea014f6001ad05f04c4715b0d5e4e7134e9e1/OpenPWS), `815ea014f6001ad05f04c4715b0d5e4e7134e9e1` | HISA paper README, OpenPWS README, and OpenPWS license | [OpenPWS/LICENSE](https://raw.githubusercontent.com/MuLabPKU/TransArch/815ea014f6001ad05f04c4715b0d5e4e7134e9e1/OpenPWS/LICENSE): MIT. The repository-root `LICENSE` returned 404; the MIT file applies to the OpenPWS subdirectory, not automatically to every project in TransArch. |
| [UltimateJupiter/Periodic-Weak-Spots](https://github.com/UltimateJupiter/Periodic-Weak-Spots/tree/09c109910ba29b834f54441d96b442ab9e1634ae), `09c109910ba29b834f54441d96b442ab9e1634ae` | README and root license | [Root LICENSE](https://raw.githubusercontent.com/UltimateJupiter/Periodic-Weak-Spots/09c109910ba29b834f54441d96b442ab9e1634ae/LICENSE): MIT. The README describes a minimal public release that omits checkpoints, a training recipe, pretraining data, generated prompts, and other materials. |

### Hugging Face model repositories

Only API metadata and small text license/README files were inspected. No weight shards were downloaded.

| Model repository and exact revision | Files/metadata inspected | Asset license verification |
| --- | --- | --- |
| [MiniMaxAI/MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3/tree/8f11016), revision `8f11016727d9e05be3ca12d45ce8ad88ccb2bafe` (the tree URL uses the verified abbreviated revision) | 59 safetensors shard names, configuration names, and no inference directory | [LICENSE](https://huggingface.co/MiniMaxAI/MiniMax-M3/resolve/8f11016727d9e05be3ca12d45ce8ad88ccb2bafe/LICENSE): MiniMax Community License, non-commercial by default with commercial-use conditions and prohibited uses. This is not MIT. |
| [deepseek-ai/DeepSeek-V3.2-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/tree/194c67e12b1b0d6df0ef373ddcf215bc84027409), revision `194c67e12b1b0d6df0ef373ddcf215bc84027409` | Inference Python files, 163 safetensors shard names, and configuration names | [LICENSE](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/resolve/194c67e12b1b0d6df0ef373ddcf215bc84027409/LICENSE): MIT, copyright 2023 DeepSeek. |
| [deepseek-ai/DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/b5968e9190ef611bbf34a7229255be88a0e937c1), revision `b5968e9190ef611bbf34a7229255be88a0e937c1` | Inference Python files, 64 safetensors shard names, and configuration names | [LICENSE](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/resolve/b5968e9190ef611bbf34a7229255be88a0e937c1/LICENSE): MIT, copyright 2023 DeepSeek. |
| [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6), revision `314113f8a7dadb388215396ba5fbee2c610a04d6` | Inference reference implementation, 48 safetensors shard names, and configuration names | [LICENSE](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/314113f8a7dadb388215396ba5fbee2c610a04d6/LICENSE): MIT, copyright 2023 DeepSeek. The inference README calls the code a readable reference implementation, not a production serving engine. |
| M4 asset | No verified Hugging Face repository | The API did not return a valid M4 model record, and the pinned GitHub README says weights are forthcoming. License and availability remain unresolved. |

## Searches and identification method

Searches were performed on 2026-12-21 using the arXiv search endpoint, primary paper HTML/PDF, GitHub commit Atom feeds and raw files, and Hugging Face API metadata. Acronym expansion was accepted only when stated or unambiguously given by the exact primary-source title and mechanism.

| Search | Result and disposition |
| --- | --- |
| `"MSA2"` | Found MSA2 (2612.07395), the M4 report (2612.11484), and unrelated nnUNet work (2509.01498). The nnUNet result was rejected. |
| `"MiniMax Sparse Attention"` | Found MSA (2606.13392), MSA2 (2612.07395), M4 (2612.11484), and Tree-MSA (2612.16864). Only MSA/MSA2 are core sources; no mechanism claims were taken from the other reports. |
| `"CSA2"` | Found DeepSeek-V4.1-Flash (2609.19969), establishing **Compressed Sparse Attention 2**. |
| `"Compressed Sparse Attention"` | Found CSA in DeepSeek-V4 (2606.19348), CSA2 in V4.1-Flash (2609.19969), and related compression papers. Native Compressed Attention (2612.00550) and StreamIndex (2605.02568) were logged as related but outside the 12-source core. |
| `"Causal Sparse Attention"` | Returned the unrelated Cobra image-colorization paper (2504.12240). Rejected; CSA is not expanded as “Causal” here. |
| `"DeepSeek Sparse Attention"` | Returned 16 results, including DeepSeek-V3.2 and later DSA descendants. V3.2 is the core DSA source. |
| `"HySparse"` | Returned HySparse (2602.03560) and HySparse2 (2609.26368). |
| `"Dynamic Sparse Attention"` | Returned 50 results across many fields. This confirmed that the generic phrase is not a safe acronym mapping; MInference was identified separately by its exact title. |

Unauthenticated GitHub API requests hit the shared IP rate limit. Public commit Atom feeds, commit-pinned raw files, and repository HTML were used instead. Hugging Face API responses supplied revision SHAs and file lists; no model weights were fetched.

## Ambiguous, rejected, and unresolved leads

- **CSA / causal collision:** the Cobra result is unrelated and was excluded.
- **MSA2 / nnUNet collision:** the self-adaptive convolution result is unrelated and was excluded.
- **Generic DSA:** “dynamic sparse attention” is a broad research phrase, not sufficient evidence for the DeepSeek mapping.
- **MSA2 branch inconsistency:** the main MSA README points to `nv_dev` for MSA2 kernels, but the reviewed branch README and expected paper path do not verify that release. This remains unresolved.
- **M4 availability:** the pinned repository says weights will be released later, has no root license file, and has no verified Hugging Face model record. No M4 weight or code license is inferred.
- **No linked official implementation:** no official implementation URL was found in the reviewed HTML for NSA, HySparse, HySparse2, or the lower-bounds paper. This is a statement about the reviewed sources, not proof that no implementation exists elsewhere.
- **Periodic Weak Spots HTML:** versioned HTML was unavailable; the versioned PDF and pinned code README/license were inspected instead.
- **Related but non-core papers:** Native Compressed Attention, StreamIndex, M4, and Tree-MSA were noted during searching but were not allowed to displace the 12-source core or supply unverified claims.

## Verification limits

- No GPU kernels, upstream test suites, model training, or model inference were run. All published quality and speed numbers remain author-reported and configuration-specific.
- No complete third-party dependency or legal license audit was performed. Root licenses, the MSA NOTICE, and the specifically linked asset licenses were inspected; bundled components retain their own terms.
- No weight shards, datasets, figures, checkpoints, or other binary artifacts were copied or executed.
- HISA's paper reports only a limited eight-prompt refactored-code consistency check, not bitwise equivalence of full runs.
- The Periodic Weak Spots public release is explicitly minimal and does not contain everything needed to reproduce all reported experiments.
- Dynamic repositories and model hubs can change after the verification timestamp; the recorded SHAs are the authoritative pins for this review.
- The formal lower-bound paper is discussed only within its pairwise Top-k model and Andreev-task assumptions. Its societal framing is not treated as proof of causation.

## Validation performed

- `python -B sparse_attention_stdlib.py -v` on Python 3.13.17: **8 tests passed** (elapsed time omitted).
- Documentation lint across the two Markdown files and the Python example: **79 Markdown links checked, 0 problems**. Local targets exist, and no trailing whitespace, local absolute paths, local file-URL links, or placeholder-status labels were found.
- Register consistency check: **12 unique full 40-hex pins and 12 versioned arXiv IDs** matched the expected sets, with no missing or unexpected values.
- External link validation: **48 unique HTTPS URLs returned 2xx responses (200 or 206), 0 failures**. The MiniMax-M3 tree link uses abbreviated revision `8f11016`; the full revision `8f11016727d9e05be3ca12d45ce8ad88ccb2bafe` was independently verified through the model API and license resolver. Intentional negative checks for missing M4 licenses and the MSA2 branch paper path are recorded above and are not counted as unexpected link failures.
- All 12 versioned abstract pages and 11 available versioned HTML papers were fetched; the remaining versioned PDF was fetched and parsed in memory.
- Paper license links and the specific pinned license/README files listed above were fetched and inspected. Explicit 404 results are preserved rather than hidden.
- The archive checkout remained at `124b653a2f84495d8a0f58dc4a9707856666239f` with no reported working-tree changes during the final read-only check.

## Numerical-claim policy

Every numerical research claim in the topic is attached to a source identifier and qualified by its metric, model, precision, hardware, or evaluation setup where applicable. Toy operation counts and test outcomes in the standard-library example are original to this contribution and are not presented as published benchmark results.
