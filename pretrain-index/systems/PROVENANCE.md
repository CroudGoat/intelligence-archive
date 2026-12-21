# PROVENANCE — `systems` mirror

## Source identity and license

- **Repository:** Sudhendra/pretrain-index
- **Source clone:** `https://github.com/Sudhendra/pretrain-index/tree/43d662b513b47cb68180d7b075171f3bba807f06`
- **Exact commit:** `43d662b513b47cb68180d7b075171f3bba807f06`
- **Commit verification:** `git rev-parse HEAD` returned the exact commit above;
  the source worktree was clean before and after the mirror operation.
- **Source license:** CC0 1.0 Universal, as stated by the source repository's
  `LICENSE` and `package.json` (`CC0-1.0`).
- **CC0 deed:** <https://creativecommons.org/publicdomain/zero/1.0/>
- **CC0 legal code:** <https://creativecommons.org/publicdomain/zero/1.0/legalcode>
- The source `README.md` describes the initial corpus as clean-room original
  synthesis with independent minimal pseudocode and no copy-pasted paper text
  or proprietary code. No per-file license exception was found in the assigned
  entries.

The source `LICENSE` notice and the archive `MITNC-1.0` license notice and
flow-down are reproduced in [NOTICE.md](NOTICE.md). This draft's scope,
methodology, and validation details are recorded here; see
[README.md](README.md) for the summary.

## Review method

All 40 candidate `techniques/<category>/*.md` files in the three assigned
categories were inspected. The review covered the complete Markdown body and
parsed YAML frontmatter, including prose, code fences, citations, links, and
license indicators. Checks looked for third-party or non-permissive code,
embedded figures, datasets, weights, checkpoints, other binary/encoded
artifacts, copied paper passages, and unclear or per-file licenses.

The mirrored entries contain original explanatory prose and minimal conceptual
or clean-room pseudocode. Third-party projects and APIs are named as technical
references; external `source_url` and `sources[].url` values remain citations
only. No external paper, figure, dataset, weight, checkpoint, or other artifact
was downloaded or copied. Heuristic scans found 12 `Abstract` citation-locator
strings; manual review confirmed that these are locators in observation metadata,
not copied abstracts.

## Mirrored files

Each row maps the source file raw-identical to checked-out files and commit-identical after CRLF/LF normalization to the listed mirror path. Filenames
are preserved exactly.

### `parallelism-communication` — 20 files

| Source under `techniques/parallelism-communication/` | Mirror path |
|---|---|
| `5d-parallelism-topology-mapping.md` | `pretrain-index/systems/parallelism-communication/5d-parallelism-topology-mapping.md` |
| `async-tp-gemm-comm-overlap.md` | `pretrain-index/systems/parallelism-communication/async-tp-gemm-comm-overlap.md` |
| `context-parallelism-ring-ulysses.md` | `pretrain-index/systems/parallelism-communication/context-parallelism-ring-ulysses.md` |
| `decentralized-elastic-mesh-opendiloco.md` | `pretrain-index/systems/parallelism-communication/decentralized-elastic-mesh-opendiloco.md` |
| `diloco-and-low-comm-training.md` | `pretrain-index/systems/parallelism-communication/diloco-and-low-comm-training.md` |
| `expert-coupling-correlated-placement.md` | `pretrain-index/systems/parallelism-communication/expert-coupling-correlated-placement.md` |
| `expert-parallelism-deepep.md` | `pretrain-index/systems/parallelism-communication/expert-parallelism-deepep.md` |
| `gradient-compression-powersgd-1bit-adam.md` | `pretrain-index/systems/parallelism-communication/gradient-compression-powersgd-1bit-adam.md` |
| `lasp-linear-attention-sequence-parallelism.md` | `pretrain-index/systems/parallelism-communication/lasp-linear-attention-sequence-parallelism.md` |
| `moe-fine-grained-comm-overlap-comet.md` | `pretrain-index/systems/parallelism-communication/moe-fine-grained-comm-overlap-comet.md` |
| `ncclx-ctran-host-driven-collectives.md` | `pretrain-index/systems/parallelism-communication/ncclx-ctran-host-driven-collectives.md` |
| `parallel-track-moe-and-pt-transformers.md` | `pretrain-index/systems/parallelism-communication/parallel-track-moe-and-pt-transformers.md` |
| `pipeline-parallelism-1f1b-interleaved.md` | `pretrain-index/systems/parallelism-communication/pipeline-parallelism-1f1b-interleaved.md` |
| `pipeline-parallelism-zero-bubble-dualpipe.md` | `pretrain-index/systems/parallelism-communication/pipeline-parallelism-zero-bubble-dualpipe.md` |
| `ragged-shard-vescale-fsdp.md` | `pretrain-index/systems/parallelism-communication/ragged-shard-vescale-fsdp.md` |
| `striped-attention-loongtrain-2d-cp.md` | `pretrain-index/systems/parallelism-communication/striped-attention-loongtrain-2d-cp.md` |
| `synchronous-multicluster-ai-wan-training.md` | `pretrain-index/systems/parallelism-communication/synchronous-multicluster-ai-wan-training.md` |
| `tensor-sequence-parallelism.md` | `pretrain-index/systems/parallelism-communication/tensor-sequence-parallelism.md` |
| `zero-fsdp-sharding.md` | `pretrain-index/systems/parallelism-communication/zero-fsdp-sharding.md` |
| `zero-plusplus-quantized-collectives.md` | `pretrain-index/systems/parallelism-communication/zero-plusplus-quantized-collectives.md` |

### `memory-activation-kernels` — 11 files

| Source under `techniques/memory-activation-kernels/` | Mirror path |
|---|---|
| `compressed-activation-checkpointing-actnn.md` | `pretrain-index/systems/memory-activation-kernels/compressed-activation-checkpointing-actnn.md` |
| `cuda-graphs-and-expandable-segments.md` | `pretrain-index/systems/memory-activation-kernels/cuda-graphs-and-expandable-segments.md` |
| `flash-attention-4-blackwell.md` | `pretrain-index/systems/memory-activation-kernels/flash-attention-4-blackwell.md` |
| `flash-attention-training-backward.md` | `pretrain-index/systems/memory-activation-kernels/flash-attention-training-backward.md` |
| `flex-attention-and-regional-compile.md` | `pretrain-index/systems/memory-activation-kernels/flex-attention-and-regional-compile.md` |
| `fused-chunked-cross-entropy.md` | `pretrain-index/systems/memory-activation-kernels/fused-chunked-cross-entropy.md` |
| `fused-transformer-block-kernels-liger.md` | `pretrain-index/systems/memory-activation-kernels/fused-transformer-block-kernels-liger.md` |
| `quantized-optimizer-states-8bit.md` | `pretrain-index/systems/memory-activation-kernels/quantized-optimizer-states-8bit.md` |
| `selective-activation-checkpointing.md` | `pretrain-index/systems/memory-activation-kernels/selective-activation-checkpointing.md` |
| `triton-tile-compiler-kernel-codesign.md` | `pretrain-index/systems/memory-activation-kernels/triton-tile-compiler-kernel-codesign.md` |
| `zero-offload-infinity-cpu-nvme.md` | `pretrain-index/systems/memory-activation-kernels/zero-offload-infinity-cpu-nvme.md` |

### `fault-tolerance-ops` — 9 files

| Source under `techniques/fault-tolerance-ops/` | Mirror path |
|---|---|
| `async-checkpointing-and-elastic-recovery.md` | `pretrain-index/systems/fault-tolerance-ops/async-checkpointing-and-elastic-recovery.md` |
| `batch-invariant-deterministic-kernels.md` | `pretrain-index/systems/fault-tolerance-ops/batch-invariant-deterministic-kernels.md` |
| `checkpointless-elastic-fault-tolerance.md` | `pretrain-index/systems/fault-tolerance-ops/checkpointless-elastic-fault-tolerance.md` |
| `in-memory-p2p-and-unified-checkpointing.md` | `pretrain-index/systems/fault-tolerance-ops/in-memory-p2p-and-unified-checkpointing.md` |
| `preflight-burn-in-and-automated-remediation.md` | `pretrain-index/systems/fault-tolerance-ops/preflight-burn-in-and-automated-remediation.md` |
| `rdma-congestion-control-rail-fabrics.md` | `pretrain-index/systems/fault-tolerance-ops/rdma-congestion-control-rail-fabrics.md` |
| `silent-data-corruption-and-straggler-mitigation.md` | `pretrain-index/systems/fault-tolerance-ops/silent-data-corruption-and-straggler-mitigation.md` |
| `slice-granularity-elastic-training.md` | `pretrain-index/systems/fault-tolerance-ops/slice-granularity-elastic-training.md` |
| `stateful-dataloader-resumption-bugs.md` | `pretrain-index/systems/fault-tolerance-ops/stateful-dataloader-resumption-bugs.md` |

## Exclusions

**No files were excluded.** All 40 candidates passed the safety and licensing
review, so the excluded-file list is empty. No external papers, figures,
datasets, weights, checkpoints, non-permissive code, or other artifact files
were added to the draft.

## Validation results

- **Commit and scope:** exact commit matched; 40 candidates found (20 + 11 + 9).
- **Copy integrity:** all 40 destination files are raw-identical to checked-out files and commit-identical after CRLF/LF normalization
  their source files by SHA-256 comparison; filenames and category mapping were
  preserved. The payload contains only these 40 Markdown files.
- **YAML/frontmatter:** all 40 files parsed successfully with PyYAML 6.0.4.
  Custom checks for required fields, kebab-case IDs, filename/category alignment,
  taxonomy enums, observation required fields and URLs, source entries, and
  date formats reported **0 errors**.
- **Markdown structure:** all 82 code-fence delimiters (41 code blocks) are
  balanced. The 40 mirrored technique files contain no inline Markdown links.
- **Local links:** all 7 local Markdown links across the 43 final Markdown files
  resolve to existing files or directories. The 40 mirrored technique files
  contain no inline Markdown links.
- **License notices:** exact substring checks confirm that `NOTICE.md` contains
  the complete source `LICENSE` and `deep-integration/LICENSE` payloads.
- **Source state:** `git status --porcelain=v1` was empty after validation.

## Review boundaries and unresolved issues

- The upstream `npm run validate` command was not run because its Node
  dependencies are not installed and dependency installation was prohibited.
  The documented PyYAML/custom checks above were used instead.
- No network requests or artifact downloads were made. External citation URLs,
  locator accuracy, and factual claims were not network-validated.
- Originality was assessed from the repository's CC0/clean-room declaration and
  direct file review, not by an external plagiarism or source-code comparison.
- No known local mirror integrity issues remain; external citation and third-party license review remains outside this contribution's scope.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** this new original research contribution is authorized by the maintainer for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes newly written explanatory prose and mirrored CC0 technique entries with attribution. No standalone upstream source files, datasets, weights, checkpoints, figures, or model artifacts are vendored. CC0 Markdown may contain code/pseudocode snippets; external code originality and license review remains outside this contribution's scope.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.

## Mirror scope notes

- **Line-ending note:** mirrored files are raw-identical to checked-out files and commit-identical after CRLF/LF normalization.
- **Graph reference scope:** technique frontmatter may reference techniques outside the mirrored pillar. Those targets are source-global references to the full pretrain-index corpus at the pinned commit, not standalone-resolvable mirrors within this pillar.

## Archive license source and scope

- **Archive repository:** empero-org/intelligence-archive
- **Archive baseline commit:** `8b3d4507b0152fabd880959b07f83f6ce4adb99f`
- **License path:** `LICENSE`
- **License SHA-256:** `925c682bf1dc99bfc817a2e5163c38d4a5168f71dbea25ebda3e72b18bbaf108`
- **Scope:** upstream mirrored technique entries remain CC0. Only newly written archive metadata is provided under MITNC-1.0; empero-org/intelligence-archive at commit 8b3d4507b0152fabd880959b07f83f6ce4adb99f (LICENSE, SHA-256 925c682bf1dc99bfc817a2e5163c38d4a5168f71dbea25ebda3e72b18bbaf108) does not relicense the CC0 payload or third-party materials.
- **Authorization reference:** maintainer instruction to mirror selected pretrain-index content into empero-org/intelligence-archive, 2026-12-21.

## Final mirror validation

- `python validate_mirror.py .`: `MIRRORED_TECHNIQUE_FILES 40; ERRORS 0`.
- `python validate_deep_research.py .`: `BROKEN_LOCAL_LINKS 0`, `LOCAL_OR_DRAFT_HYGIENE 0`, `MISSING_RIGHTS 0`, `MODEL_OR_BINARY_ARTIFACTS 0`.
- `CSV_MISSING` is an archive-wide finding and is separate from mirror validation.

## External verification limits

- External papers, repositories, datasets, and source bodies were not downloaded. Copied-paper-text absence, third-party code originality, external licenses, technical claims, and source locators cannot be independently certified. Local scans found no obvious copied-from markers, abstract headings, blockquotes, license headers, or artifact loaders, but this is not plagiarism verification. Maintainer authorization and historical clean-state claims remain externally unverified; current source HEAD and cleanliness were verified.
