# Provenance — pretrain-index systems mirror

## Source and license

- **Repository:** [Sudhendra/pretrain-index](https://github.com/Sudhendra/pretrain-index)
- **Exact source commit:** `43d662b513b47cb68180d7b075171f3bba807f06`
- **Source license:** CC0 1.0 Universal. The pinned `LICENSE` states that the authors waived copyright and related rights in original content and code under CC0 1.0.
- **Source methodology:** the pinned `README.md` describes clean-room original synthesis with independent minimal pseudocode and no copy-pasted paper text.
- **CC0 legal text:** <https://creativecommons.org/publicdomain/zero/1.0/legalcode>

## Review method and rights decision

- **Scope:** only the included technique Markdown files in the categories below were mirrored. Filenames and category paths are unchanged; excluded entries are listed below.
- **Local review:** source inventory, Markdown/local-link checks, YAML frontmatter, fenced-Python syntax, and artifact scans were performed. No external paper, figure, dataset, weight, checkpoint, or external repository artifact was vendored.
- **Rights basis:** this mirror relies on the pinned source repository's CC0 declaration for original content and code and its clean-room/independent-pseudocode methodology. Inline Python blocks are part of the CC0 Markdown entries and are illustrative pseudocode; they were syntax-checked, not executed. This is not independent certification of code referenced by external citations or of third-party licenses.
- **Exclusions:** 9 assigned files were excluded for the confirmed reasons listed below; the remaining 31 files were included.

## Category accounting

| Category | Assigned | Mirrored | Excluded |
|---|---:|---:|---:|
| `parallelism-communication` | 20 | 18 | 2 |
| `memory-activation-kernels` | 11 | 7 | 4 |
| `fault-tolerance-ops` | 9 | 6 | 3 |
| **Total** | **40** | **31** | **9** |

## Mirrored files

Each destination matches the checked-out source and the pinned source-commit blob after CRLF/LF normalization. Raw checkout line endings can differ; no content other than line endings was changed. Paths below are repository-relative; source paths are relative to the pinned source repository.

- `pretrain-index/systems/parallelism-communication/5d-parallelism-topology-mapping.md` — source `techniques/parallelism-communication/5d-parallelism-topology-mapping.md`
- `pretrain-index/systems/parallelism-communication/async-tp-gemm-comm-overlap.md` — source `techniques/parallelism-communication/async-tp-gemm-comm-overlap.md`
- `pretrain-index/systems/parallelism-communication/context-parallelism-ring-ulysses.md` — source `techniques/parallelism-communication/context-parallelism-ring-ulysses.md`
- `pretrain-index/systems/parallelism-communication/decentralized-elastic-mesh-opendiloco.md` — source `techniques/parallelism-communication/decentralized-elastic-mesh-opendiloco.md`
- `pretrain-index/systems/parallelism-communication/diloco-and-low-comm-training.md` — source `techniques/parallelism-communication/diloco-and-low-comm-training.md`
- `pretrain-index/systems/parallelism-communication/expert-coupling-correlated-placement.md` — source `techniques/parallelism-communication/expert-coupling-correlated-placement.md`
- `pretrain-index/systems/parallelism-communication/expert-parallelism-deepep.md` — source `techniques/parallelism-communication/expert-parallelism-deepep.md`
- `pretrain-index/systems/parallelism-communication/gradient-compression-powersgd-1bit-adam.md` — source `techniques/parallelism-communication/gradient-compression-powersgd-1bit-adam.md`
- `pretrain-index/systems/parallelism-communication/lasp-linear-attention-sequence-parallelism.md` — source `techniques/parallelism-communication/lasp-linear-attention-sequence-parallelism.md`
- `pretrain-index/systems/parallelism-communication/moe-fine-grained-comm-overlap-comet.md` — source `techniques/parallelism-communication/moe-fine-grained-comm-overlap-comet.md`
- `pretrain-index/systems/parallelism-communication/ncclx-ctran-host-driven-collectives.md` — source `techniques/parallelism-communication/ncclx-ctran-host-driven-collectives.md`
- `pretrain-index/systems/parallelism-communication/parallel-track-moe-and-pt-transformers.md` — source `techniques/parallelism-communication/parallel-track-moe-and-pt-transformers.md`
- `pretrain-index/systems/parallelism-communication/pipeline-parallelism-1f1b-interleaved.md` — source `techniques/parallelism-communication/pipeline-parallelism-1f1b-interleaved.md`
- `pretrain-index/systems/parallelism-communication/pipeline-parallelism-zero-bubble-dualpipe.md` — source `techniques/parallelism-communication/pipeline-parallelism-zero-bubble-dualpipe.md`
- `pretrain-index/systems/parallelism-communication/synchronous-multicluster-ai-wan-training.md` — source `techniques/parallelism-communication/synchronous-multicluster-ai-wan-training.md`
- `pretrain-index/systems/parallelism-communication/tensor-sequence-parallelism.md` — source `techniques/parallelism-communication/tensor-sequence-parallelism.md`
- `pretrain-index/systems/parallelism-communication/zero-fsdp-sharding.md` — source `techniques/parallelism-communication/zero-fsdp-sharding.md`
- `pretrain-index/systems/parallelism-communication/zero-plusplus-quantized-collectives.md` — source `techniques/parallelism-communication/zero-plusplus-quantized-collectives.md`
- `pretrain-index/systems/memory-activation-kernels/compressed-activation-checkpointing-actnn.md` — source `techniques/memory-activation-kernels/compressed-activation-checkpointing-actnn.md`
- `pretrain-index/systems/memory-activation-kernels/flex-attention-and-regional-compile.md` — source `techniques/memory-activation-kernels/flex-attention-and-regional-compile.md`
- `pretrain-index/systems/memory-activation-kernels/fused-chunked-cross-entropy.md` — source `techniques/memory-activation-kernels/fused-chunked-cross-entropy.md`
- `pretrain-index/systems/memory-activation-kernels/fused-transformer-block-kernels-liger.md` — source `techniques/memory-activation-kernels/fused-transformer-block-kernels-liger.md`
- `pretrain-index/systems/memory-activation-kernels/quantized-optimizer-states-8bit.md` — source `techniques/memory-activation-kernels/quantized-optimizer-states-8bit.md`
- `pretrain-index/systems/memory-activation-kernels/selective-activation-checkpointing.md` — source `techniques/memory-activation-kernels/selective-activation-checkpointing.md`
- `pretrain-index/systems/memory-activation-kernels/triton-tile-compiler-kernel-codesign.md` — source `techniques/memory-activation-kernels/triton-tile-compiler-kernel-codesign.md`
- `pretrain-index/systems/fault-tolerance-ops/async-checkpointing-and-elastic-recovery.md` — source `techniques/fault-tolerance-ops/async-checkpointing-and-elastic-recovery.md`
- `pretrain-index/systems/fault-tolerance-ops/checkpointless-elastic-fault-tolerance.md` — source `techniques/fault-tolerance-ops/checkpointless-elastic-fault-tolerance.md`
- `pretrain-index/systems/fault-tolerance-ops/in-memory-p2p-and-unified-checkpointing.md` — source `techniques/fault-tolerance-ops/in-memory-p2p-and-unified-checkpointing.md`
- `pretrain-index/systems/fault-tolerance-ops/preflight-burn-in-and-automated-remediation.md` — source `techniques/fault-tolerance-ops/preflight-burn-in-and-automated-remediation.md`
- `pretrain-index/systems/fault-tolerance-ops/rdma-congestion-control-rail-fabrics.md` — source `techniques/fault-tolerance-ops/rdma-congestion-control-rail-fabrics.md`
- `pretrain-index/systems/fault-tolerance-ops/silent-data-corruption-and-straggler-mitigation.md` — source `techniques/fault-tolerance-ops/silent-data-corruption-and-straggler-mitigation.md`

## Exclusions

**9 of 40 assigned files were excluded.**

- `parallelism-communication/ragged-shard-vescale-fsdp.md` — align_unit is unused, so the advertised block-aligned sharding is not implemented.
- `parallelism-communication/striped-attention-loongtrain-2d-cp.md` — Padding/causal rule can leak row-zero attention despite the claimed exact mask.
- `memory-activation-kernels/cuda-graphs-and-expandable-segments.md` — Graph capture/gradient clearing and LR update logic can produce incorrect replay behavior.
- `memory-activation-kernels/flash-attention-4-blackwell.md` — torch.max tuple result is passed as a tensor to torch.maximum.
- `memory-activation-kernels/flash-attention-training-backward.md` — Causal masking alone does not provide the claimed packed-document isolation.
- `memory-activation-kernels/zero-offload-infinity-cpu-nvme.md` — Prefetch synchronization can read the CPU slot before the D2H copy completes.
- `fault-tolerance-ops/batch-invariant-deterministic-kernels.md` — torch.mean does not implement the promised fixed reduction tree or custom dispatch.
- `fault-tolerance-ops/slice-granularity-elastic-training.md` — Background repair is a no-op and try_rejoin is never invoked.
- `fault-tolerance-ops/stateful-dataloader-resumption-bugs.md` — global_sample_offset is never advanced, so repeated slices repeat the same range.

Excluded files were removed from the destination; the pinned source files were not modified.

## Validation results

- Mirror integrity: **31/31** files match after CRLF/LF normalization; **0 content discrepancies**.
- YAML frontmatter: **31/31** entries parsed with required fields and matching IDs; **0 errors**.
- Fenced Python: **31** blocks passed syntax compilation; **0 syntax errors**. Snippets were not executed.
- General archive validation is run by the maintainer after this metadata update; final combined results are recorded in the PR description.
- External citation targets, external licenses, and technical claims were not comprehensively network-validated. The upstream npm validation suite was not run because dependencies were not installed.

## Unresolved issues and limits

The source's CC0/clean-room declaration is the rights basis for this mirror, not an independent legal certification. External papers, repositories, datasets, and other cited materials remain under their own terms. No external artifact was downloaded or vendored as part of this mirror. Source-global frontmatter references may point to techniques outside this pillar or to excluded entries; they are not standalone-resolvable links within this contribution.

## Citation version limits

- Citation URLs are preserved as written. This mirror does not independently verify external paper versions, repository commits, or third-party licenses.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** the maintainer explicitly instructed “Mirror into our archive” in the current review session for the selected pretrain-index technique content.
- **Scope:** newly written archive metadata is provided under **MIT + NO CLAUDE License (MITNC-1.0)**. The source declaration covers its original content and code under CC0; this mirror does not independently certify every embedded snippet. MITNC-1.0 does not relicense third-party material.
- **Third-party materials:** cited papers, repositories, datasets, and other external works retain their original licenses. No external papers, figures, datasets, weights, checkpoints, or standalone third-party code artifacts are vendored by this contribution. Inline pseudocode is covered only by the source declaration described above and is not independently certified.
- **Attribution:** preserve the source commit, source links, file inventory, and license notices.

## Archive license source and scope

- **Archive repository:** `empero-org/intelligence-archive`
- **Archive baseline commit:** `8b3d4507b0152fabd880959b07f83f6ce4adb99f`
- **License path:** `LICENSE`
- **Commit-blob SHA-256:** `925c682bf1dc99bfc817a2e5163c38d4a5168f71dbea25ebda3e72b18bbaf108`
- **Checked-out CRLF file SHA-256:** `695d0b6adac688d3474c6cdc69afed3bb32561dbcef7294e2788256578be7927`
- **Scope:** the source CC0 declaration is retained for upstream original content and code; no third-party material is relicensed. Only newly written archive metadata is provided under MITNC-1.0.
- **Authorization reference:** maintainer instruction “Mirror into our archive” in the current review session, 2026-12-21.
