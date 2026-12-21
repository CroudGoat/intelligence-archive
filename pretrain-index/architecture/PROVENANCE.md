# Provenance — pretrain-index architecture mirror

## Source and license

- **Repository:** Sudhendra/pretrain-index
- **Exact source commit:** `43d662b513b47cb68180d7b075171f3bba807f06`
- **Source clone inspected read-only:** `https://github.com/Sudhendra/pretrain-index/tree/43d662b513b47cb68180d7b075171f3bba807f06`
- **Source license:** CC0 1.0 Universal
- **CC0 license link:** <https://creativecommons.org/publicdomain/zero/1.0/>
- **CC0 legal code:** <https://creativecommons.org/publicdomain/zero/1.0/legalcode>
- **Source license evidence:** `https://github.com/Sudhendra/pretrain-index/blob/43d662b513b47cb68180d7b075171f3bba807f06/LICENSE` states that the authors of pretrain-index waived copyright and related rights in original content and code under CC0 1.0 Universal.
- **Archive license:** MITNC-1.0; the CC0 notice and complete archive notice/flow-down are in `NOTICE.md`.

## Review method and rights decision

All 91 assigned files were read and reviewed systematically, not copied wholesale without inspection. The review covered third-party code, figures, datasets, weights, checkpoints, copied paper text, and license clarity. The source repository declares CC0 for original content and code and documents clean-room prose/independent pseudocode as its authoring method. Per-file inspection found original clean-room Markdown/pseudocode, citation-only external URLs, and no embedded external papers, figures, datasets, weights, checkpoints, or non-permissive source code. Standard-library/framework API references in pseudocode are references, not vendored third-party source code. Mentions of datasets, weights, checkpoints, or figures in prose or locator fields are descriptive references, not embedded artifacts.

Accordingly, every assigned file was accepted as accepted as safe original CC0 based on local review and the repository's CC0 declaration; external code originality and license review remains outside this contribution's scope Markdown. No file was excluded. No external artifact was copied or downloaded.

## Category accounting

| Category | Assigned | Mirrored | Excluded |
|---|---:|---:|---:|
| attention-mechanisms | 19 | 19 | 0 |
| positional-encoding | 10 | 10 | 0 |
| ffn-activations | 6 | 6 | 0 |
| moe-routing | 13 | 13 | 0 |
| subquadratic-hybrids | 13 | 13 | 0 |
| residual-normalization | 14 | 14 | 0 |
| memory-and-scaling | 11 | 11 | 0 |
| initialization-parametrization | 5 | 5 | 0 |
| **Total** | **91** | **91** | **0** |

## Mirrored files

Each destination below is raw-identical to checked-out files and commit-identical after CRLF/LF normalization its corresponding source `techniques/<category>/<filename>` and was accepted after review. Paths are relative to pretrain-index/architecture.

### attention-mechanisms

- `pretrain-index/architecture/attention-mechanisms/attention-sinks-and-quiet-softmax.md` — accepted; source `techniques/attention-mechanisms/attention-sinks-and-quiet-softmax.md`
- `pretrain-index/architecture/attention-mechanisms/compressed-hybrid-attention-csa-hca.md` — accepted; source `techniques/attention-mechanisms/compressed-hybrid-attention-csa-hca.md`
- `pretrain-index/architecture/attention-mechanisms/deepseek-sparse-attention-dsa.md` — accepted; source `techniques/attention-mechanisms/deepseek-sparse-attention-dsa.md`
- `pretrain-index/architecture/attention-mechanisms/differential-attention.md` — accepted; source `techniques/attention-mechanisms/differential-attention.md`
- `pretrain-index/architecture/attention-mechanisms/encoder-decoder-cross-attention.md` — accepted; source `techniques/attention-mechanisms/encoder-decoder-cross-attention.md`
- `pretrain-index/architecture/attention-mechanisms/exclusive-self-attention-xsa.md` — accepted; source `techniques/attention-mechanisms/exclusive-self-attention-xsa.md`
- `pretrain-index/architecture/attention-mechanisms/gated-attention.md` — accepted; source `techniques/attention-mechanisms/gated-attention.md`
- `pretrain-index/architecture/attention-mechanisms/grouped-query-attention.md` — accepted; source `techniques/attention-mechanisms/grouped-query-attention.md`
- `pretrain-index/architecture/attention-mechanisms/indexcache-cross-layer-sparse-index-reuse.md` — accepted; source `techniques/attention-mechanisms/indexcache-cross-layer-sparse-index-reuse.md`
- `pretrain-index/architecture/attention-mechanisms/logit-softcapping.md` — accepted; source `techniques/attention-mechanisms/logit-softcapping.md`
- `pretrain-index/architecture/attention-mechanisms/mixture-of-block-attention-moba.md` — accepted; source `techniques/attention-mechanisms/mixture-of-block-attention-moba.md`
- `pretrain-index/architecture/attention-mechanisms/multi-head-latent-attention.md` — accepted; source `techniques/attention-mechanisms/multi-head-latent-attention.md`
- `pretrain-index/architecture/attention-mechanisms/native-sparse-attention-nsa.md` — accepted; source `techniques/attention-mechanisms/native-sparse-attention-nsa.md`
- `pretrain-index/architecture/attention-mechanisms/partial-key-offset-1layer-induction.md` — accepted; source `techniques/attention-mechanisms/partial-key-offset-1layer-induction.md`
- `pretrain-index/architecture/attention-mechanisms/qk-norm.md` — accepted; source `techniques/attention-mechanisms/qk-norm.md`
- `pretrain-index/architecture/attention-mechanisms/scalable-softmax-and-temp-scaling.md` — accepted; source `techniques/attention-mechanisms/scalable-softmax-and-temp-scaling.md`
- `pretrain-index/architecture/attention-mechanisms/sliding-window-and-hybrid-local-global-attention.md` — accepted; source `techniques/attention-mechanisms/sliding-window-and-hybrid-local-global-attention.md`
- `pretrain-index/architecture/attention-mechanisms/tensor-product-attention-tpa.md` — accepted; source `techniques/attention-mechanisms/tensor-product-attention-tpa.md`
- `pretrain-index/architecture/attention-mechanisms/value-residual-learning.md` — accepted; source `techniques/attention-mechanisms/value-residual-learning.md`

### positional-encoding

- `pretrain-index/architecture/positional-encoding/absolute-sinusoidal-and-learned-pe.md` — accepted; source `techniques/positional-encoding/absolute-sinusoidal-and-learned-pe.md`
- `pretrain-index/architecture/positional-encoding/alibi-linear-position-biases.md` — accepted; source `techniques/positional-encoding/alibi-linear-position-biases.md`
- `pretrain-index/architecture/positional-encoding/dynamic-yarn-window-warmup.md` — accepted; source `techniques/positional-encoding/dynamic-yarn-window-warmup.md`
- `pretrain-index/architecture/positional-encoding/longrope-non-uniform-extension.md` — accepted; source `techniques/positional-encoding/longrope-non-uniform-extension.md`
- `pretrain-index/architecture/positional-encoding/multimodal-rope-mrope.md` — accepted; source `techniques/positional-encoding/multimodal-rope-mrope.md`
- `pretrain-index/architecture/positional-encoding/nope-and-hybrid-irope.md` — accepted; source `techniques/positional-encoding/nope-and-hybrid-irope.md`
- `pretrain-index/architecture/positional-encoding/partial-rope-fractional-rotation.md` — accepted; source `techniques/positional-encoding/partial-rope-fractional-rotation.md`
- `pretrain-index/architecture/positional-encoding/path-attention-householder-pe.md` — accepted; source `techniques/positional-encoding/path-attention-householder-pe.md`
- `pretrain-index/architecture/positional-encoding/rope-and-context-extension.md` — accepted; source `techniques/positional-encoding/rope-and-context-extension.md`
- `pretrain-index/architecture/positional-encoding/t5-relative-position-bias.md` — accepted; source `techniques/positional-encoding/t5-relative-position-bias.md`

### ffn-activations

- `pretrain-index/architecture/ffn-activations/gelu-and-silu-smooth-activations.md` — accepted; source `techniques/ffn-activations/gelu-and-silu-smooth-activations.md`
- `pretrain-index/architecture/ffn-activations/parallel-transformer-blocks.md` — accepted; source `techniques/ffn-activations/parallel-transformer-blocks.md`
- `pretrain-index/architecture/ffn-activations/relu-squared-activation.md` — accepted; source `techniques/ffn-activations/relu-squared-activation.md`
- `pretrain-index/architecture/ffn-activations/situ-glu-bounded-activation.md` — accepted; source `techniques/ffn-activations/situ-glu-bounded-activation.md`
- `pretrain-index/architecture/ffn-activations/swiglu-and-gated-ffns.md` — accepted; source `techniques/ffn-activations/swiglu-and-gated-ffns.md`
- `pretrain-index/architecture/ffn-activations/xielu-trainable-activation.md` — accepted; source `techniques/ffn-activations/xielu-trainable-activation.md`

### moe-routing

- `pretrain-index/architecture/moe-routing/aux-loss-free-moe-balancing.md` — accepted; source `techniques/moe-routing/aux-loss-free-moe-balancing.md`
- `pretrain-index/architecture/moe-routing/base-layers-linear-assignment-routing.md` — accepted; source `techniques/moe-routing/base-layers-linear-assignment-routing.md`
- `pretrain-index/architecture/moe-routing/dropless-moe-megablocks.md` — accepted; source `techniques/moe-routing/dropless-moe-megablocks.md`
- `pretrain-index/architecture/moe-routing/expert-choice-routing.md` — accepted; source `techniques/moe-routing/expert-choice-routing.md`
- `pretrain-index/architecture/moe-routing/fine-grained-and-shared-experts-moe.md` — accepted; source `techniques/moe-routing/fine-grained-and-shared-experts-moe.md`
- `pretrain-index/architecture/moe-routing/global-batch-moe-load-balancing.md` — accepted; source `techniques/moe-routing/global-batch-moe-load-balancing.md`
- `pretrain-index/architecture/moe-routing/global-router-token-drop-mitigation.md` — accepted; source `techniques/moe-routing/global-router-token-drop-mitigation.md`
- `pretrain-index/architecture/moe-routing/latent-moe-projected-experts.md` — accepted; source `techniques/moe-routing/latent-moe-projected-experts.md`
- `pretrain-index/architecture/moe-routing/moe-aux-load-balance-loss.md` — accepted; source `techniques/moe-routing/moe-aux-load-balance-loss.md`
- `pretrain-index/architecture/moe-routing/moe-router-z-loss.md` — accepted; source `techniques/moe-routing/moe-router-z-loss.md`
- `pretrain-index/architecture/moe-routing/relaymoe-ring-expert-routing.md` — accepted; source `techniques/moe-routing/relaymoe-ring-expert-routing.md`
- `pretrain-index/architecture/moe-routing/soft-moe-differentiable-routing.md` — accepted; source `techniques/moe-routing/soft-moe-differentiable-routing.md`
- `pretrain-index/architecture/moe-routing/zero-computation-null-experts-moe.md` — accepted; source `techniques/moe-routing/zero-computation-null-experts-moe.md`

### subquadratic-hybrids

- `pretrain-index/architecture/subquadratic-hybrids/gated-deltanet-linear-attention.md` — accepted; source `techniques/subquadratic-hybrids/gated-deltanet-linear-attention.md`
- `pretrain-index/architecture/subquadratic-hybrids/gated-linear-attention-gla.md` — accepted; source `techniques/subquadratic-hybrids/gated-linear-attention-gla.md`
- `pretrain-index/architecture/subquadratic-hybrids/hybrid-ssm-transformer-interleaving.md` — accepted; source `techniques/subquadratic-hybrids/hybrid-ssm-transformer-interleaving.md`
- `pretrain-index/architecture/subquadratic-hybrids/hyena-and-shortconv-hybrids.md` — accepted; source `techniques/subquadratic-hybrids/hyena-and-shortconv-hybrids.md`
- `pretrain-index/architecture/subquadratic-hybrids/kda-plus-symmetric-delta-gates.md` — accepted; source `techniques/subquadratic-hybrids/kda-plus-symmetric-delta-gates.md`
- `pretrain-index/architecture/subquadratic-hybrids/kimi-delta-attention-kda.md` — accepted; source `techniques/subquadratic-hybrids/kimi-delta-attention-kda.md`
- `pretrain-index/architecture/subquadratic-hybrids/lightning-attention-linear.md` — accepted; source `techniques/subquadratic-hybrids/lightning-attention-linear.md`
- `pretrain-index/architecture/subquadratic-hybrids/mamba-2-structured-state-space.md` — accepted; source `techniques/subquadratic-hybrids/mamba-2-structured-state-space.md`
- `pretrain-index/architecture/subquadratic-hybrids/mamba-3-state-space.md` — accepted; source `techniques/subquadratic-hybrids/mamba-3-state-space.md`
- `pretrain-index/architecture/subquadratic-hybrids/rwkv-7-goose.md` — accepted; source `techniques/subquadratic-hybrids/rwkv-7-goose.md`
- `pretrain-index/architecture/subquadratic-hybrids/ssm-internal-rmsnorm-stabilization.md` — accepted; source `techniques/subquadratic-hybrids/ssm-internal-rmsnorm-stabilization.md`
- `pretrain-index/architecture/subquadratic-hybrids/test-time-training-ttt.md` — accepted; source `techniques/subquadratic-hybrids/test-time-training-ttt.md`
- `pretrain-index/architecture/subquadratic-hybrids/titans-and-miras-neural-memory.md` — accepted; source `techniques/subquadratic-hybrids/titans-and-miras-neural-memory.md`

### residual-normalization

- `pretrain-index/architecture/residual-normalization/attention-residuals-attnres.md` — accepted; source `techniques/residual-normalization/attention-residuals-attnres.md`
- `pretrain-index/architecture/residual-normalization/denseformer-depth-weighted-average.md` — accepted; source `techniques/residual-normalization/denseformer-depth-weighted-average.md`
- `pretrain-index/architecture/residual-normalization/dynamic-tanh-and-derf-norm-free.md` — accepted; source `techniques/residual-normalization/dynamic-tanh-and-derf-norm-free.md`
- `pretrain-index/architecture/residual-normalization/hyper-connections-mhc.md` — accepted; source `techniques/residual-normalization/hyper-connections-mhc.md`
- `pretrain-index/architecture/residual-normalization/layerscale-cait.md` — accepted; source `techniques/residual-normalization/layerscale-cait.md`
- `pretrain-index/architecture/residual-normalization/multi-head-attention-residuals-mhar.md` — accepted; source `techniques/residual-normalization/multi-head-attention-residuals-mhar.md`
- `pretrain-index/architecture/residual-normalization/ngpt-hyperspherical-transformer.md` — accepted; source `techniques/residual-normalization/ngpt-hyperspherical-transformer.md`
- `pretrain-index/architecture/residual-normalization/post-ln-and-deepnorm.md` — accepted; source `techniques/residual-normalization/post-ln-and-deepnorm.md`
- `pretrain-index/architecture/residual-normalization/pre-ln-rmsnorm.md` — accepted; source `techniques/residual-normalization/pre-ln-rmsnorm.md`
- `pretrain-index/architecture/residual-normalization/residual-backout-subtraction.md` — accepted; source `techniques/residual-normalization/residual-backout-subtraction.md`
- `pretrain-index/architecture/residual-normalization/residual-skip-connections-and-unet-skips.md` — accepted; source `techniques/residual-normalization/residual-skip-connections-and-unet-skips.md`
- `pretrain-index/architecture/residual-normalization/sandwich-ln-and-peri-ln.md` — accepted; source `techniques/residual-normalization/sandwich-ln-and-peri-ln.md`
- `pretrain-index/architecture/residual-normalization/spectral-sphere-constrained-residuals.md` — accepted; source `techniques/residual-normalization/spectral-sphere-constrained-residuals.md`
- `pretrain-index/architecture/residual-normalization/zero-centered-rmsnorm.md` — accepted; source `techniques/residual-normalization/zero-centered-rmsnorm.md`

### memory-and-scaling

- `pretrain-index/architecture/memory-and-scaling/bigram-hash-sign-trick.md` — accepted; source `techniques/memory-and-scaling/bigram-hash-sign-trick.md`
- `pretrain-index/architecture/memory-and-scaling/cross-layer-kv-sharing-yoco-cla.md` — accepted; source `techniques/memory-and-scaling/cross-layer-kv-sharing-yoco-cla.md`
- `pretrain-index/architecture/memory-and-scaling/engram-and-hashed-ngram-memory.md` — accepted; source `techniques/memory-and-scaling/engram-and-hashed-ngram-memory.md`
- `pretrain-index/architecture/memory-and-scaling/looped-latent-depth-transformers.md` — accepted; source `techniques/memory-and-scaling/looped-latent-depth-transformers.md`
- `pretrain-index/architecture/memory-and-scaling/memory-grafting-offline-conditional-memory.md` — accepted; source `techniques/memory-and-scaling/memory-grafting-offline-conditional-memory.md`
- `pretrain-index/architecture/memory-and-scaling/memory-layers-at-scale.md` — accepted; source `techniques/memory-and-scaling/memory-layers-at-scale.md`
- `pretrain-index/architecture/memory-and-scaling/mixture-of-depths-mod.md` — accepted; source `techniques/memory-and-scaling/mixture-of-depths-mod.md`
- `pretrain-index/architecture/memory-and-scaling/mixture-of-recursions-mor.md` — accepted; source `techniques/memory-and-scaling/mixture-of-recursions-mor.md`
- `pretrain-index/architecture/memory-and-scaling/peer-product-key-million-experts.md` — accepted; source `techniques/memory-and-scaling/peer-product-key-million-experts.md`
- `pretrain-index/architecture/memory-and-scaling/per-layer-embeddings-ple.md` — accepted; source `techniques/memory-and-scaling/per-layer-embeddings-ple.md`
- `pretrain-index/architecture/memory-and-scaling/ultramem-sparse-memory-networks.md` — accepted; source `techniques/memory-and-scaling/ultramem-sparse-memory-networks.md`

### initialization-parametrization

- `pretrain-index/architecture/initialization-parametrization/fixup-rezero-and-smallinit.md` — accepted; source `techniques/initialization-parametrization/fixup-rezero-and-smallinit.md`
- `pretrain-index/architecture/initialization-parametrization/hyperp-hypersphere-parameterization.md` — accepted; source `techniques/initialization-parametrization/hyperp-hypersphere-parameterization.md`
- `pretrain-index/architecture/initialization-parametrization/mup-and-completep.md` — accepted; source `techniques/initialization-parametrization/mup-and-completep.md`
- `pretrain-index/architecture/initialization-parametrization/u-mup-unit-scaled-parametrization.md` — accepted; source `techniques/initialization-parametrization/u-mup-unit-scaled-parametrization.md`
- `pretrain-index/architecture/initialization-parametrization/xavier-kaiming-gpt2-residual-init.md` — accepted; source `techniques/initialization-parametrization/xavier-kaiming-gpt2-residual-init.md`

## Exclusions

**None.** All 91 assigned files were reviewed and mirrored. There are no excluded files and therefore no exclusion-specific reasons to record. In particular, no external paper, figure, dataset, weight, checkpoint, or non-permissive code artifact was included.

## Validation results

- Source HEAD verified as `43d662b513b47cb68180d7b075171f3bba807f06`; the source working tree was clean before copying and was not modified.
- Assigned-file enumeration and review: **91/91** files reviewed; no unreviewed file copied.
- YAML/frontmatter: **91/91** parsed with PyYAML; opening/closing delimiters, required fields, filename IDs, and category values passed.
- Byte-for-byte source/destination comparison: **91/91** passed.
- Python syntax: **91/91** `python` fenced snippets passed `ast.parse`; code was not executed.
- Embedded-artifact review: **0** Markdown images/base64 payloads found; forbidden artifact suffix scan found **0** files.
- Local Markdown links in technique files: **0** actual links after excluding fenced/inline code; metadata local links were checked separately and passed. External URLs were not fetched.
- `python validate_mirror.py mirror-drafts/architecture`: **MIRRORED_TECHNIQUE_FILES 91; ERRORS 0**.
- Mirror audit validation: **MIRRORED_TECHNIQUE_FILES 91; ERRORS 0**.
- Generic archive validators were also run. Their three reported “broken links” are Python subscript expressions inside code, not Markdown links; the code-aware link check passed. Their archive-specific `MISSING_RIGHTS 0` and `CSV_MISSING` findings concern separate archive-wide contribution rules, not this CC0 file mirror.
- No dependencies were installed and no artifacts were downloaded.

## Unresolved issues / limits

No known local mirror integrity issue remains; external citation and third-party license review remains outside this contribution's scope. The originality review used full-file inspection, clean-room labels, and the repository's CC0 statement; external source bodies were not downloaded for independent line-by-line plagiarism comparison. Linked papers, repositories, datasets, and other external materials were not downloaded or independently re-licensed because external downloads were prohibited; they remain citations only and are not included in this contribution. Technical claims and source locators were not independently re-verified. Generic archive-wide maintainer-authorization and CSV checks remain separate archive-level review items and were not used to alter this mirror.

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

- `python validate_mirror.py .`: `MIRRORED_TECHNIQUE_FILES 91; ERRORS 0`.
- `python validate_deep_research.py .`: `BROKEN_LOCAL_LINKS 0`, `LOCAL_OR_DRAFT_HYGIENE 0`, `MISSING_RIGHTS 0`, `MODEL_OR_BINARY_ARTIFACTS 0`.
- `CSV_MISSING` is an archive-wide finding and is separate from mirror validation.

## External verification limits

- External papers, repositories, datasets, and source bodies were not downloaded. Copied-paper-text absence, third-party code originality, external licenses, technical claims, and source locators cannot be independently certified. Local scans found no obvious copied-from markers, abstract headings, blockquotes, license headers, or artifact loaders, but this is not plagiarism verification. Maintainer authorization and historical clean-state claims remain externally unverified; current source HEAD and cleanliness were verified.
