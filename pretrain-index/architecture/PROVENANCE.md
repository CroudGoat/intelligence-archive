# Provenance — pretrain-index architecture mirror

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
- **Exclusions:** 45 assigned files were excluded for the confirmed reasons listed below; the remaining 46 files were included.

## Category accounting

| Category | Assigned | Mirrored | Excluded |
|---|---:|---:|---:|
| `attention-mechanisms` | 19 | 12 | 7 |
| `positional-encoding` | 10 | 6 | 4 |
| `ffn-activations` | 6 | 4 | 2 |
| `moe-routing` | 13 | 7 | 6 |
| `subquadratic-hybrids` | 13 | 4 | 9 |
| `residual-normalization` | 14 | 6 | 8 |
| `memory-and-scaling` | 11 | 5 | 6 |
| `initialization-parametrization` | 5 | 2 | 3 |
| **Total** | **91** | **46** | **45** |

## Mirrored files

Each destination matches the checked-out source and the pinned source-commit blob after CRLF/LF normalization. Raw checkout line endings can differ; no content other than line endings was changed. Paths below are repository-relative; source paths are relative to the pinned source repository.

- `pretrain-index/architecture/attention-mechanisms/attention-sinks-and-quiet-softmax.md` — source `techniques/attention-mechanisms/attention-sinks-and-quiet-softmax.md`
- `pretrain-index/architecture/attention-mechanisms/compressed-hybrid-attention-csa-hca.md` — source `techniques/attention-mechanisms/compressed-hybrid-attention-csa-hca.md`
- `pretrain-index/architecture/attention-mechanisms/encoder-decoder-cross-attention.md` — source `techniques/attention-mechanisms/encoder-decoder-cross-attention.md`
- `pretrain-index/architecture/attention-mechanisms/exclusive-self-attention-xsa.md` — source `techniques/attention-mechanisms/exclusive-self-attention-xsa.md`
- `pretrain-index/architecture/attention-mechanisms/grouped-query-attention.md` — source `techniques/attention-mechanisms/grouped-query-attention.md`
- `pretrain-index/architecture/attention-mechanisms/indexcache-cross-layer-sparse-index-reuse.md` — source `techniques/attention-mechanisms/indexcache-cross-layer-sparse-index-reuse.md`
- `pretrain-index/architecture/attention-mechanisms/logit-softcapping.md` — source `techniques/attention-mechanisms/logit-softcapping.md`
- `pretrain-index/architecture/attention-mechanisms/mixture-of-block-attention-moba.md` — source `techniques/attention-mechanisms/mixture-of-block-attention-moba.md`
- `pretrain-index/architecture/attention-mechanisms/multi-head-latent-attention.md` — source `techniques/attention-mechanisms/multi-head-latent-attention.md`
- `pretrain-index/architecture/attention-mechanisms/qk-norm.md` — source `techniques/attention-mechanisms/qk-norm.md`
- `pretrain-index/architecture/attention-mechanisms/scalable-softmax-and-temp-scaling.md` — source `techniques/attention-mechanisms/scalable-softmax-and-temp-scaling.md`
- `pretrain-index/architecture/attention-mechanisms/tensor-product-attention-tpa.md` — source `techniques/attention-mechanisms/tensor-product-attention-tpa.md`
- `pretrain-index/architecture/positional-encoding/dynamic-yarn-window-warmup.md` — source `techniques/positional-encoding/dynamic-yarn-window-warmup.md`
- `pretrain-index/architecture/positional-encoding/longrope-non-uniform-extension.md` — source `techniques/positional-encoding/longrope-non-uniform-extension.md`
- `pretrain-index/architecture/positional-encoding/multimodal-rope-mrope.md` — source `techniques/positional-encoding/multimodal-rope-mrope.md`
- `pretrain-index/architecture/positional-encoding/nope-and-hybrid-irope.md` — source `techniques/positional-encoding/nope-and-hybrid-irope.md`
- `pretrain-index/architecture/positional-encoding/path-attention-householder-pe.md` — source `techniques/positional-encoding/path-attention-householder-pe.md`
- `pretrain-index/architecture/positional-encoding/t5-relative-position-bias.md` — source `techniques/positional-encoding/t5-relative-position-bias.md`
- `pretrain-index/architecture/ffn-activations/gelu-and-silu-smooth-activations.md` — source `techniques/ffn-activations/gelu-and-silu-smooth-activations.md`
- `pretrain-index/architecture/ffn-activations/parallel-transformer-blocks.md` — source `techniques/ffn-activations/parallel-transformer-blocks.md`
- `pretrain-index/architecture/ffn-activations/situ-glu-bounded-activation.md` — source `techniques/ffn-activations/situ-glu-bounded-activation.md`
- `pretrain-index/architecture/ffn-activations/swiglu-and-gated-ffns.md` — source `techniques/ffn-activations/swiglu-and-gated-ffns.md`
- `pretrain-index/architecture/moe-routing/aux-loss-free-moe-balancing.md` — source `techniques/moe-routing/aux-loss-free-moe-balancing.md`
- `pretrain-index/architecture/moe-routing/fine-grained-and-shared-experts-moe.md` — source `techniques/moe-routing/fine-grained-and-shared-experts-moe.md`
- `pretrain-index/architecture/moe-routing/global-batch-moe-load-balancing.md` — source `techniques/moe-routing/global-batch-moe-load-balancing.md`
- `pretrain-index/architecture/moe-routing/moe-aux-load-balance-loss.md` — source `techniques/moe-routing/moe-aux-load-balance-loss.md`
- `pretrain-index/architecture/moe-routing/relaymoe-ring-expert-routing.md` — source `techniques/moe-routing/relaymoe-ring-expert-routing.md`
- `pretrain-index/architecture/moe-routing/soft-moe-differentiable-routing.md` — source `techniques/moe-routing/soft-moe-differentiable-routing.md`
- `pretrain-index/architecture/moe-routing/zero-computation-null-experts-moe.md` — source `techniques/moe-routing/zero-computation-null-experts-moe.md`
- `pretrain-index/architecture/subquadratic-hybrids/gated-linear-attention-gla.md` — source `techniques/subquadratic-hybrids/gated-linear-attention-gla.md`
- `pretrain-index/architecture/subquadratic-hybrids/hyena-and-shortconv-hybrids.md` — source `techniques/subquadratic-hybrids/hyena-and-shortconv-hybrids.md`
- `pretrain-index/architecture/subquadratic-hybrids/lightning-attention-linear.md` — source `techniques/subquadratic-hybrids/lightning-attention-linear.md`
- `pretrain-index/architecture/subquadratic-hybrids/rwkv-7-goose.md` — source `techniques/subquadratic-hybrids/rwkv-7-goose.md`
- `pretrain-index/architecture/residual-normalization/dynamic-tanh-and-derf-norm-free.md` — source `techniques/residual-normalization/dynamic-tanh-and-derf-norm-free.md`
- `pretrain-index/architecture/residual-normalization/layerscale-cait.md` — source `techniques/residual-normalization/layerscale-cait.md`
- `pretrain-index/architecture/residual-normalization/multi-head-attention-residuals-mhar.md` — source `techniques/residual-normalization/multi-head-attention-residuals-mhar.md`
- `pretrain-index/architecture/residual-normalization/ngpt-hyperspherical-transformer.md` — source `techniques/residual-normalization/ngpt-hyperspherical-transformer.md`
- `pretrain-index/architecture/residual-normalization/pre-ln-rmsnorm.md` — source `techniques/residual-normalization/pre-ln-rmsnorm.md`
- `pretrain-index/architecture/residual-normalization/zero-centered-rmsnorm.md` — source `techniques/residual-normalization/zero-centered-rmsnorm.md`
- `pretrain-index/architecture/memory-and-scaling/cross-layer-kv-sharing-yoco-cla.md` — source `techniques/memory-and-scaling/cross-layer-kv-sharing-yoco-cla.md`
- `pretrain-index/architecture/memory-and-scaling/looped-latent-depth-transformers.md` — source `techniques/memory-and-scaling/looped-latent-depth-transformers.md`
- `pretrain-index/architecture/memory-and-scaling/memory-layers-at-scale.md` — source `techniques/memory-and-scaling/memory-layers-at-scale.md`
- `pretrain-index/architecture/memory-and-scaling/peer-product-key-million-experts.md` — source `techniques/memory-and-scaling/peer-product-key-million-experts.md`
- `pretrain-index/architecture/memory-and-scaling/ultramem-sparse-memory-networks.md` — source `techniques/memory-and-scaling/ultramem-sparse-memory-networks.md`
- `pretrain-index/architecture/initialization-parametrization/fixup-rezero-and-smallinit.md` — source `techniques/initialization-parametrization/fixup-rezero-and-smallinit.md`
- `pretrain-index/architecture/initialization-parametrization/mup-and-completep.md` — source `techniques/initialization-parametrization/mup-and-completep.md`

## Exclusions

**45 of 91 assigned files were excluded.**

- `attention-mechanisms/deepseek-sparse-attention-dsa.md` — Future-masked scores are followed by row-independent top-k selection, allowing future/-inf indices for early queries.
- `attention-mechanisms/differential-attention.md` — Documented 1-indexed lambda initialization is inconsistent with direct layer_idx use in the code.
- `attention-mechanisms/gated-attention.md` — The gate is applied only to SDPA output and cannot produce the claimed reduction in BOS/token-0 attention mass.
- `attention-mechanisms/native-sparse-attention-nsa.md` — The standalone Python fence uses torch without importing it.
- `attention-mechanisms/partial-key-offset-1layer-induction.md` — The shift lacks packed-document boundary masking despite the required document-reset behavior.
- `attention-mechanisms/sliding-window-and-hybrid-local-global-attention.md` — The standalone fence calls flash_attn_func while its import is commented out, causing NameError if executed.
- `attention-mechanisms/value-residual-learning.md` — Per-head lambda broadcasting aligns with the wrong tensor axis and can fail for ordinary attention shapes.
- `positional-encoding/absolute-sinusoidal-and-learned-pe.md` — Odd d_model produces mismatched cosine destination and computed column counts.
- `positional-encoding/alibi-linear-position-biases.md` — The generated slopes for three heads contradict the strictly decreasing global-order smoke test.
- `positional-encoding/partial-rope-fractional-rotation.md` — QK-norm equivalence does not hold with usual per-channel affine RMSNorm gains; rotation does not commute with them.
- `positional-encoding/rope-and-context-extension.md` — Casting cos/sin to the input dtype does not provide the promised FP32 rotation arithmetic for BF16 inputs.
- `ffn-activations/relu-squared-activation.md` — The claimed fixed 85–95% zero fraction conflicts with the file’s own initialization smoke test and is data-dependent.
- `ffn-activations/xielu-trainable-activation.md` — Only the negative branch is clamped, allowing the unselected positive branch to overflow and produce backward NaNs.
- `moe-routing/base-layers-linear-assignment-routing.md` — Independent argmax after approximate Sinkhorn does not enforce the claimed exact per-expert quotas.
- `moe-routing/dropless-moe-megablocks.md` — GPU counts are converted with tolist in the permutation path, contradicting the zero-synchronization smoke test.
- `moe-routing/expert-choice-routing.md` — The forward pass returns scattered expert output without adding flat_x, making unchosen tokens zero and contradicting the residual-skip claim.
- `moe-routing/global-router-token-drop-mitigation.md` — The function does not filter local_topk_idx assignments or implement the advertised drop-mitigation plan.
- `moe-routing/latent-moe-projected-experts.md` — Expert weights are allocated with torch.empty and never initialized; quantile also lacks the documented large-input guard.
- `moe-routing/moe-router-z-loss.md` — The almost-zero-force claim is false at all-zero logits; the derivative is nonzero.
- `subquadratic-hybrids/gated-deltanet-linear-attention.md` — The stated norm condition does not imply instability; normalized keys give non-expansive rather than strictly contractive updates.
- `subquadratic-hybrids/hybrid-ssm-transformer-interleaving.md` — The schedule can contain no full-attention layer when num_layers<attn_every, contradicting the always-place guarantee.
- `subquadratic-hybrids/kda-plus-symmetric-delta-gates.md` — The claimed universal O(sqrt(T)) state bound requires assumptions not established by non-expansive transitions and bounded writes.
- `subquadratic-hybrids/kimi-delta-attention-kda.md` — The stability and softplus/clamp claims do not follow from the shown eigenvalue and gate computations.
- `subquadratic-hybrids/mamba-2-structured-state-space.md` — The update omits dt despite projecting it, so the claimed Euler equivalence requires an undocumented convention.
- `subquadratic-hybrids/mamba-3-state-space.md` — Rotating B and C in opposite directions does not provide the claimed phase-cancellation/invariance for a real dot product.
- `subquadratic-hybrids/ssm-internal-rmsnorm-stabilization.md` — Normalization before dt_proj/softplus does not bound final Delta, and the smoke test logs the wrong quantity.
- `subquadratic-hybrids/test-time-training-ttt.md` — Gradients are computed at W0 rather than sequentially updated weights, invalidating the exact causal-SGD/parity claim.
- `subquadratic-hybrids/titans-and-miras-neural-memory.md` — Bounded momentum does not require alpha under the stated assumptions, contradicting the unconditional growth claim.
- `residual-normalization/attention-residuals-attnres.md` — Empty blocks with partial_block=None reaches torch.stack on an empty sequence.
- `residual-normalization/denseformer-depth-weighted-average.md` — The claimed factorial growth from all-one DWA weights does not follow from the shown recurrence.
- `residual-normalization/hyper-connections-mhc.md` — Spectral norm and finite Sinkhorn arguments do not prove strict signal conservation or an exact Birkhoff projection.
- `residual-normalization/post-ln-and-deepnorm.md` — Learned-affine RMSNorm does not strictly bound sublayer outputs or residual growth as claimed.
- `residual-normalization/residual-backout-subtraction.md` — With one block, backout_layer=-1 matches no loop index and silently disables the backout.
- `residual-normalization/residual-skip-connections-and-unet-skips.md` — The step-0 identity and baseline-loss claims are inconsistent with the stated lambda initialization and model output.
- `residual-normalization/sandwich-ln-and-peri-ln.md` — Casting before FP32 weight multiplication promotes the norm output and residual stream to FP32, contradicting the precision claim.
- `residual-normalization/spectral-sphere-constrained-residuals.md` — An untested hypothesis is presented as proving depth-independent Lipschitz bounds without sufficient assumptions.
- `memory-and-scaling/bigram-hash-sign-trick.md` — The forward pass creates fake/boundary bigrams and lacks the mandatory packed-document mask.
- `memory-and-scaling/engram-and-hashed-ngram-memory.md` — Position zero and packed document boundaries use fabricated/preceding-document tokens without the required mask.
- `memory-and-scaling/memory-grafting-offline-conditional-memory.md` — graft_vec is not detached, so the stated zero-gradient guarantee for offline bank tensors is not enforced.
- `memory-and-scaling/mixture-of-depths-mod.md` — Top-k spans future positions without a causal mask, and the block output is used as a delta without subtracting the selected input.
- `memory-and-scaling/mixture-of-recursions-mor.md` — The full shared block is evaluated before masking, so the claimed adaptive-compute savings are not implemented.
- `memory-and-scaling/per-layer-embeddings-ple.md` — Ordinary nn.Embedding tables default to sparse=False, contradicting the strictly sparse-gradient smoke test.
- `initialization-parametrization/hyperp-hypersphere-parameterization.md` — An exactly zero candidate has no sphere-projection guard and cannot attain the requested nonzero Frobenius radius.
- `initialization-parametrization/u-mup-unit-scaled-parametrization.md` — One forward scale cannot make forward and backward unit-variance for rectangular layers; a key constant remains unverified.
- `initialization-parametrization/xavier-kaiming-gpt2-residual-init.md` — Skipping ndim<2 parameters leaves biases, so exact identity residual/logit claims do not follow; the smoke test also conflicts with the default flag.

Excluded files were removed from the destination; the pinned source files were not modified.

## Validation results

- Mirror integrity: **46/46** files match after CRLF/LF normalization; **0 content discrepancies**.
- YAML frontmatter: **46/46** entries parsed with required fields and matching IDs; **0 errors**.
- Fenced Python: **46** blocks passed syntax compilation; **0 syntax errors**. Snippets were not executed.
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
