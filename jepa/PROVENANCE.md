# Provenance — JEPA and self-supervised predictive representation learning

## Archive inputs and contribution scope

- Primary research input, inspected read-only: the JEPA research report. Its source table records arXiv searches performed on **2026-12-20** and distinguishes full-PDF inspection from abstract/introduction inspection.
- Required rights wording, inspected read-only: the archive's standard rights template.
- This folder contains original prose and one original archive example. **No upstream code, data, weights, checkpoints, or model artifacts are vendored.** The example uses only deterministic synthetic vectors.
- This contribution does not modify the intelligence archive or any upstream repository, and it does not assert a new benchmark result.

## Primary sources, exact version pins, and verification depth

The versioned links below were checked against the arXiv abstract pages on **2026-12-20**. For papers with multiple versions, the pin is the latest version shown on that abstract page when checked; the v1 date is also recorded where available. These metadata checks are not a claim that every section was diffed between versions. The deeper inspection depths are those recorded by the supplied primary research report, not a fresh full-text audit for this folder.

| Topic and claims used | Primary source and exact pin | Verification depth | License notice displayed on the abstract page |
|---|---|---|---|
| I-JEPA: context/target/predictor roles, multi-block masking, L2 latent loss, EMA target, collapse controls, downstream evaluation, ImageNet results | Assran et al., *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*, [arXiv:2301.08243v3](https://arxiv.org/abs/2301.08243v3). v1 submitted 2023-01-19; v3 last revised 2023-04-13. Canonical ID: [2301.08243](https://arxiv.org/abs/2301.08243). | Supplied report: exact-title arXiv search resolved the ID; full PDF inspected for method, ablations, evaluation, and App. A–B. This folder rechecked abstract metadata/version/license only. | [arXiv nonexclusive distribution license 1.0](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) |
| Original V-JEPA: video tubelets, spatiotemporal masks, L1 feature prediction, stop-gradient/EMA, VideoMix2M, attentive probing, pixels-versus-features ablation | Bardes et al., *Revisiting Feature Prediction for Learning Visual Representations from Video*, [arXiv:2404.08471v1](https://arxiv.org/abs/2404.08471v1). v1 submitted 2024-02-15. Canonical ID: [2404.08471](https://arxiv.org/abs/2404.08471). | Supplied report: exact-title and ID searches resolved the same paper; full PDF inspected, including §3 and App. C/D. This folder rechecked abstract metadata/version/license only. | [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) |
| V-JEPA 2: scaled image/video pretraining, action-free masked latent prediction, 3D RoPE, V-JEPA 2-AC action/proprioception-conditioned rollouts and planning | Assran et al., *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*, [arXiv:2506.09985v1](https://arxiv.org/abs/2506.09985v1). v1 submitted 2025-06-11. Canonical ID: [2506.09985](https://arxiv.org/abs/2506.09985). | Supplied report: exact-title arXiv search resolved the ID; full PDF inspected for §§2–7 and appendices. This folder rechecked abstract metadata/version/license only. The pretraining optimizer name remains an explicit gap. | [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) |
| V-JEPA 2.1: dense prediction on visible and masked tokens, deep self-supervision, multimodal tokenizers, scaling | Mur-Labadia et al., *V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning*, [arXiv:2603.14482v3](https://arxiv.org/abs/2603.14482v3). v1 submitted 2026-03-15; v3 last revised 2026-06-11. Canonical ID: [2603.14482](https://arxiv.org/abs/2603.14482). | Supplied report: exact-title arXiv search resolved the ID; **abstract and introduction only** inspected. This folder rechecked abstract metadata/version/license only; no detailed recipe was reviewed. | [Creative Commons Attribution-NonCommercial-NoDerivatives 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) |
| SimCLR comparison: augmentation-defined views, NT-Xent negatives, projection head, representation before the head | Chen et al., *A Simple Framework for Contrastive Learning of Visual Representations*, [arXiv:2002.05709v3](https://arxiv.org/abs/2002.05709v3). v1 submitted 2020-02-13; v3 last revised 2020-07-01. Canonical ID: [2002.05709](https://arxiv.org/abs/2002.05709). | Supplied report: exact-title arXiv search resolved the ID; PDF inspected for projection head, augmentations, loss, and evaluation. This folder rechecked abstract metadata/version/license only. | [arXiv nonexclusive distribution license 1.0](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) |
| MAE comparison: visible-patch encoder, lightweight pixel decoder, masked-patch MSE, masking and augmentation | He et al., *Masked Autoencoders Are Scalable Vision Learners*, [arXiv:2111.06377v3](https://arxiv.org/abs/2111.06377v3). v1 submitted 2021-11-11; v3 last revised 2021-12-19. Canonical ID: [2111.06377](https://arxiv.org/abs/2111.06377). | Supplied report: exact-title arXiv search resolved the ID; PDF inspected for architecture, pixel loss, masking, augmentations, and optimization. This folder rechecked abstract metadata/version/license only. | [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) |

The supplied report's exact-title and ID-search URLs remain the identifier-resolution trail; the versioned abstract URLs above are direct primary-source links. No repository commit, dataset release, checkpoint, or weight version is pinning this folder because no such upstream artifact is included or used.

## Verification limits and unresolved issues

- **V-JEPA 2 optimizer gap:** the supplied report confirmed a warmup–constant–cooldown schedule, 252K iterations, global batch 3072, fixed EMA coefficient 0.99925, and weight decay 0.04 in the reviewed recipe, but did **not** verify the pretraining optimizer name in the inspected sections. This folder deliberately leaves that name unresolved rather than inferring it from I-JEPA or original V-JEPA.
- **V-JEPA 2.1 recipe gap:** the supplied report inspected only the abstract and introduction. Dense/all-token prediction, deep self-supervision, multimodal tokenizers, and scaling are high-level claims; detailed optimization, augmentation, masking, tokenizer, and evaluation recipes remain unverified follow-up work.
- No independent training, reproduction, full-paper version diff, or audit of upstream code was performed for this folder. Cross-paper accuracy comparisons are system-level unless the supplied report identifies a matched ablation; dataset, architecture, resolution, probe, and compute differences matter.
- The arXiv version pins identify the abstract-page versions current at the metadata check. They do not retroactively certify that every inspected claim is identical in every earlier version.

## Original archive example

`examples/latent_prediction_demo.py` is **original archive code**, not upstream code. It is standard-library Python (verified with Python 3.13.17), runs offline, and generates its vectors with `random.Random(19)`. It illustrates a small context encoder, a stop-gradient target encoder, a predictor trained by latent MSE, and an EMA target update; it does not copy an upstream implementation or constitute a full JEPA/vision benchmark.

Verification command, run successfully on 2026-12-20:

```sh
python -B examples/latent_prediction_demo.py
```

Output:

```text
Original archive code; synthetic vectors only; no upstream implementation.
initial latent MSE: 0.048251
final latent MSE:   0.002693
target spread:      0.168797
EMA target lag:     0.009272
```

The script's assertions passed: final loss was below initial loss and target spread remained above the collapse diagnostic threshold. No network access, upstream data, upstream weights, or external Python packages were used.

## Upstream license limitations

- The license notices above are the notices displayed on the checked arXiv abstract pages. ArXiv open access is not treated as a reuse license, and no license is inferred for upstream repositories, datasets, checkpoints, weights, or model artifacts.
- V-JEPA 2.1 displays **CC BY-NC-ND 4.0**. This folder links and summarizes that paper at a high level; it does not copy figures or substantial text and does not assert permission for an adapted upstream artifact. The other displayed notices likewise remain with their upstream materials.
- Dataset names such as ImageNet, VideoMix2M, VideoMix22M, Droid, Kinetics, Something-Something, and related sources are mentioned only as research context. No dataset artifact or dataset license is included or asserted by this contribution.
- All upstream materials are linked, not vendored, and remain under their original licenses. The original example and prose are not represented as upstream-licensed code or text.

The following required rights section is reproduced verbatim from the archive's standard rights template:

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
