# Provenance — `vision-foundations`

Original archive topic prepared on **2026-12-20** from primary vision literature and official documentation. The README prose and `examples/patch_tokens_demo.py` were written for this folder. **No upstream code, data, weights, checkpoints, or model artifacts are vendored.** The example's data are synthetic and generated in memory at runtime.

## Research input and verification scope

- The source register distinguishes papers whose full-text PDFs were read from live arXiv abstract, bibliographic, DOI, and repository-metadata checks.
- The verification levels below are **inherited from that report**. This preparation pass did not independently download and reread every paper PDF, audit upstream repositories, or rerun the reported vision experiments. Repository links in the research report are reproducibility pointers, not evidence that repository code was audited.
- The report records that arXiv search returned exact results for ViT, RandAugment, and MAE. For several other papers it records only a live arXiv abstract-record check because subsequent arXiv search/API requests were rate-limited. Those cases are not described here as search-verified.
- No arXiv version number, repository commit, conference DOI, or license is inferred where the report does not supply one. Venue names and links below retain the report's pins.

## Primary sources and exact links

### Representation and architecture

1. **Kaiming He et al., “Deep Residual Learning for Image Recognition,” CVPR 2016.**  
   [Official CVF full-text page](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html); [DOI 10.1109/CVPR.2016.90](https://doi.org/10.1109/cvpr.2016.90); [arXiv:1512.03385](https://arxiv.org/abs/1512.03385).  
   **Verification recorded in the report:** full-text PDF read; live arXiv abstract record checked; arXiv search rate-limited; DOI metadata checked through Crossref. No arXiv version number is asserted.

2. **Alexey Dosovitskiy et al., “An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale,” ICLR 2021.**  
   [arXiv:2010.11929](https://arxiv.org/abs/2010.11929).  
   **Verification recorded in the report:** full-text arXiv PDF read; exact arXiv search result verified. The venue pin is ICLR 2021 as recorded in the report; no conference DOI is asserted.

### Supervised training and optimization API references

3. **PyTorch 2.16 official documentation:** [`CrossEntropyLoss`](https://docs.pytorch.org/docs/2.16/generated/torch.nn.CrossEntropyLoss.html), [`SGD`](https://docs.pytorch.org/docs/2.16/generated/torch.optim.SGD.html), and [`AdamW`](https://docs.pytorch.org/docs/2.16/generated/torch.optim.AdamW.html).  
   **Verification recorded in the report:** full official documentation retrieved. These pages pin the documented APIs used for raw-logit and optimizer terminology; they are not evidence that one optimizer is universally optimal.

### Self-supervised objectives

4. **Kaiming He et al., “Masked Autoencoders Are Scalable Vision Learners” (MAE), CVPR 2022.**  
   [Official CVF full-text page](https://openaccess.thecvf.com/content/CVPR2022/html/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.html); [DOI 10.1109/CVPR52688.2022.01553](https://doi.org/10.1109/cvpr52688.2022.01553); [arXiv:2111.06377](https://arxiv.org/abs/2111.06377).  
   **Verification recorded in the report:** full-text CVF PDF read; exact arXiv search result verified; DOI metadata checked through Crossref.

5. **Ting Chen et al., “A Simple Framework for Contrastive Learning of Visual Representations” (SimCLR), ICML 2020.**  
   [PMLR full-text page, volume 119](https://proceedings.mlr.press/v119/chen20j.html); [PMLR PDF](https://proceedings.mlr.press/v119/chen20j/chen20j.pdf); [arXiv:2002.05709](https://arxiv.org/abs/2002.05709).  
   **Verification recorded in the report:** full-text PMLR PDF read; live arXiv abstract record checked; arXiv search rate-limited. The PMLR volume/page pin is the venue version used here.

6. **Jean-Bastien Grill et al., “Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning” (BYOL), NeurIPS 2020.**  
   [arXiv:2006.07733](https://arxiv.org/abs/2006.07733).  
   **Verification recorded in the report:** full-text arXiv PDF read; live arXiv abstract record checked; arXiv search rate-limited. No venue DOI or arXiv version number is asserted.

7. **Xinlei Chen and Kaiming He, “Exploring Simple Siamese Representation Learning” (SimSiam), CVPR 2021.**  
   [Official CVF full-text page](https://openaccess.thecvf.com/content/CVPR2021/html/Chen_Exploring_Simple_Siamese_Representation_Learning_CVPR_2021_paper.html); [DOI 10.1109/CVPR46437.2021.01549](https://doi.org/10.1109/cvpr46437.2021.01549); [arXiv:2011.10566](https://arxiv.org/abs/2011.10566).  
   **Verification recorded in the report:** full-text CVF PDF read; live arXiv abstract record checked; arXiv search rate-limited; DOI metadata checked through Crossref.

### Vision-language training

8. **Alec Radford et al., “Learning Transferable Visual Models From Natural Language Supervision” (CLIP), ICML 2021.**  
   [PMLR full-text page, volume 139](https://proceedings.mlr.press/v139/radford21a.html); [PMLR PDF](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf); [arXiv:2103.00020](https://arxiv.org/abs/2103.00020).  
   **Verification recorded in the report:** full-text PMLR PDF read; live arXiv abstract record checked; arXiv search rate-limited. The PMLR volume/page pin is the venue version used here.

## Original archive example

- **File:** [`examples/patch_tokens_demo.py`](examples/patch_tokens_demo.py), also linked from the README.
- **Status:** **original archive code** written for this topic; no upstream implementation was copied.
- **Dependencies and data:** Python standard library only (`math`, `random`, and `typing`). It generates deterministic 8 × 8 × 1 synthetic images in memory and reads or saves no dataset.
- **What it demonstrates:** original non-overlapping HWC patch flattening in row-major order, a deliberately toy per-patch pooling projection, and a small two-class softmax classifier trained with cross-entropy and full-batch gradient descent. The pooling operation is not presented as a learned ViT embedding.
- **Verification command:** `python examples/patch_tokens_demo.py`.
- **Observed output on 2026-12-20:**

  ```text
  Original archive code: synthetic patches + supervised softmax
  images=24, image=8x8x1, patch=4x4, tokens/image=4, values/token=16
  initial: loss=0.693147, accuracy=50.00%
  final:   loss=0.006037, accuracy=100.00%
  ```

  The script also checks patch counts, token widths, and flattening order. The 100% result is a synthetic **training-set** optimization check, not held-out accuracy, a vision benchmark, or a reproduction of upstream results.

## Upstream license and reuse limitations

- Papers, documentation, repositories, datasets, and other third-party materials are **linked, not vendored**, and remain under their original terms. Public accessibility is not treated as a reuse license.
- ArXiv open access is not treated as a Creative Commons or other unrestricted reuse license. No paper figures, tables, or substantial text are republished in this folder; the prose is an original synthesis with attribution.
- The research report's repository-metadata checks are not license-file audits. This folder asserts no upstream repository license and supplies no repository commit pin because none was needed for the original prose or example. Any future reuse of upstream code, data, weights, or artifacts requires a separate review of the exact source revision, license, notices, and dataset or model terms.
- Publisher and documentation pages may have separate terms. No license grant is inferred from a CVF, PMLR, DOI, arXiv, PyTorch, or repository link.
- The synthetic dataset and the original example are not upstream artifacts. Nothing in this folder relicenses third-party materials under the archive license.

## Remaining verification limits

- Full-text versus abstract/metadata status is reported from the supplied research brief rather than represented as a fresh independent audit in this preparation pass.
- The arXiv rate-limit qualifications recorded for ResNet, SimCLR, BYOL, SimSiam, and CLIP remain source-verification limitations; no search verification is claimed for those records.
- No upstream repository code, dataset, checkpoint, or model artifact was audited or included. No real-image training run or benchmark reproduction was performed; only the original offline synthetic example was executed.
- This folder contains original archive content; upstream projects remain external.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
