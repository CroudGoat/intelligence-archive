# Vision foundations

This topic connects image representation, architecture choice, and the training objective. The central design questions are what a model receives, what target it learns from, and how its output will be evaluated downstream.

## 1. From pixels to patch tokens

An image array is commonly shaped as height × width × channels (`H × W × C`): one channel for grayscale and three for RGB. Integer files often store values from 0 to 255, whereas a model usually receives floating-point values after scaling and normalization. A batch may use NCHW or NHWC layout depending on the framework. Channel order, layout, and normalization must agree with the checkpoint being used; copying preprocessing between models can silently change the input distribution.

For a patch-based ViT, choose a square patch size `P` and tile the image without overlaps. Flattening each `P × P` patch yields `P²C` values; a learned linear projection then maps that vector to a `D`-dimensional token. Position information and, optionally, a class token are added. For a 224 × 224 RGB image with 16 × 16 patches, the patch grid contains 196 tokens, or 197 when a class token is included.

Reducing `P` preserves detail but lengthens the token sequence. Because standard attention compares token pairs, interaction cost and memory grow approximately quadratically with sequence length. Increasing `P` shortens the sequence but can lose fine detail. A patch grid does not remove the need for positional information.

## 2. CNN and ViT trade-offs

| Property | Convolutional network | Vision Transformer |
|---|---|---|
| Input structure | Spatial feature maps processed by shared local kernels | A sequence of projected patch vectors |
| Inductive bias | Locality, weight sharing, and translation equivariance; hierarchical downsampling | Global token interaction with positional information rather than a convolution-local prior |
| Context | Receptive fields grow through layers and downsampling | Any pair of tokens can interact in an attention layer |
| Compute concern | Cost depends on spatial size, kernel size, and channel count | Token projections and MLPs plus attention over token pairs |
| Adaptation concern | Deep plain stacks can be difficult to optimize without suitable shortcuts | Data and regularization matter; higher-resolution adaptation may require position-embedding interpolation |

These are different design biases, not a simple old-versus-new ranking. A convolutional backbone is a useful data-efficient baseline, while a ViT can use global context but must learn much of the spatial structure from its training data. Hybrid models combine convolutional feature extraction with transformer processing. For [ResNet](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html) and [ViT](https://arxiv.org/abs/2010.11929), compare architectures at matched data, resolution, and compute budgets rather than relying on architecture labels alone.

## 3. Supervised classification workflow

A practical labeled-classification experiment should:

1. **Create train, validation, and test splits before augmentation.** Keep the test set untouched until final evaluation, and augment only training examples with label-preserving transforms.
2. **Train on logits with cross-entropy.** For `K` classes, the model emits `K` raw scores per example. The loss encourages the true class score to dominate the others; applying softmax twice is a common API mistake.
3. **Tune the optimization budget.** SGD with momentum is an established convolutional baseline, while AdamW is a common transformer choice. Learning rate, batch size, weight decay, and schedule should be tuned for the actual model and dataset rather than copied as universal defaults.
4. **Check generalization.** Use validation data for model selection and held-out data for final metrics. Depending on the task, inspect per-class errors, confusion, calibration, and robustness in addition to overall accuracy.
5. **Measure adaptation.** For a pretrained representation, compare a frozen linear probe with full fine-tuning. The two results answer different questions about representation quality and adaptability.

Start with a small CNN and a ViT on the same split, augmentation policy, and evaluation protocol. Random resized crops, flips, and mild color changes are reasonable candidates only when they preserve the label. Excess augmentation and weight decay can underfit just as insufficient regularization can overfit. Larger batches improve throughput but reduce updates per epoch and may require learning-rate retuning; mixed precision also needs numerical checks. Historical optimizer settings in papers are experiment-specific starting points, not guaranteed best practices.

## 4. Self-supervised objectives are not interchangeable

Self-supervised training derives its target from the image itself. The important distinctions are what is predicted, which examples count as positive or negative, and what prevents a trivial constant representation.

| Objective | Training signal | Practical trade-off |
|---|---|---|
| **MAE** | Mask image patches, encode the visible patches, and use a lightweight decoder to reconstruct missing pixels. The reconstruction error is computed on masked patches. | High masking can remove redundancy and reduce encoder work, but the ratio must suit the data and patch size. Pixel reconstruction also spends capacity on low-level detail. The [MAE paper](https://openaccess.thecvf.com/content/CVPR2022/html/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.html) reports roughly 75% masking in its main design. |
| **SimCLR** | Treat two augmented views of one image as a positive pair, use the remaining views in the minibatch as negatives, and optimize a temperature-scaled contrastive loss on normalized projections. | View augmentations strongly affect what semantics are learned. More negatives usually require a larger batch, increasing memory and computation. The [SimCLR paper](https://proceedings.mlr.press/v119/chen20j.html) is the primary reference. |
| **BYOL / SimSiam** | Use positive-only prediction through an asymmetric predictor and target pathway instead of explicit negatives. BYOL uses an exponential moving-average target network; SimSiam uses stop-gradient and network asymmetry without a momentum encoder. | Positive similarity alone can collapse to constant outputs. The predictor, stop-gradient, EMA, or other anti-collapse design should not be removed without a stability test. See [BYOL](https://arxiv.org/abs/2006.07733) and [SimSiam](https://openaccess.thecvf.com/content/CVPR2021/html/Chen_Exploring_Simple_Siamese_Representation_Learning_CVPR_2021_paper.html). |

Choose among these methods by downstream task and available compute, not by pretraining loss alone. A falling loss can coexist with collapsed or useless features. Inspect embedding variation and downstream probes, and evaluate both a frozen linear classifier and fine-tuning. For contrastive methods, tune view strength and batch size together; for reconstruction methods, tune masking difficulty together with patch size.

## 5. CLIP-style vision-language training

CLIP-style training uses aligned image–text pairs instead of a fixed image-class label set. Separate image and text encoders map each pair into a shared embedding space. Within a minibatch of `N` pairs, normalized embeddings produce an `N × N` similarity matrix; the diagonal contains the matched pairs. A learned scale and symmetric cross-entropy train both image-to-text and text-to-image retrieval, as described in the [CLIP paper](https://proceedings.mlr.press/v139/radford21a.html).

This objective supports retrieval and zero-shot classification through natural-language class descriptions. It also imports caption noise, dataset coverage problems, linguistic and demographic bias, and sensitivity to prompt wording. The similarity matrix adds batch-dependent memory, and two encoders increase training cost. Larger batches provide more contrastive examples but are not free.

Treat embedding cosine similarity as a ranking score, not automatically as a calibrated probability. Validate prompt wording and per-class behavior, audit paired data, and report zero-shot results separately from supervised fine-tuning. Consistent preprocessing and tokenization with the chosen checkpoint are essential.

## 6. Original archive example

[`examples/patch_tokens_demo.py`](examples/patch_tokens_demo.py) is **original archive code** written for this topic. It uses only the Python standard library and deterministic synthetic data, so it runs offline. The script extracts non-overlapping patches from an `H × W × C` nested-list image, flattens each patch into a token vector, pools each token into a toy feature, and trains a small two-class softmax classifier with cross-entropy and full-batch gradient descent.

From this directory, run:

```sh
python examples/patch_tokens_demo.py
```

The demonstration checks that training loss decreases and synthetic training accuracy reaches 100%. That result verifies only the toy optimization path; it is not a vision benchmark or a reproduction of an upstream implementation. No upstream code, data, weights, checkpoints, or model artifacts are included.

See [PROVENANCE.md](PROVENANCE.md) for primary-source pins, verification levels, license limitations, and reuse terms.
