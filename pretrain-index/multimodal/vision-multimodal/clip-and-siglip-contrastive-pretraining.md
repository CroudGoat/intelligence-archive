---
id: clip-and-siglip-contrastive-pretraining
name: Language-Image Contrastive Pre-training (CLIP InfoNCE → SigLIP / SigLIP 2 Sigmoid Loss)
category: vision-multimodal
modalities:
  - vision
  - multimodal
era: 2021
summary: "Aligns vision and text encoders on billions of image-caption pairs; SigLIP replaces CLIP's global-batch softmax InfoNCE with independent pairwise binary sigmoid loss, removing massive All-Gather normalization bottlenecks and scaling cleanly from small batches to 1M batch sizes."
optimizes:
  - sample-efficiency
  - systems-throughput
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - CLIP
  - SigLIP
  - SigLIP 2
  - Sigmoid Contrastive Loss
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - oom-activation-memory
  - low-mfu
edges:
  requires:
    - vit-and-navit-native-resolution
  synergizes_with:
    - qk-norm
    - lion-sign-momentum
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Learning Transferable Visual Models From Natural Language Supervision: CLIP (Radford et al., OpenAI)"
    date: "2021-03"
    scale:
      params_total: "ViT-L/14 (~428M, 400M image-text pairs, batch=32,768)"
      precision: "fp16"
    outcome: positive
    metric: "zeroshot_imagenet_transfer"
    delta: "Unlocked 76.2% zero-shot ImageNet accuracy without labeled training data and established the standard vision encoder backbone for VLM pre-training"
    notes: "Softmax InfoNCE requires computing the full B x B cross-device similarity matrix, making memory O(B^2) and hurting small-batch efficiency."
    source_url: "https://arxiv.org/abs/2103.00020"
    locator: "Section 2-3, Table 1, Figure 1"
  - source_label: "Sigmoid Loss for Language Image Pre-Training: SigLIP (Zhai et al., Google, ICCV 2023)"
    date: "2023-03"
    scale:
      params_total: "ViT-B/16 -> So400m/14 (WebLI, batch=4K to 1M)"
      precision: "bf16"
    outcome: positive
    metric: "imagenet_zeroshot_and_batch_efficiency"
    delta: "Outperformed CLIP InfoNCE decisively at moderate batch sizes (4K-32K) while enabling memory-efficient chunked ring computation up to 1M batch size (saturated around ~32K batch size!)"
    notes: "Crucial initialization detail: initialize temperature t=10.0 and negative bias b=-10.0 so step-0 loss is NOT overwhelmed by the B*(B-1) negative pairs!"
    source_url: "https://doi.org/10.1109/iccv51070.2023.01100"
    locator: "Section 3-4, Figure 1-3"
  - source_label: "SigLIP 2 (Tschannen et al., Google DeepMind)"
    date: "2025-02"
    scale:
      params_total: "ViT-B/L/So400m/g (NaViT native-res)"
      precision: "bf16"
    outcome: positive
    metric: "dense_localization_ocr_and_vlm_transfer"
    delta: "Added decoder captioning (LocCa), self-distillation (DINO-style), and online data curation on top of SigLIP sigmoid loss—eliminating CLIP/SigLIP's traditional weakness on dense localization, counting, and fine-grained OCR"
    notes: "Standard vision encoder choice inside Gemma 3 and leading 2025-2026 open VLMs."
    source_url: "https://arxiv.org/abs/2502.14786"
    locator: "Section 2-4, Table 1-3"
sources:
  - title: "Learning Transferable Visual Models From Natural Language Supervision"
    url: "https://arxiv.org/abs/2103.00020"
    kind: paper
  - title: "Sigmoid Loss for Language Image Pre-Training"
    url: "https://doi.org/10.1109/iccv51070.2023.01100"
    kind: paper
  - title: "SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features"
    url: "https://arxiv.org/abs/2502.14786"
    kind: paper
---

## Mechanism

CLIP computes symmetric cross-entropy over the `B × B` cosine similarity matrix `S = exp(t) * (I @ T^T)`, requiring global row- and column-wise `logsumexp` across all GPUs. **SigLIP** treats every `(image_i, text_j)` pair as an independent binary logistic classification problem (`y_ij = +1` on the diagonal, `-1` off-diagonal):

```
L_SigLIP = -(1 / B) * sum_{i,j} log( sigmoid( y_ij * (exp(t) * (v_i · u_j) + b) ) )
```

Because there is **no global softmax denominator**, each GPU computes its local block and swaps text embeddings around a cheap ring (zero `O(B^2)` global All-Gather!), and small-to-medium batches (`4K–16K`) converge dramatically faster than InfoNCE. **SigLIP 2** fuses this sigmoid loss with generative captioning + self-distillation so dense patch features match `dinov2-self-distillation-vision` while keeping full language alignment.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn.functional as F

def siglip_loss(img_emb: torch.Tensor, txt_emb: torch.Tensor, log_t: torch.Tensor, bias: torch.Tensor):
    # img_emb, txt_emb: [B, D] L2-normalized; init log_t = log(10.0), bias = -10.0 (MANDATORY!)
    logits = (img_emb.float() @ txt_emb.float().T) * log_t.float().exp().clamp(max=100.0) + bias.float()
    B = logits.size(0)
    labels = 2.0 * torch.eye(B, device=logits.device) - 1.0  # +1 diag, -1 off-diag
    return -F.logsigmoid(labels * logits).sum() / B
```

## Hyperparameter Knobs & Safe Defaults

- **Mandatory initial bias `b = -10.0` and `t = log(10.0)`:** With `B = 32,768`, there are `32,767×` more negative pairs than positives! Initializing `b = 0.0` causes an explosive negative-pair gradient shock on step 1 that kills convergence permanently!
- **Clamp `exp(log_t) <= 100.0`:** Prevents temperature runaway and logit explosion late in training (same failure mode as attention logit explosion!).
- **Batch size knee:** SigLIP saturates cleanly around **`B = 32,768`** (beyond 32K gives minimal extra gain, unlike InfoNCE which benefits from larger negative pools).

## 100-Step Smoke Test

- Verify step-0 `bias = -10.0` and `exp(log_t) = 10.0`, confirm diagonal cosine similarities climb smoothly above `0.25–0.40` while off-diagonal similarities stay near `0.0`, and check `exp(log_t)` never diverges past `100`.

## Tradeoffs, Failure Modes & Scale Behavior

- Pure contrastive encoders (CLIP / SigLIP-1) behave like "bags of semantic concepts"—strong on zero-shot classification, weaker on exact spatial geometry, counting, and fine-grained localization unless augmented with dense self-distillation + captioning (**SigLIP 2**) or fused with `dinov2-self-distillation-vision` features!
