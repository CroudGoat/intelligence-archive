---
id: pretraining-logit-distillation
name: Online Logit Distillation & Pruning-Plus-Distillation During Pre-training (Minitron / Gemma 2)
category: model-growth-transfer
modalities:
  - text
  - vision
  - multimodal
era: 2024
summary: "Trains a smaller student model using soft next-token probability distributions (KL divergence) from a much larger pre-trained teacher—optionally initialized by structured pruning of the teacher (Minitron)—dramatically surpassing from-scratch small models at a fraction of the token budget."
optimizes:
  - sample-efficiency
  - downstream-inference
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Pre-training Distillation
  - Gemma 2 Distillation
  - Minitron Pruning + Distillation
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - overtraining-inference-optimal-scaling
    - bpe-and-vocab-scaling
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Distilling the Knowledge in a Neural Network (Hinton et al., 2015)"
    date: "2015-03"
    scale:
      params_total: "Ensembles -> single compact networks (MNIST & speech)"
      precision: "fp32"
    outcome: positive
    metric: "soft_target_generalization"
    delta: "Formalized temperature-scaled soft-target KL knowledge distillation, transferring dark knowledge from large teacher ensembles into smaller student models"
    notes: "Foundational precursor to modern LLM online pre-training logit distillation."
    source_url: "https://arxiv.org/abs/1503.02531"
    locator: "Section 2-4"
  - source_label: "Gemma 2 Technical Report (Google DeepMind — 2B & 9B Distilled from 27B+)"
    date: "2024-08"
    scale:
      params_total: "2B (2T tok) & 9B (8T tok) student"
      precision: "bf16"
    outcome: positive
    metric: "downstream_benchmarks_vs_scratch"
    delta: "Training 2B and 9B students with teacher next-token logits instead of pure one-hot ground truth yielded dramatically stronger MMLU/reasoning scores than training identical architectures from scratch on the same tokens"
    notes: "Soft teacher probabilities give the student dense gradient signal over all plausible continuations (dark knowledge) rather than a single noisy one-hot target."
    source_url: "https://arxiv.org/abs/2408.00118"
    locator: "Section 2.2, Table 2"
  - source_label: "Compact Language Models via Pruning and Knowledge Distillation (Muralidharan et al., NVIDIA, NeurIPS 2024)"
    date: "2024-07"
    scale:
      params_total: "15B -> 8B / 4B"
      tokens: "94B-380B recovery tokens"
      precision: "bf16"
    outcome: positive
    metric: "compute_savings_and_mmlu"
    delta: "Structured width+depth pruning followed by logit-only KL distillation achieved up to 16% higher MMLU and 40x fewer training tokens than pre-training a 4B/8B model from scratch"
    notes: "Key ablation: pure forward-KL logit distillation beat mixing hard CE + KL, and width pruning beat depth pruning for single-axis reduction."
    source_url: "https://arxiv.org/abs/2407.14679"
    locator: "Abstract, Section 3-5, Table 1-4"
  - source_label: "LLM Pruning and Distillation in Practice: The Minitron Approach (Sreenivas et al., NVIDIA, 2024)"
    date: "2024-08"
    scale:
      params_total: "Llama 3.1 8B -> 4B & Mistral NeMo 12B -> 8B"
      precision: "bf16"
    outcome: positive
    metric: "practical_pruning_and_teacher_correction"
    delta: "Extended Minitron to Llama 3.1 8B -> 4B and Mistral NeMo 12B -> 8B with Teacher Correction and practical width-vs-depth pruning recipes"
    notes: "Companion follow-up to arXiv:2407.14679 detailing Teacher Correction when recovery data differs from the teacher's original pre-training corpus."
    source_url: "https://arxiv.org/abs/2408.11796"
    locator: "Abstract & Teacher Correction Section"
sources:
  - title: "Distilling the Knowledge in a Neural Network"
    url: "https://arxiv.org/abs/1503.02531"
    kind: paper
  - title: "Compact Language Models via Pruning and Knowledge Distillation"
    url: "https://arxiv.org/abs/2407.14679"
    kind: paper
  - title: "LLM Pruning and Distillation in Practice: The Minitron Approach"
    url: "https://arxiv.org/abs/2408.11796"
    kind: paper
  - title: "Gemma 2: Improving Open Language Models at a Practical Size"
    url: "https://arxiv.org/abs/2408.00118"
    kind: report
---

## Mechanism

One-hot next-token cross-entropy tells the student only which single token appeared in the corpus, hiding the entire distribution of valid synonyms, reasoning steps, and calibrated uncertainties. **Pre-training Logit Distillation** runs a frozen larger teacher (which must share the exact same tokenizer!) alongside the student and minimizes KL divergence `KL(p_teacher || p_student)` (or reverse/hybrid KL):
- **From-scratch distillation (Gemma 2 2B/9B):** Train a randomly initialized student purely against teacher logits (or top-`k` cached teacher logits, e.g., top-64 probabilities per token, which slashes teacher communication/storage by `2000×`!).
- **Prune-then-Distill (Minitron):** First measure neuron/head/layer importance on a tiny calibration set, prune the `15B` teacher structurally down to `8B` or `4B`, then recover in `<100B–400B` tokens via logit distillation—saving `10×–40×` compute over training from scratch!

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn.functional as F

def topk_logit_distill_loss(student_logits: torch.Tensor, teacher_topk_vals: torch.Tensor, teacher_topk_idx: torch.Tensor, temp: float = 1.0):
    # Memory-efficient top-K distillation (e.g. K=64-128 avoids storing full 128K-vocab teacher logits!)
    # student_logits: [N, V], teacher_topk_vals/idx: [N, K]
    s_log_probs = F.log_softmax(student_logits.float() / temp, dim=-1)
    s_topk_logp = s_log_probs.gather(-1, teacher_topk_idx)
    t_topk_probs = F.softmax(teacher_topk_vals.float() / temp, dim=-1)
    return -(t_topk_probs * s_topk_logp).sum(dim=-1).mean() * (temp ** 2)
```

## Hyperparameter Knobs & Safe Defaults

- **Tokenizer lock (hard constraint):** Teacher and student MUST share the exact same tokenizer vocabulary for token-level logit distillation.
- **Top-K sparse teacher logits:** Storing/transmitting only the **top-64 to top-128** teacher logits + indices per token captures `>99%` of probability mass while making offline teacher pre-computation or async teacher-server streaming cheap!
- **Forward vs Reverse KL:** Forward KL (`KL(P_T || P_S)`) is mode-covering (standard for pre-training breadth, Minitron/Gemma 2); mixing a small hard-CE term (`0.1 * CE + 0.9 * KL`) protects against rare teacher hallucinations.

## 100-Step Smoke Test

- Verify exact token alignment between teacher logits and student targets (`CE(teacher_logits, targets)` should match the teacher's known low validation loss!), and confirm student KL drops smoothly in the first 100 steps.

## Tradeoffs, Failure Modes & Scale Behavior

- **Teacher forward FLOP overhead:** Online distillation pays a full teacher forward pass every step (~`2 N_teacher D` FLOPs)—only compute-optimal if you already have a stronger teacher *and* are building a smaller, inference-critical family (e.g., distilling `70B → 8B/3B/1B` or `27B → 2B/9B`).
- Students inherit teacher biases and knowledge cutoffs unless mixed with fresh ground-truth CE.
