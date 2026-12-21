---
id: pretraining-capability-filtering-and-gradient-routing
name: "Capability-Targeted Pre-Training Filtering & Gradient Routing (CBRN, SGTM, GRAM)"
category: data-curation
modalities:
  - text
  - multimodal
era: 2024
summary: "Moves dual-use capability control (e.g., CBRN risks) upstream from fragile post-training refusals into pre-training itself via classifier-based corpus filtering and gradient-routing localization (Gradient Routing, Selective Gradient Masking / SGTM, and Gradient-Routed Auxiliary Modules / GRAM). Isolates sensitive knowledge into removable auxiliary parameters so it can be cleanly ablated or access-controlled without degrading general capabilities."
optimizes:
  - downstream-inference
  - stability
evidence_tier: T2_single_ablation
aliases:
  - CBRN Pre-training Filtering
  - Gradient Routing
  - SGTM
  - Selective Gradient Masking
  - GRAM
  - Gradient-Routed Auxiliary Modules
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: regime-dependent
trades_off:
  - compute-efficiency
blast_radius: optimizer-loop
symptoms_addressed:
  - val-downstream-mismatch
edges:
  requires:
    - model-based-quality-filtering
  synergizes_with:
    - pii-toxicity-and-opt-out-filtering
    - goldfish-loss-memorization-mitigation
  conflicts_with: []
  evolved_from:
    - pii-toxicity-and-opt-out-filtering
observations:
  - source_label: "Gradient Routing: Masking Gradients to Localize Computation in Neural Networks (Cloud et al., 2024)"
    date: "2024-10"
    scale:
      params_total: "Controlled neural network & LM localization experiments"
      precision: "bf16/fp32"
    outcome: positive
    metric: "capability_localization_and_ablation"
    delta: "Data-dependent gradient masking localized target concepts into designated parameter subsets so ablating those subsets removed the targeted behavior while preserving general task accuracy"
    notes: "Foundational pre-training localization mechanism underlying SGTM and GRAM."
    source_url: "https://arxiv.org/abs/2410.04332"
    locator: "Abstract & Sections 3-5"
  - source_label: "Beyond Data Filtering: Knowledge Localization for Capability Removal in LLMs (SGTM, arXiv:2512.05648)"
    date: "2025-12"
    scale:
      params_total: "LLM capability-removal ablations"
      precision: "bf16"
    outcome: positive
    metric: "label_noise_robustness_and_relearning_resistance"
    delta: "Selective Gradient Masking (SGTM) proved significantly more robust than naive pre-training filtering under imperfect data labels and made scrubbed capabilities far harder to recover via fine-tuning than post-hoc unlearning"
    notes: "Anthropic Fellows Program research exploring pre-training defenses against dual-use capabilities."
    source_url: "https://arxiv.org/abs/2512.05648"
    locator: "Abstract & Evaluation"
  - source_label: "Modular Pretraining Enables Access Control (GRAM, arXiv:2607.08077)"
    date: "2026-07"
    scale:
      params_total: "Modular dual-use LLM pre-training runs"
      precision: "bf16"
    outcome: positive
    metric: "single_run_access_control"
    delta: "Gradient-Routed Auxiliary Modules (GRAM) isolated dual-use knowledge (e.g., virology/CBRN) into toggleable auxiliary neuron groups/adapters during a single pre-training run — enabling vetted vs public deployment variants from one checkpoint"
    notes: "Joint Anthropic / AE Studio research offering hardware/weight-level removal instead of prompt-level refusal filters."
    source_url: "https://arxiv.org/abs/2607.08077"
    locator: "Abstract & Method"
assumptions:
  relies_on:
    - "A reasonably accurate domain classifier tagging sensitive/dual-use documents or tokens during pre-training (though SGTM/GRAM tolerate moderate label noise better than pure hard dropping)"
    - "Training-loop support for token-/example-level conditional backward gradient masking into core vs auxiliary parameter subsets"
  why_it_stalled: "Pure post-training refusal alignment leaves dangerous knowledge embedded in the weights (vulnerable to jailbreaks and fast fine-tuning recovery), while aggressive binary pre-training data filtering forces a costly trade-off: train separate models per trust tier or lose benign overlapping scientific capability."
sources:
  - title: "Gradient Routing: Masking Gradients to Localize Computation in Neural Networks"
    url: "https://arxiv.org/abs/2410.04332"
    kind: paper
  - title: "Beyond Data Filtering: Knowledge Localization for Capability Removal in LLMs (SGTM)"
    url: "https://arxiv.org/abs/2512.05648"
    kind: paper
  - title: "Modular Pretraining Enables Access Control (GRAM)"
    url: "https://arxiv.org/abs/2607.08077"
    kind: paper
---

## Mechanism

Three escalating layers of **pre-training capability control** keep dangerous dual-use knowledge (e.g., CBRN synthesis workflows) out of publicly deployed weights:

1. **Classifier-Based Pre-Training Filtering:** Uses domain classifiers (`model-based-quality-filtering`) to strip high-risk documents prior to tokenization. Simple and effective against explicit manuals, but suffers from false negatives/positives and cannot easily serve vetted scientific users from the same run.
2. **Gradient Routing & Selective Gradient Masking (`SGTM`, `arXiv:2410.04332`, `arXiv:2512.05648`):**
   - Partitions parameters into **`θ_core`** (retained for everyone) and **`θ_forget`** (designated removable subset/neurons).
   - On **benign general examples**, gradients flow normally (updating `θ_core` and optionally `θ_forget`).
   - On **tagged sensitive examples**, backward gradients into `θ_core` are **zero-masked** so updates route *exclusively* into `θ_forget`!
   - Even if the classifier misses some sensitive samples ("label noise"), representation absorption channels remaining related features preferentially into `θ_forget`, which is then **zeroed/ablated** before deployment.
3. **Gradient-Routed Auxiliary Modules (`GRAM`, `arXiv:2607.08077`):**
   - Attaches small parallel **auxiliary MLP/adapter modules** (`θ_aux`) across Transformer layers.
   - During a single pre-training run, sensitive domain gradients route cleanly into `θ_aux`. At inference time, **public deployments detach/zero `θ_aux`** (physically removing the weights — immune to text jailbreaks!), while **vetted research deployments keep `θ_aux` enabled** without paying for a second full pre-training run.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn as nn

class GRAMLinear(nn.Module):
    """Conceptual core + toggleable auxiliary branch trained with gradient routing."""
    def __init__(self, d_in: int, d_out: int, d_aux: int = 128):
        super().__init__()
        self.core = nn.Linear(d_in, d_out, bias=False)
        self.aux_down = nn.Linear(d_in, d_aux, bias=False)
        self.aux_up = nn.Linear(d_aux, d_out, bias=False)
        nn.init.zeros_(self.aux_up.weight)

    def forward(self, x: torch.Tensor, use_aux: bool = True) -> torch.Tensor:
        out = self.core(x)
        if use_aux:
            out = out + self.aux_up(torch.nn.functional.silu(self.aux_down(x)))
        return out

def accumulate_routed_grads(
    model: nn.Module,
    loss: torch.Tensor,
    is_sensitive_microbatch: bool,
    is_core_param_fn,
    core_grad_accum: dict[str, torch.Tensor],
    aux_grad_accum: dict[str, torch.Tensor],
):
    """
    Safe gradient-accumulation routing: calls backward via autograd.grad on ONE
    homogeneous micro-batch so sensitive micro-batches NEVER zero out previously
    accumulated benign gradients on core parameters.
    """
    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, [p for _, p in named_params], allow_unused=True)
    for (name, _), g in zip(named_params, grads):
        if g is None:
            continue
        if is_core_param_fn(name):
            # Route sensitive micro-batches AWAY from core weights without wiping prior benign grads
            if not is_sensitive_microbatch:
                core_grad_accum[name] = core_grad_accum.get(name, torch.zeros_like(g)) + g.detach()
        else:
            aux_grad_accum[name] = aux_grad_accum.get(name, torch.zeros_like(g)) + g.detach()

def flush_routed_grads(model: nn.Module, core_grad_accum: dict[str, torch.Tensor], aux_grad_accum: dict[str, torch.Tensor]):
    """Copy accumulated routed gradients onto p.grad immediately before optimizer.step()."""
    for name, p in model.named_parameters():
        g = core_grad_accum.pop(name, None)
        if g is None:
            g = aux_grad_accum.pop(name, None)
        p.grad = g
```

## Hyperparameter Knobs & Safe Defaults

- **Separate micro-batches:** Accumulate **sensitive** and **general** documents into distinct micro-batches using separate buffers (`accumulate_routed_grads`) rather than calling `p.grad.zero_()` inside standard gradient accumulation (which would silently erase prior benign gradients into `θ_core`).
- **Auxiliary capacity (`d_aux`):** Size `θ_aux` large enough to absorb the tagged domain without overflowing gradient signal back into `θ_core` (typically a few percent of layer FFN width).
- **Decoupled AdamW weight decay & momentum:** Watch optimizer state leakage! Standard AdamW applies **weight decay** and momentum EMA decay even when `p.grad == 0`; ensure masked steps do not distort momentum scaling (`β1, β2`) on `θ_core`, or skip updating `θ_core`'s moments on pure-sensitive micro-batches.
- **Re-learning audit:** Always test the ablated checkpoint (`use_aux=False`) against adversarial fine-tuning on held-out sensitive data — measure steps-to-recover vs a clean baseline trained from scratch without that domain.

## 100-Step Smoke Test

- Train a small proxy LM for 100 steps on mixed general English + a synthetic sentinel domain (e.g., synthetic code cipher or distinct language tag) routed to `θ_aux`.
- At step 100, evaluate validation loss with `use_aux=True` vs `use_aux=False`:
  - **General English loss:** `delta <= +0.02` nats when toggling `use_aux=False`.
  - **Sentinel domain loss:** **sharp jump** (approaching near-random/untrained baseline) when toggling `use_aux=False`!
- Confirm `θ_core` receives **zero** parameter updates on pure-sensitive synthetic steps (excluding intentional AdamW state handling).

## Tradeoffs, Failure Modes & Scale Behavior

- **Compute & throughput overhead:** Auxiliary branch forward/backward adds a small constant FLOPs/memory cost, and segregating sensitive micro-batches can reduce packing density slightly if the sensitive subset is tiny.
- **Indirect / proxy feature leakage:** Sensitive concepts strongly entangled with benign biology/chemistry/software fundamentals still partially reside in `θ_core` — verify with downstream red-team probes rather than relying solely on perplexity gaps.
- **Frontier scale status:** While CBRN pre-training filtering is deployed in production frontier pipelines, **GRAM/SGTM** remain primarily validated at research/mid-scale ablations (`T2`), with full `100B+` trillion-token public validation still emerging.
