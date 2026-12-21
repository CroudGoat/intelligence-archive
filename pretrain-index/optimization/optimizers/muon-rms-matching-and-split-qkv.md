---
id: muon-rms-matching-and-split-qkv
name: "Muon Shape-Aware RMS Matching (`0.2 * sqrt(max(A,B))`) & Split/Paired-Head QKV Orthogonalization"
category: optimizers
modalities:
  - modality-agnostic
era: 2025
summary: "Fixes two silent scaling bugs in Muon: (1) Moonshot AI's `0.2 * sqrt(max(A,B))` update-RMS scaling + decoupled WD so differently shaped matrices match AdamW's step RMS and reuse AdamW LR/WD directly, and (2) splitting fused QKV matrices (even into paired K/V heads) so Newton-Schulz stops coupling Q/K/V singular spectra."
optimizes:
  - stability
  - sample-efficiency
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - Muon RMS Matching
  - Moonlight Muon Scaling
  - Split QKV Newton-Schulz
  - Paired-Head KV Orthogonalization
secondary_categories:
  - training-stability
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: optimizer-loop
symptoms_addressed:
  - hp-transfer-failure
  - loss-spike
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - dion-and-dion2-distributed-orthonormalized
    - polar-express-and-normuon
    - adamw-decoupled
  conflicts_with: []
  evolved_from:
    - muon-optimizer
observations:
  - source_label: "Muon is Scalable for LLM Training (Moonshot AI / Moonlight, 2025)"
    date: "2025-02"
    scale:
      params_total: "3B active / 16B total MoE (Moonlight)"
      tokens: "5.7T"
      precision: "bf16"
    outcome: positive
    metric: "compute_efficiency_and_stability_vs_adamw"
    delta: "~2x computational efficiency vs AdamW under compute-optimal scaling; scaling orthogonalized updates by `0.2 * sqrt(max(A, B))` + adding decoupled WD enabled direct reuse of tuned AdamW LR and WD without exhaustive retuning"
    notes: "Showed vanilla Muon without shape RMS matching and WD drifts in weight/output RMS over trillion-token horizons."
    source_url: "https://arxiv.org/abs/2502.16982"
    locator: "Abstract, Section 2-3"
  - source_label: "modded-nanogpt PR #253 (Split / Paired-Head QKV Orthogonalization)"
    date: "2025"
    scale:
      params_total: "124M GPT-2 speedrun scale"
      precision: "bf16"
    outcome: positive
    metric: "steps_and_time_to_3.28_val_loss"
    delta: "-10 steps, -0.4s wall-clock (val loss 3.2788 vs 3.2800 at 1480 steps)"
    notes: "Running Newton-Schulz independently on Q, K, V — and paired heads in K and V — outperformed orthogonalizing a single fused `[3d, d]` QKV tensor."
    source_url: "https://github.com/KellerJordan/modded-nanogpt/pull/253"
    locator: "PR #253 description & benchmark logs"
assumptions:
  relies_on:
    - "Hidden 2D weights receive Muon orthogonalized updates while embeddings, LM head, and 1D params remain on AdamW."
    - "Transformer weights stored in fused QKV buffers (`[3d, d]` or `[d_q + 2*d_kv, d]`) are sliced back into separate Q/K/V (or head-group) views before calling Newton-Schulz."
  why_it_stalled: "Vanilla speedrun Muon recipes worked with tuned per-matrix LR multipliers on uniform GPT-2 shapes; both failure modes only become obvious when scaling to multi-shape MoE/GQA layers and trillion-token horizons."
sources:
  - title: "Muon is Scalable for LLM Training (Moonshot AI)"
    url: "https://arxiv.org/abs/2502.16982"
    kind: paper
  - title: "modded-nanogpt PR #253 — Split / Paired-Head QKV Orthogonalization"
    url: "https://github.com/KellerJordan/modded-nanogpt/pull/253"
    kind: pull_request
---

## Problem & Motivation

Vanilla `muon-optimizer` runs Newton-Schulz iterations directly on each parameter tensor's momentum matrix, returning an approximate polar factor $O \in \mathbb{R}^{A \times B}$ with singular values close to `1`. When practitioners scale Muon past uniform tiny speedruns to real production Transformers (with GQA, SwiGLU rectangular shapes, and fused QKV buffers), **two silent bugs** degrade convergence and stability:

1. **Shape-dependent update RMS mismatch:** An orthogonal matrix of shape $[A, B]$ has Frobenius norm $\approx \sqrt{\min(A, B)}$, so its **element-wise RMS** is $\frac{\sqrt{\min(A, B)}}{\sqrt{A \cdot B}} = \frac{1}{\sqrt{\max(A, B)}}$. Meanwhile, AdamW produces empirically consistent update RMS $\approx 0.2$ regardless of matrix shape! Without rescaling, wide rectangular layers (`down_proj`, `gate_up`, GQA `k_proj/v_proj`) take wildly mismatched effective step sizes, and omitting decoupled weight decay lets weight/activation RMS drift unboundedly over trillions of tokens.
2. **Fused QKV spectral coupling:** Megatron/TorchTitan/nanoGPT routinely concatenate `Q`, `K`, and `V` weights into one fused `[3d, d]` tensor for faster forward GEMMs. Passing that fused tensor directly into Newton-Schulz **artificially couples the singular spectra of Q, K, and V** — and mixes unrelated attention heads' gradient magnitudes together!

## Mechanism & Clean-Room Architecture

1. **Moonshot RMS Matching (`0.2 * sqrt(max(A, B))`):** Rescale every orthogonalized update $O \in \mathbb{R}^{A \times B}$ to match AdamW's empirical `0.2` element-wise RMS, and apply decoupled weight decay identically to AdamW:

$$
\Delta W = -\eta_t \cdot \left( 0.2 \sqrt{\max(A, B)} \cdot O + \lambda W \right)
$$

2. **Split / Per-Head-Group Orthogonalization:** Before running Newton-Schulz on a fused QKV tensor `[d_q + d_k + d_v, d]` (or fused SwiGLU `gate_up` `[2 * d_ff, d]`), slice it along the output dimension into logically independent projections (`Q`, `K`, `V`, `gate`, `up` — or even pairs of heads in `K`/`V` as in `modded-nanogpt` PR #253), orthogonalize each slice **independently**, and apply RMS scaling using **each slice's own shape** `(A_slice, B)`!

```python
import math
import torch

@torch.no_grad()
def muon_rms_matched_step(
    W: torch.Tensor,               # [A, B] (or fused slice view)
    O: torch.Tensor,               # [A, B] Newton-Schulz polar factor of momentum
    lr: float,
    wd: float = 0.1,
    target_rms: float = 0.2,       # empirical AdamW update RMS (Moonshot AI)
):
    A, B = W.shape
    scale = target_rms * math.sqrt(max(A, B))
    if wd != 0.0:
        W.mul_(1.0 - lr * wd)
    W.add_(O, alpha=-lr * scale)

@torch.no_grad()
def muon_fused_qkv_update(
    W_qkv: torch.Tensor,           # [d_q + d_k + d_v, d_in]
    M_qkv: torch.Tensor,           # same shape momentum
    newton_schulz_fn,              # approx polar factor
    dims: tuple[int, int, int],    # (d_q, d_k, d_v)
    lr: float,
    wd: float = 0.1,
    head_group_split: int = 1,     # optionally split K/V into sub-groups (e.g. head pairs)
):
    d_q, d_k, d_v = dims
    slices = [(0, d_q), (d_q, d_q + d_k), (d_q + d_k, d_q + d_k + d_v)]
    for start, end in slices:
        if head_group_split > 1 and (end - start) % head_group_split == 0:
            step = (end - start) // head_group_split
            for s in range(start, end, step):
                O = newton_schulz_fn(M_qkv[s : s + step])
                muon_rms_matched_step(W_qkv[s : s + step], O, lr=lr, wd=wd)
        else:
            O = newton_schulz_fn(M_qkv[start:end])
            muon_rms_matched_step(W_qkv[start:end], O, lr=lr, wd=wd)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Mixing vanilla Muon scale (`sqrt(max(1, A/B))`) with Moonshot scale (`0.2 * sqrt(max(A, B))`):** They differ by a factor of **`0.2 * sqrt(B)`** (typically `~6x–18x` on `d = 1024–8192`!). Never copy a vanilla speedrun LR (`0.02`) directly into Moonshot RMS-matched Muon (which expects **AdamW-scale LRs** like `3e-4 – 1e-3`).
- **Fused SwiGLU `gate_up` suffers the same coupling:** If your MLP fuses `W_gate` and `W_up` into `[2*d_ff, d]`, slice them separately before Newton-Schulz just like Q/K/V.
- **Keep GQA `K` and `V` shapes accurate:** In GQA (`d_k << d_q`), slicing properly lets `K` and `V` orthogonalize on their true rectangular shapes rather than being drowned out by the `4x–8x` larger `Q` block.
- **Watch weight norm equilibrium:** Adding decoupled WD prevents Moonshot-style Muon weight norms from drifting upward over multi-trillion-token runs, which previously silently caused late-stage BF16/FP8 precision degradation.

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `target_rms` | `0.2` (Moonshot AI) | `0.15 – 0.25` | Lets you reuse tuned AdamW `lr` and `wd` directly across all layer shapes. |
| `wd` | Match AdamW (`0.1`) | `0.05 – 0.2` | Mandatory for trillion-token stability (missing in original tiny speedrun Muon). |
| `slice_layout` | Separate `Q`, `K`, `V`, `gate`, `up` | Optional paired-head K/V | Slight extra kernel count; batch slices of equal shape together when possible. |

## 100-Step Smoke Test

1. After applying `muon_rms_matched_step`, print `((O * scale).square().mean().sqrt()).item()` across `Q`, `K`, `V`, `gate`, and `down` projections: **every single matrix shape must report update RMS `≈ 0.20 ± 0.03`!**
2. Confirm splitting fused QKV doesn't break fused forward-pass weight strides (in-place writes `W_qkv[start:end].add_(...)` preserve contiguity).
3. Verify `W` Frobenius norms remain tightly bounded rather than growing linearly over the first 100 steps.

## When NOT to Use

- No reason to skip RMS matching when using `muon-optimizer` at `>= 500M` scale or on heterogeneous shapes (GQA, MoE).
- Only skip fine-grained paired-head splitting if tiny kernel-launch overhead exceeds step-count gains under your specific fused Triton/CUDA optimizer implementation.
