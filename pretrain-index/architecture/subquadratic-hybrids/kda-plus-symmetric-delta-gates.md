---
id: kda-plus-symmetric-delta-gates
name: "KDA+ (Symmetric Channel-Wise Erase/Write Gates for Linear Attention)"
category: subquadratic-hybrids
modalities:
  - text
era: 2026
summary: "Diagnoses Gated DeltaNet-2 (GDN-2) long-context training failures as non-normal erase operators triggering exponential state growth, and resolves them by combining KDA's symmetric delta update with independent channel-wise erase/write gates and decay-regulated residual writing—proving an O(sqrt(T)) state-growth bound."
optimizes:
  - stability
  - sample-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - KDA+
  - Symmetric Delta Gates
secondary_categories: []
scale_regimes:
  - small-mid
scaling_verdict: untested-at-scale
trades_off: []
blast_radius: distributed-kernel
symptoms_addressed:
  - loss-spike
  - long-context-degradation
  - grad-norm-explosion
edges:
  requires: []
  synergizes_with:
    - kimi-delta-attention-kda
    - hybrid-ssm-transformer-interleaving
    - gated-deltanet-linear-attention
  conflicts_with: []
  evolved_from:
    - kimi-delta-attention-kda
    - gated-deltanet-linear-attention
observations:
  - source_label: "KDA+: Understanding and Mitigating Recurrent State Instability (Zhang et al., 2026)"
    date: "2026-11"
    scale:
      params_total: "1.6B (recurrent and hybrid)"
      seq_len: 131072
      precision: "bf16"
    outcome: positive
    metric: "ruler_128k_and_downstream_avg"
    delta: "+6.80 pts 128K average RULER score vs GDN-2 (recurrent setting); +0.62 pts average accuracy across 9 downstream tasks vs GDN-2 (hybrid setting)"
    notes: "Establishes a theoretical O(sqrt(T)) upper bound on recurrent state growth while preserving chunkwise parallel computation."
    source_url: "https://arxiv.org/abs/2611.34051"
    locator: "Abstract, v3 (submitted 2026-11-25, revised 2026-11-30)"
assumptions:
  relies_on:
    - "Symmetry between read and modify directions keeps the erase operator non-expansive across arbitrary sequence lengths."
    - "Decay-regulated residual writing retains expressiveness when decoupling channel-wise erase and write gates."
  why_it_stalled: "Published late November 2026; scaling validation beyond 1.6B to frontier KDA hybrids (such as Kimi K3-class 100B+ active MoEs) remains open."
sources:
  - title: "KDA+: Understanding and Mitigating Recurrent State Instability"
    url: "https://arxiv.org/abs/2611.34051"
    kind: paper
---

## Mechanism

Gated DeltaNet-2 (GDN-2) introduced independent channel-wise control over erasure and writing to improve in-context retrieval, yet exhibits severe **training instability at long contexts**. Analysis shows the root cause: **asymmetry between the reading and modification directions** during erasure produces a **non-normal erase operator** whose directional singular values exceed $1$. Even with zero new writes, repeated application across tokens triggers **exponential recurrent state growth**.

**KDA+** restores stability without sacrificing independent channel-wise expressiveness by building on the **symmetric delta update** of `kimi-delta-attention-kda`:

1. **Symmetric non-expansive erase operator:** Keeps reading and modification coupled along the same L2-normalized key direction $k_t$ combined with fine-grained diagonal decay $\alpha_t \in (0, 1)^{D_k}$, ensuring the state-transition operator stays non-expansive (eigenvalues and spectral norm bounded).
2. **Independent channel-wise erase and write gates + decay-regulated residual writing:** Decouples how aggressively each channel erases existing associations ($\beta_t$) from how strongly new values are written ($\gamma_t$), regulated by the decay factor so net state norm satisfies an **$O(\sqrt{T})$ theoretical upper bound** over sequence length $T$.
3. **Chunkwise parallel compatibility:** Retains structured WY-representation chunking for Tensor Core training efficiency.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn.functional as F

def kda_plus_step(
    S: torch.Tensor,          # [B, H, D_k, D_v] FP32 recurrent state
    q: torch.Tensor,          # [B, H, D_k]
    k: torch.Tensor,          # [B, H, D_k]
    v: torch.Tensor,          # [B, H, D_v]
    alpha: torch.Tensor,      # [B, H, D_k] in (0, 1) channel-wise decay
    beta_erase: torch.Tensor, # [B, H, 1] in (0, 1) symmetric erase gate
    beta_write: torch.Tensor, # [B, H, D_v] in (0, 1) independent write gate
) -> tuple[torch.Tensor, torch.Tensor]:
    """Conceptual symmetric KDA+ step preventing non-normal state explosion.

    Reading and erasure share the normalized key k with a symmetric factor
    (I - beta_e k k^T) so the transition operator stays strictly non-expansive
    (spectral norm <= 1) while write flexibility is decoupled via beta_write.
    """
    qf = F.normalize(q.float(), p=2, dim=-1)
    kf = F.normalize(k.float(), p=2, dim=-1)
    # Channel-wise fine-grained decay on key axis (non-expansive for alpha in (0, 1))
    S_dec = S * alpha.float().unsqueeze(-1)
    # Symmetric read-modify erasure along normalized key direction k
    old_v = torch.einsum("bhkv,bhk->bhv", S_dec, kf)
    erase_v = old_v * beta_erase.float()
    S_erased = S_dec - torch.einsum("bhk,bhv->bhkv", kf, erase_v)
    # Decay-regulated independent residual write
    write_v = v.float() * beta_write.float()
    S_new = S_erased + torch.einsum("bhk,bhv->bhkv", kf, write_v)
    y = torch.einsum("bhkv,bhk->bhv", S_new, qf)
    return y.to(v.dtype), S_new
```

## Hyperparameter Knobs & Safe Defaults

- **Mandatory L2 key normalization:** Keep `||k_t||_2 = 1.0` strictly enforced before the symmetric delta operator.
- **Gate bounds:** Constrain `alpha` and erase gates via sigmoid/log-sigmoid in `(0, 1)` (with safe negative lower bound on `log(alpha)` matching KDA conventions) and accumulate `S` in `FP32`.
- **Hybrid ratio:** Works both as a pure recurrent stack (`+6.80 pts` 128K RULER vs GDN-2) and in a linear+full-attention hybrid (`+0.62 pts` avg across 9 downstream tasks).

## 100-Step Smoke Test

- **Zero-write stability probe:** Feed `v = 0` for `T = 4096` random unit-norm keys `k_t` and verify `||S_T||_F <= ||S_0||_F` strictly (non-expansive erase operator check; asymmetric GDN-2 updates can grow above `||S_0||_F`).
- **State growth curve:** With unit-norm random `k, v` over `T = 16384`, verify `||S_t||_F` scales smoothly at or below $O(\sqrt{t})$ without diverging spikes.

## Tradeoffs, Failure Modes & Scale Behavior

- **Expressiveness vs operator normality:** Asymmetric updates briefly offer slightly more unconstrained transformations per step, but explode under long contexts (`128K`); KDA+ trades unconstrained non-normality for provable $O(\sqrt{T})$ stability and higher empirical long-context RULER accuracy.
- **Scale horizon:** Verified at `1.6B` parameters (recurrent and hybrid); validation at `10B–100B+` active frontier scale remains open.
