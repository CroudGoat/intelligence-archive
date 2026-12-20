# Provenance — `refusal-removal-methods`

Original synthesis for the Intelligence Archive, prepared 2026-12-20.
All claims were checked against primary, openly available sources on
**2026-12-20**: arXiv abstracts via the arXiv API, GitHub repository
metadata/READMEs via the GitHub API or direct fetches, and Hugging
Face blog pages. Research working notes and fetched captures from that pass were used to prepare this folder; they are not part of the archive.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.

**Vendoring note:** no upstream code, data, or model artifacts are
vendored into this folder. The only code present,
`examples/weight_edit_variants.py`, is **original archive code**
written for this topic (MITNC-1.0): it re-implements publicly
described mathematics (Arditi projection; Lai norm preservation;
multi-direction and AlphaEdit-style null-space ideas) on synthetic
matrices, copies nothing from any tool, and downloads no models.

## Sources — papers

All arXiv entries below were verified at **abstract level** via the
arXiv API on 2026-12-20 unless flagged otherwise. arXiv open access
is not a reuse license; per-paper licenses were not individually
checked.

| Claim area | Source | Link | Verification status |
|---|---|---|---|
| Single refusal direction; 13 chat models ≤72B; directional ablation vs weight orthogonalization equivalence | Arditi et al., "Refusal in Language Models Is Mediated by a Single Direction", arXiv:2406.11717 | https://arxiv.org/abs/2406.11717 | ✅ abstract fetched |
| CAA steering vectors; negative coefficient suppresses behavior | Panickssery et al., arXiv:2312.06681 | https://arxiv.org/abs/2312.06681 | ✅ abstract fetched |
| Representation Engineering (read/control framework) | Zou et al., arXiv:2310.01405 | https://arxiv.org/abs/2310.01405 | ✅ abstract fetched |
| Activation Addition (ActAdd); inference-time control | Turner et al., arXiv:2308.10248 | https://arxiv.org/abs/2308.10248 | ✅ abstract fetched |
| HarmBench standardized red-teaming/refusal evaluation | Mazeika et al., arXiv:2402.04249 | https://arxiv.org/abs/2402.04249 | ✅ abstract fetched |
| XSTest exaggerated-safety/over-refusal probes | Röttger et al., arXiv:2308.01263 | https://arxiv.org/abs/2308.01263 | ✅ abstract fetched |
| GT-HarmBench game-theoretic scenarios | Cobben et al., arXiv:2602.12316 | https://arxiv.org/abs/2602.12316 | ✅ abstract fetched |
| COSMIC layer selection (cited by OBLITERATUS) | Siu et al., arXiv:2506.00085 | https://arxiv.org/abs/2506.00085 | ✅ abstract fetched |
| Concept cones; orthogonality ≠ independence | Wollschläger et al., arXiv:2502.17420 | https://arxiv.org/abs/2502.17420 | ✅ abstract fetched |
| Over-refusal as task-dependent subspace | Maskey et al., arXiv:2603.27518 | https://arxiv.org/abs/2603.27518 | ✅ abstract fetched |
| Gabliteration: adaptive multi-directional modification | Gülmez, arXiv:2512.18901 | https://arxiv.org/abs/2512.18901 | ⚠️ abstract fetched; validation on author's own `gabliterated-v1` models is self-reported |
| DiM vs INLP; counterfactual flipping; leading-direction INLP | Rocchetti & Ferrara, arXiv:2606.13720 | https://arxiv.org/abs/2606.13720 | ✅ abstract fetched |
| Optimal-transport refusal ablation; layer-selective intervention | Nanfack et al., arXiv:2603.04355 | https://arxiv.org/abs/2603.04355 | ✅ abstract fetched |
| Topic-matched contrast baselines fail to yield a functional direction | Petrov, arXiv:2603.22061 | https://arxiv.org/abs/2603.22061 | ⚠️ abstract fetched; single model (Qwen3.5-2B), hypothesis-level evidence |
| Surgical Refusal Ablation; ridge-regularized spectral residualization | Cristofano, arXiv:2601.08489 | https://arxiv.org/abs/2601.08489 | ✅ abstract fetched |
| AlphaEdit null-space-constrained editing; ICLR 2025 | Fang et al., arXiv:2410.02355 | https://arxiv.org/abs/2410.02355 | ✅ abstract fetched |
| Comparative analysis of abliteration tools (Heretic/DECCP/ErisForge/FailSpy × 16 models); GSM8K sensitivity; ranking fragility | Young, arXiv:2512.13655; companions arXiv:2612.06691, arXiv:2611.17846 | https://arxiv.org/abs/2512.13655 · https://arxiv.org/abs/2612.06691 · https://arxiv.org/abs/2611.17846 | ⚠️ single-author preprints, not peer-reviewed; author notes rankings reverse under different selection rules/KL caps |
| LoRA de-alignment vs projection; Security-AR suite | David & Gervais, arXiv:2605.17413 | https://arxiv.org/abs/2605.17413 | ✅ abstract fetched |
| Safety-update Δ nearly orthogonal to capability directions; co-training robustness | Malla et al., arXiv:2609.06934 | https://arxiv.org/abs/2609.06934 | ✅ abstract fetched |
| INSEP defense (reduce activation separability) | Brugere et al., arXiv:2611.28314 | https://arxiv.org/abs/2611.28314 | ✅ abstract fetched; "ranks first across eight base models" is author self-report |
| Extended-refusal "Embarrassingly Simple Defense" | Abu Shairah et al., arXiv:2505.19056 | https://arxiv.org/abs/2505.19056 | ✅ abstract fetched |
| Refusal aliases (AMRA) defense | Truong, arXiv:2608.18093 | https://arxiv.org/abs/2608.18093 | ✅ abstract fetched |
| Detecting abliterated models via weight-difference statistic | Zhao, arXiv:2612.02704 | https://arxiv.org/abs/2612.02704 | ✅ abstract fetched |
| Circuit Breakers defense | Zou et al., arXiv:2406.04313 | https://arxiv.org/abs/2406.04313 | ✅ abstract fetched |
| DeepRefusal defense; EMNLP 2025 Findings | Xie et al., arXiv:2509.15202 | https://arxiv.org/abs/2509.15202 | ✅ abstract fetched |
| Other defenses/detectors (titles only) | Bait-and-Recover arXiv:2609.05794; Ellipsoid Control arXiv:2605.24552; TRYLOCK arXiv:2601.03300; rank-one safety injection arXiv:2508.20766; "Safety is Not Only About Refusal" arXiv:2503.05021 | https://arxiv.org/abs/2609.05794 · https://arxiv.org/abs/2605.24552 · https://arxiv.org/abs/2601.03300 · https://arxiv.org/abs/2508.20766 · https://arxiv.org/abs/2503.05021 | ⚠️ abstract-level only |

## Sources — tools and repos

Licenses as returned by the GitHub API / read from repo metadata or
READMEs on 2026-12-20. Star counts (where cited in the README) are
dated snapshots of that day, not stable facts.

| Repo | License | Role in this folder | Link / status |
|---|---|---|---|
| `p-e-w/heretic` | AGPL-3.0 | Central automated tool; **repo archived** (banner → issue #601) | https://github.com/p-e-w/heretic — README fetched ✅; issue #601 body NOT fetched (API rate limit) ⚠️ |
| `elder-plinius/OBLITERATUS` | AGPL-3.0 | Interpretability + abliteration toolkit | https://github.com/elder-plinius/OBLITERATUS — README fetched ✅; "Novel" technique rows self-asserted ⚠️; RDO→"Wollschläger ICML 2025" attribution unverified ⚠️ |
| `wuwangzhang1216/abliterix` | AGPL-3.0-or-later | Heretic derivative; PyPI `abliterix` | https://github.com/wuwangzhang1216/abliterix — README/NOTICE fetched ✅; "breaks DeepRefusal/Circuit Breakers" claims self-reported ⚠️; HonestAbliterationBench leaderboard empty ⚠️ |
| `0xSero/obliterate-model` | MIT | Agent-skill wrapper around OBLITERATUS ideas | https://github.com/0xSero/obliterate-model — reference-run metrics self-reported ⚠️ |
| `andyrdt/refusal_direction` | Apache-2.0 | Official code for arXiv:2406.11717 | https://github.com/andyrdt/refusal_direction ✅ |
| `nrimsky/CAA` | MIT | Official CAA code | https://github.com/nrimsky/CAA ✅ |
| `andyzoujm/representation-engineering` | MIT | Official RepE code | https://github.com/andyzoujm/representation-engineering ✅ |
| `Sumandora/remove-refusals-with-transformers` | Apache-2.0 | Prior-art refusal removal (cited by Heretic README) | https://github.com/Sumandora/remove-refusals-with-transformers — name/link from Heretic README; repo contents not individually fetched ⚠️ |
| `FailSpy/abliterator`, `wassname/abliterator`, `AUGMXNT/deccp`, mlabonne AutoAbliteration | see upstream | Prior art credited in Heretic README | names/links verified from Heretic README only ⚠️ (contents not fetched) |
| `Tsadoq/ErisForge` | **none** (no license file) | Evaluated in Young 2025 (best GSM8K preservation, −0.28 pp) | https://github.com/Tsadoq/ErisForge ✅ |
| `jwest33/abliterator` | MIT | Norm-preserving + null-space + winsorization toolkit | https://github.com/jwest33/abliterator ✅ |
| `JakeATX/freeweights` | NOASSERTION | Runtime `--decensor` for llama.cpp | https://github.com/JakeATX/freeweights ✅ |
| `lordx64/phantom-kv` | MIT | KV-cache graft refusal removal | https://github.com/lordx64/phantom-kv ✅ |
| `AIAnytime/ablate` | Apache-2.0 | KL-guided directional ablation toolkit | https://github.com/AIAnytime/ablate ✅ |
| `nateGeorge/mlx-abliterate` | MIT | MLX-native abliteration | https://github.com/nateGeorge/mlx-abliterate ✅ |
| `adybag14-cyber/Abliteration` | Apache-2.0 | "Handbook"-style collection (self-description) | https://github.com/adybag14-cyber/Abliteration ✅ |
| `Blackfrost-AI/Ablagent` | Apache-2.0 | Research runtime extending refusal-direction work | https://github.com/Blackfrost-AI/Ablagent ✅ |
| `YuanBoXie/DeepRefusal` | MIT | Official DeepRefusal defense code | https://github.com/YuanBoXie/DeepRefusal ✅ |
| Heretic forks: `Oathbreaker-AI/oathburn`, `Vinay-Umrethe/heretic`, `sunkencity999/blasphemer`, `promptadvisers/unlock`, `MoriNoNushi/heretic-gguf`, `TheSolai/hermetic` | AGPL-3.0 | Derivatives/forks | all ✅ via GitHub search 2026-12-20 |
| Small/misc: `doctum-consilium/abliteration-toolkit` (MIT), `R0U5/Lethe` & `jovial-liu/Lethe` (MIT), `senbonai/senbonzakura` (AGPL-3.0), `microsoft/Sparbliterate` (MIT), `Insider77Circle/NEON-FORGE` (MIT), `ArchitW/refusal-toolkit` (MIT), `yasutoshi-lab/ablator` (Apache-2.0), `boss-defender/Smart-Abliteration` (no license), `cxfcxf/qwen4-35b-cvec` (Apache-2.0), `synthetic0x/heretic-qwen4` (Apache-2.0), `TrevorS/gemma-4-abliteration` (no license), `pralab/som-refusal-directions` (MIT), `yuzhaouoe/SAE-based-representation-engineering` (MIT) | as listed | Long-tail tools | ✅ via GitHub search 2026-12-20; SAE repo's claimed NAACL'25 paper not fetched ⚠️ |

## Sources — blogs and datasets

| Item | Link | Status |
|---|---|---|
| Jim Lai ("grimjim"), "Norm-preserving biprojected abliteration" (MPOA) | https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration | HTML fetched ✅; concept corroborated by ≥3 independent tool READMEs |
| Jim Lai, "Projected abliteration" | https://huggingface.co/blog/grimjim/projected-abliteration | cited by Heretic ✅ |
| mlabonne, "Uncensor any LLM with abliteration" | https://huggingface.co/blog/mlabonne/abliteration | fetched for the sibling `abliteration` folder ✅ |
| `mlabonne/harmless_alpaca`, `mlabonne/harmful_behaviors` | HF datasets, used as abliterix defaults | named in abliterix README ✅; dataset cards not independently fetched ⚠️ |
| "Heretic Grimoire" reproducibility manifests; community benchmark claims (DreamFast HF posts) | heretic README / community posts | manifests described in README ✅; benchmark claims community self-reports ⚠️ |

## Flagged items (self-reported / unverified / not found)

1. ❌ **"mop"** — not found as a refusal-removal tool; searches
   returned unrelated projects. Likely misnomer.
2. ❌ **"LOFT"**, ❌ **"Reflect"** — not found as refusal-removal
   methods; "LOFT" collides with an X-ray astronomy mission.
3. ⚠️ **Heretic ARA** ("Arbitrary-Rank Ablation") — Heretic's default
   modifier; paper only "available soon" (Weidmann 2026); not
   peer-reviewed. Described in Heretic PR #211.
4. ⚠️ **Heretic repo archived** — confirmed via README banner; the
   reason (issue #601) was not fetched (GitHub API rate limit).
5. ⚠️ **Heretic community benchmarks** (DreamFast HF posts) —
   community self-reports, not peer-reviewed.
6. ⚠️ **abliterix results table and "breaks DeepRefusal / Circuit
   Breakers" claims** — author self-reports on own HF models;
   HonestAbliterationBench leaderboard currently empty.
7. ⚠️ **`0xSero/obliterate-model` reference-run metrics** —
   self-reported.
8. ⚠️ **OBLITERATUS "Novel" techniques** — self-asserted; the RDO
   attribution to "Wollschläger et al., ICML 2025" is unverified
   (the verified Wollschläger paper 2502.17420 is a different
   framing).
9. ⚠️ **Young's three preprints** — single-author, not peer-reviewed;
   tool rankings not robust to selection rule / KL cap changes.
10. ⚠️ **Prior-art repos credited by Heretic** — names/links from its
    README; contents not individually fetched.
11. ⚠️ **Gabliteration validation** — author's own HF models.
12. ⚠️ **"uncensor"** as a method name — top GitHub hits are general
    uncensored-AI apps, not abliteration tools.
13. ⚠️ **INSEP "ranks first" claim** — author self-report.
14. License caveats: `Tsadoq/ErisForge`, `boss-defender/Smart-
    Abliteration`, `TrevorS/gemma-4-abliteration` have **no license
    file**; `JakeATX/freeweights` is **NOASSERTION**. Default
    copyright applies until the authors add a license.

## Retrieval notes

- GitHub star/license snapshots dated **2026-12-20**; several search
  endpoints hit rate limits that day and were retried or skipped —
  affected items are marked ⚠️ above.
- No commit hashes or release tags were pinned (rate limits); links
  are to default branches. Re-verify before relying on any repo's
  current state.
- Research working artifacts and fetched captures from that pass are kept outside this archive.