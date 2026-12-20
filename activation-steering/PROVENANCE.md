# Provenance — `activation-steering`

Corrected rewrite of PR #23 (`neuron-steering`). Original synthesis; no upstream code, datasets, weights, or model artifacts are vendored.

## Sources

| Claim area | Primary source | Version / license / verification |
|---|---|---|
| Pain Axis method, 25 models, S1/S2 directions, AUCs, steering and fine-tuned Qwen results | Tagliabue, Dung & Berg, “The Pain Axis: LLMs Represent Self-Directed Harm and Act on It” | https://arxiv.org/abs/2609.16247 — v3, 2026-11-03; preprint |
| v1 title and original relief framing | Same paper, v1 | https://arxiv.org/html/2609.16247v1 — title: “…Act to Relieve It” |
| v2/v3 title and changed relief interpretation | Same paper, v2 and v3 | https://arxiv.org/html/2609.16247v2 and https://arxiv.org/html/2609.16247 — current text reports that models do not reliably seek relief; this is not described as a formal retraction |
| Pain Axis code/data | `valen-research/Pain-axis` | Commit `2c44783dd20ed235b87fc23749f155f6dfa7eb41` (2026-11-25); MIT; linked only, not vendored |
| Numerical replication and schedule controls | Allchin et al., “Relief-seeking or steering? A replication and extension of The Pain Axis” | Zenodo record 22902830, https://zenodo.org/records/22902830 and https://zenodo.org/api/records/22902830 — CC-BY-4.0; reports 51/51 table cells matched and 14/15 fresh-run cells |
| Models do not report injected pain | Ferrara, “All Quiet on the Neural Front: Language Models Do Not Report Injected Pain States” | https://arxiv.org/abs/2611.10123 — paper claim; 0/2,880 in Qwen2.5-32B |
| ActAdd / CAA / RepE / ITI / refusal direction | Turner et al.; Panickssery et al.; Zou et al.; Li et al.; Arditi et al. | arXiv:2308.10248; 2312.06681; 2310.01405; 2306.03341; 2406.11717 |
| Static-embedding and distributed-head challenges | arXiv:2603.04317; arXiv:2602.19159 | Primary papers linked by ID; claim-specific details should be read in the papers |
| Single-neuron distinction | Q-NeuS | https://arxiv.org/abs/2610.14519 — different technique from residual-stream steering |

## Verification notes

- Inspected v1, v2, and v3 directly. The rewrite deliberately says **“changed framing/interpretation”**, not “retracted.”
- The Zenodo record was checked through its public API on 2026-12-20. Its metadata identifies CC-BY-4.0 and the replication code/logs; those artifacts are linked, not copied.
- Ferrara and the methodological-challenge papers are cited as sources for their own claims; no independent reproduction was performed for this archive.
- ArXiv open access is not treated as a reuse license. The archive contributes original prose and links only.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and links. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. In particular, the Zenodo replication is CC-BY-4.0 and the Pain Axis repository is MIT.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
