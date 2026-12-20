# Provenance — `neuron-steering`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| Pain Axis: method, 25 models, AUCs, steering ladder, fine-tuned Qwen harmful-choice results, v2/v3 retraction of "relieve pain" | Tagliabue, Dung & Berg, arXiv:2609.16247 | <https://arxiv.org/abs/2609.16247> |
| Pain Axis code/data (`pain_vectors.pt`, MIT) | github.com/valen-research/Pain-axis | <https://github.com/valen-research/Pain-axis> |
| ActAdd / CAA / RepE / ITI / refusal direction | arXiv:2308.10248; 2312.06681; 2310.01405; 2306.03341; 2406.11717 | arXiv (open access) |
| Replication: 51 table cells match, schedule controls | Allchin et al., Zenodo 10.5281/zenodo.22902830 | <https://doi.org/10.5281/zenodo.22902830> |
| Models do not report injected pain (0/2,880) | Ferrara, arXiv:2611.10123 | <https://arxiv.org/abs/2611.10123> |
| Static-embedding baseline AUC 0.85–0.88; distributed heads | arXiv:2603.04317; arXiv:2602.19159 | arXiv (open access) |

## Verification notes

- arXiv:2609.16247 is a preprint, not peer-reviewed.
- "Neuron steering" proper (single-MLP-neuron gating, e.g.
  Q-NeuS, arXiv:2610.14519) is a different technique from
  residual-stream direction steering; not conflated here.
- CAA is cited by arXiv ID (Panickssery et al.); some repos
  cite "Rimsky et al." for the same work.
