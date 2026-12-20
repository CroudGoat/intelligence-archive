# Provenance — `pretraining-data-sanitization-mixing`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied. arXiv IDs were
checked against the arXiv API (two initially-guessed IDs were
wrong and were corrected; see below).

| Claim area | Primary source | Pinned reference |
|---|---|---|
| FineWeb pipeline, MinHash, filters, FineWeb-Edu, PII/toxicity limits | Penedo et al., arXiv:2406.17557 | <https://arxiv.org/abs/2406.17557> |
| Dolma decontamination, PII/toxicity thresholds, licensing | Soldaini et al., arXiv:2402.00159 | <https://arxiv.org/abs/2402.00159> |
| Decontamination evasion (paraphrase/translation), LLM decontaminator | Yang et al., arXiv:2311.04850 | <https://arxiv.org/abs/2311.04850> |
| DoReMi (Group-DRO mixture search) | Xie et al., arXiv:2305.10429 | <https://arxiv.org/abs/2305.10429> (corrected from 2305.10425 = SLiC-HF) |
| Data Mixing Laws | Liu et al., arXiv:2403.16952 | <https://arxiv.org/abs/2403.16952> (corrected from 2403.16973 = VoiceCraft) |
| RegMix | Liu et al., arXiv:2407.01492 | <https://arxiv.org/abs/2407.01492> |
| SlimPajama-DC (global MinHashLSH) | Gunasekar et al., arXiv:2309.10818 | <https://arxiv.org/abs/2309.10818> |
| The Pile (no PII filtering documented) | Gao et al., arXiv:2101.00027 | <https://arxiv.org/abs/2101.00027> |

## Verification notes

- GPT-3 (13-gram) and GPT-4 (50-char) decontamination definitions
  are quoted second-hand via Yang et al.; primary texts not
  fetched.
- RedPajama v1 PII/toxicity/licensing and Lee et al. dedup paper:
  **unverified** in this pass (discarded guessed IDs).
- No Hugging Face README claims were relied on.
