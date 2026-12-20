# Provenance — `energy-based-methods`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| EBFT definition (feature matching, frozen φ, L_FM + γ·L_CE, theoretical-only energy, RLOO reward, strided sampling) and paper-claimed results/cost | Jelassi et al., arXiv:2603.12248v2 | <https://arxiv.org/abs/2603.12248> |
| EBFT implementation (OpenRLHF-based, Ray, configs) | sjelassi/ebft_openrlhf | <https://github.com/sjelassi/ebft_openrlhf> |
| "EBSFT" non-existence | arXiv API searches `all:"EBSFT"`, `all:"EB-SFT"`, `all:"energy-based supervised"` (zero results); GitHub repo search | searched 2026-12-20 |
| Broader EBM landscape (Du & Mordatch; Dawid & LeCun; Bakhtin Residual EBMs; COLD; Mix-and-Match; EDLM; Hong et al.; EBRM; Electric) | Primary papers as cited in the research report | arXiv (open access) |

## Verification notes

- All EBFT results are the paper's claims; no third-party
  reproduction was found. Venue unverified (OpenReview 403).
- Mode collapse for EBFT/text EBMs: not verified in fetched
  primaries; flagged, not asserted.
- Two unrelated "EBFT" acronyms (Egalitarian BFT; sparse-LLM
  block fine-tuning) excluded.
