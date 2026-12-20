# Provenance — `energy-based-fine-tuning`

Corrected contribution for PR #24 (`refs/pull/24/head`, commit `d8cf665be903672e501e7fe4c2b7c071768aff3b`). Original synthesis; no upstream code, datasets, weights, checkpoints, or model artifacts are vendored. Primary sources and publisher records were checked against the links below.

## Sources and verification notes

| Claim area | Primary source | Exact version / license / verification |
|---|---|---|
| EBFT title, feature-matching objective, frozen feature network, on-policy REINFORCE/RLOO training, strided rollouts, theoretical energy view, and experimental configuration | Samy Jelassi et al., *Matching Features, Not Tokens: Energy-Based Fine-Tuning of Language Models* | arXiv:2603.12248**v2**, 16 March 2026: <https://arxiv.org/abs/2603.12248v2>. The audit identifies the arXiv record as **CC BY 4.0**. See §§2.1–2.4, Appendices D–G, and Appendix G's hyperparameter table. |
| Reported downstream results and validation cross-entropy | Same paper, §4.1 and Table 1 | Authors' claims, not an independent replication. Table 1 summarizes best results per method and includes warm-started variants; the README identifies the main-text RLVR CE trajectory separately. |
| Reported training cost | Same paper, Appendix G | Authors' implementation- and hardware-specific timings: SFT 0.5 h/epoch on one 80 GB H100; RLVR about 28 h/epoch with vLLM on two 80 GB H100s; EBFT about 36 h/epoch with an under-optimized implementation without vLLM. |
| Implementation | `sjelassi/ebft_openrlhf` | <https://github.com/sjelassi/ebft_openrlhf> — commit `4064b49b1b6e81c614b80b22e2d3905ea96b77c0`; **Apache-2.0**. Linked only; not vendored. |
| Search-qualified “EBSFT” statement | PR #24 search record | arXiv API queries `all:"EBSFT"`, `all:"EB-SFT"`, and `all:"energy-based supervised"`, plus GitHub and web searches, searched 2026-12-20. No primary source using the exact term was found **in these searches**; this is not an existence proof. |

## Verification and caveats

- The v2 paper text was used for the objective and configuration details. The frozen network is initialized from the pretrained model; only the generator is trained. The theoretical KL term (`β > 0`) is distinct from the experimental KL coefficient (0), and from the cross-entropy weight `γ`.
- No third-party reproduction was found in the reviewed sources. The venue remained unverified because the OpenReview fetch returned 403. Mode collapse was not verified and is not asserted.
- The CC BY 4.0 note applies to the audited EBFT arXiv record. It must not be generalized to sources whose audit record is non-exclusive; arXiv non-exclusive distribution is not a Creative Commons reuse license.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
