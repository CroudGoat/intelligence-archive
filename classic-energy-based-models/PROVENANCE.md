# Provenance — `classic-energy-based-models`

Corrected contribution for PR #24 (`refs/pull/24/head`, commit `d8cf665be903672e501e7fe4c2b7c071768aff3b`). Original notes; no upstream code, datasets, weights, checkpoints, or model artifacts are vendored. Primary sources and publisher records were checked against the links below.

## Verified sources used in this note

| Use | Exact citation | Version / license / verification notes from the audit |
|---|---|---|
| Sequence-level generation / residual EBM | Anton Bakhtin, Yuntian Deng, Sam Gross, Myle Ott, Marc'Aurelio Ranzato, and Arthur Szlam, *Residual Energy-Based Models for Text* | arXiv:2004.10188**v2**: <https://arxiv.org/abs/2004.10188v2>; JMLR: <https://jmlr.org/papers/v22/20-326.html>. **ArXiv non-exclusive; published-version licenses were not fully verified.** Related ICLR version: Yuntian Deng, Anton Bakhtin, Myle Ott, Arthur Szlam, and Marc'Aurelio Ranzato, *Residual Energy-Based Models for Text Generation*, arXiv:2004.11714**v1**: <https://arxiv.org/abs/2004.11714v1>. The related arXiv record also notes substantial text overlap with 2004.10188. |
| Constrained generation / Langevin decoding | Lianhui Qin, Sean Welleck, Daniel Khashabi, and Yejin Choi, *COLD Decoding: Energy-based Constrained Text Generation with Langevin Dynamics* | arXiv:2202.11705**v3**: <https://arxiv.org/abs/2202.11705v3>; NeurIPS: <https://proceedings.neurips.cc/paper_files/paper/2022/hash/3e25d1aff47964c8409fd5c8dc0438d7-Abstract-Conference.html>; code: <https://github.com/qkaren/COLD_decoding>. **arXiv CC BY 4.0; code Apache-2.0.** It is not Du et al. |
| Learning-free controllable generation | Fatemehsadat Mireshghallah, Kartik Goyal, and Taylor Berg-Kirkpatrick, *Mix and Match: Learning-free Controllable Text Generation using Energy Language Models* | arXiv:2203.13299**v2**: <https://arxiv.org/abs/2203.13299v2>; ACL 2022: <https://aclanthology.org/2022.acl-long.31/>; code: <https://github.com/mireshghallah/mixmatch>. **ArXiv non-exclusive; ACL published version CC BY 4.0; no root license file detected in the code repository.** |
| Diffusion language generation | Minkai Xu, Tomas Geffner, Karsten Kreis, Weili Nie, Yilun Xu, Jure Leskovec, Stefano Ermon, and Arash Vahdat, *Energy-Based Diffusion Language Models for Text Generation* | arXiv:2410.21357**v4**: <https://arxiv.org/abs/2410.21357v4>; ICLR 2025: <https://proceedings.iclr.cc/paper_files/paper/2025/hash/535baca36883a4e0450423b26b150a48-Abstract-Conference.html>; code: <https://github.com/MinkaiXu/Energy-Diffusion-LLM>. **arXiv CC BY 4.0; code MIT.** It is not Du et al. |
| Gradient-based MCMC generation / sampling | Li Du, Afra Amini, Lucas Torroba Hennigen, Xinyan Velocity Yu, Jason Eisner, Holden Lee, and Ryan Cotterell, *Principled Gradient-based Markov Chain Monte Carlo for Text Generation* | arXiv:2312.17710**v1**: <https://arxiv.org/abs/2312.17710v1>. **arXiv CC BY 4.0.** This is a generation/sampling citation, not a preference/reward citation. |
| NMT scoring / reranking | Sumanta Bhattacharyya, Amirmohammad Rooshenas, Subhajit Naskar, Simeng Sun, Mohit Iyyer, and Andrew McCallum, *Energy-Based Reranking: Improving Neural Machine Translation Using Energy-Based Models* | arXiv:2009.13267**v4**: <https://arxiv.org/abs/2009.13267v4>; ACL-IJCNLP 2021: <https://aclanthology.org/2021.acl-long.349/>. **ArXiv non-exclusive; ACL published version CC BY 4.0.** |
| Cloze modeling / scoring / reranking | Kevin Clark, Minh-Thang Luong, Quoc V. Le, and Christopher D. Manning, *Pre-Training Transformers as Energy-Based Cloze Models* | arXiv:2012.08561**v1**: <https://arxiv.org/abs/2012.08561v1>; EMNLP 2020: <https://aclanthology.org/2020.emnlp-main.20/>. **ArXiv non-exclusive; ACL published version CC BY 4.0.** Electric is cloze/scoring/reranking, not the same as preference/reward models. |
| General EBM background only | Anna Dawid and Yann LeCun, *Introduction to Latent Variable Energy-Based Models: A Path Towards Autonomous Machine Intelligence* | arXiv:2306.02572**v1**: <https://arxiv.org/abs/2306.02572v1>; DOI: <https://doi.org/10.1088/1742-5468/ad292b>. **arXiv CC BY 4.0.** This is a **general EBM survey, not a text-specific survey**. |

Repository links are supplied for attribution. The audit supplied a commit pin for the EBFT repository in the sibling EBFT note, but did not supply commit pins for the classic-method repositories; none are inferred here.

## Deferred items — not used for methodological claims

- **Du–Mordatch text-specific mapping:** the intended text-specific citation was not verified. No arXiv ID or title is assigned as that mapping, and general Du–Mordatch papers are not substituted for it.
- **Hong et al.:** *Energy-Based Preference Model Offers Better Offline Alignment than the Bradley-Terry Preference Model*, arXiv:2412.13862 (<https://arxiv.org/abs/2412.13862>). The audit identifies **CC BY-NC-ND 4.0**. Deferral is due to restrictive and unresolved published terms; no published landing-page license is guessed.
- **EBRM:** *Energy-Based Reward Models for Robust Language Model Alignment*, Lochab and Zhang, arXiv:2504.13134 (<https://arxiv.org/abs/2504.13134>). The arXiv record is **non-exclusive**; no root license was detected in the code repository, and the COLM landing page remains deferred/unresolved. No citation or license is guessed.

## License notes

- **ArXiv non-exclusive distribution is not a Creative Commons reuse license.** It is not interchangeable with CC BY 4.0 or with an ACL published-version CC BY 4.0 notice.
- ACL CC BY 4.0 notes apply to the linked published versions, not automatically to the arXiv versions or to code repositories. A repository with no detected root license file is not treated as openly licensed.
- All third-party materials remain under their original licenses. Links are provided without vendoring code, data, weights, checkpoints, or model artifacts.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
