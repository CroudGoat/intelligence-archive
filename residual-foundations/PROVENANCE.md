# Provenance — residual-stream foundations

Original research synthesis and original standard-library example prepared on
2026-12-21 UTC. The dedicated integration worktree was inspected read-only at
`origin/main` commit `1a4bad084ef81408efe9285ea57f7fa086e55203`; its
`git status --short` was empty at that time. This is a historical record for
that worktree, not a claim about the separate `intelligence-archive` checkout,
whose local `main` may be behind.
No baseline checkout, Git ref, pull request, or sibling directory was modified.
The supplied rights template and baseline license text were inspected.

The baseline license identifies **MIT + NO CLAUDE License (MITNC-1.0)**, SPDX
`LicenseRef-MITNC-1.0`. The template's earlier authorization sentence was not
reused. This new original contribution has the separate maintainer authorization
recorded at the end of this file.

The contribution contains newly written explanatory prose, short attributed mathematical
expressions, and an original standard-library example with tests. It does not
vendor upstream source code, datasets, weights, checkpoints, figures, result
files, or model artifacts. Temporary research helpers were removed; the final
contribution files were validated after cleanup.

- **Files in this contribution:** [README.md](README.md), [PROVENANCE.md](PROVENANCE.md), [residual_example.py](residual_example.py), [test_residual_example.py](test_residual_example.py), and [NOTICE.md](NOTICE.md), a verbatim copy of the archive license at baseline commit `1a4bad084ef81408efe9285ea57f7fa086e55203` (SHA-256 `695d0b6adac688d3474c6cdc69afed3bb32561dbcef7294e2788256578be7927`).

## 1. Verification convention

All 12 final sources were inspected in full text or the available versioned
HTML/PDF/dated HTML record, as described below. This is a targeted inspection,
not a claim that every page was read line by line, that HTML was compared
visually with every PDF, or that any empirical result was independently
reproduced.

Versioned abstract pages supplied titles, authors, submission histories, current version identifiers, and displayed license links. Final citations use exact versions, not unversioned links. ArXiv HTML is experimental; response hashes in §3 record fetched bodies and are not official semantic-version identifiers.

## 2. Primary source, version, and paper-license register

Paper-page license entries describe only notices displayed on pinned arXiv
abstract pages. They are not repository, dataset, weight, or asset licenses. The
actual arXiv non-exclusive license text was fetched and states that the submitter
grants arXiv.org a perpetual, non-exclusive license to distribute the article; it
is not a general public reuse license.

| ID | Verified source | Exact pin and displayed paper license |
|---|---|---|
| S1 | Kaiming He et al., *Deep Residual Learning for Image Recognition* | [arXiv:1512.03385v1](https://arxiv.org/abs/1512.03385v1), [HTML v1](https://arxiv.org/html/1512.03385v1); arXiv non-exclusive distribution 1.0 |
| S2 | Kaiming He et al., *Identity Mappings in Deep Residual Networks* | [arXiv:1603.05027v3](https://arxiv.org/abs/1603.05027v3), [HTML v3](https://arxiv.org/html/1603.05027v3); arXiv non-exclusive distribution 1.0 |
| S3 | Andreas Veit, Michael Wilber, and Serge Belongie, *Residual Networks Behave Like Ensembles of Relatively Shallow Networks* | [arXiv:1605.06431v2](https://arxiv.org/abs/1605.06431v2), [HTML v2](https://arxiv.org/html/1605.06431v2); arXiv non-exclusive distribution 1.0 |
| S4 | Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E. Hinton, *Layer Normalization* | [arXiv:1607.06450v1](https://arxiv.org/abs/1607.06450v1), [HTML v1](https://arxiv.org/html/1607.06450v1); arXiv non-exclusive distribution 1.0 |
| S5 | Ashish Vaswani et al., *Attention Is All You Need* | [arXiv:1706.03762v7](https://arxiv.org/abs/1706.03762v7), [HTML v7](https://arxiv.org/html/1706.03762v7); arXiv non-exclusive distribution 1.0 |
| S6 | Ruibin Xiong et al., *On Layer Normalization in the Transformer Architecture* | [arXiv:2002.04745v2](https://arxiv.org/abs/2002.04745v2), [HTML v2](https://arxiv.org/html/2002.04745v2); arXiv non-exclusive distribution 1.0 |
| S7 | Jingjing Xu et al., *Understanding and Improving Layer Normalization* | [arXiv:1911.07013v1](https://arxiv.org/abs/1911.07013v1), [HTML v1](https://arxiv.org/html/1911.07013v1); arXiv non-exclusive distribution 1.0 |
| S8 | Thomas Bachlechner et al., *ReZero is All You Need: Fast Convergence at Large Depth* | [arXiv:2003.04887v2](https://arxiv.org/abs/2003.04887v2), [HTML v2](https://arxiv.org/html/2003.04887v2); arXiv non-exclusive distribution 1.0 |
| S9 | Hugo Touvron et al., *Going deeper with Image Transformers* | [arXiv:2103.17239v2](https://arxiv.org/abs/2103.17239v2), [HTML v2](https://arxiv.org/html/2103.17239v2); arXiv non-exclusive distribution 1.0 |
| S10 | Hongyu Wang et al., *DeepNet: Scaling Transformers to 1,000 Layers* | [arXiv:2203.00555v1](https://arxiv.org/abs/2203.00555v1), [HTML v1](https://arxiv.org/html/2203.00555v1); arXiv non-exclusive distribution 1.0 |
| S11 | Fei Wang et al., *Residual Attention Network for Image Classification* | [arXiv:1704.06904v1](https://arxiv.org/abs/1704.06904v1), [HTML v1](https://arxiv.org/html/1704.06904v1); arXiv non-exclusive distribution 1.0 |
| S12 | Nelson Elhage et al., *A Mathematical Framework for Transformer Circuits* | [dated HTML, published 2021-12-22](https://transformer-circuits.pub/2021/framework/index.html); no visible article-level license or Creative Commons notice |

The actual license target for S1–S11 is
[arXiv non-exclusive distribution 1.0](https://arxiv.org/licenses/nonexclusive-distrib/1.0/).
No NC/ND, CC BY-SA, or CC BY-NC-SA notice was observed in the final paper-page
register. This is an observation about fetched notices, not a legal determination
about every associated material.

## 3. Submission histories and response pins

Dates below are UTC dates from versioned abstract-page submission histories. The
pinned version is the one used for technical inspection.

| ID | Version history checked |
|---|---|
| S1 | v1 2015-12-10 |
| S2 | v1 2016-03-16; v2 2016-04-12; **v3 2016-07-25** |
| S3 | v1 2016-05-20; **v2 2016-10-27** |
| S4 | v1 2016-07-21 |
| S5 | v1 2017-06-12; v2 2017-06-19; v3 2017-06-20; v4 2017-06-30; v5 2017-12-06; v6 2023-07-24; **v7 2023-08-02** |
| S6 | v1 2020-02-12; **v2 2020-06-29** |
| S7 | v1 2019-11-16 |
| S8 | v1 2020-03-10; **v2 2020-06-25** |
| S9 | v1 2021-03-31; **v2 2021-04-07** |
| S10 | v1 2022-03-01 |
| S11 | v1 2017-04-23 |
| S12 | HTML published 2021-12-22; no arXiv version was established in targeted searches |

The following response bodies were fetched on 2026-12-21. Byte counts and
SHA-256 values are reproducibility pins for this research pass. They do not make
a living HTML page immutable and do not replace versioned source links.

| ID | HTML bytes | SHA-256 |
|---|---:|---|
| S1 | 362,667 | `4bfe1eda302fa981e62efb8b8891c928fe450623775251bf57cedcd5b971ef90` |
| S2 | 212,374 | `c1c49d9fd13fb4d0dd0aab0e6c177fc2538e967b49bb38bef7f54668b921bb79` |
| S3 | 116,142 | `ffca677ad0af3e47fe983fdfb135ddb8ec65ccff87bc2265f56b6ff5b53b36a2` |
| S4 | 257,007 | `0c8078c546b53e781f6ce513255ec3ebfeec57a466d0d53373e9eb4abdd6a391` |
| S5 | 188,707 | `fe1288e9c6f8322156429ab44bf5ced203155f8ecc7ea9fe6cfd125872c72a3b` |
| S6 | 549,089 | `c9b4511c4b7f5de11f5b1ec7b1da9a14ef9b76c1e16f87488faeca2502661166` |
| S7 | 408,859 | `6c23f5432ad5aa19c07fa253497b3745117dc157389e3579096aa458b94690e7` |
| S8 | 234,397 | `87f4aabc36377118ec1c621a62670231394c9e17f663616ac723c6eaeeb9cf21` |
| S9 | 387,240 | `15d68a11033f4bd6b390ece27e28a45a63e0eca711e105b2efe1cd9fe9ff285e` |
| S10 | 380,126 | `6977b944312df83cacfda9f949ba6c2c507ce46c6de48961ba207becf12b9515` |
| S11 | 202,967 | `973521ece88ff7637be945ef86616072a5f8d12e1e9d20291040d4861229dd03` |
| S12 | 6,426,186 | `5b072df765d9dc659068841083d1b1e6012f04ad37f9ea62c11908b30eb61350` |

## 4. Technical source verification

These records identify targeted material inspected. They do not claim full manual
proofreading or independent reproduction.

| ID | Material checked and method | Verification limit |
|---|---|---|
| S1 | Residual mapping `F=H-x`, identity shortcut passage, and optimization argument in versioned HTML | HTML-only targeted check; no model training or benchmark reproduction |
| S2 | Identity skip and after-addition activation, scaled/gated skip comparisons, and forward/backward equations in MathML | HTML-only equation check; downsampling and projection blocks need separate treatment |
| S3 | Unraveled path count, lesion and reordering experiments, and path-specific gradient discussion | HTML-only targeted check; no lesion experiment was rerun |
| S4 | Per-example mean and population variance across hidden units, normalization, gain, and bias equations | HTML-only equation check; affine behavior is examined again in S7 |
| S5 | `LayerNorm(x+Sublayer(x))` and residual connections around attention and feed-forward sublayers | Version 7 metadata and targeted HTML checked; no original training run |
| S6 | Post-LN and pre-LN sublayer equations, final LayerNorm, initialization analysis, and warm-up discussion | Mean-field conclusions are tied to the paper's assumptions and setup |
| S7 | Forward normalization versus derivatives of mean/variance, DetachNorm, LayerNorm-simple, and AdaNorm discussion | Authors' ablations are reported, not independently reproduced |
| S8 | ReZero update `x_{i+1}=x_i+α_iF(x_i)`, zero initialization, and normalization-complement discussion | HTML-only equation check; dynamical-isometry claims remain authors' results in their setting |
| S9 | LayerScale diagonal per-channel scaling, small nonzero initialization, CaiT architecture, and appendix comparisons | HTML-only targeted check; small nonzero initialization is not declared universally superior |
| S10 | DeepNorm update `LN(αx+G(x,θ))`, residual-branch weight scaling by `β`, and architecture-dependent constants | Pinned v1 visible text contains no SAN or “Scale-attention” passage; no SAN claim is made |
| S11 | Naive mask update `M⊙T`, ARL update `(1+M)⊙T`, sigmoid-mask range versus signed channel-attention variant, and signal-attenuation discussion | Fetched HTML contains model/section-specific CIFAR-100 values; no RAN benchmark number is used |
| S12 | Residual stream as a communication channel, direct path, additive heads, path expansion, and layer-normalization technical details | Dated living HTML; no claim that all full Transformers have independent paths |

## 5. Repository commit pins and license-file checks

Repositories were resolved with `git ls-remote` on 2026-12-21. No repository was
cloned, no checkout was created, no package was installed, and no upstream
implementation was executed. These are default-branch tips resolved at
verification, not commits named by the papers. They pin the metadata inspected
at that time, not a claim that the tree is the exact code used for a paper's
experiments. Commit pins identify metadata inspected at that time.

| Repository and paper evidence | Exact commit pin | Inspected license and root metadata | Scope |
|---|---|---|---|
| [KaimingHe/resnet-1k-layers](https://github.com/KaimingHe/resnet-1k-layers/tree/fde7ee93c464d8312ca9b3df1c488cb245a9e2c1), linked by S2 | `fde7ee93c464d8312ca9b3df1c488cb245a9e2c1` (`master`) | Root contents contained `.gitignore`, `README.md`, and `resnet-pre-act.lua`; pinned root `LICENSE` request returned HTTP 404. No root license was inferred | Metadata only; no code copied and no dependency terms audited |
| [majumderb/rezero](https://github.com/majumderb/rezero/tree/e2c94a825c5564217e8cf4d75a28d59cab1d7029), linked by S8 | `e2c94a825c5564217e8cf4d75a28d59cab1d7029` (`master`) | [Pinned LICENSE](https://github.com/majumderb/rezero/blob/e2c94a825c5564217e8cf4d75a28d59cab1d7029/LICENSE) is MIT, copyright 2020 Bodhisattwa Majumder; `requirements.txt` declares `torch==1.4.0` | MIT applies to upstream code/docs, not to this original example; dependency was not installed |
| [facebookresearch/deit](https://github.com/facebookresearch/deit/tree/7e160fe43f0252d17191b71cbb5826254114ea5b), linked by S9 | `7e160fe43f0252d17191b71cbb5826254114ea5b` (`main`) | [Pinned LICENSE](https://github.com/facebookresearch/deit/blob/7e160fe43f0252d17191b71cbb5826254114ea5b/LICENSE) is Apache License 2.0; pinned README and README_cait declare repository-level Apache 2.0; root `NOTICE` request returned HTTP 404 | Code/docs terms recorded separately from assets; no checkpoint downloaded or used |

The DeiT paper-linked README inspects a model zoo, but this contribution does
not reproduce a checkpoint URL or download a model. The repository-level Apache
statement is not treated as a separate audit of every externally hosted asset or
third-party dependency. Asset-specific terms remain unverified and are not relied
on. The ResNet repository's README notes a Torch ResNets dependency; its terms
were not inspected because no upstream code or dependency was used.

## 6. Search and selection record

Research was performed on 2026-12-21 UTC. This was a targeted foundation map, not
a systematic review.

- Direct arXiv API and abstract-page metadata checks verified S1, S2, S4, S5, S6,
  S9, and initial candidates for other papers. A later aggregate API request
  received HTTP 429; no claim depends on that failed response.
- An exact arXiv title search for *Residual Networks Behave Like Ensembles of
  Relatively Shallow Networks* resolved S3 to `1605.06431v2`.
- OpenAlex discovery located S7 (`1911.07013`), S8 (`2003.04887`), S10
  (`2203.00555`), and S11 (`1704.06904`). Every located identifier was then
  checked against arXiv title, author, version, and license metadata.
- A final sequential abstract-page fetch verified all 11 arXiv titles, authors,
  current versions, submission histories, and displayed license targets. The
  corresponding versioned HTML bodies were fetched for targeted inspection.
- Several recalled identifiers were rejected after title metadata proved them
  unrelated: `1605.06049` (*A Multi-Batch L-BFGS Method for Machine Learning*),
  `2003.02100` (*Multiple scaling limits of U(N)^2 × O(D) multi-matrix models*),
  `2105.03403` (*Influence of bulk mass distribution on orbital precession of S2
  star in Yukawa gravity*), `2009.05152` (*CasGCN: Predicting future cascade
  growth based on information diffusion graph*), `2101.05296` (an ALMA astronomy
  paper), `1912.09193` (*Eliminating turbulent self-interaction through the
  parallel boundary condition in local gyrokinetic simulations*), and
  `2202.10624` (*Passive verification protocol for thermal graph states*). None
  is a final source or evidence for a claim.
- An arXiv all-fields search for `SkipInit` returned later papers mentioning the
  method, not the original SkipInit paper. SkipInit is therefore not a primary
  source here; mentions in S8 and S9 are not treated as independent verification
  of SkipInit.
- OpenAlex title searches for *A Mathematical Framework for Transformer
  Circuits* and *The Logit Lens* did not produce a usable target record. S12 was
  instead verified directly as dated Transformer Circuits HTML. The Logit Lens
  was excluded rather than cited from an unverified identifier.
- A Crossref title query for *Going Nested with Vision Transformers* did not
  resolve the intended paper. The actual S9 arXiv title was verified as *Going
  deeper with Image Transformers*; the alias was not used.
- Semantic Scholar requests received HTTP 429. ArXiv API rate limiting and
  unsuccessful discovery attempts were not used as evidence. No repository badge,
  search snippet, or guessed acronym was substituted for an inspected source.

## 7. Rights flags for maintainer review

- No NC/ND, CC BY-SA, or CC BY-NC-SA notice was observed in the final paper-page
  register. No adaptation clearance under those licenses is claimed or decided
  here.
- S1–S11 display arXiv's non-exclusive distribution notice. The actual license
  text grants arXiv distribution rights, not a general reuse license. This
  contribution uses original paraphrase and short attributed expressions rather
  than redistributing full paper text or figures.
- S12 has no visible article-level license or Creative Commons notice in fetched
  HTML. Embedded loader JavaScript contains a comment pointing to
  `loader.js.LICENSE.txt`; the corresponding URL returned HTTP 403 during the
  check. No article-level reuse grant is inferred from that embedded script
  comment. Maintainer review is required before any verbatim article reuse.
- The pinned ResNet repository has no root license file at the inspected commit.
  Maintainer review is required before any upstream code reuse. No such code is
  included here.
- DeiT checkpoint or other asset-specific terms were not audited. No asset is
  included or specifically linked by this contribution. Maintainer review is
  required before adding a checkpoint, dataset, or other asset.
- Paper, code, and asset terms are deliberately separate. MITNC-1.0 does not
  relicense any linked paper, repository, dependency, dataset, weight, checkpoint,
  or other third-party material.

## 8. Original example and test results

[`residual_example.py`](residual_example.py) and
[`test_residual_example.py`](test_residual_example.py) are original code written
for this contribution. They use only `math`, `typing`, and `unittest` from the
Python standard library. The implementation is not a transcription of an
upstream repository.

Environment: **Python 3.13.17**. No packages were installed and no downloads or
network requests were needed for the example or tests.

From this topic directory, the following commands were run:

```sh
python -B residual_example.py
python -B -m unittest discover -s . -p "test_*.py" -v
```

Observed example output:

```text
Synthetic arithmetic only; no model or benchmark is run.
linear residual derivative at depth 8, branch scale -0.5: 0.00390625
linear residual derivative at depth 8, branch scale 0.0: 1.0
linear residual derivative at depth 8, branch scale 1.0: 256.0
zero-scale residual: value=2.0, dy/dx=1.0, dy/dscale=4.0
pre-LN update: [2.0, 3.0]
post-LN update: [1.0, -1.0]
path counts for four blocks: [1, 4, 6, 4, 1]
fixed writes: [1.75, 1.5]
```

Observed unittest result: **exit 0; 7 tests ran; all passed (`OK`)**. The tests
cover known layer-normalization statistics, pre/post placement, zero-scale
identity and gate derivatives, vanishing and exploding scalar derivatives, path
counts, additive writes, and explicit validation errors. They do not test a
complete language model, an upstream implementation, a paper benchmark, or a
production system.

## 9. Documentation validation

- A standard-library static pass checked all three Markdown files (`README.md`, `PROVENANCE.md`, and `NOTICE.md`) for local absolute paths, file URLs, trailing whitespace, prohibited editorial markers, missing relative-link targets, and malformed source-register rows. It found 57 Markdown
  links, including 29 unique external links, and verified exactly 12 source-register
  rows and 12 response-pin rows. It also parsed both Python files with `ast` and
  executed the example and tests. Result: **pass**.
- A HEAD/GET reachability check fetched all 29 unique external links on
  2026-12-21 UTC. All 29 returned HTTP 200 after redirects. A separate full-content
  pass verified all 12 recorded byte counts and SHA-256 values. Reachability and
  hash checks do not independently verify paper content or legal terms.
- The dedicated integration worktree was checked again with `git rev-parse HEAD origin/main` and
  `git status --short`; both refs remained at the historical baseline commit and
  that worktree remained clean. This does not assert the state of the separate
  `intelligence-archive` checkout. Result: **pass** for that worktree.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-21):** this new original research
  contribution is authorized by the maintainer for contribution under the
  archive's MITNC-1.0 license; it is not an existing submission.
- **Scope:** this contribution contains original explanatory prose, short
  attributed mathematical expressions, and an original standard-library
  illustration with tests. No upstream source code, datasets, weights,
  checkpoints, figures, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other
  third-party materials remain under their original licenses and are not
  relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license
  notices in this file and in the linked upstream materials.

## Archive license notice

The archive's MITNC-1.0 license, including Section 1 notice/flow-down and Section 2 NO CLAUDE exclusion/reservation, is included in [NOTICE.md](NOTICE.md). The notice does not by itself determine whether AI-assisted contribution or distribution is within the license scope; that requires separate maintainer review.
