# Provenance — generative image models and diffusion

## Source basis and artifact scope

- Primary sources: the diffusion research report and official documentation, read on 2026-12-20. `README.md` is an original synthesis with practical trade-offs reorganized for this folder.
- The required rights wording is the archive's standard contribution-rights section, reproduced verbatim at the end of this file.
- **No upstream code, data, weights, checkpoints, or model artifacts are vendored.** The only code in this folder is `examples/ddpm_noise_demo.py`, which is **original archive code** written for this folder. It uses synthetic vectors generated at runtime.

## Sources, exact links, and version-pin status

The research report's source table is the basis for the following links and verification labels. ArXiv IDs are exact permanent identifiers. The report did **not** record arXiv version suffixes or Diffusers documentation release/commit revisions, so this folder does not invent them. The unversioned arXiv links resolve to the current version at retrieval time; re-pin a version before relying on version-specific wording. `stable-diffusion-v1-4` is a model identifier, not a verified repository commit pin.

Verification labels used below are those recorded in the primary report:

- **A:** quoted arXiv API title search produced an exact title match and the listed arXiv ID; the arXiv abstract page was also checked.
- **O:** exact-title OpenAlex search produced the title and arXiv ID; the arXiv abstract page was independently checked. This alternate route was used for S11–S13 because arXiv search/API requests returned HTTP 429.
- **F:** relevant full-text HTML sections or passages were inspected; this does not claim that every page of the paper was read.
- **D:** official documentation or model-card page was fetched and the relevant parameter or passage was inspected.

| ID | Primary source / official documentation | Verification depth recorded by the report | Pin / scope note |
|---|---|---|---|
| **S1** | Jonathan Ho, Ajay Jain, Pieter Abbeel, *Denoising Diffusion Probabilistic Models* — <https://arxiv.org/abs/2006.11239> | **A+F**: exact arXiv title search; abstract and forward/reverse/simplified-loss passages checked. | arXiv:2006.11239; no version suffix recorded. |
| **S2** | Yang Song, Stefano Ermon, *Generative Modeling by Estimating Gradients of the Data Distribution* — <https://arxiv.org/abs/1907.05600> | **A+F**: exact arXiv title search; abstract and score-matching/denoising-objective passages checked. | arXiv:1907.05600; no version suffix recorded. |
| **S3** | Yang Song et al., *Score-Based Generative Modeling through Stochastic Differential Equations* — <https://arxiv.org/abs/2011.13456> | **A+F**: exact arXiv title search; abstract and reverse-SDE/probability-flow sections checked. | arXiv:2011.13456; no version suffix recorded. |
| **S4** | Alex Nichol, Prafulla Dhariwal, *Improved Denoising Diffusion Probabilistic Models* — <https://arxiv.org/abs/2102.09672> | **A+F**: exact arXiv title search; abstract and cosine-schedule/learned-variance/fewer-step passages checked. | arXiv:2102.09672; no version suffix recorded. |
| **S5** | Jiaming Song et al., *Denoising Diffusion Implicit Models* — <https://arxiv.org/abs/2010.02502> | **A+F**: exact arXiv title search; abstract, non-Markovian discussion, and step-count results checked. | arXiv:2010.02502; no version suffix recorded. |
| **S6** | Robin Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models* — <https://arxiv.org/abs/2112.10752> | **A+F**: exact arXiv title search; abstract, autoencoder/two-phase training, cross-attention, and compute passages checked. | arXiv:2112.10752; no version suffix recorded. |
| **S7** | William Peebles, Saining Xie, *Scalable Diffusion Models with Transformers* — <https://arxiv.org/abs/2212.09748> | **A+F**: exact arXiv title search; abstract, DiT design, conditioning, and Gflops/scaling passages checked. | arXiv:2212.09748; no version suffix recorded. |
| **S8** | Yaron Lipman et al., *Flow Matching for Generative Modeling* — <https://arxiv.org/abs/2210.02747> | **A+F**: exact arXiv title search; abstract and conditional-flow-matching/probability-path passages checked. | arXiv:2210.02747; no version suffix recorded. |
| **S9** | Xingchao Liu et al., *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow* — <https://arxiv.org/abs/2209.03003> | **A+F**: exact arXiv title search; abstract, linear-path/reflow, and few-step/distillation passages checked. | arXiv:2209.03003; no version suffix recorded. |
| **S10** | Yang Song et al., *Consistency Models* — <https://arxiv.org/abs/2303.01469> | **A+F**: exact arXiv title search; abstract, consistency-function definition, boundary condition, and training/sampling passages checked. | arXiv:2303.01469; no version suffix recorded. |
| **S11** | Jonathan Ho, Tim Salimans, *Classifier-Free Diffusion Guidance* — <https://arxiv.org/abs/2207.12598> | **O+F**: exact-title OpenAlex search returned the ID; arXiv abstract and CFG training/Algorithm 2/discussion passages checked. | arXiv:2207.12598; no version suffix recorded; OpenAlex route due to arXiv rate limiting. |
| **S12** | Chitwan Saharia et al., *Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding* — <https://arxiv.org/abs/2205.11487> | **O+F**: exact-title OpenAlex search returned the ID; arXiv abstract and T5/cross-attention/guidance/dynamic-thresholding passages checked. | arXiv:2205.11487; no version suffix recorded; OpenAlex route due to arXiv rate limiting. |
| **S13** | Mahmoud Assran et al., *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* — <https://arxiv.org/abs/2301.08243> | **O+F**: exact-title OpenAlex search returned the ID; arXiv abstract and I-JEPA method/compute passages checked. | arXiv:2301.08243; no version suffix recorded; OpenAlex route due to arXiv rate limiting. |
| **S14** | Hugging Face Diffusers, [DDIMScheduler documentation](https://huggingface.co/docs/diffusers/api/schedulers/ddim) | **D**: official page fetched; `num_train_timesteps`, `beta_schedule`, `set_timesteps`, and `eta` passages checked. | Living documentation; no release or commit pin recorded. |
| **S15** | Hugging Face Diffusers, [DDPMScheduler documentation](https://huggingface.co/docs/diffusers/api/schedulers/ddpm) | **D**: official page fetched; schedule, timestep, variance, and prediction-type parameters checked. | Living documentation; no release or commit pin recorded. |
| **S16** | Hugging Face Diffusers, [FlowMatchEulerDiscreteScheduler documentation](https://huggingface.co/docs/diffusers/api/schedulers/flow_match_euler_discrete) | **D**: official page fetched; `num_inference_steps`, sigmas/timesteps, and shift parameters checked. | Living documentation; no release or commit pin recorded. |
| **S17** | Hugging Face Diffusers, [Conditional image generation guide](https://huggingface.co/docs/diffusers/using-diffusers/conditional_image_generation) | **D**: official guide fetched; latent pipeline and `guidance_scale` quality/artifact guidance checked. | Living documentation; no release or commit pin recorded. |
| **S18** | Hugging Face Diffusers, [Stable Diffusion text-to-image API](https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/text2img) | **D**: official API page fetched; `guidance_scale`, `num_inference_steps`, cross-attention, and frozen-CLIP description checked. | Living documentation; no release or commit pin recorded. |
| **S19** | CompVis, [Stable Diffusion v1-4 model card](https://huggingface.co/CompVis/stable-diffusion-v1-4) | **D**: official model card fetched; latent/text-cross-attention/CLIP, noise loss, and conditioning-dropout details checked. | Model identifier `stable-diffusion-v1-4`; no revision commit recorded. |

## Verification notes and limitations

- The labels above are inherited from the primary research report; this folder did not perform a new full-text audit of every paper. In particular, S11–S13 use the report's documented OpenAlex exact-title route plus arXiv abstract cross-check because arXiv search/API requests were rate-limited. The other arXiv IDs were confirmed there by quoted arXiv title searches and abstract metadata.
- Paper-specific numerical statements in `README.md`, including the DDIM roughly 20–100-step experiments and the DiT roughly 15% Gflops cross-attention overhead, are **author-reported results for their respective setups**, not independently reproduced archive benchmarks or controlled comparisons across models. The compute formulas are schematics, not measured benchmark results.
- Official documentation was used for implementation-specific claims. Living documentation and unversioned arXiv URLs are exact source links, but they are not immutable version pins. No Diffusers release, repository commit, model revision, or arXiv version suffix was verified for this folder beyond the identifiers explicitly listed above.
- No upstream code was copied into the example. Mathematical equations are described in original prose and original Python vector arithmetic; the script does not import or execute an upstream diffusion library.

## Original archive code example

`examples/ddpm_noise_demo.py` is **original archive code** written for this folder. It uses only Python's standard library (`math`, `random`, and `typing`) and fixed-seed synthetic vectors. It demonstrates:

1. cumulative \(\bar\alpha_t\) values and closed-form DDPM forward noising;
2. inversion to estimate clean data from a synthetic noise prediction;
3. one DDPM posterior-mean reverse step without adding reverse randomness; and
4. classifier-free guidance in the CFG paper's \((1+w)\) conditional / \(w\) unconditional convention.

The noise predictor is an explicit synthetic oracle for algebra demonstration, not a trained model or checkpoint. The script performs no network access and writes no files. It was run successfully with **Python 3.13.17** using:

```sh
python examples/ddpm_noise_demo.py
```

All synthetic algebra checks passed, including forward-noising inversion, clean-estimate recovery, finite reverse-mean output, and the expected CFG values.

## Upstream license limitations

- The primary report verifies technical sources and passages, **not upstream reuse licenses**. No upstream license was independently audited for the linked papers, Diffusers pages, or the Stable Diffusion model card in this folder; accessibility must not be interpreted as permission to copy or relicense material.
- ArXiv open access is not treated as a reuse license. Hugging Face documentation, model cards, checkpoints, text encoders, autoencoders, and any linked datasets remain subject to their own terms. The Stable Diffusion v1-4 card is a factual implementation example only; its card/model terms and any associated component licenses were not verified here.
- **No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.** The example is original archive code and contains only synthetic runtime values. Linked upstream materials remain under their original licenses and are not relicensed by this folder or by MITNC-1.0.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the existing submission and this corrected rewrite are authorized for contribution under the archive's MITNC-1.0 license.
- **Scope:** this archive contributes original prose and, where present, a mechanically transcribed CSV with attribution. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored.
- **Upstream rights:** linked papers, repositories, datasets, and other third-party materials remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
