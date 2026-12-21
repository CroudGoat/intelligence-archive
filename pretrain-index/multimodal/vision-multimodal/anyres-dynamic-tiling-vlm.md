---
id: anyres-dynamic-tiling-vlm
name: "AnyRes Dynamic High-Resolution Tiling & Global-Thumbnail Context"
category: vision-multimodal
modalities:
  - vision
  - multimodal
era: 2024
summary: "Lets fixed-resolution ViT encoders handle arbitrary high-resolution aspect ratios (PDFs, UI screenshots, wide charts) by selecting an optimal tile grid, encoding each cropped tile at native ViT resolution, and appending a downsampled global thumbnail tile with explicit row/tile separators."
optimizes:
  - downstream-inference
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - AnyRes
  - Dynamic High-Resolution Tiling
  - Dynamic Tiling VLM
  - LLaVA-NeXT Tiling
  - InternVL Dynamic Resolution
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: data-pipeline
symptoms_addressed:
  - val-downstream-mismatch
  - long-context-degradation
edges:
  requires:
    - vit-and-navit-native-resolution
  synergizes_with:
    - vlm-connectors-perceiver-qformer-pixel-unshuffle
    - vlm-dense-recaptioning-and-ocr-data-curation
    - document-packing-intra-doc-masking
  conflicts_with: []
  evolved_from:
    - vit-and-navit-native-resolution
observations:
  - source_label: "LLaVA-NeXT AnyRes (Liu et al., Jan 2024)"
    date: "2024-01"
    scale:
      params_total: "7B -> 34B LLM + CLIP-ViT-L/14 (336px base tiles)"
    outcome: positive
    metric: "ocr_docvqa_chartqa_and_world_knowledge"
    delta: "Splitting high-res images into up to a 2x2 grid of 336px tiles (plus 1 global downsampled thumbnail) dramatically boosted OCR, chart reading, and reasoning over fine visual details without modifying or retraining the underlying fixed-position ViT encoder"
    notes: "Later extended to AnyRes-Max / LLaVA-OneVision with spatial pooling to cap token growth across extreme resolutions."
    source_url: "https://llava-vl.github.io/blog/2024-01-30-llava-next/"
    locator: "Approach & Ablation sections"
  - source_label: "InternVL 1.5 Dynamic High-Resolution (Chen et al., OpenGVLab, 2024)"
    date: "2024-04"
    scale:
      params_total: "26B (6B InternViT + 20B InternLM2, up to 12 tiles of 448px + thumbnail)"
    outcome: positive
    metric: "high_res_document_and_ocr_benchmarks"
    delta: "Dynamic aspect-ratio matching up to 4K resolution (12 local 448x448 tiles + 1 global thumbnail, compressed 4x by pixel-unshuffle) narrowed the gap to proprietary frontier VLMs across DocVQA, ChartQA, InfoVQA, and OCRBench"
    notes: "Uses explicit <IMG_START>/<IMG_END> boundary tokens and pixel-unshuffle to keep up to 4K documents within ~3.3K LLM tokens."
    source_url: "https://arxiv.org/abs/2404.16821"
    locator: "Section 2.2, Table 1-4"
  - source_label: "DeepSeek-VL2 Dynamic Tiling (Wu et al., DeepSeek, 2024)"
    date: "2024-12"
    scale:
      params_total: "3B / 16B / 28B MoE (1B / 2.8B / 4.5B active, SigLIP-SO400M 384px tiles)"
    outcome: positive
    metric: "visual_grounding_ocr_and_sparse_prefill_efficiency"
    delta: "Combined dynamic aspect-ratio tiling with explicit row-newline and view-separator learned tokens plus an MoE LLM backbone, delivering strong high-res OCR/chart/document grounding at much lower active FLOPs per visual token"
    notes: "Row-newline tokens explicitly encode 2D tile grid topology for the causal LLM."
    source_url: "https://arxiv.org/abs/2412.10302"
    locator: "Section 2.1, Table 1-3"
assumptions:
  relies_on:
    - "A fixed-resolution pretrained ViT (e.g., 336px, 384px, or 448px) whose position embeddings must not be stretched excessively."
    - "Explicit 2D layout separators (row newline tokens and/or global-vs-local view separators) so the LLM can reassemble tile boundaries."
    - "Downstream pixel-unshuffle or spatial pooling so multi-tile sequences fit comfortably inside LLM context budgets."
  why_it_stalled: "Tiling introduces seam discontinuities and redundant square padding on awkward aspect ratios; newer native-resolution ViTs with 2D axial RoPE and variable-length packed attention (Qwen2.5-VL / NaViT) bypass tiling entirely when you can afford to retrain the ViT."
sources:
  - title: "LLaVA-NeXT: Improved reasoning, OCR, and world knowledge"
    url: "https://llava-vl.github.io/blog/2024-01-30-llava-next/"
    kind: blog
  - title: "How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites (InternVL 1.5)"
    url: "https://arxiv.org/abs/2404.16821"
    kind: paper
  - title: "DeepSeek-VL2: Mixture-of-Experts Vision-Language Models for Advanced Multimodal Understanding"
    url: "https://arxiv.org/abs/2412.10302"
    kind: paper
---

## Problem & Motivation

Off-the-shelf vision encoders like CLIP-ViT-L/14 (`336px`) and SigLIP-SO400M (`384px`) use **fixed absolute 2D positional embeddings**. Feeding a `2400×600` wide table or a `1200×3200` PDF page directly into a square `384×384` resize either squashes text into unreadable sub-pixel blobs or destroys aspect geometry.

**AnyRes dynamic tiling** lets you keep an off-the-shelf fixed-resolution ViT completely intact while scaling input detail up to 4K:
1. Enumerate candidate integer grids `(g_h, g_w)` with `min_tiles <= g_h * g_w <= max_tiles`.
2. Pick the grid matching the original image's aspect ratio with minimal wasted area and minimal upscaling distortion.
3. Resize the image to `(g_w * tile_size, g_h * tile_size)` and slice into `g_h * g_w` non-overlapping local tiles.
4. Also resize the entire image to `(tile_size, tile_size)` as **1 global thumbnail tile** so the LLM never loses coarse scene layout, multi-panel relationships, or cross-tile object continuity.
5. Encode all tiles as a batched ViT forward pass (zero variable-length flash-attn needed inside the ViT!), apply `2×2` pixel-unshuffle, insert **row-newline** and **view-separator** tokens, and concatenate into the LLM prompt.

*(Note: Distinct from `vit-and-navit-native-resolution`, which modifies the ViT architecture itself via packed varlen attention and 2D axial RoPE instead of tiling fixed-size crops.)*

## Mechanism & Clean-Room Architecture

Two subtle details make dynamic tiling work reliably in practice:
- **Aspect-ratio scoring function:** Maximizing *effective filled area* (and breaking ties by minimizing `abs(target_ar - img_ar)` while avoiding excessive upscaling of tiny images) prevents wasting tokens on empty padding or splitting a tiny `200×200` icon into 12 zoomed-in blurry tiles.
- **Explicit 2D topology tokens:** Learned `[NEWLINE]` tokens placed at the end of every tile-row (or every patch-row inside the reassembled 2D grid, as in DeepSeek-VL2 / LLaVA-NeXT `unpad`) plus a `[VIEW_SEP]` between the global thumbnail and local tiles tell the 1D causal LLM *exactly* where rows wrap.

```python
def select_best_tile_grid(
    img_w: int,
    img_h: int,
    tile_size: int = 384,
    min_tiles: int = 1,
    max_tiles: int = 9,
) -> tuple[int, int]:
    """Selects (g_w, g_h) minimizing aspect distortion & wasted area (InternVL/AnyRes style)."""
    orig_ar = img_w / max(img_h, 1)
    orig_area = img_w * img_h
    candidates = [
        (gw, gh)
        for n in range(min_tiles, max_tiles + 1)
        for gw in range(1, n + 1)
        for gh in range(1, n + 1)
        if min_tiles <= gw * gh <= max_tiles
    ]
    candidates = sorted(set(candidates), key=lambda g: g[0] * g[1])

    best_grid, best_diff, best_area = (1, 1), float("inf"), 0.0
    for gw, gh in candidates:
        target_ar = gw / gh
        ar_diff = abs(orig_ar - target_ar)
        target_area = (gw * tile_size) * (gh * tile_size)
        if ar_diff < best_diff - 1e-6:
            best_diff, best_grid, best_area = ar_diff, (gw, gh), target_area
        elif abs(ar_diff - best_diff) <= 1e-6:
            # Prefer larger grid only if image actually has enough native pixels
            if target_area > 0.5 * orig_area and target_area < best_area:
                best_grid, best_area = (gw, gh), target_area
            elif orig_area >= 0.5 * target_area and target_area > best_area:
                best_grid, best_area = (gw, gh), target_area
    return best_grid

def assemble_tile_tokens_2d(
    global_tokens: torch.Tensor,     # [Ht*Wt, D]
    local_tokens: torch.Tensor,      # [gh*gw, Ht, Wt, D]
    gh: int,
    gw: int,
    newline_tok: torch.Tensor,       # [1, D]
    view_sep_tok: torch.Tensor,      # [1, D]
) -> torch.Tensor:
    """Reassembles local tiles into a true row-major 2D canvas with newline tokens (DeepSeek-VL2)."""
    Ht, Wt, D = local_tokens.shape[1:]
    # Rearrange tiles -> unified [gh*Ht, gw*Wt, D] grid
    canvas = local_tokens.view(gh, gw, Ht, Wt, D).permute(0, 2, 1, 3, 4).reshape(gh * Ht, gw * Wt, D)
    nl = newline_tok.expand(gh * Ht, 1, D)
    local_with_nl = torch.cat([canvas, nl], dim=1).reshape(-1, D)
    return torch.cat([global_tokens, view_sep_tok, local_with_nl], dim=0)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Tile-major vs. canvas-row-major flattening:** Flattening each tile independently (`[tile0, tile1, tile2, tile3]`) breaks horizontal sentences that cross a tile seam, forcing the LLM to mentally stitch left-to-right text spanning distant token indices. DeepSeek-VL2 and LLaVA-NeXT `unpad` reassemble tiles back into a **true unified `(gh*Ht, gw*Wt)` 2D canvas** before appending row-newline tokens!
- **Forgetting `unpad` after aspect-ratio letterboxing:** If you pad a wide image with black bars to fill the chosen grid, remove the padded feature rows/columns before feeding the LLM; otherwise you waste 20%–40% of visual tokens on empty black space.
- **Unbounded `max_tiles` causes DP stragglers & OOM:** A single 8K image in a batch with `max_tiles = 12–16` can emit 3×–10× more tokens than normal images. Always enforce `max_tiles` *and* either pack sequences or use a dynamic visual-token budget across batches.
- **Small-image over-tiling:** Upscaling a `224×224` icon into a `2×2` grid of `384px` tiles wastes 4× compute with zero extra information. Cap tile selection so tiny images fall back to `(1, 1)` (skip local tiles or omit thumbnail duplication!).
- **Missing global thumbnail:** Local-only tiling fails badly on global layout questions ("how many panels?", "compare top-left title to bottom-right legend") because the ViT never sees the full image in one self-attention window.
- **Double-counting thumbnail when `grid == (1, 1)`:** For small square images where `(1, 1)` is selected, avoid encoding the exact same image twice (keep only the single global view).

## Knobs & Hyperparameters

| Knob | Safe Default | Effect / Regime Notes |
|---|---|---|
| `tile_size` | `384` (SigLIP) / `448` (InternViT) / `336` (CLIP-L) | Must match pretrained ViT native resolution |
| `max_tiles` | `6–12` (train) / up to `12–24` (inference) | Higher improves dense 4K PDFs/OCR but scales prefill linearly/quadratically |
| Thumbnail tile | Always enabled when `gw * gh > 1` | Adds 1 tile cost; essential for coarse scene/layout grounding |
| Layout separators | Learned `[NEWLINE]` per row + `[VIEW_SEP]` | Critical for tables, multi-column PDFs, and bounding-box grounding |
| Pixel-unshuffle | `2x2` per tile (`256` tokens for `448px` ViT-14) | Keeps 12 tiles + thumbnail within ~3.3K LLM tokens |

## 100-Step Smoke Test

- **Aspect-ratio grid unit test:** Run `select_best_tile_grid` across extreme ratios (`1:4`, `4:1`, `16:9`, `3:4`, `1:1`, tiny `200×200`) and verify: (a) tiny images select `(1, 1)`, (b) `1:4` selects a tall column grid (`1×4`), (c) no duplicate `(1, 1)` thumbnail is appended.
- **Seam-continuity check:** Draw a horizontal text line across a tile boundary in a synthetic image, run `assemble_tile_tokens_2d`, and confirm tokens immediately left and right of the seam occupy adjacent indices inside the same row before `[NEWLINE]`.
- **Sequence-length histogram:** Verify max visual tokens per sample across 100 real training batches stays strictly below your configured budget with zero OOM spikes.

## When NOT to Use

- **When training a vision encoder from scratch with packed varlen FlashAttention:** Native-resolution ViTs with 2D axial RoPE (`vit-and-navit-native-resolution`, e.g., Qwen2.5-VL / NaViT) eliminate seam artifacts and duplicate global thumbnails cleanly.
- **Low-resolution classification or natural-scene captioning:** If objects occupy most of a `224–384px` frame with zero small text, dynamic tiling multiplies prefill cost for negligible gain.
- **Multi-frame video streams:** Tiling every frame of a 120-frame video explodes context; use single-tile or downsampled frame budgets (`framepack-context-packing-long-video` / Perceiver pooling) instead.
