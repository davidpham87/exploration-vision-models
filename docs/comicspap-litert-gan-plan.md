# ComicsPAP Bubble-Free Dataset & LiteRT Style-Transfer GAN Plan

This document specifies an end-to-end plan to turn Golden Age comic panels
from [`VLR-CVC/ComicsPAP`](https://huggingface.co/datasets/VLR-CVC/ComicsPAP)
(CC-BY-SA-4.0) into a clean, bubble-free comic style dataset and train a tiny
on-device LiteRT style-transfer GAN.

See also:
- [datasets.md](./datasets.md)
- [litert-gan-style-transfer-guide.md](./litert-gan-style-transfer-guide.md)
- [storage-sr-deblur-strategy.md](./storage-sr-deblur-strategy.md)

---

## 1. Pipeline Architecture

```text
+------------------------------------------------------------------------------+
| COMIC STYLE DATASET + LITERT GAN PIPELINE                                    |
+------------------------------------------------------------------------------+
| [ComicsPAP] -> [SHA-256 Dedup] -> [RT-DETR Bubble/Text Box] -> [Dilate +12px]|
| (24.8k rows)   (unique panels)    (ogkalu ONNX, Apache-2.0)    (kill tails)  |
|                                                                      |       |
|  +---------------------------<---------------------------------------+       |
|  v                                                                           |
| [2D Free Mask] -> [Max-Empty-Rect DP] -> [Filter >= 224px] -> [256x256 WebP] |
|  (no bubbles)     (skip white voids)     (cluster by color)   (clean style)  |
|                                                                      |       |
| [Unsplash Lite] ------> [Generator G: 32-48ch DSC + Bilinear] <------+       |
| (content photos)        [Losses: VGG Content + Gram + TV + Color]            |
|                         [      + PatchGAN (edge-blurred negs)   ]            |
|                                           |                                  |
|              [Drop D/VGG] -> [litert-torch FP32] -> [litert-quantizer FP16]  |
+------------------------------------------------------------------------------+
```

---

## 2. Measured Source Facts (`VLR-CVC/ComicsPAP`)

Measured directly from the Hugging Face Datasets Server (`caption_relevance`
and 10 sampled panels):

| Metric | Measured Value |
| :--- | :--- |
| Config `caption_relevance` splits | 23,604 train / 932 test / 262 val |
| Total `caption_relevance` rows | 24,798 rows (16.9 GB download, 89.6 GB Arrow) |
| Config `char_coherence` splits | 10,157 train / 489 test / 143 val (22.2 GB) |
| Avg panels per row (`caption_relevance`) | 4.00 (`options` = 4, `context` = 0) |
| Total panel appearances | ~99,200 (`caption_relevance`) |
| Sampled median panel size (n=10) | **403 x 570 px** |
| Sampled panel size range | 276 x 321 px to 675 x 602 px |
| Sampled WebP thumb (`max 360px, q=76`) | 26.9 KB avg |
| License | CC-BY-SA-4.0 |

### Resolution Takeaway

Because panels are ~403 x 570 px (not 2K), clean bubble-free sub-crops mostly
land around **224–380 px**. Use **`256 x 256` patches** for style training.
Avoid upscaling tiny crops to `512 x 512`, or the generator learns soft blur.

---

## 3. Bubble & Text Detection + Clean Cropping

### Recommended Detector

- **Model:** [`ogkalu/comic-text-and-bubble-detector`](https://huggingface.co/models/ogkalu/comic-text-and-bubble-detector)
- **License:** Apache-2.0
- **Architecture:** RT-DETR v2 (`detector-v4-s_int8.onnx`, `detector.onnx`,
  and `model.safetensors`)
- **Detected classes:** `bubble`, `text_bubble`, `text_free`

### Step-by-Step Algorithm

1. **Stream and deduplicate by SHA-256.**
   `ComicsPAP` repeats panels across `context` and multiple-choice `options`.
   Hash raw panel bytes before detection so duplicates are skipped.
2. **Detect bubble and text bounding boxes.**
   Run `detector-v4-s_int8.onnx` (or `detector.onnx` on GPU) with a
   conservative confidence threshold (e.g., `0.30–0.40`) so faint lettering is
   caught rather than leaked into style crops.
3. **Dilate boxes by `+10` to `+14 px`.**
   Expand each box slightly to remove curved balloon borders, ink outlines,
   and pointing speech tails.
4. **Choose one clean-crop strategy:**
   - **Option A — Zero-Bubble Filter (purest):** keep only whole panels with
     `0` detected boxes (silent action frames, establishing shots, scenery).
   - **Option B — Maximal Empty Rectangle (highest yield):** build a binary
     mask (`0 = art`, `1 = dilated box`), downscale 4x for speed, and run the
     `O(H * W)` histogram **largest empty rectangle** DP algorithm. Project
     the best rectangle back to full resolution and crop from the original.
5. **Apply quality guards:**
   - Require `min(crop_w, crop_h) >= 224 px` (or `>= 192 px` for tight runs).
   - Drop extreme aspect ratios (`max(w/h, h/w) > 2.0`).
   - Drop flat white/black margins or blank gutters (low RGB std-dev check).
6. **Never fill bubbles with solid boxes or naive inpainting.**
   Masking bubbles with flat colors teaches the GAN to paint blank rectangles
   onto skies, walls, and faces.

### Storage Format & Provenance

Store outputs under Drive `pictures/datasets/comicspap_clean/`:
- Images: `.webp` (`q=90`) or lossless `.jxl`.
- `manifest.json`: `source`, `license`, `detector_id`, `conf_thresh`,
  `dilate_px`, `min_side_px`, `count`, and per-crop `sha256`, `orig_wh`,
  `crop_box`, and `kept_area_ratio`.

### Live Before / After Crop Preview

![ComicsPAP before and after crops](assets/comicspap/before_after_grid.webp)

Red boxes mark detected bubble and text regions on four sampled panels
(`#0`, `#1`, `#3`, `#5`). Green boxes mark the maximal empty rectangle after
dilation and aspect-ratio guarding. This preview uses the pure-PIL heuristic
fallback (`v3`); running RT-DETR on Colab catches thin speech-bubble tails.

### Colab / CLI Usage

Run [`scripts/crop_comicspap.py`](../scripts/crop_comicspap.py) locally with
the pure-PIL fallback or in Colab with ONNX RT-DETR (`onnxruntime` + `numpy`):

```bash
# Auto mode: uses RT-DETR when onnxruntime + numpy exist, else PIL fallback.
python3 scripts/crop_comicspap.py \
  --input-dir raw_panels \
  --output-dir comicspap_clean \
  --detector auto \
  --pad 12 \
  --min-side 224 \
  --save-before-after
```

Force a specific backend with `--detector rtdetr` or `--detector pil`.
The script writes clean `.webp` crops plus `manifest.json` with SHA-256
hashes, original dimensions, crop boxes, and kept area ratios.

---

## 4. Predicted Dataset Sizes (Planning Estimates)

| Scenario | Raw -> Unique Panels | Yield Assumption | Clean Crops | Est. Size (`256x256` WebP `q=90`) |
| :--- | :--- | :--- | :--- | :--- |
| **Starter** *(first 1.5k rows)* | ~6k -> ~2.5k–4k | ~55% clean rect | **1,500–2,200** | **~60–120 MB** |
| **Full Option A** *(zero-bubble)* | ~99k -> ~25k–50k | ~15–25% clean | **~4,000–12,000** | **~160–650 MB** |
| **Full Option B** *(max-rect >=224)* | ~99k -> ~25k–50k | ~45–65% clean | **~11,000–32,000** | **~450 MB–1.8 GB** |

Start with the **Starter** subset streamed directly in Colab (no need to
download the full 89.6 GB Arrow cache first).

---

## 5. Training a Comic Style-Transfer GAN for LiteRT

### Step 1: Cluster to One Cohesive Comic Style

`ComicsPAP` mixes many Golden Age publishers, colorists, and paper tints.
Training one tiny GAN on all crops averages line weights into muddy beige.

1. Compute simple features (HSV color histogram + Canny ink-edge density) or
   `EmbeddingGemma 2` vectors per clean crop.
2. Run K-means (`k = 5–10`).
3. Pick **one tight cluster** (e.g., bold black ink + primary colors,
   500–1,000 crops) per filter or LoRA adapter.

### Step 2: Unpaired Setup & Tiny Generator

- **Content (`X`):** 2,000 real photos from `Unsplash Lite` (`256` -> `512`).
- **Style (`Y`):** 500–1,500 clean crops from one `ComicsPAP` cluster.
- **Generator (`G`):** feed-forward ResNet generator:
  - `32` or `48` base channels.
  - Depthwise-separable `3 x 3` convolutions (~8x fewer MACs).
  - **Bilinear resize + `3 x 3` conv** (avoids checkerboard artifacts).
  - `InstanceNorm` or `GroupNorm` (benchmark speed vs `BatchNorm`).
  - Target footprint: **3–12 MB in FP16**.

### Step 3: Two-Stage Training Recipe (Colab T4)

1. **Stage 1 — Stable Warm-Up (~15–20 min, no discriminator):**
   - VGG feature **Content loss** (preserves geometry & faces).
   - VGG **Gram matrix Style loss** (transfers palette & ink texture).
   - Mild **Total Variation (TV) loss** (suppresses pixel noise).
2. **Stage 2 — Crisp Ink & Halftone (~45–90 min, add PatchGAN `D`):**
   - **Real inputs to `D`:** clean comic crops `Y`.
   - **Fake inputs to `D`:** `G(X)` **plus edge-blurred copies of `Y`**
     (blur only around Canny edges). This CartoonGAN/AnimeGAN trick forces `D`
     to specifically reward **sharp black ink outlines**.
   - **Color-reconstruction loss:** constrain luminance/chroma drift (YUV or
     Lab) so skin tones and blue skies stay recognizable instead of turning
     aged newsprint yellow.
   - **Optional LoRA:** train one shared base generator across clusters, then
     attach rank `r = 4–8` LoRA adapters (< 2 MB each) per comic palette.
     Always merge $W' = W + \frac{\alpha}{r} B A$ before LiteRT export.

### Step 4: Export, Quantize & Run on LiteRT

1. **Drop dead heads:** remove PatchGAN `D` and VGG loss networks.
2. **Export float32 `.tflite`:** use `litert-torch` at a **fixed static
   shape** (e.g., `512 x 512`). Dynamic shapes break NPU compilation.
3. **Quantize with `litert-quantizer`:**
   - Start with **FP16** on mobile GPU (`ML Drift`) — best for flat comic
     fills and halftone gradients without contour banding.
   - For NPU **static INT8**, calibrate on 100–300 diverse `Unsplash Lite`
     photos (night scenes, bright skies, skin tones, flat walls). If banding
     appears, fall back to **W8A16** or brief QAT fine-tuning.
4. **Optional masked blending:** run MediaPipe Image Segmenter at `256 x 256`
   with a 3–7 px feathered blur to reduce comic distortion on faces while
   applying full style to backgrounds.

---

## 6. Verification Checklist

- [ ] Inspect 50 random crops visually for leaked speech-bubble fragments.
- [ ] Verify single-cluster color consistency before launching Stage 2.
- [ ] Compare Stage 1 vs Stage 2 on a fixed 16-image contact sheet
      (`pictures/comparisons/`).
- [ ] Verify FP16 vs W8A16 vs INT8 ink sharpness and gradient banding.
- [ ] Measure on-device `p50` / `p95` latency and 60-second thermal stability.
- [ ] Record `CC-BY-SA-4.0` attribution and share-alike notes in `manifest.json`
      before distributing derived model weights or datasets.
