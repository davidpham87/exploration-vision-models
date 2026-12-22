# Storage, Super-Resolution, and Deblurring Strategy

GAN experiments create thousands of near-identical images fast.
One careless loop saves 10,000 PNGs and quietly turns your cloud folder into a
digital attic.

This strategy keeps output sharp, reversible, and small.

---

## 1. Pick the Right Image Format for Each Job

PNG is simple, yet bloated for photos and stylized art.
Modern formats cut file size by 40–70% at equal visual quality.

| Format | Best For | Size vs PNG/JPEG | Speed (Encode / Decode) | Support (2026) | Caveat |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **JPEG XL (`.jxl`)** | Lossless masters & archives | Best lossless; ~20% smaller lossless JPG recompression | Fast decode; moderate encode | Chrome 155+, Firefox 158+, Python plugins | Check older mobile viewer apps |
| **AVIF (`.avif`)** | Smallest lossy previews & web | ~50% smaller than JPEG at equal look | **Slow encode**; fast decode | Very wide (Android, iOS, browsers) | Slow batch encoding on CPU |
| **WebP (`.webp`)** | Universal fallback & Drive preview | Good lossless & lossy (smaller than PNG/JPG) | Fast encode & fast decode | Universal (Google Drive, mobile, Python/PIL) | Trails AVIF/JXL on extreme ratios |
| **PNG (`.png`)** | Exact pixel masks & tiny sprites | Baseline (huge for photos!) | Fast | Universal | Avoid for large photo outputs |
| **HEIC (`.heic`)** | Apple-native camera inputs | Small lossy | Hardware accelerated on Apple | Weak on web / Linux ML pipelines | Skip for dataset storage |

### Our Exact Format Rule

```text
+-----------------------+------------------+----------------------------------+
| Bucket in Drive       | Format           | Why                              |
+-----------------------+------------------+----------------------------------+
| pictures/raw/         | Original / .jxl  | Keep source intact; no double    |
|                       |                  | lossy compression.               |
| pictures/datasets/    | .jxl (lossless)  | Zero artifact pollution; or      |
|                       | or .webp (q=90)  | WebP if fast Pillow load matters.|
| pictures/styled/      | .avif (q=65) or  | Smallest visual archive; fast to |
|                       | .webp (q=80)     | share and view in Drive.         |
| pictures/comparisons/ | .webp (q=82)     | Renders cleanly everywhere.      |
| Segmentation masks    | .png (8-bit gray)| Exact integer IDs, compresses    |
|                       |                  | tiny with flat regions.          |
+-----------------------+------------------+----------------------------------+
```

*(Note: verify AVIF/JXL thumbnails inside Google Drive web UI before converting
whole folders; `.webp` displays reliably across Drive previews and Colab.)*

---

## 2. Illustrative Storage Budget (10,000 Images)

These rough estimates show why **format + resolution** matter together:

| Resolution | PNG (lossless) | WebP (q=80) | AVIF (q=65) | Pixel Count vs 512 |
| :--- | :--- | :--- | :--- | :--- |
| `512 x 512` | ~3.5–5.0 GB | ~0.35–0.70 GB | ~0.20–0.45 GB | **1x** |
| `1024 x 1024` | ~12–20 GB | ~1.2–2.2 GB | ~0.7–1.4 GB | **4x** |
| `2048 x 2048` | ~45–80 GB | ~4–8 GB | ~2.5–5.0 GB | **16x** |

*Illustrative planning ranges — real sizes vary with image texture (flat anime
compresses much smaller than oil-painting brushstrokes).*

---

## 3. Do Not Store What You Can Recompute

The cheapest image on disk is the image you never save.

1. **Store the recipe, not every variation.**
   Save: `input_hash`, `model_sha256`, `lora_id`, `quant_mode`, `seed`, `args`.
   A JSON manifest for 10,000 runs takes ~2 MB instead of 20 GB.
2. **Deduplicate by SHA-256 hash.**
   Content images shared across 15 filter runs live **once** in `pictures/raw/`.
3. **Prune training checkpoints aggressively.**
   Keep only `best.pt`, `final.pt`, and quantized `.tflite`/`.litert` artifacts.
   Delete intermediate optimizer states after a run finishes.
   Optimizer state alone doubles or triples checkpoint size!
4. **Separate eval grids from full dumps.**
   Save a fixed 16-image contact sheet (`pictures/comparisons/`) every epoch.
   Skip saving 5,000 full-res previews per epoch.

---

## 4. Super-Resolution Strategy: "Store Small, Upscale on Demand"

Saving `2048x2048` outputs burns **16x** more space than `512x512`.
For galleries and previews, store compact stylized frames and upscale only when
a user exports or zooms in.

```text
Store on Drive (512x512 AVIF/WebP) ---> Display / Export
          |                                   |
          +--> [Optional 2x/4x SR Model] -----+--> 1024 / 2048 crisp output
```

### Lightweight SR Models Worth Testing

| Model | Upscale | Notes | License / Fit |
| :--- | :--- | :--- | :--- |
| **`realesr-general-x4v3`** (`SRVGGNetCompact`) | `4x` (or resize to `2x`) | Much smaller/faster than `RRDBNet` (`x4plus`); built for video/low latency | BSD-3-Clause (verify exact weight card) |
| **`QuickSRNet`** | `2x` / `4x` | Very lightweight conv net designed for mobile GPU/NPU | Mobile-friendly |
| **`RealESRGAN_x2plus`** (`RRDBNet`) | `2x` | Higher quality, heavier compute; run on Colab GPU or offline | BSD-3-Clause |

> **Honest caveat:** Super-resolution *invents* plausible detail.
> It does not recover exact ground-truth pixels.
> Never run SR *before* measuring PSNR/SSIM/LPIPS against original targets, or
> you fool your own metrics.

---

## 5. Deblurring Strategy (Remove Blur)

Style GANs often look blurry for **two totally different reasons**.
Fix the right cause before adding another model to your app.

### Case A: Motion or Focus Blur in the Input Photo

Fix blur *before* or *separately* from style transfer:

1. **Classical fast baseline (zero ML weights):**
   - **Unsharp Mask:** boosts edge contrast in `< 1 ms`.
   - **Wiener / Richardson-Lucy deconvolution:** works when you know the blur
     kernel (e.g., uniform camera shake).
   - *Catch:* classical filters amplify sensor noise and add white halos.
2. **Lightweight neural deblurring (on-device / Colab):**
   - **`DeblurGAN-v2` (MobileNet / MobileNet-DSC backbone):**
     FPN generator + relativistic discriminator. It runs **10–100x faster**
     than heavy backbones and fits real-time video pipelines.
   - **`NAFNet`:** clean CNN design (no heavy attention blocks); strong
     PSNR/SSIM, practical on mobile with **tiling** (`tile` + `tile_pad`).

### Case B: Soft or Blurry GAN Output

Do **not** tape a deblur model onto a blurry generator!
That is like buying louder speakers to fix a bad microphone.
Fix the generator training itself:

1. **Add edge-aware or high-frequency loss** (Sobel / Laplacian / FFT loss).
2. **Replace transposed convs** with bilinear upsample + conv (cleaner edges).
3. **Avoid excessive TV loss weight** (high TV loss irons out real brush texture).
4. **Check quantization clipping:** if INT8 turns crisp lines soft, switch to
   **FP16** or **W8A16**.
5. **Apply mild sharpening (`unsharp mask`, amount `0.2–0.4`) only at the very
   end**, after masked blending.

---

## 6. Recommended Folder Workflow (Google Drive)

```text
Antigravity/Antigravity Data/exploration-vision-models/  [anyone: reader]
├── pictures/
│   ├── raw/           # Immutable source photos (hashed, JXL/WebP/original)
│   ├── datasets/      # Small curated packs + manifest.json (license, sha256)
│   ├── styled/        # Compact 512x512 stylized outputs (AVIF/WebP)
│   └── comparisons/   # 16-image epoch grids & A/B quantization strips
├── weights/
│   ├── checkpoints/   # Best/final float32 weights only (no optimizer state)
│   ├── lora/          # Tiny style adapter packs (1–2 MB each)
│   ├── litert/        # Exported float32 .tflite/.litert files
│   └── quantized/     # Final FP16 / INT8 / W8A16 deployable models
└── docs/              # Learning guide, dataset catalog, storage strategy
```

---

## Key References

- [Image Formats Comparison (2026): AVIF vs WebP vs JPEG XL](https://fixphotolab.com/blog/avif-vs-webp-vs-jpeg-xl/)
- [Real-ESRGAN Architecture & Variants](https://www.libreyolo.com/docs/models/real-esrgan)
- [DeblurGAN-v2 Paper (ICCV 2019)](https://arxiv.org/html/1908.03826v1)
- [Running Real-ESRGAN and NAFNet on Android (2026)](https://dev.to/nabil_aman_/running-real-esrgan-and-nafnet-on-android-engineering-a-100-on-device-ai-video-upscaler-5c1o)
