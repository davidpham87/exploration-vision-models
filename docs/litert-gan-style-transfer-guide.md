# Build Tiny LiteRT GANs for On-Device Style Transfer

You want Instagram-style photo filters that run on a phone in milliseconds.
No cloud bill. No spinning wheel. Just pixels in, art out.

This guide walks you through each step in plain, active English.
It covers tiny GANs, LoRA, quantization, and LiteRT export.
It also covers object boxes, masks, and tags for smart filters.

> **Reality check (2026):** Old blog posts still tell you to run
> `ai-edge-quantizer` or quantize during conversion.
> Google deprecated both paths.
> Today, use `litert-torch` and `litert-quantizer` instead.

---

## The Pipeline at a Glance

Before you write code, picture the whole system on one screen.

```text
+----------------------------------------------------------------------+
|                    TRAINING (Colab T4 / GPU)                         |
|  Content + Style Images --> Small Generator (GAN / NST) + Losses     |
|           |                        |                                 |
|           v                        v                                 |
|   Optional LoRA Pack      Full Float32 Checkpoint (.pt / SavedModel) |
|    (merged at export)              |                                 |
+------------------------------------+---------------------------------+
                                     |
                                     v
+----------------------------------------------------------------------+
|                   EXPORT & COMPRESSION (CPU / Colab)                 |
|  1. Merge LoRA deltas into base weights (zero runtime cost).         |
|  2. Convert to float32 LiteRT (.tflite) with litert-torch.           |
|  3. Calibrate + quantize with litert-quantizer (FP16 or INT8).       |
+------------------------------------+---------------------------------+
                                     |
                                     v
+----------------------------------------------------------------------+
|                    ON-DEVICE INFERENCE (LiteRT)                      |
|  Camera Frame --> [Box / Mask / Tag] --+                             |
|       |                                v                             |
|       +--> Tiny GAN (GPU / NPU) --> Blend by Mask --> Output Image   |
+----------------------------------------------------------------------+
```

Notice the rule of three: train big enough, shrink ruthlessly, blend smartly.
One giant model burns your battery.
One tiny model plus a mask looks twice as good for half the heat.

---

## Step 1: Pick a Small Generator Architecture

Large diffusion models need gigabytes of RAM and seconds per photo.
A phone camera wants 30 frames per second, not a coffee break.

Pick a feed-forward convolutional generator instead:

| Model Family | Typical Size (FP16) | Strengths | Best Use |
| :--- | :--- | :--- | :--- |
| Fast Neural Style (Johnson) | 3–8 MB | Very fast (`13.9 ms` p50*) | One artistic filter per file |
| AnimeGANv3 (tiny variants) | 4–12 MB | Crisp lines, flat color | Anime and cartoon filters |
| MobileStyleGAN | 10–20 MB | Style mixing controls | Face and portrait edits |
| CycleGAN (ResNet-6, narrowed) | 6–15 MB | Unpaired domain transfer | Photo to painting / sketch |

*\*Measured on Galaxy S26 with LiteRT 2.2.0 GPU (ML Drift) for
`litert-community/Fast-Neural-Style-LiteRT` (`style_candy_fp16`).*

### Design Tricks That Shrink the Model Early

- Replace standard `3x3` convolutions with **depthwise-separable convolutions**.
  You cut multiply-add work by roughly 8x with minimal visual loss.
- Use **bilinear resize + `3x3` conv** instead of transposed convolutions.
  This stops ugly checkerboard artifacts before they start.
- Prefer **InstanceNorm** or **GroupNorm** over **BatchNorm** for style.
  Wait: BatchNorm folds cleanly into conv layers, while InstanceNorm does not.
  Test both on device speed before you lock your choice.
- Cap training width at `32` or `48` base channels instead of `64`.
  Cutting channels in half cuts FLOPs by about **4x**.

---

## Step 2: Train With Clean Losses (Not Just Adversarial Hope)

GANs are famously moody.
Give a generator only an adversarial loss, and it invents psychedelic soup.
Pair it with calm, steady anchor losses:

1. **Content loss (VGG feature map or L1):** keeps shapes and faces recognizable.
2. **Style loss (Gram matrix or feature stats):** copies brush strokes and color.
3. **Total Variation (TV) loss:** smooths noisy pixel confetti.
4. **Adversarial loss (optional lightweight PatchGAN):** adds crisp texture.

Start **without** the discriminator first (Fast Neural Style).
Get a boring, clean filter working in 30 minutes on a T4 GPU.
Then add a discriminator only when the output looks too smooth.

---

## Step 3: Adapt Styles Fast With LoRA (and Merge Before Export)

Training a full GAN from scratch for every new filter wastes GPU hours.
**LoRA** (Low-Rank Adaptation) solves that problem with tiny math.

Instead of updating a whole weight matrix $W$ (size $d \times k$), you freeze
$W$ and learn two skinny matrices:

$$
W' = W + \frac{\alpha}{r} B A
$$

Here, $A$ has shape $r \times k$ and $B$ has shape $d \times r$.
Pick a small rank like $r = 4$, $8$, or $16$.
You cut trainable parameters by 90% or more.

```text
+--------------------+         +--------+
|  Frozen Base W     |   +     | B x A  |   ==>   Merged Weight W'
|  (large, shared)   |         | (tiny) |         (zero extra latency!)
+--------------------+         +--------+
```

### How to Use LoRA With Small Style GANs

1. **Train one strong base generator** on mixed photo-to-art styles.
2. **Attach LoRA adapters** to convolution and projection layers for new styles.
3. **Save only the adapter** in Drive `weights/lora/` (often under 1–2 MB per
   filter).
4. **Merge $B A$ into $W$ before LiteRT export.**
   Runtime speed stays identical to the base model.
   If you ship LoRA unmerged, the phone does extra matrix math on every frame.
   That is like carrying a folded bicycle while jogging.

> **Watch out for quantization + LoRA:**
> Quantizing to INT8 *before* applying adapters can erase weight deltas into
> rounding noise.
> Always merge first, then quantize — or train with **configuration-aware
> LoRA** (or QAT) when shipping ultra-low-bit weights.

### Bonus: Knowledge Distillation

Have a big, slow diffusion or heavy GAN teacher that makes gorgeous images?
Use it to generate 2,000–5,000 paired inputs and outputs on Colab.
Train your tiny 5 MB student GAN directly on those pairs with L1 + LPIPS loss.
You skip unstable adversarial training and keep most of the visual magic.

---

## Step 4: Optimize for Quantization and Model Size

Quantization stores weights and activations in fewer bits.
Less precision means smaller files, lower memory traffic, and faster NPU math.

### Pick the Right Quantization Mode

| Mode | Size vs FP32 | Typical Visual Risk | Best Target Hardware |
| :--- | :--- | :--- | :--- |
| **FP16** | ~2x smaller | Almost zero | Mobile GPU (ML Drift, Metal) |
| **Dynamic Range (W8)** | ~4x smaller | Low to medium | Quick CPU baseline |
| **Full INT8 (W8A8)** | ~4x smaller | Medium (color banding!) | CPU & edge NPUs |
| **Mixed W8A16** | ~3–4x smaller | Low | Style outputs needing smooth gradients |

Style transfer hates aggressive quantization on **color ramps**.
Skies and cheeks turn into contour maps if activations clip to INT8.
Try **FP16 on GPU first**.
Move to **INT8 or W8A16** only when NPU speed or APK size forces you.

### Use the Modern Two-Step LiteRT Workflow

Google deprecated quantizing during conversion.
Run two clean steps instead:

1. **Export to a float32 LiteRT model** with `litert-torch` (from PyTorch):

```bash
pip install litert-torch litert-quantizer
```

2. **Quantize the float32 `.tflite` file** with `litert-quantizer`.
   Pass a **representative dataset** of 100–300 real photos for static INT8.
   Include dark night shots, bright skies, skin tones, and flat walls.
   If you calibrate only on sunny beaches, every indoor photo turns orange.

### Quantization-Aware Training (QAT)

Post-training quantization (PTQ) finishes in seconds, with no retraining.
If PTQ creates banding or blur, switch to **QAT**:

1. Start from your best float32 checkpoint.
2. Insert fake-quantization nodes (simulate INT8 rounding during forward pass).
3. Fine-tune for a short run (5–15% of normal steps) at a low learning rate.
4. Export to float32 LiteRT and quantize with `litert-quantizer`.

QAT lets the weights nudge themselves around rounding cliffs.
It takes one extra coffee, not a whole weekend.

### Extra Size Cuts (After Quantization)

- **Channel pruning:** drop low-L1-norm channels, then fine-tune briefly.
- **Weight clustering:** share centroids to improve zip/APK compression.
- **Remove dead heads:** never export discriminators or VGG loss networks!
  You laugh, yet people ship 50 MB discriminators inside phone apps every week.

---

## Step 5: Fast On-Device Inference With LiteRT

Converting the model is only half the race.
How you run it decides whether your phone stays cool or becomes a toaster.

1. **Use the LiteRT `CompiledModel` API** (LiteRT 2.x / Next).
2. **Choose hardware delegates carefully:**
   - **GPU (ML Drift / OpenCL / Metal):** best default for FP16 image GANs.
   - **NPU (vendor accelerators):** best watts-per-frame for static INT8 graphs.
   - **CPU (XNNPACK):** reliable fallback; keep models tiny (< 5M MACs/pixel).
3. **Fix input shapes at export.**
   Dynamic shapes force shader recompilation and break NPU compilation.
   Export `512x512` (fast preview) or `768x768` (export) as static graphs.
4. **Reuse input/output buffers.**
   Avoid allocating a new RGB array on every camera frame.
   Keep memory flat so the garbage collector stops photobombing your preview.
5. **Test on real hardware, not a laptop.**
   Measure `p50` and `p95` latency after 50 warm-up frames.
   Watch thermal throttling over a 60-second run.

---

## Step 6: Add Boxing, Segmentation, and Tagging

Global filters treat a human face the same way they treat brick asphalt.
Smart filters detect *what* is in the photo first, then apply style selectively.

### Three Building Blocks

| Task | Output | Good On-Device Models | Style Filter Use Case |
| :--- | :--- | :--- | :--- |
| **Boxing (Detection)** | `[x1, y1, x2, y2, label]` | MediaPipe Object Detector, `YOLO11n` | Find faces/pets; protect boxes |
| **Segmentation** | Per-pixel class mask | MediaPipe Image Segmenter, `YOLO11n-seg`, `MobileSAM` | Stylize sky/bg, keep person crisp |
| **Tagging (Labels)** | Top-k tags + scores | MobileNetV3/V4, SigLIP2-lite | Auto-pick filter (`sunset` -> warm) |

> **License note:** Check model weight licenses before shipping closed apps.
> For example, Ultralytics YOLO models carry AGPL/commercial restrictions;
> Qualcomm AI Hub provides export paths, not raw weight redistribution.
> MediaPipe tasks and Apache-2.0 backbones stay simpler for commercial use.

### How to Compose Them With Your Style GAN

```text
Input Photo (512x512)
       |
       +---> [Tagging Model]   --> "portrait, sunset" --> Pick style LoRA
       |
       +---> [Segmenter Mask]  --> Person=1.0, Bg=0.0 (feather edges!)
       |
       +---> [Tiny Style GAN]  --> Full Stylized Image
                                          |
       Output = mask * original + (1 - mask) * stylized   (smooth alpha blend)
```

Three practical tips make the blend look pro:

1. **Feather the mask edge** with a small Gaussian blur (3–7 px).
   Hard binary masks look like someone cut you out with kitchen scissors.
2. **Run segmentation at lower resolution** (`256x256`) and upsample the mask.
   Masks are smooth; style pixels are sharp.
   Save compute where eyes do not look.
3. **Cache tags per photo.**
   You only need to tag a gallery photo once, even if the user tries 10 filters.

---

## Step 7: Your First Hands-On Checklist (Colab T4)

Save outputs in our shared Google Drive folder (layout in
[storage-sr-deblur-strategy.md](./storage-sr-deblur-strategy.md#6-recommended-folder-workflow-google-drive)).

1. Grab 2,000 photos (`Unsplash Lite`) + 1–50 CC0 paintings (`MetFaces` or
   `PD12M`) to match Combo A in [datasets.md](./datasets.md).
2. Train one `Fast Neural Style` generator at `256x256`, then `512x512`.
3. Evaluate with LPIPS + side-by-side grids in Drive `pictures/comparisons/`.
4. Save the merged float32 checkpoint to Drive `weights/checkpoints/`.
5. Convert to float32 `.tflite`/`.litert` with `litert-torch`; save in
   `weights/litert/`.
6. Quantize to FP16 and static INT8 with `litert-quantizer` (200 calibration
   shots); save in `weights/quantized/`.
7. Compare file size, SSIM/LPIPS vs float32, and latency on a phone or emulator.
8. Add MediaPipe Image Segmenter for background-only stylization.
9. Stop your Colab session when done so idle billing returns to `0.00/hr`.

---

## Key References

- [LiteRT Model Optimization](https://developers.google.com/edge/litert/quantization/model_optimization)
- [LiteRT Torch (`google-ai-edge/litert-torch`)](https://github.com/google-ai-edge/litert-torch)
- [LiteRT Migration Guide](https://developers.google.com/edge/litert/migration)
- [Fast-Neural-Style-LiteRT on Hugging Face](https://huggingface.co/litert-community/Fast-Neural-Style-LiteRT)
- [AnimeGANv3 Project Page](https://tachibanayoshino.github.io/AnimeGANv3/)
- [MobileStyleGAN Paper](https://arxiv.org/html/2104.04767v2)
- [MediaPipe Repository (`google-ai-edge/mediapipe`)](https://github.com/google-ai-edge/mediapipe)
- [MediaPipe Tasks Guide (for AI Agents)](https://developers.google.com/edge/mediapipe/solutions/agents)
- [MobileSAM Docs](https://docs.ultralytics.com/models/mobile-sam)
