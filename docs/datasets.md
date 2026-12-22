# Open-Source Datasets for Style Transfer Training

Pick datasets by license and size before you hit download.
Your Google Drive has room.
Still, downloading 100 GB for a 3 MB filter is like renting a cargo ship to
deliver a pizza.

Start small (500–2,000 images). Scale up only after your baseline works.

---

## 1. Quick-Start Curated Table

| Dataset | Role | Size (Approx.) | License / Terms | Best Use | Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Unsplash Lite** | Content photos | ~700 MB zip (~1 GB raw) metadata/URLs only; pixels fetched separately | Commercial & non-commercial (per Unsplash Dataset terms) | Clean real-world photos, fast start | [unsplash/datasets](https://github.com/unsplash/datasets) |
| **MetFaces** | Artistic portraits | 1.6 GB aligned PNG (`1024x1024`); 13 GB raw | **CC0** (Public Domain, Met Museum) | Portrait style & oil-painting GANs | [NVlabs/metfaces-dataset](https://github.com/NVlabs/metfaces-dataset) |
| **Public Domain 12M (PD12M)** | Aesthetic content & art | 12.4M images (multi-TB full; stream subsets) | **CC0 / Public Domain** | Broad commercial-safe training | [PD12M paper](https://arxiv.org/html/2410.23144v1) |
| **WikiArt** | Artistic styles | 81,444 images (129 artists; ~30+ GB full) | Mixed artist copyrights / research use — verify per artwork | Multi-style painting & brush textures | [huggan/wikiart](https://huggingface.co/datasets/huggan/wikiart) |
| **DIV2K** | High-res content & SR | 800 train + 100 val 2K PNGs (~4 GB) | Academic / research only | Crisp content, super-res, deblur | [DIV2K ETH](https://data.vision.ee.ethz.ch/cvl/DIV2K/) |
| **COCO 2017** | Diverse content + boxes/masks | ~19 GB train (118k), ~1 GB val (5k) | Annotations CC-BY 4.0; image Flickr terms vary | Content images + segmentation masks | [cocodataset.org](https://cocodataset.org/) |
| **Places365** | Outdoor & indoor scenes | ~24 GB (`256x256` std) | Research / educational use | Landscape & architecture filters | [Places365 MIT](http://places2.csail.mit.edu/) |
| **CelebA-HQ** | Aligned faces | 30k faces (~89 GB build from raw) | Non-commercial research only | Selfie / face cartoonization | [celebA-HQ scripts](https://github.com/suvojit-0x55aa/celebA-HQ-dataset-download) |
| **AnimeGAN / AnimeGANv3 sets** | Anime/cartoon style | Varies (~50–500 MB per style pack) | Check upstream film/art copyright! | Learning / research anime filters | [AnimeGANv2](https://github.com/TachibanaYoshino/AnimeGANv2) / [AnimeGANv3](https://tachibanayoshino.github.io/AnimeGANv3/) |
| **Unsplash Full** | Large photo corpus | 7.4M+ URLs/meta (multi-TB if fetched) | Non-commercial research only | Large-scale pretraining | [unsplash/datasets](https://github.com/unsplash/datasets) |

> **Important licensing note:** This table is a technical summary, not legal
> advice. Always inspect the license on each dataset page before commercial
> release.

---

## 2. Recommended Starter Combos (Colab T4 Friendly)

### Combo A: Fast First Filter (Under 2 GB, Commercial-Friendly)

- **Content:** 2,000 photos from **Unsplash Lite** (resized to `512x512`).
- **Style:** 1–50 curated CC0 paintings from **MetFaces** or **PD12M**.
- **Time on T4:** ~15–30 minutes for a first `Fast Neural Style` checkpoint.

### Combo B: Portrait-to-Painting LoRA Pack

- **Content:** **Unsplash Lite** portraits (filter by tags).
- **Style:** **MetFaces** aligned `1024x1024` CC0 subset.
- **Extra win:** Run MediaPipe Image Segmenter to isolate faces and test
  masked blending right away.

### Combo C: Sharpness, Super-Res, and Deblur Experiments

- **Clean ground truth:** **DIV2K** (800 train + 100 val).
- **Synthetic degradation:** Downscale 2x/4x or add motion blur kernels on the
  fly during training. Zero extra Drive storage needed!

---

## 3. Dataset Pitfalls to Avoid

1. **Tiny skin-tone or lighting diversity:**
   Tests on AnimeGANv3 showed worse FID (up to 94% on Hayao) for
   underrepresented photos.
   Balance lighting, indoor/outdoor scenes, and skin tones from day one.
2. **Low-res JPEG artifacts in style inputs:**
   A GAN happily learns JPEG mosquito noise as part of your "artistic style."
   Inspect 20 random style crops before training.
3. **Mixing licenses in one folder:**
   Save a `manifest.json` per dataset in Drive `pictures/datasets/`.
   Log `source`, `license`, `count`, and `sha256` (see
   [storage-sr-deblur-strategy.md](./storage-sr-deblur-strategy.md#6-recommended-folder-workflow-google-drive)).
