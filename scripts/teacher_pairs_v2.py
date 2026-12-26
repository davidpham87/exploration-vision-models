"""Shared LCM-Dreamshaper + ControlNet Canny teacher pair generator."""

from __future__ import annotations

import io
import subprocess
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageOps

STYLE_SPECS: Tuple[Dict[str, str], ...] = (
    {
        "name": "golden_comic",
        "prompt": (
            "1940s vintage American comic book panel, bold black ink outlines, "
            "flat retro primary colors, classic cel shading, stylized art"
        ),
    },
    {
        "name": "noir_ink",
        "prompt": (
            "stark black and white graphic novel frame, dramatic high contrast "
            "monochrome shadows, solid black silhouettes, crisp white highlights"
        ),
    },
    {
        "name": "anime_cel",
        "prompt": (
            "vibrant anime film still, Makoto Shinkai and Studio Ghibli style, "
            "clean thin contours, smooth flat cel shaded colors, painted sky"
        ),
    },
    {
        "name": "ligne_claire",
        "prompt": (
            "European ligne claire comic panel, Herge and Moebius style, "
            "uniform crisp black contour lines, bold flat solid color blocks"
        ),
    },
)

NEG_PROMPT = (
    "hand, fingers, pencil, pen, brush, artist, desk, photorealistic, "
    "film grain, blurry, watermark, text, speech bubble, border, frame"
)


def pil_canny_control(img: Image.Image, size: int = 512) -> Image.Image:
    """Fast dependency-free Sobel/FindEdges control map aligned with input."""
    fit = ImageOps.fit(img.convert("RGB"), (size, size), Image.Resampling.LANCZOS)
    edges = fit.convert("L").filter(ImageFilter.FIND_EDGES)
    arr = np.asarray(edges, dtype=np.float32)
    arr = np.clip((arr - 18.0) * 3.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(np.stack([arr, arr, arr], axis=-1), mode="RGB")


def _postprocess_style(img: Image.Image, style_name: str) -> Image.Image:
    """Enforce crisp monochrome contrast for noir_ink targets."""
    if style_name != "noir_ink":
        return img
    gray = ImageOps.autocontrast(img.convert("L"), cutoff=1.0)
    return gray.convert("RGB")


def _load_lcm_controlnet_pipe():
    """Load LCM_Dreamshaper_v7 + ControlNet Canny in fp16 on CUDA."""
    import torch
    from diffusers import (
        ControlNetModel,
        LCMScheduler,
        StableDiffusionControlNetImg2ImgPipeline,
    )
    cnet = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11p_sd15_canny", torch_dtype=torch.float16
    )
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        "SimianLuo/LCM_Dreamshaper_v7",
        controlnet=cnet,
        torch_dtype=torch.float16,
        safety_checker=None,
    )
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to("cuda")


def _to_webp(img: Image.Image, quality: int = 86) -> bytes:
    """Encode PIL Image as WebP bytes."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="WEBP", quality=quality, method=4)
    return buf.getvalue()


def _write_pair_tar(
    tar_path: Path, src_blobs: Sequence[bytes], tgt_imgs: Sequence[Image.Image]
) -> None:
    """Save aligned source/target WebPs into a single tar archive."""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w") as tf:
        for i, (src_b, tgt_im) in enumerate(zip(src_blobs, tgt_imgs)):
            for kind, data in (("src", src_b), ("tgt", _to_webp(tgt_im))):
                info = tarfile.TarInfo(name=f"{i:04d}_{kind}.webp")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))


def _run_lcm_batch(
    pipe: Any, style: Dict[str, str], s_chunk: Sequence[Image.Image],
    c_chunk: Sequence[Image.Image], seed: int,
    strength: float = 0.90, cnet_scale: float = 0.52,
    steps: int = 8, guidance: float = 2.2,
) -> List[Image.Image]:
    """Run one LCM + ControlNet Canny img2img batch."""
    import torch
    gen = torch.Generator(device="cuda").manual_seed(seed)
    raw = pipe(
        prompt=[style["prompt"]] * len(s_chunk),
        negative_prompt=[NEG_PROMPT] * len(s_chunk),
        image=list(s_chunk), control_image=list(c_chunk),
        strength=strength, controlnet_conditioning_scale=cnet_scale,
        num_inference_steps=steps, guidance_scale=guidance, generator=gen,
    ).images
    return [_postprocess_style(im, style["name"]) for im in raw]


def _generate_one_style(
    pipe: Any, style: Dict[str, str], src_blobs: Sequence[bytes],
    out_tar: Path, img_size: int, batch_size: int, seed: int,
    lcm_cfg: Dict[str, float] | None = None,
) -> None:
    """Generate aligned comic targets for one style prompt and write tar."""
    cfg = lcm_cfg or {}
    kw = {"strength": float(cfg.get("strength", 0.90)), "cnet_scale": float(cfg.get("cnet_scale", 0.52)),
          "steps": int(cfg.get("steps", 8)), "guidance": float(cfg.get("guidance", 2.2))}
    src_pils = [ImageOps.fit(Image.open(io.BytesIO(b)).convert("RGB"),
                             (img_size, img_size), Image.Resampling.LANCZOS) for b in src_blobs]
    ctrl_pils = [pil_canny_control(im, img_size) for im in src_pils]
    tgt_pils: List[Image.Image] = []
    for start in range(0, len(src_pils), batch_size):
        tgt_pils.extend(_run_lcm_batch(pipe, style, src_pils[start:start + batch_size],
                                       ctrl_pils[start:start + batch_size], seed + start, **kw))
    _write_pair_tar(out_tar, [_to_webp(im) for im in src_pils], tgt_pils)


def load_pair_tar(tar_path: Path) -> List[Tuple[bytes, bytes]]:
    """Read (src_bytes, tgt_bytes) aligned pairs from a tar archive."""
    buckets: Dict[str, Dict[str, bytes]] = {}
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            idx, kind = Path(m.name).stem.split("_", 1)
            f = tf.extractfile(m)
            if f is not None:
                buckets.setdefault(idx, {})[kind] = f.read()
    return [
        (buckets[k]["src"], buckets[k]["tgt"])
        for k in sorted(buckets)
        if "src" in buckets[k] and "tgt" in buckets[k]
    ]


def _sync_pair_tar(tar_p: Path, gcs_out: str) -> None:
    """Upload one teacher pair tar to GCS if gcs_out is configured."""
    if not gcs_out:
        return
    dst = f"{gcs_out.rstrip('/')}/teacher_pairs/{tar_p.name}"
    subprocess.run(["gcloud", "storage", "cp", str(tar_p), dst, "--quiet"], check=False)


def generate_shared_pairs(
    content_blobs: Sequence[bytes], out_dir: Path, n_pairs: int = 256,
    img_size: int = 512, batch_size: int = 4, seed: int = 42,
    gcs_out: str = "", style_specs: Sequence[Dict[str, str]] | None = None,
    lcm_cfg: Dict[str, float] | None = None,
) -> Dict[str, Path]:
    """Generate and cache aligned teacher pairs for all styles once."""
    specs, chosen = tuple(style_specs) if style_specs is not None else STYLE_SPECS, list(content_blobs[:n_pairs])
    paths: Dict[str, Path] = {}
    missing = [s for s in specs if not (out_dir / f"{s['name']}.tar").exists()]
    pipe = _load_lcm_controlnet_pipe() if missing else None
    for s in specs:
        tar_p = out_dir / f"{s['name']}.tar"
        if not tar_p.exists():
            print(f"[teacher] generating {len(chosen)} pairs for {s['name']}", flush=True)
            _generate_one_style(pipe, s, chosen, tar_p, img_size, batch_size, seed, lcm_cfg)
            _sync_pair_tar(tar_p, gcs_out)
        paths[s["name"]] = tar_p
    del pipe
    return paths
