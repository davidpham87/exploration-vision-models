"""Shared evaluation, grids, interpolation strips, metrics, and LiteRT export."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn

import losses_v2 as lv2


def sync_gcs(local_path: Path, gcs_out: str, rel: str) -> None:
    """Best-effort GCS upload so Spot preemption loses zero finished work."""
    if not gcs_out:
        return
    dst = f"{gcs_out.rstrip('/')}/{rel}"
    subprocess.run(
        ["gcloud", "storage", "cp", str(local_path), dst, "--quiet"],
        check=False,
    )


def decode_pil(blob: bytes, size: int) -> Image.Image:
    """Decode raw bytes to a square RGB PIL image."""
    im = Image.open(io.BytesIO(blob)).convert("RGB")
    return ImageOps.fit(im, (size, size), Image.Resampling.LANCZOS)


def pil_to_tensor(im: Image.Image) -> torch.Tensor:
    """Convert RGB PIL Image to [-1, 1] CHW float32 tensor."""
    arr = np.asarray(im, dtype=np.float32)
    return torch.from_numpy(arr).permute(2, 0, 1) / 127.5 - 1.0


def tensor_to_pil(t_m11: torch.Tensor) -> Image.Image:
    """Convert [-1, 1] CHW tensor to RGB PIL Image."""
    arr = ((t_m11.detach().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).byte()
    return Image.fromarray(arr.permute(1, 2, 0).contiguous().numpy(), mode="RGB")


def save_webp(img: Image.Image, path: Path, quality: int = 86) -> None:
    """Ensure parent dir exists and save WebP image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="WEBP", quality=quality, method=6)


def compute_style_metrics(
    outputs: Sequence[torch.Tensor], src: torch.Tensor
) -> Dict[str, float]:
    """Compute edge sharpness ratio, flat smoothness, and inter-style diff."""
    with torch.no_grad():
        src_edge = lv2._sobel_mag(src).mean().item() + 1e-6
        edge_ratios = [float(lv2._sobel_mag(o).mean().item() / src_edge) for o in outputs]
        tvs = [float(lv2.tv_loss(o).item()) for o in outputs]
        diffs: List[float] = []
        for i in range(len(outputs)):
            for j in range(i + 1, len(outputs)):
                diffs.append(float((outputs[i] - outputs[j]).abs().mean().item() * 127.5))
    return {
        "mean_edge_ratio": round(sum(edge_ratios) / max(1, len(edge_ratios)), 3),
        "mean_tv": round(sum(tvs) / max(1, len(tvs)), 4),
        "inter_style_diff_255": round(sum(diffs) / max(1, len(diffs)), 2),
    }


def render_multi_style_sheet(
    src_pils: Sequence[Image.Image],
    style_cols: Sequence[Tuple[str, Sequence[Image.Image]]],
    out_path: Path, size: int = 256,
) -> None:
    """Render rows=eval photos, cols=[Original, style_0, ..., style_N]."""
    n_rows = len(src_pils)
    n_cols = 1 + len(style_cols)
    canvas = Image.new("RGB", (n_cols * size, n_rows * size), (18, 18, 18))
    for r, s_im in enumerate(src_pils):
        canvas.paste(s_im.resize((size, size)), (0, r * size))
    for c_idx, (_, col_imgs) in enumerate(style_cols, start=1):
        for r, im in enumerate(col_imgs):
            canvas.paste(im.resize((size, size)), (c_idx * size, r * size))
    save_webp(canvas, out_path)


def render_interp_strip(
    eval_fn: Callable[[torch.Tensor, float], torch.Tensor],
    src_pils: Sequence[Image.Image], out_path: Path,
    alphas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    size: int = 256, device: torch.device = torch.device("cpu"),
) -> None:
    """Render continuous interpolation strip (rows=photos, cols=alphas)."""
    canvas = Image.new("RGB", (len(alphas) * size, len(src_pils) * size), (18, 18, 18))
    with torch.no_grad():
        for r, im in enumerate(src_pils):
            x = pil_to_tensor(im.resize((size, size))).unsqueeze(0).to(device)
            for c, a in enumerate(alphas):
                out = tensor_to_pil(eval_fn(x, float(a))[0])
                canvas.paste(out, (c * size, r * size))
    save_webp(canvas, out_path)


def eval_models_on_panel(
    named_models: Sequence[Tuple[str, nn.Module]],
    src_pils: Sequence[Image.Image], size: int, device: torch.device,
) -> Tuple[List[Tuple[str, List[Image.Image]]], Dict[str, float]]:
    """Run multiple standalone generators on the exact same held-out photos."""
    batch = torch.stack([pil_to_tensor(im.resize((size, size))) for im in src_pils]).to(device)
    cols: List[Tuple[str, List[Image.Image]]] = []
    outs: List[torch.Tensor] = []
    with torch.no_grad():
        for name, model in named_models:
            y = model.to(device).eval()(batch)
            outs.append(y.cpu())
            cols.append((name, [tensor_to_pil(y[i]) for i in range(len(src_pils))]))
    return cols, compute_style_metrics(outs, batch.cpu())


def eval_film_on_panel(
    film_model: nn.Module, style_names: Sequence[str],
    src_pils: Sequence[Image.Image], size: int, device: torch.device,
) -> Tuple[List[Tuple[str, List[Image.Image]]], Dict[str, float]]:
    """Run a FiLM multi-style generator across all one-hot style vectors."""
    batch = torch.stack([pil_to_tensor(im.resize((size, size))) for im in src_pils]).to(device)
    n_s = len(style_names)
    cols: List[Tuple[str, List[Image.Image]]] = []
    outs: List[torch.Tensor] = []
    with torch.no_grad():
        film_model.to(device).eval()
        for idx, name in enumerate(style_names):
            sw = torch.zeros(batch.shape[0], n_s, device=device)
            sw[:, idx] = 1.0
            y = film_model(batch, sw)
            outs.append(y.cpu())
            cols.append((name, [tensor_to_pil(y[i]) for i in range(len(src_pils))]))
    return cols, compute_style_metrics(outs, batch.cpu())


def export_film_litert(
    model: nn.Module, out_path: Path, n_styles: int = 4, img_size: int = 512
) -> Dict[str, Any]:
    """Export single FiLM multi-style generator (image, style_w) -> .tflite."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_m = model.to("cpu").eval()
    sample = (
        torch.zeros(1, 3, img_size, img_size, dtype=torch.float32),
        torch.tensor([[1.0] + [0.0] * (n_styles - 1)], dtype=torch.float32),
    )
    try:
        import litert_torch
        litert_torch.convert(cpu_m, sample).export(str(out_path))
        return {"status": "ok", "path": str(out_path), "bytes": out_path.stat().st_size}
    except Exception as exc:
        return {"status": "skipped", "error": str(exc)[:180]}


def quantize_w8_afp32(fp32_path: Path, out_path: Path) -> Dict[str, Any]:
    """Fast dynamic W8/AFP32 LiteRT quantization for compact mobile deploy."""
    try:
        from litert_quantizer import Quantizer, recipe
        qt = Quantizer(str(fp32_path))
        qt.load_quantization_recipe(recipe.dynamic_wi8_afp32())
        qt.quantize().export_model(str(out_path), overwrite=True)
        return {"status": "ok", "path": str(out_path), "bytes": out_path.stat().st_size}
    except Exception as exc:
        return {"status": "skipped", "error": str(exc)[:180]}
