#!/usr/bin/env python3
"""Train shared base generator + 7 cluster LoRA comic style GANs for LiteRT."""

from __future__ import annotations

import argparse
import io
import json
import random
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from PIL import Image, ImageOps
import torch
import torch.nn as nn

import export_litert as el
import gan_losses as gl
import tiny_style_gan as tsg

CLI_SPEC: Tuple[Tuple[str, Dict[str, Any]], ...] = (
    ("--data-dir", {"type": Path, "required": True}),
    ("--output-dir", {"type": Path, "required": True}),
    ("--gcs-out", {"default": ""}),
    ("--base-ch", {"type": int, "default": 32}),
    ("--n-blocks", {"type": int, "default": 5}),
    ("--lora-rank", {"type": int, "default": 8}),
    ("--lora-alpha", {"type": float, "default": 16.0}),
    ("--img-size", {"type": int, "default": 256}),
    ("--export-size", {"type": int, "default": 512}),
    ("--batch-size", {"type": int, "default": 16}),
    ("--warmup-steps", {"type": int, "default": 1500}),
    ("--base-gan-steps", {"type": int, "default": 2000}),
    ("--lora-steps", {"type": int, "default": 750}),
    ("--lr", {"type": float, "default": 2e-4}),
    ("--seed", {"type": int, "default": 42}),
    ("--skip-export", {"action": "store_true"}),
)

LOSS_WEIGHTS = {
    "content": 1.5, "style": 25.0, "color": 4.0, "tv": 0.15, "adv": 0.6,
}


def load_tar_bytes(tar_path: Path) -> List[bytes]:
    """Load raw WebP/image member bytes from a tar archive into memory."""
    blobs: List[bytes] = []
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if m.isfile():
                f = tf.extractfile(m)
                if f is not None:
                    blobs.append(f.read())
    return blobs


def _decode_tensor(
    blob: bytes, size: int, rng: random.Random, flip: bool = True
) -> torch.Tensor:
    """Decode image bytes to a [-1, 1] CHW float32 tensor."""
    im = Image.open(io.BytesIO(blob)).convert("RGB")
    im = ImageOps.fit(im, (size, size), method=Image.Resampling.BILINEAR)
    if flip and rng.random() < 0.5:
        im = ImageOps.mirror(im)
    raw = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8)
    t = raw.view(size, size, 3).permute(2, 0, 1).float()
    return (t / 127.5) - 1.0


def sample_batch(
    blobs: Sequence[bytes], batch_size: int, size: int,
    rng: random.Random, device: torch.device,
) -> torch.Tensor:
    """Sample a random minibatch of [-1, 1] NCHW tensors onto device."""
    picks = [rng.choice(blobs) for _ in range(batch_size)]
    batch = torch.stack([_decode_tensor(b, size, rng) for b in picks], dim=0)
    return batch.to(device, non_blocking=True)


def _tensor_to_pil(t_m11: torch.Tensor) -> Image.Image:
    """Convert a single [-1, 1] CHW tensor to an RGB PIL Image."""
    arr = ((t_m11.detach().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).byte()
    hwc = arr.permute(1, 2, 0).contiguous().numpy()
    return Image.fromarray(hwc, mode="RGB")


def render_comparison_grid(
    gen: nn.Module, eval_blobs: Sequence[bytes], out_path: Path,
    size: int = 256, device: torch.device = torch.device("cpu"),
) -> None:
    """Render 8 original/styled pairs as a 4x4 WebP contact sheet."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gen.eval()
    canvas = Image.new("RGB", (4 * size, 4 * size), (20, 20, 20))
    rng = random.Random(0)
    with torch.no_grad():
        for i, blob in enumerate(eval_blobs[:8]):
            im = ImageOps.fit(Image.open(io.BytesIO(blob)).convert("RGB"),
                              (size, size), Image.Resampling.LANCZOS)
            inp = _decode_tensor(blob, size, rng, flip=False).unsqueeze(0).to(device)
            row, col = i // 2, (i % 2) * 2
            canvas.paste(im, (col * size, row * size))
            canvas.paste(_tensor_to_pil(gen(inp)[0]), ((col + 1) * size, row * size))
    canvas.save(out_path, format="WEBP", quality=84, method=6)


def _sync_gcs(local_path: Path, gcs_out: str, rel: str) -> None:
    """Best-effort checkpoint upload to GCS so Spot preemption loses nothing."""
    if not gcs_out:
        return
    dst = f"{gcs_out.rstrip('/')}/{rel}"
    subprocess.run(
        ["gcloud", "storage", "cp", str(local_path), dst, "--quiet"],
        check=False,
    )


def _train_step_g(
    gen: nn.Module, disc: nn.Module | None, vgg: nn.Module,
    opt_g: torch.optim.Optimizer, c_b: torch.Tensor, s_b: torch.Tensor,
    use_adv: bool,
) -> Dict[str, float]:
    """One generator optimization step (Stage 1 warm-up or Stage 2 GAN)."""
    opt_g.zero_grad(set_to_none=True)
    fake = gen(c_b)
    c_l, s_l = vgg(fake, c_b, s_b)
    w = LOSS_WEIGHTS
    loss = (w["content"] * c_l + w["style"] * s_l
            + w["color"] * gl.yuv_color_loss(fake, c_b) + w["tv"] * gl.tv_loss(fake))
    adv_l = gl.lsgan_g_loss(disc(fake)) if (use_adv and disc is not None) else None
    if adv_l is not None:
        loss = loss + w["adv"] * adv_l
    loss.backward()
    opt_g.step()
    return {"total": float(loss.item()), "c": float(c_l.item()),
            "s": float(s_l.item()), "adv": float(adv_l.item()) if adv_l else 0.0}


def _train_step_d(
    gen: nn.Module, disc: nn.Module, opt_d: torch.optim.Optimizer,
    content: torch.Tensor, style: torch.Tensor,
) -> float:
    """One PatchGAN discriminator step using edge-blurred comic negatives."""
    opt_d.zero_grad(set_to_none=True)
    with torch.no_grad():
        fake = gen(content)
        edge_neg = gl.edge_blur_batch(style)
    d_loss = gl.lsgan_d_loss(disc(style), disc(fake), disc(edge_neg))
    d_loss.backward()
    opt_d.step()
    return float(d_loss.item())


def _run_stage(
    label: str, gen: nn.Module, disc: nn.Module | None, vgg: nn.Module,
    opts: Tuple[torch.optim.Optimizer, torch.optim.Optimizer | None],
    data: Tuple[Sequence[bytes], Sequence[bytes]],
    steps: int, cfg: Dict[str, Any], dev: torch.device, use_adv: bool,
) -> Dict[str, float]:
    """Execute a fixed-step training stage and return final loss metrics."""
    rng = random.Random(int(cfg["seed"]) + int(use_adv))
    bsz, sz = int(cfg["batch_size"]), int(cfg["img_size"])
    gen.train()
    last: Dict[str, float] = {}
    for step in range(1, steps + 1):
        c_b, s_b = sample_batch(data[0], bsz, sz, rng, dev), sample_batch(data[1], bsz, sz, rng, dev)
        d_v = _train_step_d(gen, disc, opts[1], c_b, s_b) if (use_adv and disc and opts[1]) else 0.0
        last = _train_step_g(gen, disc, vgg, opts[0], c_b, s_b, use_adv)
        last["d"] = d_v
        if step % 250 == 0 or step == steps:
            print(f"[{label}] {step}/{steps} L={last['total']:.3f} d={d_v:.3f}", flush=True)
    return last


def _make_adam(params, lr: float) -> torch.optim.Optimizer:
    """Create standard GAN Adam optimizer (beta1=0.5)."""
    return torch.optim.Adam(params, lr=lr, betas=(0.5, 0.999))


def _train_base_generator(
    pair: Tuple[Sequence[bytes], Sequence[bytes]], vgg: nn.Module,
    out_dir: Path, cfg: Dict[str, Any], dev: torch.device,
) -> Tuple[nn.Module, nn.Module, Dict[str, Any]]:
    """Phase 1: Train shared base generator across all comic clusters."""
    base_pt = out_dir / "weights" / "checkpoints" / "base_generator.pt"
    base_pt.parent.mkdir(parents=True, exist_ok=True)
    gen = tsg.TinyStyleGenerator(int(cfg["base_ch"]), int(cfg["n_blocks"])).to(dev)
    disc = tsg.PatchDiscriminator(48).to(dev)
    if base_pt.exists():
        gen.load_state_dict(torch.load(base_pt, map_location=dev))
        return gen, disc, {"resumed": True}
    opt_g, opt_d = _make_adam(gen.parameters(), float(cfg["lr"])), _make_adam(disc.parameters(), float(cfg["lr"]))
    m1 = _run_stage("base-warm", gen, None, vgg, (opt_g, None), pair, int(cfg["warmup_steps"]), cfg, dev, False)
    m2 = _run_stage("base-gan", gen, disc, vgg, (opt_g, opt_d), pair, int(cfg["base_gan_steps"]), cfg, dev, True)
    torch.save(gen.state_dict(), base_pt)
    _sync_gcs(base_pt, str(cfg["gcs_out"]), "weights/checkpoints/base_generator.pt")
    return gen, disc, {"warmup": m1, "gan": m2}


def _verify_merge_equivalence(
    adapted: nn.Module, merged: nn.Module, device: torch.device
) -> float:
    """Return max absolute output difference between LoRA and merged model."""
    adapted.eval()
    merged.eval()
    x = torch.randn(1, 3, 64, 64, device=device)
    with torch.no_grad():
        return float((adapted(x) - merged(x)).abs().max().item())


def _save_and_sync_cluster(
    name: str, adapted: nn.Module, merged: nn.Module, eval_blobs: Sequence[bytes],
    out_dir: Path, cfg: Dict[str, Any], device: torch.device,
) -> Tuple[Path, Path, Path]:
    """Save LoRA, merged weights, and 4x4 grid, then sync to GCS."""
    lora_pt = out_dir / "weights" / "lora" / f"{name}_lora.pt"
    merged_pt = out_dir / "weights" / "checkpoints" / f"{name}_merged.pt"
    grid_p = out_dir / "comparisons" / f"{name}_grid.webp"
    lora_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tsg.extract_lora_state(adapted), lora_pt)
    torch.save(merged.state_dict(), merged_pt)
    render_comparison_grid(merged, eval_blobs, grid_p, int(cfg["img_size"]), device)
    for p, rel in ((lora_pt, f"weights/lora/{lora_pt.name}"),
                   (merged_pt, f"weights/checkpoints/{merged_pt.name}"),
                   (grid_p, f"comparisons/{grid_p.name}")):
        _sync_gcs(p, str(cfg["gcs_out"]), rel)
    return lora_pt, merged_pt, grid_p


def _fit_cluster_adapter(
    name: str, base_pair: Tuple[nn.Module, nn.Module], vgg: nn.Module,
    pair: Tuple[Sequence[bytes], Sequence[bytes]], cfg: Dict[str, Any],
    dev: torch.device,
) -> Tuple[nn.Module, int, Dict[str, float]]:
    """Attach LoRA to base generator and train on one comic cluster."""
    adapted, n_wrap = tsg.attach_lora(
        base_pair[0], int(cfg["lora_rank"]), float(cfg["lora_alpha"])
    )
    adapted = adapted.to(dev)
    disc = tsg.PatchDiscriminator(48).to(dev)
    disc.load_state_dict(base_pair[1].state_dict())
    lr = float(cfg["lr"])
    opt_g = _make_adam([p for p in adapted.parameters() if p.requires_grad], lr)
    opt_d = _make_adam(disc.parameters(), lr * 0.5)
    m = _run_stage(name, adapted, disc, vgg, (opt_g, opt_d), pair,
                   int(cfg["lora_steps"]), cfg, dev, True)
    return adapted, n_wrap, m


def _resume_existing_cluster(
    name: str, merged_pt: Path, eval_blobs: Sequence[bytes],
    calib: Sequence[Any], out_dir: Path, cfg: Dict[str, Any], dev: torch.device,
) -> Dict[str, Any]:
    """Load an already-trained merged cluster, re-render grid, and export."""
    merged = tsg.TinyStyleGenerator(int(cfg["base_ch"]), int(cfg["n_blocks"])).to(dev)
    merged.load_state_dict(torch.load(merged_pt, map_location=dev))
    grid_p = out_dir / "comparisons" / f"{name}_grid.webp"
    render_comparison_grid(merged, eval_blobs, grid_p, int(cfg["img_size"]), dev)
    _sync_gcs(grid_p, str(cfg["gcs_out"]), f"comparisons/{grid_p.name}")
    exp = ({"skipped": True} if cfg["skip_export"] else
           el.export_all_formats(merged, name, out_dir, calib, int(cfg["export_size"])))
    print(f"[{name}] resumed from checkpoint and exported", flush=True)
    return {"cluster": name, "resumed": True, "export": exp}


def _export_or_skip(
    merged: nn.Module, name: str, out_dir: Path,
    calib: Sequence[Any], cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Run LiteRT export unless --skip-export is enabled."""
    if cfg["skip_export"]:
        return {"skipped": True}
    return el.export_all_formats(
        merged, name, out_dir, calib, int(cfg["export_size"])
    )


def _train_cluster_lora(
    name: str, base_pair: Tuple[nn.Module, nn.Module], vgg: nn.Module,
    blobs: Tuple[Sequence[bytes], Sequence[bytes], Sequence[bytes]],
    calib: Sequence[Any], out_dir: Path, cfg: Dict[str, Any], dev: torch.device,
) -> Dict[str, Any]:
    """Phase 2+3: Train cluster LoRA (or resume), merge, render grid, export."""
    merged_pt = out_dir / "weights" / "checkpoints" / f"{name}_merged.pt"
    if merged_pt.exists():
        return _resume_existing_cluster(name, merged_pt, blobs[2], calib, out_dir, cfg, dev)
    t0 = time.time()
    adapted, n_wrap, m = _fit_cluster_adapter(name, base_pair, vgg, blobs[:2], cfg, dev)
    merged = tsg.merge_lora_weights(adapted).to(dev)
    diff = _verify_merge_equivalence(adapted, merged, dev)
    lora_pt, _, _ = _save_and_sync_cluster(name, adapted, merged, blobs[2], out_dir, cfg, dev)
    exp = _export_or_skip(merged, name, out_dir, calib, cfg)
    return {
        "cluster": name, "lora_layers": n_wrap, "merge_diff": diff,
        "lora_bytes": lora_pt.stat().st_size, "elapsed_sec": round(time.time() - t0, 1),
        "metrics": m, "export": exp,
    }


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser from declarative CLI_SPEC."""
    p = argparse.ArgumentParser(description="Train 7 cluster comic GANs.")
    for flag, kwargs in CLI_SPEC:
        p.add_argument(flag, **kwargs)
    return p


def _load_all_datasets(data_dir: Path, export_size: int):
    """Load Unsplash content, calibration tensors, and cluster tar blobs."""
    u_dir = data_dir / "unsplash_lite_content"
    c_dir = data_dir / "comicspap_clusters"
    content = load_tar_bytes(u_dir / "content_2000.tar")
    calib = el.load_calibration_tensors(u_dir / "calibration_200.tar", export_size)
    tars = sorted(c_dir.glob("cluster_*.tar"))
    return content, calib, [(t.stem, load_tar_bytes(t)) for t in tars]


def _write_report(out_dir: Path, gcs_out: str, payload: Dict[str, Any]) -> None:
    """Write training_report.json and sync it to GCS."""
    rep_path = out_dir / "training_report.json"
    rep_path.write_text(json.dumps(payload, indent=2))
    _sync_gcs(rep_path, gcs_out, "training_report.json")


def main(argv: Sequence[str] | None = None) -> int:
    """Run Phase 1 (base), Phase 2 (7 LoRAs), Phase 3 (LiteRT export)."""
    cfg = vars(build_parser().parse_args(argv))
    torch.manual_seed(int(cfg["seed"]))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir: Path = cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    content, calib, clusters = _load_all_datasets(cfg["data_dir"], int(cfg["export_size"]))
    all_style = [b for _, blobs in clusters for b in blobs]
    vgg = gl.VGGPerceptualLoss().to(dev)
    base_g, base_d, base_rep = _train_base_generator((content[8:], all_style), vgg, out_dir, cfg, dev)
    results = [
        _train_cluster_lora(nm, (base_g, base_d), vgg,
                            (content[8:], bl, content[:8]), calib, out_dir, cfg, dev)
        for nm, bl in clusters
    ]
    _write_report(out_dir, str(cfg["gcs_out"]),
                  {"device": str(dev), "base": base_rep, "clusters": results})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
