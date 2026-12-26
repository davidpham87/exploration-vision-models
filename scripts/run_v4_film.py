#!/usr/bin/env python3
"""v4 crisp-aligned LCM+ControlNet teacher -> FiLM 4-in-1 adversarial LiteRT."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

import eval_v2_tracks as ev
import losses_v2 as lv2
import run_v2_tracks as rv2
import style_backbone_v2 as sb
import teacher_pairs_v2 as tp

V4_STYLE_SPECS: Tuple[Dict[str, str], ...] = (
    {
        "name": "golden_comic",
        "prompt": (
            "vintage comic illustration style, keep exact same scene and "
            "objects, bold crisp black ink outlines, flat retro colors, cel shaded"
        ),
    },
    {
        "name": "noir_ink",
        "prompt": (
            "stark black and white monochrome graphic illustration, keep exact "
            "same scene and objects, crisp black shadows, high contrast highlights"
        ),
    },
    {
        "name": "anime_cel",
        "prompt": (
            "clean vibrant anime illustration style, keep exact same scene and "
            "objects, thin crisp contour lines, smooth flat cel shaded colors"
        ),
    },
    {
        "name": "ligne_claire",
        "prompt": (
            "European ligne claire illustration style, keep exact same scene "
            "and objects, uniform crisp black linework, bold flat color blocks"
        ),
    },
)

V4_LCM_CFG = {"strength": 0.72, "cnet_scale": 0.88, "steps": 8, "guidance": 2.0}
V4_W = {"l1": 1.8, "percep": 2.2, "ink": 2.4, "tv": 0.04, "adv": 0.45}


def _edge_corr(src: torch.Tensor, tgt: torch.Tensor) -> float:
    """Pearson correlation of luminance Sobel edge maps (measures alignment)."""
    a = lv2._sobel_mag(src).flatten()
    b = lv2._sobel_mag(tgt).flatten()
    a, b = a - a.mean(), b - b.mean()
    denom = (a.norm() * b.norm()).clamp_min(1e-6)
    return float((a * b).sum().item() / denom.item())


def _measure_teacher(
    pair_map: Dict[str, List[Tuple[bytes, bytes]]], out_dir: Path, gcs_out: str
) -> Dict[str, float]:
    """Save v4 teacher contact sheet and report style diff + edge alignment."""
    names = sorted(pair_map.keys())
    src_pils = [ev.decode_pil(pair_map[names[0]][i][0], 256) for i in range(4)]
    cols = [(n, [ev.decode_pil(pair_map[n][i][1], 256) for i in range(4)]) for n in names]
    sheet = out_dir / "teacher_pairs" / "teacher_v4_samples.webp"
    ev.render_multi_style_sheet(src_pils, cols, sheet, 256)
    ev.sync_gcs(sheet, gcs_out, "teacher_pairs/teacher_v4_samples.webp")
    src_t = torch.stack([ev.pil_to_tensor(im) for im in src_pils])
    ts = [torch.stack([ev.pil_to_tensor(im) for im in c[1]]) for c in cols]
    diff = sum((ts[i] - ts[j]).abs().mean().item() * 127.5 for i in range(4) for j in range(i + 1, 4)) / 6.0
    corr = sum(_edge_corr(src_t, t) for t in ts) / 4.0
    print(f"[teacher-v4] diff_255={diff:.2f} edge_corr={corr:.3f}", flush=True)
    return {"inter_style_diff_255": round(diff, 2), "edge_corr": round(corr, 3)}


def _film_adv_step(
    film: nn.Module, disc: nn.Module, vgg: lv2.VGGFeatures,
    og: torch.optim.Optimizer, od: torch.optim.Optimizer,
    sb_t: torch.Tensor, tb_t: torch.Tensor, sw: torch.Tensor, dev: torch.device,
) -> float:
    """One adversarial + XDoG-ink + perceptual FiLM distillation step."""
    od.zero_grad(set_to_none=True)
    with rv2._amp(dev):
        with torch.no_grad():
            fake_d = film(sb_t, sw)
        lv2.lsgan_d_loss(disc(tb_t), disc(fake_d), None).backward()
    od.step()
    og.zero_grad(set_to_none=True)
    with rv2._amp(dev):
        fake = film(sb_t, sw)
        parts = lv2.distill_g_losses(vgg, fake, tb_t)
        loss = sum(V4_W[k] * v for k, v in parts.items()) + V4_W["adv"] * lv2.lsgan_g_loss(disc(fake))
    loss.backward()
    og.step()
    return float(loss.item())


def _train_v4_film(
    p_banks: Dict[str, Tuple[torch.Tensor, torch.Tensor]], names: Sequence[str],
    vgg: lv2.VGGFeatures, steps: int, bsz: int, lr: float, dev: torch.device,
) -> nn.Module:
    """Train FiLM 4-in-1 generator with per-style SpectralPatchD sharpeners."""
    n_s = len(names)
    film = sb.StyleGenV2(base_ch=48, n_blocks=5, n_styles=n_s).to(dev)
    discs = [sb.SpectralPatchD(48).to(dev) for _ in range(n_s)]
    og = torch.optim.Adam(film.parameters(), lr=lr, betas=(0.5, 0.999))
    ods = [torch.optim.Adam(d.parameters(), lr=lr * 0.5, betas=(0.5, 0.999)) for d in discs]
    for step in range(1, steps + 1):
        idx = step % n_s
        sb_t, tb_t = rv2._sample_pair_bank(p_banks[names[idx]], bsz, dev)
        sw = rv2._one_hot(sb_t.shape[0], n_s, idx, dev)
        lv = _film_adv_step(film, discs[idx], vgg, og, ods[idx], sb_t, tb_t, sw, dev)
        if step % 300 == 0 or step == steps:
            print(f"[v4-film] {step}/{steps} L={lv:.3f}", flush=True)
    return film


def _render_pair_morph(
    film: nn.Module, i: int, j: int, src_pils: Sequence[Any],
    out_p: Path, sz: int, dev: torch.device,
) -> None:
    """Render 0->100% continuous FiLM morph strip between styles i and j."""
    def fn(x: torch.Tensor, a: float) -> torch.Tensor:
        sw = torch.zeros(x.shape[0], 4, device=dev)
        sw[:, i], sw[:, j] = 1.0 - a, a
        return film(x, sw)
    ev.render_interp_strip(fn, src_pils[:4], out_p, size=sz, device=dev)


def _export_v4(film: nn.Module, out_dir: Path, gcs_out: str) -> Dict[str, Any]:
    """Export single 4-in-1 FiLM LiteRT FP32 and W8/AFP32 models."""
    exp_dir = out_dir / "litert_v4"
    fp32_p = exp_dir / "v4_film_fp32.tflite"
    w8_p = exp_dir / "v4_film_w8.tflite"
    res = {"fp32": ev.export_film_litert(film, fp32_p, n_styles=4, img_size=512)}
    if res["fp32"].get("status") == "ok":
        res["w8"] = ev.quantize_w8_afp32(fp32_p, w8_p)
        ev.sync_gcs(fp32_p, gcs_out, "litert_v4/v4_film_fp32.tflite")
        ev.sync_gcs(w8_p, gcs_out, "litert_v4/v4_film_w8.tflite")
    return res


def _eval_and_save_v4(
    film: nn.Module, names: Sequence[str], eval_pils: Sequence[Any],
    out_dir: Path, sz: int, dev: torch.device, gcs_out: str,
) -> Dict[str, float]:
    """Save weights, 4-style sheet, and two 0->100% morph strips."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(sb.clone_state_cpu(film), out_dir / "v4_film_multistyle.pt")
    cols, metrics = ev.eval_film_on_panel(film, names, eval_pils, sz, dev)
    ev.render_multi_style_sheet(eval_pils, cols, out_dir / "v4_film_styles.webp", sz)
    _render_pair_morph(film, 0, 1, eval_pils, out_dir / "v4_interp_0_1.webp", sz, dev)
    _render_pair_morph(film, 2, 3, eval_pils, out_dir / "v4_interp_2_3.webp", sz, dev)
    for p in sorted(out_dir.glob("*.webp")):
        ev.sync_gcs(p, gcs_out, p.name)
    ev.sync_gcs(out_dir / "v4_film_multistyle.pt", gcs_out, "v4_film_multistyle.pt")
    return metrics


def _parse_v4_args() -> argparse.Namespace:
    """Parse CLI arguments for v4 aligned FiLM training."""
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--gcs-out", default="")
    p.add_argument("--n-pairs", type=int, default=256)
    p.add_argument("--steps", type=int, default=2200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--img-size", type=int, default=256)
    return p.parse_args()


def main() -> int:
    """Run v4 aligned teacher generation + sharp FiLM 4-in-1 training."""
    args = _parse_v4_args()
    t0, dev = time.time(), torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_c = rv2._load_tar_blobs(args.data_dir / "unsplash_lite_content" / "content_2000.tar")
    eval_p = [ev.decode_pil(b, args.img_size) for b in all_c[-8:]]
    paths = tp.generate_shared_pairs(all_c[:-8], args.output_dir / "teacher_pairs", args.n_pairs, 512, 4, 42, args.gcs_out, V4_STYLE_SPECS, V4_LCM_CFG)
    pair_map = {n: tp.load_pair_tar(fp) for n, fp in paths.items()}
    t_metrics = _measure_teacher(pair_map, args.output_dir, args.gcs_out)
    p_banks = {n: (rv2._predecode_bank([x[0] for x in ps], args.img_size), rv2._predecode_bank([x[1] for x in ps], args.img_size)) for n, ps in pair_map.items()}
    names = sorted(p_banks.keys())
    film = _train_v4_film(p_banks, names, lv2.VGGFeatures().to(dev).eval(), args.steps, args.batch_size, 2e-4, dev)
    metrics = _eval_and_save_v4(film, names, eval_p, args.output_dir, args.img_size, dev, args.gcs_out)
    rep = {"elapsed_sec": round(time.time() - t0, 1), "teacher": t_metrics, "v4_film": metrics, "export": _export_v4(film, args.output_dir, args.gcs_out)}
    (args.output_dir / "v4_report.json").write_text(json.dumps(rep, indent=2))
    ev.sync_gcs(args.output_dir / "v4_report.json", args.gcs_out, "v4_report.json")
    print("V4_FILM_DONE", json.dumps(rep, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
