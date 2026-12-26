#!/usr/bin/env python3
"""v5 residual-skip FiLM 4-in-1 reusing cached v4 aligned teacher pairs."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import eval_v2_tracks as ev
import losses_v2 as lv2
import run_v2_tracks as rv2
import run_v4_film as rv4
import style_backbone_v2 as sb
import teacher_pairs_v2 as tp

V5_W = {
    "l1": 0.25, "percep": 2.8, "ink": 3.0,
    "style": 20.0, "palette": 2.0, "tv": 0.03, "adv": 0.70,
}


def _v5_g_loss(
    vgg: lv2.VGGFeatures, fake: torch.Tensor, tgt: torch.Tensor
) -> torch.Tensor:
    """Low-L1 perceptual + Gram style + palette + crisp XDoG ink loss."""
    ff = vgg(fake)
    with torch.no_grad():
        ft = vgg(tgt)
        ink_t = lv2.xdog_edges(tgt)
    percep = sum(F.l1_loss(a, b) for a, b in zip(ff, ft)) * 0.25
    style = sum(F.l1_loss(lv2.gram_matrix(a), lv2.gram_matrix(b)) for a, b in zip(ff[1:], ft[1:]))
    parts = {
        "l1": F.l1_loss(fake, tgt), "percep": percep, "style": style,
        "ink": F.l1_loss(lv2.xdog_edges(fake), ink_t),
        "palette": lv2.color_stats_loss(fake, tgt), "tv": lv2.tv_loss(fake),
    }
    return sum(V5_W[k] * v for k, v in parts.items())


def _v5_step(
    film: nn.Module, disc: nn.Module, vgg: lv2.VGGFeatures,
    og: torch.optim.Optimizer, od: torch.optim.Optimizer,
    sb_t: torch.Tensor, tb_t: torch.Tensor, sw: torch.Tensor, dev: torch.device,
) -> float:
    """One residual-skip FiLM adversarial + style/ink update step."""
    od.zero_grad(set_to_none=True)
    with rv2._amp(dev):
        with torch.no_grad():
            fake_d = film(sb_t, sw)
        lv2.lsgan_d_loss(disc(tb_t), disc(fake_d), None).backward()
    od.step()
    og.zero_grad(set_to_none=True)
    with rv2._amp(dev):
        fake = film(sb_t, sw)
        loss = _v5_g_loss(vgg, fake, tb_t) + V5_W["adv"] * lv2.lsgan_g_loss(disc(fake))
    loss.backward()
    og.step()
    return float(loss.item())


def _train_v5_film(
    p_banks: Dict[str, Tuple[torch.Tensor, torch.Tensor]], names: Sequence[str],
    vgg: lv2.VGGFeatures, steps: int, bsz: int, lr: float, dev: torch.device,
) -> nn.Module:
    """Train residual-skip FiLM 4-in-1 model with per-style discriminators."""
    n_s = len(names)
    film = sb.StyleGenV2(base_ch=48, n_blocks=5, n_styles=n_s, residual=True).to(dev)
    discs = [sb.SpectralPatchD(48).to(dev) for _ in range(n_s)]
    og = torch.optim.Adam(film.parameters(), lr=lr, betas=(0.5, 0.999))
    ods = [torch.optim.Adam(d.parameters(), lr=lr * 0.5, betas=(0.5, 0.999)) for d in discs]
    for step in range(1, steps + 1):
        idx = step % n_s
        sb_t, tb_t = rv2._sample_pair_bank(p_banks[names[idx]], bsz, dev)
        sw = rv2._one_hot(sb_t.shape[0], n_s, idx, dev)
        lv = _v5_step(film, discs[idx], vgg, og, ods[idx], sb_t, tb_t, sw, dev)
        if step % 300 == 0 or step == steps:
            print(f"[v5-film] {step}/{steps} L={lv:.3f}", flush=True)
    return film


def _export_v5(film: nn.Module, out_dir: Path, gcs_out: str) -> Dict[str, Any]:
    """Export single 4-in-1 residual FiLM LiteRT FP32 and W8/AFP32 models."""
    fp32_p = out_dir / "litert_v5" / "v5_film_fp32.tflite"
    w8_p = out_dir / "litert_v5" / "v5_film_w8.tflite"
    res = {"fp32": ev.export_film_litert(film, fp32_p, n_styles=4, img_size=512)}
    if res["fp32"].get("status") == "ok":
        res["w8"] = ev.quantize_w8_afp32(fp32_p, w8_p)
        ev.sync_gcs(fp32_p, gcs_out, "litert_v5/v5_film_fp32.tflite")
        ev.sync_gcs(w8_p, gcs_out, "litert_v5/v5_film_w8.tflite")
    return res


def _save_v5_outputs(
    film: nn.Module, names: Sequence[str], eval_pils: Sequence[Any],
    out_dir: Path, sz: int, dev: torch.device, gcs_out: str,
) -> Dict[str, float]:
    """Save weights, 4-style sheet, and both 0->100% morph strips."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(sb.clone_state_cpu(film), out_dir / "v5_film_multistyle.pt")
    cols, metrics = ev.eval_film_on_panel(film, names, eval_pils, sz, dev)
    ev.render_multi_style_sheet(eval_pils, cols, out_dir / "v5_film_styles.webp", sz)
    rv4._render_pair_morph(film, 0, 1, eval_pils, out_dir / "v5_interp_0_1.webp", sz, dev)
    rv4._render_pair_morph(film, 2, 3, eval_pils, out_dir / "v5_interp_2_3.webp", sz, dev)
    for p in sorted(out_dir.glob("*.webp")):
        ev.sync_gcs(p, gcs_out, p.name)
    ev.sync_gcs(out_dir / "v5_film_multistyle.pt", gcs_out, "v5_film_multistyle.pt")
    return metrics


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--pairs-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--gcs-out", default="")
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--img-size", type=int, default=256)
    return p.parse_args()


def main() -> int:
    """Train and export v5 residual-skip FiLM 4-in-1 from cached v4 pairs."""
    args = _parse_args()
    t0, dev = time.time(), torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_c = rv2._load_tar_blobs(args.data_dir / "unsplash_lite_content" / "content_2000.tar")
    eval_p = [ev.decode_pil(b, args.img_size) for b in all_c[-8:]]
    pair_map = {p.stem: tp.load_pair_tar(p) for p in sorted(args.pairs_dir.glob("*.tar"))}
    p_banks = {n: (rv2._predecode_bank([x[0] for x in ps], args.img_size), rv2._predecode_bank([x[1] for x in ps], args.img_size)) for n, ps in pair_map.items()}
    names = sorted(p_banks.keys())
    film = _train_v5_film(p_banks, names, lv2.VGGFeatures().to(dev).eval(), args.steps, args.batch_size, 2e-4, dev)
    metrics = _save_v5_outputs(film, names, eval_p, args.output_dir, args.img_size, dev, args.gcs_out)
    rep = {"elapsed_sec": round(time.time() - t0, 1), "v5_film": metrics, "export": _export_v5(film, args.output_dir, args.gcs_out)}
    (args.output_dir / "v5_report.json").write_text(json.dumps(rep, indent=2))
    ev.sync_gcs(args.output_dir / "v5_report.json", args.gcs_out, "v5_report.json")
    print("V5_FILM_DONE", json.dumps(rep, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
