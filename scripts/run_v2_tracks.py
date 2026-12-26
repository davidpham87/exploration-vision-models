#!/usr/bin/env python3
"""Shared foundation + 3 parallel improvement tracks (GPU-cached bf16 v3)."""

from __future__ import annotations

import argparse
import io
import json
import random
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from PIL import Image, ImageOps
import torch
import torch.nn as nn

import eval_v2_tracks as ev
import export_litert as el
import losses_v2 as lv2
import style_backbone_v2 as sb
import teacher_pairs_v2 as tp

CLI_SPEC: Tuple[Tuple[str, Dict[str, Any]], ...] = (
    ("--data-dir", {"type": Path, "required": True}),
    ("--output-dir", {"type": Path, "required": True}),
    ("--gcs-out", {"default": ""}),
    ("--base-ch", {"type": int, "default": 48}),
    ("--n-blocks", {"type": int, "default": 5}),
    ("--img-size", {"type": int, "default": 256}),
    ("--export-size", {"type": int, "default": 512}),
    ("--n-teacher-pairs", {"type": int, "default": 256}),
    ("--t1-warm-steps", {"type": int, "default": 550}),
    ("--t1-base-steps", {"type": int, "default": 650}),
    ("--t1-style-steps", {"type": int, "default": 450}),
    ("--t2-base-steps", {"type": int, "default": 450}),
    ("--t2-style-steps", {"type": int, "default": 550}),
    ("--t3-film-steps", {"type": int, "default": 1600}),
    ("--batch-size", {"type": int, "default": 16}),
    ("--lr", {"type": float, "default": 2e-4}),
    ("--seed", {"type": int, "default": 42}),
    ("--skip-export", {"action": "store_true"}),
)
T1_W = {"content": 1.0, "style": 55.0, "surface": 1.4, "ink": 1.2, "palette": 1.8, "tv": 0.12, "adv": 0.65}
T2_W = {"l1": 4.0, "percep": 1.8, "ink": 1.2, "tv": 0.08, "adv": 0.35}


def _load_tar_blobs(tar_path: Path, limit: int = 0) -> List[bytes]:
    """Read raw image blobs from a tar archive."""
    blobs: List[bytes] = []
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            f = tf.extractfile(m)
            if f is not None:
                blobs.append(f.read())
                if limit > 0 and len(blobs) >= limit:
                    break
    return blobs


def _predecode_bank(blobs: Sequence[bytes], size: int) -> torch.Tensor:
    """Pre-decode images once into a compact uint8 [N, 3, H, W] CPU tensor."""
    xs = []
    for b in blobs:
        im = ImageOps.fit(Image.open(io.BytesIO(b)).convert("RGB"),
                          (size, size), Image.Resampling.BILINEAR)
        t = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8)
        xs.append(t.view(size, size, 3).permute(2, 0, 1))
    return torch.stack(xs, dim=0)


def _sample_bank(bank: torch.Tensor, bsz: int, dev: torch.device) -> torch.Tensor:
    """Sample a random minibatch directly from RAM uint8 bank to [-1, 1] GPU."""
    idx = torch.randint(0, bank.shape[0], (bsz,))
    x = bank[idx].to(dev, non_blocking=True).float() / 127.5 - 1.0
    if random.random() < 0.5:
        x = torch.flip(x, dims=[3])
    return x


def _sample_pair_bank(
    pair_bank: Tuple[torch.Tensor, torch.Tensor], bsz: int, dev: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample aligned (src, tgt) minibatch with synced horizontal flip."""
    idx = torch.randint(0, pair_bank[0].shape[0], (bsz,))
    s = pair_bank[0][idx].to(dev, non_blocking=True).float() / 127.5 - 1.0
    t = pair_bank[1][idx].to(dev, non_blocking=True).float() / 127.5 - 1.0
    if random.random() < 0.5:
        s, t = torch.flip(s, dims=[3]), torch.flip(t, dims=[3])
    return s, t


def _amp(dev: torch.device):
    """Enable bf16 autocast on CUDA for fast L4 training."""
    return torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")


def _torch_kmeans(mat: torch.Tensor, k: int, iters: int = 25) -> torch.Tensor:
    """Fast deterministic cosine-space K-means on normalized feature matrix."""
    centers = mat[torch.linspace(0, mat.shape[0] - 1, k).long()].clone()
    labels = torch.zeros(mat.shape[0], dtype=torch.long)
    for _ in range(iters):
        labels = (mat @ centers.t()).argmax(dim=1)
        for i in range(k):
            mask = labels == i
            if mask.any():
                c = mat[mask].mean(dim=0)
                centers[i] = c / c.norm().clamp_min(1e-6)
    return labels


def _save_cluster_montages(
    clusters: Dict[str, List[bytes]], out_dir: Path, gcs_out: str
) -> None:
    """Save and sync 4x4 WebP montages for each VGG-clustered comic style."""
    for name, blobs in clusters.items():
        grid = Image.new("RGB", (4 * 160, 4 * 160), (20, 20, 20))
        for idx, b in enumerate(blobs[:16]):
            grid.paste(ev.decode_pil(b, 160), ((idx % 4) * 160, (idx // 4) * 160))
        mp = out_dir / f"{name}_montage.webp"
        ev.save_webp(grid, mp)
        ev.sync_gcs(mp, gcs_out, f"track1_comics/{mp.name}")


def _vgg_cluster_comics(
    comic_tars: Sequence[Path], vgg: lv2.VGGFeatures,
    out_dir: Path, dev: torch.device, k: int = 4, per_tar: int = 260,
    gcs_out: str = "",
) -> Dict[str, List[bytes]]:
    """Cluster descreened ComicsPAP crops via grayscale VGG style vectors."""
    blobs = [b for t in comic_tars for b in _load_tar_blobs(t, limit=per_tar)]
    bank = _predecode_bank(blobs, 128)
    feats = [vgg.style_descriptor(
        lv2.guided_surface_smooth(bank[i:i + 64].to(dev).float() / 127.5 - 1.0, 2, 0.03)
    ).cpu() for i in range(0, bank.shape[0], 64)]
    labels = _torch_kmeans(torch.cat(feats, dim=0), k)
    clusters: Dict[str, List[bytes]] = {f"comic_{i:02d}": [] for i in range(k)}
    for b, lbl in zip(blobs, labels.tolist()):
        clusters[f"comic_{lbl:02d}"].append(b)
    _save_cluster_montages(clusters, out_dir / "track1_comics", gcs_out)
    return clusters


def _adam(params, lr: float) -> torch.optim.Optimizer:
    return torch.optim.Adam(params, lr=lr, betas=(0.5, 0.999))


def _step_disc(
    gen: nn.Module, disc: nn.Module, opt_d: torch.optim.Optimizer,
    c_b: torch.Tensor, s_b: torch.Tensor, use_edge_neg: bool, dev: torch.device,
) -> None:
    """One Spectral-Norm PatchGAN discriminator step under bf16 autocast."""
    opt_d.zero_grad(set_to_none=True)
    with _amp(dev):
        with torch.no_grad():
            fake_d = gen(c_b)
            edge_n = lv2.edge_blur_negatives(s_b) if use_edge_neg else None
        d_l = lv2.lsgan_d_loss(disc(s_b), disc(fake_d), disc(edge_n) if edge_n is not None else None)
    d_l.backward()
    opt_d.step()


def _t1_step(
    gen: nn.Module, disc: nn.Module | None, vgg: lv2.VGGFeatures,
    opt_g: torch.optim.Optimizer, opt_d: torch.optim.Optimizer | None,
    c_b: torch.Tensor, s_b: torch.Tensor, use_adv: bool, dev: torch.device,
) -> float:
    """One fast GPU-descreened White-Box GAN v2 step."""
    s_clean = lv2.guided_surface_smooth(s_b, radius=1, eps=0.025)
    if use_adv and disc is not None and opt_d is not None:
        _step_disc(gen, disc, opt_d, c_b, s_clean, True, dev)
    opt_g.zero_grad(set_to_none=True)
    with _amp(dev):
        fake = gen(c_b)
        parts = lv2.whitebox_g_losses(vgg, fake, c_b, s_clean)
        loss = sum(T1_W[k] * v for k, v in parts.items())
        if use_adv and disc is not None:
            loss = loss + T1_W["adv"] * lv2.lsgan_g_loss(disc(fake))
    loss.backward()
    opt_g.step()
    return float(loss.item())


def _t1_loop(
    label: str, gen: nn.Module, disc: nn.Module | None, vgg: lv2.VGGFeatures,
    og: torch.optim.Optimizer, od: torch.optim.Optimizer | None,
    c_bank: torch.Tensor, s_bank: torch.Tensor,
    steps: int, cfg: Dict[str, Any], dev: torch.device, use_adv: bool,
) -> None:
    """Execute a Track 1 unpaired White-Box loop on cached GPU/RAM banks."""
    gen.train()
    for step in range(1, steps + 1):
        cb, sb_t = _sample_bank(c_bank, cfg["batch_size"], dev), _sample_bank(s_bank, cfg["batch_size"], dev)
        l_v = _t1_step(gen, disc, vgg, og, od, cb, sb_t, use_adv, dev)
        if step % 200 == 0 or step == steps:
            print(f"[{label}] {step}/{steps} L={l_v:.3f}", flush=True)


def _t1_specialize(
    c_banks: Dict[str, torch.Tensor], base_s: Dict[str, torch.Tensor],
    base_d: Dict[str, torch.Tensor], content_bank: torch.Tensor,
    vgg: lv2.VGGFeatures, cfg: Dict[str, Any], dev: torch.device,
):
    """Full-layer specialize shared base generator & saved disc per cluster."""
    named, deltas = [], []
    proto = sb.StyleGenV2(cfg["base_ch"], cfg["n_blocks"])
    for name, s_bank in sorted(c_banks.items()):
        g = sb.StyleGenV2(cfg["base_ch"], cfg["n_blocks"]).to(dev)
        d = sb.SpectralPatchD(48).to(dev)
        g.load_state_dict(base_s)
        d.load_state_dict(base_d)
        _t1_loop(f"t1-{name}", g, d, vgg, _adam(g.parameters(), cfg["lr"] * 0.7),
                 _adam(d.parameters(), cfg["lr"] * 0.5), content_bank, s_bank,
                 cfg["t1_style_steps"], cfg, dev, True)
        g_cpu = sb.apply_merged_model(proto, sb.clone_state_cpu(g))
        named.append((name, g_cpu))
        deltas.append(sb.extract_task_delta(base_s, g_cpu.state_dict()))
    return named, deltas


def _save_t1_base(
    t1_dir: Path, base_s: Dict[str, torch.Tensor], base_d: Dict[str, torch.Tensor]
) -> None:
    t1_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"gen": base_s, "disc": base_d}, t1_dir / "base_pair.pt")


def _run_track1(
    content_bank: torch.Tensor, c_banks: Dict[str, torch.Tensor],
    eval_pils: Sequence[Image.Image], vgg: lv2.VGGFeatures,
    out_dir: Path, cfg: Dict[str, Any], dev: torch.device,
) -> Dict[str, Any]:
    """Track 1: White-Box GAN v2 on GPU-descreened VGG-clustered ComicsPAP."""
    t0, all_c = time.time(), torch.cat(list(c_banks.values()), dim=0)
    gen = sb.StyleGenV2(cfg["base_ch"], cfg["n_blocks"]).to(dev)
    disc = sb.SpectralPatchD(48).to(dev)
    og, od = _adam(gen.parameters(), cfg["lr"]), _adam(disc.parameters(), cfg["lr"])
    _t1_loop("t1-warm", gen, None, vgg, og, None, content_bank, all_c, cfg["t1_warm_steps"], cfg, dev, False)
    _t1_loop("t1-base", gen, disc, vgg, og, od, content_bank, all_c, cfg["t1_base_steps"], cfg, dev, True)
    base_s, base_d, t1_dir = sb.clone_state_cpu(gen), sb.clone_state_cpu(disc), out_dir / "track1_comics"
    _save_t1_base(t1_dir, base_s, base_d)
    named, deltas = _t1_specialize(c_banks, base_s, base_d, content_bank, vgg, cfg, dev)
    cols, metrics = ev.eval_models_on_panel(named, eval_pils, cfg["img_size"], dev)
    ev.render_multi_style_sheet(eval_pils, cols, t1_dir / "track1_comparison.webp", cfg["img_size"])
    ev.sync_gcs(t1_dir / "track1_comparison.webp", cfg["gcs_out"], "track1_comics/track1_comparison.webp")
    return {"elapsed_sec": round(time.time() - t0, 1), "metrics": metrics, "named": named, "base_state": base_s, "deltas": deltas}


def _t2_step(
    gen: nn.Module, disc: nn.Module | None, vgg: lv2.VGGFeatures,
    opt_g: torch.optim.Optimizer, opt_d: torch.optim.Optimizer | None,
    src: torch.Tensor, tgt: torch.Tensor, use_adv: bool, dev: torch.device,
) -> float:
    """One paired Teacher->Student distillation step under bf16 autocast."""
    if use_adv and disc is not None and opt_d is not None:
        _step_disc(gen, disc, opt_d, src, tgt, False, dev)
    opt_g.zero_grad(set_to_none=True)
    with _amp(dev):
        fake = gen(src)
        parts = lv2.distill_g_losses(vgg, fake, tgt)
        loss = sum(T2_W[k] * v for k, v in parts.items())
        if use_adv and disc is not None:
            loss = loss + T2_W["adv"] * lv2.lsgan_g_loss(disc(fake))
    loss.backward()
    opt_g.step()
    return float(loss.item())


def _t2_loop(
    label: str, gen: nn.Module, disc: nn.Module | None, vgg: lv2.VGGFeatures,
    og: torch.optim.Optimizer, od: torch.optim.Optimizer | None,
    pbank: Tuple[torch.Tensor, torch.Tensor], steps: int,
    cfg: Dict[str, Any], dev: torch.device, use_adv: bool,
) -> None:
    """Run paired distillation steps on a cached RAM (src, tgt) tensor pair."""
    for step in range(1, steps + 1):
        s_b, t_b = _sample_pair_bank(pbank, cfg["batch_size"], dev)
        l_v = _t2_step(gen, disc, vgg, og, od, s_b, t_b, use_adv, dev)
        if step % 200 == 0 or step == steps:
            print(f"[{label}] {step}/{steps} L={l_v:.3f}", flush=True)


def _t2_specialize(
    p_banks: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    base_s: Dict[str, torch.Tensor], vgg: lv2.VGGFeatures,
    cfg: Dict[str, Any], dev: torch.device,
):
    """Distill 4 distinct styles starting from the shared Track 2 base."""
    named, deltas = [], []
    proto = sb.StyleGenV2(cfg["base_ch"], cfg["n_blocks"])
    for name, pb in sorted(p_banks.items()):
        g = sb.StyleGenV2(cfg["base_ch"], cfg["n_blocks"]).to(dev)
        d = sb.SpectralPatchD(48).to(dev)
        g.load_state_dict(base_s)
        _t2_loop(f"t2-{name}", g, d, vgg, _adam(g.parameters(), cfg["lr"] * 0.8),
                 _adam(d.parameters(), cfg["lr"] * 0.5), pb, cfg["t2_style_steps"], cfg, dev, True)
        g_cpu = sb.apply_merged_model(proto, sb.clone_state_cpu(g))
        named.append((name, g_cpu))
        deltas.append(sb.extract_task_delta(base_s, g_cpu.state_dict()))
    return named, deltas


def _run_track2(
    p_banks: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    eval_pils: Sequence[Image.Image], vgg: lv2.VGGFeatures,
    out_dir: Path, cfg: Dict[str, Any], dev: torch.device,
) -> Dict[str, Any]:
    """Track 2: Paired LCM+ControlNet Teacher->Student distillation."""
    t0 = time.time()
    all_pb = (torch.cat([v[0] for v in p_banks.values()]), torch.cat([v[1] for v in p_banks.values()]))
    base_g = sb.StyleGenV2(cfg["base_ch"], cfg["n_blocks"]).to(dev)
    _t2_loop("t2-base", base_g, None, vgg, _adam(base_g.parameters(), cfg["lr"]),
             None, all_pb, cfg["t2_base_steps"], cfg, dev, False)
    base_s = sb.clone_state_cpu(base_g)
    named, deltas = _t2_specialize(p_banks, base_s, vgg, cfg, dev)
    cols, metrics = ev.eval_models_on_panel(named, eval_pils, cfg["img_size"], dev)
    sheet = out_dir / "track2_distill" / "track2_comparison.webp"
    ev.render_multi_style_sheet(eval_pils, cols, sheet, cfg["img_size"])
    ev.sync_gcs(sheet, cfg["gcs_out"], "track2_distill/track2_comparison.webp")
    return {"elapsed_sec": round(time.time() - t0, 1), "metrics": metrics, "named": named, "base_state": base_s, "deltas": deltas}


def _one_hot(bsz: int, n_s: int, idx: int, dev: torch.device) -> torch.Tensor:
    sw = torch.zeros(bsz, n_s, device=dev)
    sw[:, idx] = 1.0
    return sw


def _train_film_model(
    p_banks: Dict[str, Tuple[torch.Tensor, torch.Tensor]], names: Sequence[str],
    vgg: lv2.VGGFeatures, cfg: Dict[str, Any], dev: torch.device,
) -> nn.Module:
    """Train one FiLM-conditioned StyleGenV2 jointly on all 4 styles."""
    n_s = len(names)
    film = sb.StyleGenV2(cfg["base_ch"], cfg["n_blocks"], n_styles=n_s).to(dev)
    opt = _adam(film.parameters(), cfg["lr"])
    for step in range(1, cfg["t3_film_steps"] + 1):
        idx = step % n_s
        sb_t, tb_t = _sample_pair_bank(p_banks[names[idx]], cfg["batch_size"], dev)
        opt.zero_grad(set_to_none=True)
        with _amp(dev):
            parts = lv2.distill_g_losses(vgg, film(sb_t, _one_hot(sb_t.shape[0], n_s, idx, dev)), tb_t)
            loss = sum(T2_W[k] * v for k, v in parts.items() if k != "adv")
        loss.backward()
        opt.step()
        if step % 300 == 0 or step == cfg["t3_film_steps"]:
            print(f"[t3-film] {step}/{cfg['t3_film_steps']} L={loss.item():.3f}", flush=True)
    return film


def _render_track3_merges(
    film: nn.Module, t2_out: Dict[str, Any], eval_pils: Sequence[Image.Image],
    t3_dir: Path, cfg: Dict[str, Any], dev: torch.device,
) -> None:
    """Render 0->100% FiLM vs Linear vs TIES morph strips (style 0 <-> 1)."""
    sz, sub, proto = cfg["img_size"], eval_pils[:4], sb.StyleGenV2(cfg["base_ch"], cfg["n_blocks"])
    base_s, deltas = t2_out["base_state"], t2_out["deltas"]
    def film_fn(x: torch.Tensor, a: float) -> torch.Tensor:
        return film(x, torch.tensor([[1.0 - a, a, 0.0, 0.0]], device=dev).expand(x.shape[0], -1))
    def lin_fn(x: torch.Tensor, a: float) -> torch.Tensor:
        return sb.apply_merged_model(proto, sb.linear_merge_state(base_s, deltas[:2], [1.0 - a, a])).to(dev)(x)
    def ties_fn(x: torch.Tensor, a: float) -> torch.Tensor:
        return sb.apply_merged_model(proto, sb.ties_merge_state(base_s, deltas[:2], [1.0 - a, a], 0.35)).to(dev)(x)
    ev.render_interp_strip(film_fn, sub, t3_dir / "interp_film_0_1.webp", size=sz, device=dev)
    ev.render_interp_strip(lin_fn, sub, t3_dir / "interp_linear_0_1.webp", size=sz, device=dev)
    ev.render_interp_strip(ties_fn, sub, t3_dir / "interp_ties_0_1.webp", size=sz, device=dev)


def _run_track3(
    p_banks: Dict[str, Tuple[torch.Tensor, torch.Tensor]], t2_out: Dict[str, Any],
    eval_pils: Sequence[Image.Image], vgg: lv2.VGGFeatures,
    out_dir: Path, cfg: Dict[str, Any], dev: torch.device,
) -> Dict[str, Any]:
    """Track 3: FiLM continuous style merge vs Linear & TIES task-vector merge."""
    t0, names, t3_dir = time.time(), sorted(p_banks.keys()), out_dir / "track3_merge"
    film = _train_film_model(p_banks, names, vgg, cfg, dev)
    t3_dir.mkdir(parents=True, exist_ok=True)
    torch.save(sb.clone_state_cpu(film), t3_dir / "film_multistyle.pt")
    cols, metrics = ev.eval_film_on_panel(film, names, eval_pils, cfg["img_size"], dev)
    ev.render_multi_style_sheet(eval_pils, cols, t3_dir / "track3_film_styles.webp", cfg["img_size"])
    _render_track3_merges(film, t2_out, eval_pils, t3_dir, cfg, dev)
    for p in sorted(t3_dir.glob("*.webp")):
        ev.sync_gcs(p, cfg["gcs_out"], f"track3_merge/{p.name}")
    return {"elapsed_sec": round(time.time() - t0, 1), "metrics": metrics, "film": film}


def _quant_and_sync(res: Dict[str, Any], gcs_out: str) -> Dict[str, Any]:
    """Quantize exported FP32 LiteRT models to W8/AFP32 and sync to GCS."""
    for k in list(res.keys()):
        if res[k].get("status") != "ok":
            continue
        p = Path(res[k]["path"])
        qp = p.with_name(p.stem.replace("_fp32", "_w8") + ".tflite")
        res[k.replace("_fp32", "_w8")] = ev.quantize_w8_afp32(p, qp)
        ev.sync_gcs(p, gcs_out, f"litert_v2/{p.name}")
        ev.sync_gcs(qp, gcs_out, f"litert_v2/{qp.name}")
    return res


def _export_key_litert(
    t1: Dict[str, Any], t2: Dict[str, Any], t3: Dict[str, Any],
    out_dir: Path, cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Export representative LiteRT FP32 + W8 models from all 3 tracks."""
    if cfg["skip_export"]:
        return {"skipped": True}
    exp_dir, sz = out_dir / "litert_v2", cfg["export_size"]
    res = {
        "track1_comic00_fp32": el.export_fp32_litert(t1["named"][0][1], exp_dir / "t1_comic00_fp32.tflite", sz),
        "track2_golden_fp32": el.export_fp32_litert(t2["named"][0][1], exp_dir / "t2_golden_fp32.tflite", sz),
        "track3_film_fp32": ev.export_film_litert(t3["film"], exp_dir / "t3_film_fp32.tflite", 4, sz),
    }
    return _quant_and_sync(res, cfg["gcs_out"])


def _save_teacher_sheet(
    pair_map: Dict[str, List[Tuple[bytes, bytes]]], out_dir: Path, cfg: Dict[str, Any]
) -> float:
    """Save teacher contact sheet and report mean inter-style pixel diff."""
    names = sorted(pair_map.keys())
    src_pils = [ev.decode_pil(pair_map[names[0]][i][0], 256) for i in range(4)]
    cols = [(n, [ev.decode_pil(pair_map[n][i][1], 256) for i in range(4)]) for n in names]
    ev.render_multi_style_sheet(src_pils, cols, out_dir / "teacher_pairs" / "teacher_samples.webp", 256)
    ev.sync_gcs(out_dir / "teacher_pairs" / "teacher_samples.webp", cfg["gcs_out"], "teacher_pairs/teacher_samples.webp")
    ts = [torch.stack([ev.pil_to_tensor(im) for im in c[1]]) for c in cols]
    diff = sum((ts[i] - ts[j]).abs().mean().item() * 127.5 for i in range(len(ts)) for j in range(i + 1, len(ts))) / 6.0
    print(f"[teacher] inter_style_diff_255={diff:.2f}", flush=True)
    return round(diff, 2)


def _prepare_shared(cfg: Dict[str, Any], out_dir: Path, dev: torch.device):
    """Build shared RAM tensor banks, eval panel, VGG clusters, and pairs."""
    all_c = _load_tar_blobs(cfg["data_dir"] / "unsplash_lite_content" / "content_2000.tar")
    eval_pils = [ev.decode_pil(b, cfg["img_size"]) for b in all_c[-8:]]
    c_bank = _predecode_bank(all_c[:-8], cfg["img_size"])
    vgg = lv2.VGGFeatures().to(dev).eval()
    tars = sorted((cfg["data_dir"] / "comicspap_clusters").glob("cluster_*.tar"))
    clusters = _vgg_cluster_comics(tars, vgg, out_dir, dev, k=4, gcs_out=cfg["gcs_out"])
    comic_banks = {k: _predecode_bank(v, cfg["img_size"]) for k, v in clusters.items()}
    p_paths = tp.generate_shared_pairs(all_c[:-8], out_dir / "teacher_pairs", cfg["n_teacher_pairs"], 512, 4, cfg["seed"], cfg["gcs_out"])
    pair_map = {n: tp.load_pair_tar(p) for n, p in p_paths.items()}
    t_diff = _save_teacher_sheet(pair_map, out_dir, cfg)
    p_banks = {n: (_predecode_bank([x[0] for x in ps], cfg["img_size"]), _predecode_bank([x[1] for x in ps], cfg["img_size"])) for n, ps in pair_map.items()}
    return c_bank, comic_banks, p_banks, eval_pils, vgg, t_diff


def main() -> int:
    """Run fast GPU-cached shared foundation followed by Tracks 1, 2, and 3."""
    p = argparse.ArgumentParser()
    for flag, kw in CLI_SPEC:
        p.add_argument(flag, **kw)
    cfg, dev = vars(p.parse_args()), torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg["output_dir"].mkdir(parents=True, exist_ok=True)
    c_bank, comic_b, p_banks, eval_p, vgg, t_diff = _prepare_shared(cfg, cfg["output_dir"], dev)
    t1 = _run_track1(c_bank, comic_b, eval_p, vgg, cfg["output_dir"], cfg, dev)
    t2 = _run_track2(p_banks, eval_p, vgg, cfg["output_dir"], cfg, dev)
    t3 = _run_track3(p_banks, t2, eval_p, vgg, cfg["output_dir"], cfg, dev)
    exp = _export_key_litert(t1, t2, t3, cfg["output_dir"], cfg)
    rep = {"teacher_inter_style_diff_255": t_diff, "export": exp,
           **{k: {"elapsed_sec": v["elapsed_sec"], "metrics": v["metrics"]} for k, v in (("track1", t1), ("track2", t2), ("track3", t3))}}
    rep_p = cfg["output_dir"] / "v2_report.json"
    rep_p.write_text(json.dumps(rep, indent=2))
    ev.sync_gcs(rep_p, cfg["gcs_out"], "v2_report.json")
    print("V3_TRACKS_DONE", json.dumps(rep, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
