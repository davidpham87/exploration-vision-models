#!/usr/bin/env python3
"""Stream ComicsPAP + Unsplash Lite, crop clean panels, and cluster for GANs.

Builds:
  1. ComicsPAP bubble-free crops clustered with largest k <= 10 such that
     every cluster has >= 500 images ("1/2k images" floor).
  2. Unsplash Lite real-world content pack (2,000 photos) + 200-image INT8
     calibration subset for LiteRT quantization.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import tarfile
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

from PIL import Image, ImageOps

import crop_comicspap as cc
from style_clusters import (
    DEFAULT_K_MAX,
    DEFAULT_MIN_CLUSTER,
    extract_style_features,
    select_valid_k_clusters,
)

DEFAULT_MAX_CROPS = 12000
DEFAULT_CONTENT_COUNT = 2000
DEFAULT_CALIB_COUNT = 200

CLI_SPEC: Tuple[Tuple[str, Dict[str, Any]], ...] = (
    ("--output-dir", {"type": Path, "required": True}),
    ("--k-max", {"type": int, "default": DEFAULT_K_MAX}),
    ("--min-cluster", {"type": int, "default": DEFAULT_MIN_CLUSTER}),
    ("--max-crops", {"type": int, "default": DEFAULT_MAX_CROPS}),
    ("--content-count", {"type": int, "default": DEFAULT_CONTENT_COUNT}),
    ("--calib-count", {"type": int, "default": DEFAULT_CALIB_COUNT}),
    ("--content-size", {"type": int, "default": 512}),
    ("--detector", {"choices": ("auto", "hf_rtdetr", "rtdetr", "pil"),
                    "default": "auto"}),
    ("--batch-size", {"type": int, "default": 16}),
    ("--pad", {"type": int, "default": 12}),
    ("--min-side", {"type": int, "default": 224}),
    ("--aspect-max", {"type": float, "default": 2.0}),
    ("--min-std", {"type": float, "default": 14.0}),
    ("--mask-scale", {"type": int, "default": 4}),
    ("--conf-thresh", {"type": float, "default": 0.35}),
    ("--webp-quality", {"type": int, "default": 90}),
    ("--model-repo", {"default": cc.DEFAULT_MODEL_REPO}),
    ("--model-file", {"default": cc.DEFAULT_MODEL_FILE}),
    ("--model-path", {"type": Path, "default": None}),
    ("--seed", {"type": int, "default": 42}),
    ("--skip-unsplash", {"action": "store_true"}),
)


def _encode_webp_bytes(img: Image.Image, quality: int = 90) -> bytes:
    """Encode an RGB PIL image to WebP bytes."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="WEBP", quality=quality, method=6)
    return buf.getvalue()


def _make_montage(webp_blobs: Sequence[bytes], tile: int = 160) -> bytes:
    """Build a 4x4 visual contact sheet WebP from up to 16 cluster images."""
    picks = list(webp_blobs[:16])
    cols, rows = 4, max(1, math.ceil(len(picks) / 4))
    canvas = Image.new("RGB", (cols * tile, rows * tile), (24, 24, 24))
    for i, blob in enumerate(picks):
        im = ImageOps.fit(
            Image.open(io.BytesIO(blob)).convert("RGB"),
            (tile, tile), method=Image.Resampling.LANCZOS,
        )
        canvas.paste(im, ((i % cols) * tile, (i // cols) * tile))
    return _encode_webp_bytes(canvas, quality=82)


def _write_tar(path: Path, named_blobs: Sequence[Tuple[str, bytes]]) -> str:
    """Write (filename, bytes) pairs to a tar archive and return its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as tf:
        for name, blob in named_blobs:
            info = tarfile.TarInfo(name=name)
            info.size = len(blob)
            tf.addfile(info, io.BytesIO(blob))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _clamp_hf_boxes(raw_boxes: Sequence[Sequence[float]], wh: Tuple[int, int]):
    """Clamp HF [x0, y0, x1, y1] boxes into image bounds."""
    out = []
    for box in raw_boxes:
        c = cc.clamp_box(box, wh[0], wh[1])
        if c is not None:
            out.append(c)
    return out


def _load_hf_rtdetr(repo_id: str, conf_thresh: float) -> Tuple[str, Callable]:
    """Load HF RTDetrV2ForObjectDetection on CUDA (fp16) or CPU."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    proc = AutoImageProcessor.from_pretrained(repo_id)
    model = AutoModelForObjectDetection.from_pretrained(
        repo_id, torch_dtype=dtype
    ).to(dev).eval()

    def detect_batch(imgs: Sequence[Image.Image]) -> List[List[Tuple]]:
        inputs = proc(images=list(imgs), return_tensors="pt").to(dev, dtype)
        with torch.no_grad():
            outputs = model(**inputs)
        sizes = torch.tensor([(im.size[1], im.size[0]) for im in imgs])
        res = proc.post_process_object_detection(
            outputs, threshold=conf_thresh, target_sizes=sizes
        )
        return [_clamp_hf_boxes(r["boxes"].tolist(), im.size)
                for r, im in zip(res, imgs)]

    return f"hf:{repo_id}@{dev}", detect_batch


def _resolve_batch_detector(cfg: Dict[str, Any]) -> Tuple[str, Callable]:
    """Resolve batched detector (preferring HF RT-DETR on GPU)."""
    mode = str(cfg["detector"])
    if mode in ("auto", "hf_rtdetr"):
        try:
            return _load_hf_rtdetr(
                str(cfg["model_repo"]), float(cfg["conf_thresh"])
            )
        except Exception as exc:
            if mode == "hf_rtdetr":
                raise RuntimeError(f"HF RT-DETR failed: {exc}") from exc
    det_id, det_fn = cc.resolve_detector(
        "auto" if mode == "auto" else mode, str(cfg["model_repo"]),
        str(cfg["model_file"]), cfg.get("model_path"), float(cfg["conf_thresh"]),
    )
    return det_id, lambda imgs: [det_fn(im) for im in imgs]


def _iter_comicspap_panels(config_name: str, splits: Sequence[str]):
    """Yield (panel_id, PIL.Image) from streaming VLR-CVC/ComicsPAP."""
    from datasets import load_dataset
    for split in splits:
        ds = load_dataset(
            "VLR-CVC/ComicsPAP", config_name, split=split, streaming=True
        )
        for idx, row in enumerate(ds):
            sid = row.get("sample_id") or f"{split}_{idx}"
            for k in ("context", "options"):
                for j, im in enumerate(row.get(k) or []):
                    if isinstance(im, Image.Image):
                        yield f"{sid}_{k[0]}{j}", im.convert("RGB")


def _crop_one(
    pid: str, sha: str, im: Image.Image, raw_boxes: Sequence, cfg: Dict[str, Any]
) -> Dict[str, Any] | None:
    """Compute clean rect from detected boxes, apply guards, encode WebP."""
    _, crop_box = cc.select_crop(im.size, raw_boxes, cfg)
    if crop_box is None:
        return None
    cropped = im.crop(crop_box)
    if not cc.passes_crop_guards(
        crop_box, cc.compute_rgb_std(cropped), int(cfg["min_side"]),
        float(cfg["aspect_max"]), float(cfg["min_std"]),
    ):
        return None
    return {
        "id": pid, "sha256": sha[:16], "orig_wh": list(im.size),
        "crop_box": list(crop_box), "crop_wh": list(cropped.size),
        "n_boxes": len(raw_boxes), "feat": extract_style_features(cropped),
        "webp": _encode_webp_bytes(cropped, int(cfg["webp_quality"])),
    }


def _flush_batch(
    batch: List[Tuple[str, str, Image.Image]], batch_det: Callable,
    kept: List[Dict[str, Any]], cfg: Dict[str, Any],
) -> None:
    """Run batched bubble detection and append valid clean crops."""
    if not batch:
        return
    all_boxes = batch_det([im for _, _, im in batch])
    for (pid, sha, im), boxes in zip(batch, all_boxes):
        if len(kept) >= int(cfg["max_crops"]):
            break
        rec = _crop_one(pid, sha, im, boxes, cfg)
        if rec is not None:
            kept.append(rec)
    batch.clear()


def _crop_streamed_comics(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Stream, deduplicate, detect bubbles in batches, and crop ComicsPAP."""
    det_id, batch_det = _resolve_batch_detector(cfg)
    bsz, target = int(cfg["batch_size"]), int(cfg["max_crops"])
    print(f"[comics] detector={det_id} bsz={bsz} target={target}", flush=True)
    seen, kept, batch, scanned = set(), [], [], 0
    splits = ("train", "test", "val")
    for pid, im in _iter_comicspap_panels("caption_relevance", splits):
        if len(kept) >= target:
            break
        sha = hashlib.sha256(im.tobytes()).hexdigest()
        if sha in seen:
            continue
        seen.add(sha)
        scanned += 1
        batch.append((pid, sha, im))
        if len(batch) >= bsz:
            _flush_batch(batch, batch_det, kept, cfg)
        if scanned % 500 == 0:
            print(f"[comics] unique={scanned} kept={len(kept)}", flush=True)
    _flush_batch(batch, batch_det, kept, cfg)
    return kept


def _write_cluster_pack(
    cdir: Path, idx: int, bucket: Sequence[Dict[str, Any]]
) -> Dict[str, Any]:
    """Write one cluster's tar archive and 4x4 montage WebP."""
    name = f"cluster_{idx:02d}"
    blobs = [(f"{r['id']}_{r['sha256']}.webp", r["webp"]) for r in bucket]
    tar_path = cdir / f"{name}.tar"
    tar_sha = _write_tar(tar_path, blobs)
    (cdir / f"{name}_montage.webp").write_bytes(
        _make_montage([r["webp"] for r in bucket])
    )
    return {
        "cluster_id": name, "count": len(bucket), "tar_file": tar_path.name,
        "tar_bytes": tar_path.stat().st_size, "tar_sha256": tar_sha,
        "montage_file": f"{name}_montage.webp",
    }


def _build_cluster_report(
    n_records: int, cfg: Dict[str, Any],
    res: Dict[str, Any], packs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Assemble JSON-serializable ComicsPAP cluster summary."""
    return {
        "source": "VLR-CVC/ComicsPAP (caption_relevance)",
        "license": "CC-BY-SA-4.0", "total_clean_crops": n_records,
        "k_requested": int(cfg["k_max"]), "k_selected": int(res["k"]),
        "min_cluster_floor": int(cfg["min_cluster"]),
        "sweep": res["sweep"], "clusters": packs,
    }


def _export_clusters(
    records: Sequence[Dict[str, Any]], out_dir: Path, cfg: Dict[str, Any]
) -> Dict[str, Any]:
    """Cluster kept crops and save per-cluster tars, montages, and reports."""
    res = select_valid_k_clusters(
        [r["feat"] for r in records],
        int(cfg["k_max"]), int(cfg["min_cluster"]), int(cfg["seed"]),
    )
    buckets: List[List[Dict[str, Any]]] = [[] for _ in range(int(res["k"]))]
    for rec, lbl in zip(records, res["labels"]):
        buckets[lbl].append(rec)
    cdir = out_dir / "comicspap_clusters"
    cdir.mkdir(parents=True, exist_ok=True)
    packs = [_write_cluster_pack(cdir, i, b) for i, b in enumerate(buckets)]
    report = _build_cluster_report(len(records), cfg, res, packs)
    (cdir / "cluster_report.json").write_text(json.dumps(report, indent=2))
    print(f"[comics] exported k={res['k']}, sizes={res['sizes']}", flush=True)
    return report


def _fetch_unsplash_pair(args: Tuple[str, str, int]) -> Tuple[str, bytes] | None:
    """Download one Unsplash Lite image and resize/fit to WebP."""
    pid, url, size = args
    sep = "&" if "?" in url else "?"
    req = urllib.request.Request(
        f"{url}{sep}w=640&q=85&auto=format",
        headers={"User-Agent": "Mozilla/5.0 litert-dataset-builder/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            im = Image.open(io.BytesIO(resp.read()))
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((size, size), Image.Resampling.LANCZOS)
        return f"{pid}.webp", _encode_webp_bytes(im, quality=90)
    except Exception:
        return None


def _save_unsplash_packs(
    out_dir: Path,
    content: Sequence[Tuple[str, bytes]],
    calib: Sequence[Tuple[str, bytes]],
) -> Dict[str, Any]:
    """Write content_2000.tar, calibration_200.tar, and manifest.json."""
    udir = out_dir / "unsplash_lite_content"
    udir.mkdir(parents=True, exist_ok=True)
    c_tar, q_tar = udir / "content_2000.tar", udir / "calibration_200.tar"
    manifest = {
        "source": "1aurent/unsplash-lite", "license": "Unsplash Dataset",
        "content_count": len(content), "content_tar": c_tar.name,
        "content_sha256": _write_tar(c_tar, content),
        "calibration_count": len(calib), "calibration_tar": q_tar.name,
        "calibration_sha256": _write_tar(q_tar, calib),
    }
    (udir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[unsplash] content={len(content)} calib={len(calib)}", flush=True)
    return manifest


def _collect_unsplash_tasks(limit: int, size: int) -> List[Tuple[str, str, int]]:
    """Collect unique (photo_id, url, size) tasks from 1aurent/unsplash-lite."""
    from datasets import load_dataset
    ds = load_dataset("1aurent/unsplash-lite", split="train", streaming=True)
    seen, tasks = set(), []
    for row in ds:
        if len(tasks) >= limit:
            break
        photo = row.get("photo") if isinstance(row.get("photo"), dict) else {}
        pid, url = photo.get("id"), photo.get("image_url")
        if pid and url and pid not in seen:
            seen.add(pid)
            tasks.append((str(pid), str(url), size))
    return tasks


def _build_unsplash_content(
    out_dir: Path, cfg: Dict[str, Any]
) -> Dict[str, Any]:
    """Stream 1aurent/unsplash-lite in parallel and pack content + calib."""
    target, calib_n = int(cfg["content_count"]), int(cfg["calib_count"])
    total, size = target + calib_n, int(cfg["content_size"])
    tasks = _collect_unsplash_tasks(int(total * 1.15) + 50, size)
    items: List[Tuple[str, bytes]] = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for res in pool.map(_fetch_unsplash_pair, tasks):
            if res is not None:
                items.append(res)
            if len(items) >= total:
                break
    return _save_unsplash_packs(out_dir, items[:target], items[target:total])


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser from declarative CLI_SPEC."""
    p = argparse.ArgumentParser(description="Build ComicsPAP + Unsplash packs.")
    for flag, kwargs in CLI_SPEC:
        p.add_argument(flag, **kwargs)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Run full dataset build and emit top-level summary.json."""
    cfg = vars(build_parser().parse_args(argv))
    out_dir: Path = cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    records = _crop_streamed_comics(cfg)
    comic_rep = _export_clusters(records, out_dir, cfg)
    u_rep = (
        None if cfg["skip_unsplash"] else _build_unsplash_content(out_dir, cfg)
    )
    summary = {"comicspap": comic_rep, "unsplash_lite": u_rep}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
