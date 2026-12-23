"""Bubble-free ComicsPAP panel cropping pipeline (CLI and Colab ready).

Pure functional geometry and quality-guard core paired with an optional
lazy ONNX RT-DETR detector and a pure-PIL adaptive heuristic fallback.
"""

import argparse
import hashlib
import json
from collections import deque
from pathlib import Path

from PIL import Image, ImageDraw, ImageStat

DEFAULT_MODEL_REPO = "ogkalu/comic-text-and-bubble-detector"
DEFAULT_MODEL_FILE = "detector-v4-s_int8.onnx"
DEFAULT_SOURCE = "VLR-CVC/ComicsPAP"
DEFAULT_LICENSE = "CC-BY-SA-4.0"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def clamp_box(box, width, height):
    """Clamp (x0, y0, x1, y1) to [0, width] x [0, height], or None."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    cx0, cy0 = max(0, min(width, x0)), max(0, min(height, y0))
    cx1, cy1 = max(0, min(width, x1)), max(0, min(height, y1))
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    return (cx0, cy0, cx1, cy1)


def dilate_boxes(boxes, pad, width, height):
    """Expand boxes by pad pixels and clamp strictly to image bounds."""
    if pad < 0:
        raise ValueError("pad must be non-negative")
    result = []
    for x0, y0, x1, y1 in boxes:
        clamped = clamp_box((x0 - pad, y0 - pad, x1 + pad, y1 + pad),
                            width, height)
        if clamped is not None:
            result.append(clamped)
    return result


def clamp_aspect(w, h, aspect_max):
    """Trim (w, h) to satisfy max(w/h, h/w) <= aspect_max."""
    if w <= 0 or h <= 0:
        return (0, 0)
    if w > aspect_max * h:
        return (int(aspect_max * h), h)
    if h > aspect_max * w:
        return (w, int(aspect_max * w))
    return (w, h)


def center_subrect(left, right, bottom, h, aspect_max):
    """Return centered aspect-valid rect inside [left, right) x top..bottom."""
    nw, nh = clamp_aspect(right - left, h, aspect_max)
    if nw <= 0 or nh <= 0:
        return None
    x0 = left + (right - left - nw) // 2
    return (x0, bottom - nh, x0 + nw, bottom)


def _mark_box(mask, box, scale, gw, gh):
    """Mark one full-res box onto a downscaled mask conservatively."""
    x0, y0, x1, y1 = box
    cx0, cy0 = max(0, x0 // scale), max(0, y0 // scale)
    cx1 = min(gw, (x1 + scale - 1) // scale)
    cy1 = min(gh, (y1 + scale - 1) // scale)
    for row in range(cy0, cy1):
        row_data = mask[row]
        for col in range(cx0, cx1):
            row_data[col] = 1


def build_blocked_mask(width, height, boxes, scale=1):
    """Build binary H x W mask (0=free, 1=blocked) at downscale factor."""
    if scale < 1:
        raise ValueError("scale must be >= 1")
    gw = max(1, (width + scale - 1) // scale)
    gh = max(1, (height + scale - 1) // scale)
    mask = [[0] * gw for _ in range(gh)]
    for box in boxes:
        _mark_box(mask, box, scale, gw, gh)
    return mask


def _better_rect(candidate, best):
    """Keep the rectangle with larger area, breaking ties deterministically."""
    if candidate is None:
        return best
    area = (candidate[2] - candidate[0]) * (candidate[3] - candidate[1])
    return (area, candidate) if area > best[0] else best


def _pop_stack(stack, col, cur_h, row, aspect_max, best):
    """Pop taller histogram bars and update the best empty rectangle."""
    start = col
    while stack and stack[-1][1] >= cur_h:
        prev_start, prev_h = stack.pop()
        cand = center_subrect(prev_start, col, row + 1, prev_h, aspect_max)
        best = _better_rect(cand, best)
        start = prev_start
    if cur_h > 0:
        stack.append((start, cur_h))
    return best


def largest_empty_rect(mask, aspect_max=2.0):
    """Exact O(H*W) histogram DP returning max aspect-valid free rect."""
    if aspect_max < 1.0:
        raise ValueError("aspect_max must be >= 1.0")
    if not mask or not mask[0]:
        return None
    width = len(mask[0])
    heights = [0] * width
    best = (0, None)
    for row_idx, row in enumerate(mask):
        stack = []
        for col in range(width):
            heights[col] = 0 if row[col] else heights[col] + 1
            best = _pop_stack(stack, col, heights[col], row_idx,
                              aspect_max, best)
        best = _pop_stack(stack, width, 0, row_idx, aspect_max, best)
    return best[1]


def project_rect(rect, scale, width, height):
    """Project a downscaled rectangle back into full-res coordinates."""
    if rect is None:
        return None
    x0, y0, x1, y1 = rect
    return clamp_box((x0 * scale, y0 * scale, x1 * scale, y1 * scale),
                     width, height)


def rect_aspect(rect):
    """Return max(w/h, h/w) for a box tuple, or inf when degenerate."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    if w <= 0 or h <= 0:
        return float("inf")
    return max(w / h, h / w)


def compute_kept_ratio(orig_wh, rect):
    """Return fraction of original panel area retained by rect."""
    orig_area = orig_wh[0] * orig_wh[1]
    if orig_area <= 0 or rect is None:
        return 0.0
    crop_area = (rect[2] - rect[0]) * (rect[3] - rect[1])
    return round(crop_area / orig_area, 4)


def compute_rgb_std(img):
    """Return mean channel std-dev for an in-memory PIL image."""
    stat = ImageStat.Stat(img.convert("RGB"))
    return sum(stat.stddev) / 3.0


def evaluate_crop_guards(rect, rgb_std, min_side=224, aspect_max=2.0,
                         min_std=18.0):
    """Evaluate size, aspect, and variance guards into a report dict."""
    if rect is None:
        return {"ok": False, "reasons": ["no_empty_rect"]}
    small = min(rect[2] - rect[0], rect[3] - rect[1])
    aspect = rect_aspect(rect)
    reasons = []
    if small < min_side:
        reasons.append("min_side")
    if aspect > aspect_max:
        reasons.append("aspect_ratio")
    if rgb_std < min_std:
        reasons.append("low_variance")
    return {"ok": not reasons, "reasons": reasons, "min_side": small,
            "aspect": round(aspect, 4), "rgb_std": round(rgb_std, 2)}


def passes_crop_guards(rect, rgb_std, min_side=224, aspect_max=2.0,
                       min_std=18.0):
    """Return True when rect and rgb_std satisfy all crop guards."""
    return evaluate_crop_guards(
        rect, rgb_std, min_side, aspect_max, min_std
    )["ok"]


def _bright_mask(small_rgb, luma_min, sat_max):
    """Build binary mask of bright low-saturation balloon pixels."""
    w, h = small_rgb.size
    px = list(getattr(small_rgb, "get_flattened_data", small_rgb.getdata)())
    mask = []
    for y in range(h):
        row = []
        for r, g, b in px[y * w:(y + 1) * w]:
            luma = (r * 299 + g * 587 + b * 114) // 1000
            sat = max(r, g, b) - min(r, g, b)
            row.append(1 if luma >= luma_min and sat <= sat_max else 0)
        mask.append(row)
    return mask


def _bfs_component(mask, visited, start_x, start_y):
    """Flood-fill one 4-connected bright component and return bbox/area."""
    h, w = len(mask), len(mask[0])
    queue = deque([(start_x, start_y)])
    visited[start_y][start_x] = True
    x0 = x1 = start_x
    y0 = y1 = start_y
    area = 0
    while queue:
        cx, cy = queue.popleft()
        area += 1
        x0, x1, y0, y1 = min(x0, cx), max(x1, cx), min(y0, cy), max(y1, cy)
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            if 0 <= nx < w and 0 <= ny < h and mask[ny][nx]:
                if not visited[ny][nx]:
                    visited[ny][nx] = True
                    queue.append((nx, ny))
    return {"bbox": (x0, y0, x1 + 1, y1 + 1), "area": area}


def _dark_inside_ratio(gray_px, img_w, bbox, dark_max):
    """Measure fraction of dark ink/text pixels inside bbox."""
    x0, y0, x1, y1 = bbox
    dark = sum(
        1 for y in range(y0, y1) for x in range(x0, x1)
        if gray_px[y * img_w + x] <= dark_max
    )
    return dark / max(1, (x1 - x0) * (y1 - y0))


def _component_is_bubble(comp, total_area, gray_px, img_w, dark_max):
    """Filter bright connected components resembling speech bubbles."""
    x0, y0, x1, y1 = comp["bbox"]
    box_area = max(1, (x1 - x0) * (y1 - y0))
    area_frac = comp["area"] / max(1, total_area)
    if area_frac < 0.008 or area_frac > 0.45:
        return False
    if (comp["area"] / box_area) < 0.22:
        return False
    dark_frac = _dark_inside_ratio(gray_px, img_w, comp["bbox"], dark_max)
    return 0.02 <= dark_frac <= 0.45


def _resize_for_pil_detect(img, work_size):
    """Downscale image preserving aspect ratio for fast PIL detection."""
    orig_w, orig_h = img.size
    scale = max(orig_w, orig_h) / float(work_size)
    if scale <= 1.0:
        return img.convert("RGB"), 1.0, 1.0
    nw = max(1, int(round(orig_w / scale)))
    nh = max(1, int(round(orig_h / scale)))
    resized = img.convert("RGB").resize((nw, nh), Image.Resampling.BILINEAR)
    return resized, orig_w / nw, orig_h / nh


def detect_bubbles_pil(img, work_size=160, luma_min=185, sat_max=55,
                       dark_max=90):
    """Pure-PIL heuristic bubble detector returning list of pixel boxes."""
    small, sx, sy = _resize_for_pil_detect(img, work_size)
    w, h = small.size
    mask = _bright_mask(small, luma_min, sat_max)
    gimg = small.convert("L")
    gray = list(getattr(gimg, "get_flattened_data", gimg.getdata)())
    visited, boxes = [[False] * w for _ in range(h)], []
    for y in range(h):
        for x in range(w):
            if mask[y][x] and not visited[y][x]:
                comp = _bfs_component(mask, visited, x, y)
                if _component_is_bubble(comp, w * h, gray, w, dark_max):
                    a, b, c, d = comp["bbox"]
                    box = clamp_box((a * sx, b * sy, c * sx, d * sy), *img.size)
                    if box is not None:
                        boxes.append(box)
    return boxes


def rtdetr_available():
    """Return True if optional numpy and onnxruntime are importable."""
    try:
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def load_rtdetr_session(repo_id=DEFAULT_MODEL_REPO,
                        filename=DEFAULT_MODEL_FILE, model_path=None):
    """Lazily download (if needed) and open an ONNX RT-DETR session."""
    import onnxruntime as ort

    if model_path is None:
        from huggingface_hub import hf_hub_download
        model_path = hf_hub_download(repo_id=repo_id, filename=filename)
    preferred = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    avail = set(ort.get_available_providers())
    providers = [p for p in preferred if p in avail] or ["CPUExecutionProvider"]
    return ort.InferenceSession(str(model_path), providers=providers)


def _prepare_rtdetr_inputs(img, session, np):
    """Build ONNX input feed dictionary for RT-DETR bubble detector."""
    rgb = img.convert("RGB")
    orig_w, orig_h = rgb.size
    feed = {}
    for inp in session.get_inputs():
        if "size" in inp.name.lower():
            feed[inp.name] = np.array([[orig_w, orig_h]], dtype=np.int64)
        else:
            h_in = inp.shape[2] if isinstance(inp.shape[2], int) else 640
            w_in = inp.shape[3] if isinstance(inp.shape[3], int) else 640
            arr = np.asarray(rgb.resize((w_in, h_in)), dtype=np.float32)
            feed[inp.name] = np.transpose(arr / 255.0, (2, 0, 1))[None, ...]
    return feed


def _parse_rtdetr_outputs(outputs, width, height, conf_thresh):
    """Filter RT-DETR (labels, boxes, scores) outputs by confidence."""
    if len(outputs) < 3:
        return []
    boxes, scores = outputs[1], outputs[2]
    if len(boxes.shape) == 3:
        boxes, scores = boxes[0], scores[0]
    kept = []
    for box, score in zip(boxes, scores):
        if float(score) >= conf_thresh:
            clamped = clamp_box(box.tolist(), width, height)
            if clamped is not None:
                kept.append(clamped)
    return kept


def detect_bubbles_rtdetr(img, session, conf_thresh=0.35):
    """Run lazy ONNX RT-DETR session on a PIL image and return boxes."""
    import numpy as np

    feed = _prepare_rtdetr_inputs(img, session, np)
    outputs = session.run(None, feed)
    return _parse_rtdetr_outputs(outputs, img.size[0], img.size[1],
                                 conf_thresh)


def resolve_detector(mode, repo_id, filename, model_path, conf_thresh):
    """Return (detector_id, callable(img) -> list[box]) for CLI mode."""
    use_rt = mode == "rtdetr" or (mode == "auto" and rtdetr_available())
    if not use_rt:
        return "pil-heuristic-v1", detect_bubbles_pil
    if not rtdetr_available():
        raise RuntimeError("Install onnxruntime and numpy for --detector "
                           "rtdetr")
    session = load_rtdetr_session(repo_id, filename, model_path)
    det_id = f"{repo_id}/{filename}"
    return det_id, lambda img: detect_bubbles_rtdetr(img, session, conf_thresh)


def select_crop(orig_wh, raw_boxes, cfg):
    """Compute dilated boxes and best aspect-valid empty crop rectangle."""
    width, height = orig_wh
    dilated = dilate_boxes(raw_boxes, cfg["pad"], width, height)
    scale = cfg["mask_scale"]
    mask = build_blocked_mask(width, height, dilated, scale=scale)
    grid_rect = largest_empty_rect(mask, aspect_max=cfg["aspect_max"])
    return dilated, project_rect(grid_rect, scale, width, height)


def render_before_after(img, boxes, crop_box):
    """Render side-by-side preview of blocked boxes and chosen crop."""
    w, h = img.size
    preview = img.convert("RGB").copy()
    draw = ImageDraw.Draw(preview)
    for box in boxes:
        draw.rectangle(box, outline=(220, 60, 40), width=3)
    if crop_box is not None:
        draw.rectangle(crop_box, outline=(30, 160, 90), width=4)
    canvas = Image.new("RGB", (w * 2, h), (245, 243, 238))
    canvas.paste(preview, (0, 0))
    if crop_box is not None:
        canvas.paste(img.crop(crop_box), (w, crop_box[1]))
    return canvas


def _save_crop_outputs(img, boxes, crop_box, stem, out_dir, cfg):
    """Save WebP crop and optional before/after preview image."""
    crop_path = out_dir / "crops" / f"{stem}.webp"
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    img.crop(crop_box).save(crop_path, format="WEBP",
                            quality=cfg["webp_quality"])
    if cfg["save_before_after"]:
        prev_path = out_dir / "previews" / f"{stem}_before_after.webp"
        prev_path.parent.mkdir(parents=True, exist_ok=True)
        render_before_after(img, boxes, crop_box).save(
            prev_path, format="WEBP", quality=82
        )
    return str(crop_path.relative_to(out_dir))


def _evaluate_image(img, path, digest, det_fn, out_dir, cfg):
    """Run detection, crop selection, guards, and save outputs if valid."""
    raw_boxes = det_fn(img)
    dilated, crop_box = select_crop(img.size, raw_boxes, cfg)
    std = compute_rgb_std(img.crop(crop_box)) if crop_box else 0.0
    report = evaluate_crop_guards(
        crop_box, std, cfg["min_side"], cfg["aspect_max"], cfg["min_std"]
    )
    entry = {
        "file": path.name, "sha256": digest, "orig_wh": list(img.size),
        "num_boxes": len(raw_boxes),
        "crop_box": list(crop_box) if crop_box else None,
        "kept_area_ratio": compute_kept_ratio(img.size, crop_box),
        "guards": report,
    }
    if report["ok"]:
        entry["output"] = _save_crop_outputs(
            img, dilated, crop_box, path.stem, out_dir, cfg
        )
    return entry


def _process_single_file(path, det_fn, seen, out_dir, cfg):
    """Process one panel file, deduplicating by raw byte SHA-256."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest in seen:
        return {"file": path.name, "sha256": digest, "skipped": "duplicate"}
    seen.add(digest)
    with Image.open(path) as img:
        return _evaluate_image(img, path, digest, det_fn, out_dir, cfg)


def _build_manifest(det_id, cfg, entries):
    """Assemble provenance manifest dictionary from processed entries."""
    return {
        "source": DEFAULT_SOURCE, "license": DEFAULT_LICENSE,
        "detector_id": det_id, "conf_thresh": cfg["conf_thresh"],
        "dilate_px": cfg["pad"], "min_side_px": cfg["min_side"],
        "aspect_max": cfg["aspect_max"], "total": len(entries),
        "kept": sum(1 for e in entries if e.get("output")), "items": entries,
    }


def run_pipeline(cfg):
    """Execute batch cropping pipeline and write manifest.json."""
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    det_id, det_fn = resolve_detector(
        cfg["detector"], cfg["model_repo"], cfg["model_file"],
        cfg["model_path"], cfg["conf_thresh"],
    )
    paths = sorted(
        p for p in Path(cfg["input_dir"]).iterdir()
        if p.suffix.lower() in IMAGE_EXTS
    )
    seen = set()
    entries = [_process_single_file(p, det_fn, seen, out_dir, cfg)
               for p in paths]
    manifest = _build_manifest(det_id, cfg, entries)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


CLI_SPEC = (
    ("--input-dir", {"required": True}),
    ("--output-dir", {"required": True}),
    ("--detector", {"choices": ["auto", "rtdetr", "pil"], "default": "auto"}),
    ("--model-repo", {"default": DEFAULT_MODEL_REPO}),
    ("--model-file", {"default": DEFAULT_MODEL_FILE}),
    ("--model-path", {"default": None}),
    ("--save-before-after", {"action": "store_true"}),
    ("--pad", {"type": int, "default": 12}),
    ("--min-side", {"type": int, "default": 224}),
    ("--aspect-max", {"type": float, "default": 2.0}),
    ("--min-std", {"type": float, "default": 18.0}),
    ("--mask-scale", {"type": int, "default": 4}),
    ("--conf-thresh", {"type": float, "default": 0.35}),
    ("--webp-quality", {"type": int, "default": 90}),
)


def build_parser():
    """Create argparse parser for the ComicsPAP cropping CLI."""
    parser = argparse.ArgumentParser(description="Crop ComicsPAP panels.")
    for flag, kwargs in CLI_SPEC:
        parser.add_argument(flag, **kwargs)
    return parser


def main(argv=None):
    """Parse CLI args, run cropping pipeline, and print summary."""
    args = build_parser().parse_args(argv)
    manifest = run_pipeline(vars(args))
    print(f"Processed {manifest['total']} panels, kept {manifest['kept']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
