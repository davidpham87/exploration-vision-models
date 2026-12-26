"""Pure style feature extraction and adaptive k-means clustering."""

from __future__ import annotations

import math
import random
from typing import Any, Callable, Dict, List, Sequence, Tuple

from PIL import Image

import crop_comicspap as cc

DEFAULT_K_MAX = 10
DEFAULT_MIN_CLUSTER = 500


def _l2_normalize(vec: Sequence[float]) -> List[float]:
    """Return L2-normalized float list (zero-safe)."""
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [v / norm for v in vec]


def _hsv_histograms(hsv_img: Image.Image) -> List[float]:
    """Compute normalized 16-H + 8-S + 8-V histograms (32 dims)."""
    hist = hsv_img.histogram()
    tot = max(1, hsv_img.size[0] * hsv_img.size[1])
    h_b = [sum(hist[i * 16:(i + 1) * 16]) / tot for i in range(16)]
    s_b = [sum(hist[256 + i * 32:256 + (i + 1) * 32]) / tot for i in range(8)]
    v_b = [sum(hist[512 + i * 32:512 + (i + 1) * 32]) / tot for i in range(8)]
    return h_b + s_b + v_b


def _gray_pixels(gray_img: Image.Image) -> List[int]:
    """Return flat grayscale pixel values compatible with Pillow 13/14."""
    getter = getattr(gray_img, "get_flattened_data", gray_img.getdata)
    return list(getter())


def _edge_stats(gray_img: Image.Image) -> List[float]:
    """Compute 4 ink-edge density & contrast stats from small grayscale."""
    w, h = gray_img.size
    px = _gray_pixels(gray_img)
    strong = dark = 0
    grad_sum = 0.0
    pairs = max(1, (h - 1) * (w - 1))
    for y in range(h - 1):
        row, nxt = y * w, (y + 1) * w
        for x in range(w - 1):
            v = px[row + x]
            dark += int(v < 70)
            g = abs(v - px[row + x + 1]) + abs(v - px[nxt + x])
            grad_sum += g
            strong += int(g > 80)
    std = cc.compute_rgb_std(gray_img.convert("RGB")) / 128.0
    grad = min(1.0, grad_sum / (pairs * 255))
    return [strong / pairs, dark / pairs, grad, std]


def extract_style_features(img: Image.Image) -> List[float]:
    """Extract a 42-dim L2-normalized style descriptor (color + ink edges)."""
    small = img.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)
    hsv_vec = _hsv_histograms(small.convert("HSV"))
    hist = small.histogram()
    n = 96 * 96
    rgb_stats: List[float] = []
    for ch in range(3):
        sl = hist[ch * 256:(ch + 1) * 256]
        mean = sum(i * c for i, c in enumerate(sl)) / n
        var = sum(((i - mean) ** 2) * c for i, c in enumerate(sl)) / n
        rgb_stats.extend([mean / 255.0, math.sqrt(var) / 128.0])
    edges = _edge_stats(small.convert("L"))
    return _l2_normalize(hsv_vec + rgb_stats + edges)


def _sq_dist(a: Sequence[float], b: Sequence[float]) -> float:
    """Squared Euclidean distance between two equal-length vectors."""
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _kmeans_pp_init(
    feats: Sequence[Sequence[float]], k: int, rng: random.Random
) -> List[List[float]]:
    """Deterministic farthest-first K-means++ initialization."""
    centers = [list(feats[rng.randrange(len(feats))])]
    for _ in range(1, k):
        dists = [min(_sq_dist(v, c) for c in centers) for v in feats]
        best_i = max(range(len(feats)), key=lambda i: dists[i])
        centers.append(list(feats[best_i]))
    return centers


def _recompute_centers(
    feats: Sequence[Sequence[float]], labels: Sequence[int],
    old_centers: List[List[float]], k: int, dim: int,
) -> List[List[float]]:
    """Update K-means centroids while preserving any empty cluster center."""
    sums = [[0.0] * dim for _ in range(k)]
    counts = [0] * k
    for v, lbl in zip(feats, labels):
        counts[lbl] += 1
        row = sums[lbl]
        for j in range(dim):
            row[j] += v[j]
    return [
        [s / counts[c] for s in sums[c]] if counts[c] > 0 else old_centers[c]
        for c in range(k)
    ]


def _kmeans_pure(
    feats: Sequence[Sequence[float]], k: int, seed: int = 42, iters: int = 25
) -> List[int]:
    """Deterministic K-means++ fallback when scikit-learn is absent."""
    n = len(feats)
    if k <= 1 or n == 0:
        return [0] * n
    dim = len(feats[0])
    centers = _kmeans_pp_init(feats, k, random.Random(seed))
    labels = [0] * n
    for _ in range(iters):
        nxt = [
            min(range(k), key=lambda c: _sq_dist(v, centers[c])) for v in feats
        ]
        if nxt == labels:
            break
        labels = nxt
        centers = _recompute_centers(feats, labels, centers, k, dim)
    return labels


def _run_kmeans(
    feats: Sequence[Sequence[float]], k: int, seed: int = 42
) -> List[int]:
    """Use scikit-learn KMeans when available; fall back to pure Python."""
    if k <= 1:
        return [0] * len(feats)
    try:
        from sklearn.cluster import KMeans
        import numpy as np
        arr = np.asarray(feats, dtype=np.float32)
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        return [int(x) for x in km.fit_predict(arr)]
    except ImportError:
        return _kmeans_pure(feats, k, seed=seed)


def _reorder_labels_by_size(
    labels: Sequence[int], k: int
) -> Tuple[List[int], List[int]]:
    """Relabel cluster IDs 0..k-1 in descending order of cluster size."""
    counts = [0] * k
    for lbl in labels:
        counts[lbl] += 1
    order = sorted(range(k), key=lambda c: (-counts[c], c))
    remap = {old: new for new, old in enumerate(order)}
    return [remap[lbl] for lbl in labels], [counts[old] for old in order]


def select_valid_k_clusters(
    feats: Sequence[Sequence[float]], k_max: int = DEFAULT_K_MAX,
    min_cluster_size: int = DEFAULT_MIN_CLUSTER, seed: int = 42,
    cluster_fn: Callable[..., List[int]] = _run_kmeans,
) -> Dict[str, Any]:
    """Pick largest k <= k_max where every cluster has >= min_cluster_size."""
    n = len(feats)
    if n == 0:
        return {"k": 0, "labels": [], "sizes": [], "sweep": []}
    hi = min(k_max, max(1, n // max(1, min_cluster_size)))
    sweep = []
    for k in range(hi, 0, -1):
        labels, sizes = _reorder_labels_by_size(cluster_fn(feats, k, seed), k)
        min_sz = min(sizes) if sizes else 0
        ok = (k == 1) or (min_sz >= min_cluster_size)
        sweep.append({"k": k, "sizes": sizes, "min_size": min_sz, "valid": ok})
        if ok:
            return {"k": k, "labels": labels, "sizes": sizes, "sweep": sweep}
    return {"k": 1, "labels": [0] * n, "sizes": [n], "sweep": sweep}
