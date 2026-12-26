"""Unit and property-based tests for scripts/build_comic_datasets.py."""

from __future__ import annotations

import math
import random
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import build_comic_datasets as bcd


def _make_blob_features(
    sizes: list[int], dim: int = 8, seed: int = 7
) -> list[list[float]]:
    """Generate well-separated synthetic cluster feature vectors."""
    rng = random.Random(seed)
    feats: list[list[float]] = []
    for c, count in enumerate(sizes):
        base = [0.0] * dim
        base[c % dim] = 5.0 * (1 + c // dim)
        for _ in range(count):
            feats.append([v + rng.uniform(-0.08, 0.08) for v in base])
    return feats


class StyleFeatureTests(unittest.TestCase):
    """Verify style feature extraction invariants."""

    def test_feature_dim_and_unit_norm(self) -> None:
        rng = random.Random(101)
        for _ in range(25):
            rgb = (
                rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)
            )
            im = Image.new("RGB", (64, 64), rgb)
            vec = bcd.extract_style_features(im)
            self.assertEqual(len(vec), 42)
            norm = math.sqrt(sum(v * v for v in vec))
            self.assertAlmostEqual(norm, 1.0, places=5)

    def test_distinct_palettes_separate(self) -> None:
        im_r = Image.new("RGB", (64, 64), (220, 30, 30))
        im_b = Image.new("RGB", (64, 64), (25, 45, 220))
        red = bcd.extract_style_features(im_r)
        blue = bcd.extract_style_features(im_b)
        dot = sum(a * b for a, b in zip(red, blue))
        self.assertLess(dot, 0.85)


class AdaptiveKClusterTests(unittest.TestCase):
    """Verify k=10 adaptive min-cluster-size (1/2k) selection logic."""

    def test_keeps_k10_when_all_clusters_meet_floor(self) -> None:
        feats = _make_blob_features([25] * 10, dim=10, seed=1)
        res = bcd.select_valid_k_clusters(feats, k_max=10, min_cluster_size=20)
        self.assertEqual(res["k"], 10)
        self.assertTrue(all(s >= 20 for s in res["sizes"]))
        self.assertEqual(sum(res["sizes"]), 250)

    def test_steps_down_k_when_small_group_below_floor(self) -> None:
        feats = _make_blob_features([30, 30, 30, 4], dim=4, seed=2)
        res = bcd.select_valid_k_clusters(feats, k_max=4, min_cluster_size=20)
        self.assertLessEqual(res["k"], 3)
        self.assertTrue(all(s >= 20 for s in res["sizes"]))

    def test_pbt_cluster_invariants_across_random_inputs(self) -> None:
        rng = random.Random(2026)
        for trial in range(40):
            n = rng.randint(30, 120)
            k_max = rng.randint(2, 8)
            floor = rng.randint(8, 25)
            feats = [[rng.random() for _ in range(6)] for _ in range(n)]
            res = bcd.select_valid_k_clusters(
                feats, k_max=k_max, min_cluster_size=floor, seed=trial
            )
            self.assertGreaterEqual(res["k"], 1)
            self.assertLessEqual(res["k"], k_max)
            self.assertEqual(len(res["labels"]), n)
            self.assertEqual(sum(res["sizes"]), n)
            self.assertEqual(res["sizes"], sorted(res["sizes"], reverse=True))
            if res["k"] > 1:
                self.assertGreaterEqual(min(res["sizes"]), floor)


def _make_fake_records() -> list[dict]:
    """Create 12 synthetic cropped records across 2 distinct color styles."""
    recs = []
    for i in range(12):
        col = (220, 40, 40) if i < 6 else (30, 60, 220)
        im = Image.new("RGB", (64, 64), col)
        recs.append({
            "id": f"p{i}", "sha256": f"{i:016x}",
            "feat": bcd.extract_style_features(im),
            "webp": bcd._encode_webp_bytes(im, 85),
        })
    return recs


class PackagingTests(unittest.TestCase):
    """Verify tar export and montage generation."""

    def test_export_clusters_writes_tars_and_montages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = {"k_max": 3, "min_cluster": 5, "seed": 42}
            rep = bcd._export_clusters(_make_fake_records(), out_dir, cfg)
            self.assertEqual(rep["k_selected"], 2)
            cdir = out_dir / "comicspap_clusters"
            self.assertTrue((cdir / "cluster_report.json").exists())
            self.assertTrue((cdir / "cluster_00_montage.webp").exists())
            with tarfile.open(cdir / "cluster_00.tar", "r") as tf:
                self.assertEqual(len(tf.getnames()), 6)


if __name__ == "__main__":
    unittest.main()
