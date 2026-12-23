"""Unit and property-based tests for scripts/crop_comicspap.py."""

import hashlib
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import crop_comicspap as cc  # noqa: E402


def _rects_overlap(a, b):
    """Return True if half-open rectangles a and b have positive overlap."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _rect_area(rect):
    """Return area of rect tuple, or 0 when rect is None."""
    if rect is None:
        return 0
    return (rect[2] - rect[0]) * (rect[3] - rect[1])


def _random_boxes(rng, width, height, count):
    """Generate count random integer boxes inside [0, width] x [0, height]."""
    boxes = []
    for _ in range(count):
        x0 = rng.randint(0, width - 1)
        y0 = rng.randint(0, height - 1)
        x1 = rng.randint(x0 + 1, width)
        y1 = rng.randint(y0 + 1, height)
        boxes.append((x0, y0, x1, y1))
    return boxes


def _brute_force_max_area(mask, aspect_max):
    """Brute-force max area of any aspect-valid empty rect on tiny mask."""
    gh, gw = len(mask), len(mask[0])
    best = 0
    for y0 in range(gh):
        for x0 in range(gw):
            for y1 in range(y0 + 1, gh + 1):
                for x1 in range(x0 + 1, gw + 1):
                    w, h = x1 - x0, y1 - y0
                    if max(w / h, h / w) > aspect_max:
                        continue
                    if any(mask[r][c] for r in range(y0, y1)
                           for c in range(x0, x1)):
                        continue
                    best = max(best, w * h)
    return best


def _make_synthetic_panel(width=400, height=360):
    """Build textured comic panel with one white speech bubble and ink text."""
    img = Image.new("RGB", (width, height), (45, 95, 145))
    draw = ImageDraw.Draw(img)
    for x in range(0, width, 16):
        color = (210, 120, 45) if (x // 16) % 2 == 0 else (35, 130, 95)
        draw.rectangle((x, 0, x + 12, height), fill=color)
    draw.rectangle((20, 20, 160, 110), fill=(252, 250, 245),
                   outline=(15, 15, 15), width=3)
    for y in (40, 62, 84):
        draw.line((38, y, 142, y), fill=(10, 10, 10), width=4)
    return img


class FakeArray:
    """Minimal numpy-like wrapper for testing _parse_rtdetr_outputs."""

    def __init__(self, data):
        self._data = data
        self.shape = self._compute_shape(data)

    def _compute_shape(self, obj):
        if isinstance(obj, list) and obj:
            return (len(obj),) + self._compute_shape(obj[0])
        return ()

    def __getitem__(self, idx):
        return FakeArray(self._data[idx])

    def __iter__(self):
        return (FakeArray(item) if isinstance(item, list) else item
                for item in self._data)

    def tolist(self):
        return self._data


class TestDilateAndGuards(unittest.TestCase):
    """Unit tests for box clamping, dilation, and quality guards."""

    def test_dilate_clamps_and_drops_empty(self):
        boxes = [(2, 3, 20, 30), (50, 50, 50, 60), (95, 95, 120, 120)]
        got = cc.dilate_boxes(boxes, pad=10, width=100, height=100)
        self.assertEqual(got, [(0, 0, 30, 40), (40, 40, 60, 70),
                               (85, 85, 100, 100)])

    def test_dilate_negative_pad_raises(self):
        with self.assertRaises(ValueError):
            cc.dilate_boxes([(1, 1, 5, 5)], pad=-1, width=20, height=20)

    def test_build_blocked_mask_invalid_scale(self):
        with self.assertRaises(ValueError):
            cc.build_blocked_mask(20, 20, [], scale=0)

    def test_crop_guards_pass_and_fail_reasons(self):
        ok = cc.passes_crop_guards((0, 0, 250, 300), rgb_std=40.0)
        self.assertTrue(ok)
        bad_small = cc.evaluate_crop_guards((0, 0, 100, 120), 40.0)
        self.assertIn("min_side", bad_small["reasons"])
        bad_asp = cc.evaluate_crop_guards((0, 0, 600, 230), 40.0)
        self.assertIn("aspect_ratio", bad_asp["reasons"])
        bad_std = cc.evaluate_crop_guards((0, 0, 260, 260), 4.0)
        self.assertIn("low_variance", bad_std["reasons"])
        self.assertFalse(cc.passes_crop_guards(None, 50.0))

    def test_largest_empty_rect_edge_cases(self):
        self.assertIsNone(cc.largest_empty_rect([]))
        self.assertIsNone(cc.largest_empty_rect([[1, 1], [1, 1]]))
        self.assertEqual(cc.largest_empty_rect([[0]]), (0, 0, 1, 1))
        with self.assertRaises(ValueError):
            cc.largest_empty_rect([[0]], aspect_max=0.5)

    def test_largest_empty_rect_trims_wide_and_tall(self):
        wide = cc.largest_empty_rect([[0] * 10], aspect_max=2.0)
        self.assertEqual(cc.rect_aspect(wide), 2.0)
        self.assertEqual(_rect_area(wide), 2)
        tall = cc.largest_empty_rect([[0] for _ in range(10)], aspect_max=2.0)
        self.assertEqual(cc.rect_aspect(tall), 2.0)
        self.assertEqual(_rect_area(tall), 2)


class TestPropertyInvariants(unittest.TestCase):
    """Randomized property tests over 250+ generated box layouts."""

    def test_dilate_monotonic_containment(self):
        rng = random.Random(101)
        for _ in range(250):
            w, h = rng.randint(12, 80), rng.randint(12, 80)
            boxes = _random_boxes(rng, w, h, rng.randint(1, 6))
            p1 = rng.randint(0, 5)
            p2 = p1 + rng.randint(0, 6)
            small = cc.dilate_boxes(boxes, p1, w, h)
            large = cc.dilate_boxes(boxes, p2, w, h)
            self.assertEqual(len(small), len(large))
            for a, b in zip(small, large):
                self.assertTrue(b[0] <= a[0] and b[1] <= a[1])
                self.assertTrue(b[2] >= a[2] and b[3] >= a[3])

    def test_bounds_zero_overlap_and_aspect_250_layouts(self):
        rng = random.Random(202)
        aspects = (1.0, 1.5, 2.0, 3.0)
        for i in range(250):
            w, h = rng.randint(8, 36), rng.randint(8, 36)
            raw = _random_boxes(rng, w, h, rng.randint(0, 7))
            dilated = cc.dilate_boxes(raw, rng.randint(0, 3), w, h)
            mask = cc.build_blocked_mask(w, h, dilated, scale=1)
            amax = aspects[i % len(aspects)]
            rect = cc.largest_empty_rect(mask, aspect_max=amax)
            if rect is None:
                continue
            self.assertTrue(0 <= rect[0] < rect[2] <= w)
            self.assertTrue(0 <= rect[1] < rect[3] <= h)
            self.assertLessEqual(cc.rect_aspect(rect), amax + 1e-9)
            for box in dilated:
                self.assertFalse(_rects_overlap(rect, box))

    def test_monotonicity_adding_blocked_box_never_grows_area(self):
        rng = random.Random(303)
        for _ in range(250):
            w, h = rng.randint(8, 28), rng.randint(8, 28)
            base = _random_boxes(rng, w, h, rng.randint(0, 5))
            extra = _random_boxes(rng, w, h, 1)
            amax = rng.choice((1.0, 1.5, 2.0, 2.5))
            m1 = cc.build_blocked_mask(w, h, base, scale=1)
            m2 = cc.build_blocked_mask(w, h, base + extra, scale=1)
            a1 = _rect_area(cc.largest_empty_rect(m1, aspect_max=amax))
            a2 = _rect_area(cc.largest_empty_rect(m2, aspect_max=amax))
            self.assertLessEqual(a2, a1)

    def test_exact_matches_brute_force_on_tiny_grids(self):
        rng = random.Random(404)
        for _ in range(120):
            w, h = rng.randint(3, 9), rng.randint(3, 9)
            boxes = _random_boxes(rng, w, h, rng.randint(0, 4))
            amax = rng.choice((1.0, 1.5, 2.0, 3.0))
            mask = cc.build_blocked_mask(w, h, boxes, scale=1)
            got = _rect_area(cc.largest_empty_rect(mask, aspect_max=amax))
            expected = _brute_force_max_area(mask, amax)
            self.assertEqual(got, expected)

    def test_downscale_projection_stays_disjoint_from_boxes(self):
        rng = random.Random(505)
        for _ in range(200):
            w, h = rng.randint(24, 120), rng.randint(24, 120)
            scale = rng.choice((2, 3, 4))
            dilated = cc.dilate_boxes(
                _random_boxes(rng, w, h, rng.randint(1, 5)), 2, w, h
            )
            mask = cc.build_blocked_mask(w, h, dilated, scale=scale)
            grid_rect = cc.largest_empty_rect(mask, aspect_max=2.0)
            full_rect = cc.project_rect(grid_rect, scale, w, h)
            if full_rect is None:
                continue
            self.assertTrue(0 <= full_rect[0] < full_rect[2] <= w)
            self.assertTrue(0 <= full_rect[1] < full_rect[3] <= h)
            for box in dilated:
                self.assertFalse(_rects_overlap(full_rect, box))


class TestDetectorAndEndToEnd(unittest.TestCase):
    """Tests for PIL fallback, optional RT-DETR parsing, and CLI pipeline."""

    def test_rtdetr_output_parser_filters_and_clamps(self):
        labels = FakeArray([0, 1, 2])
        boxes = FakeArray([[-5, 10, 80, 90], [10, 10, 50, 50],
                           [30, 30, 999, 999]])
        scores = FakeArray([0.9, 0.2, 0.55])
        got = cc._parse_rtdetr_outputs((labels, boxes, scores), 100, 120, 0.4)
        self.assertEqual(got, [(0, 10, 80, 90), (30, 30, 100, 120)])

    def test_resolve_detector_missing_rtdetr_behavior(self):
        with mock.patch.object(cc, "rtdetr_available", return_value=False):
            det_id, _ = cc.resolve_detector("auto", "r", "f", None, 0.35)
            self.assertEqual(det_id, "pil-heuristic-v1")
            with self.assertRaises(RuntimeError):
                cc.resolve_detector("rtdetr", "r", "f", None, 0.35)

    def test_detect_bubbles_pil_finds_synthetic_bubble(self):
        img = _make_synthetic_panel()
        boxes = cc.detect_bubbles_pil(img)
        self.assertGreaterEqual(len(boxes), 1)
        self.assertTrue(any(_rects_overlap(b, (20, 20, 160, 110))
                            for b in boxes))

    def _prepare_and_run_cli(self, tmp):
        in_dir, out_dir = Path(tmp) / "in", Path(tmp) / "out"
        in_dir.mkdir()
        img_path = in_dir / "panel_01.png"
        _make_synthetic_panel().save(img_path)
        dup_bytes = img_path.read_bytes()
        (in_dir / "panel_02_dup.png").write_bytes(dup_bytes)
        rc = cc.main([
            "--input-dir", str(in_dir), "--output-dir", str(out_dir),
            "--detector", "pil", "--pad", "8", "--min-side", "180",
            "--save-before-after",
        ])
        return rc, out_dir, hashlib.sha256(dup_bytes).hexdigest()

    def test_end_to_end_cli_manifest_dedup_and_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, out_dir, digest = self._prepare_and_run_cli(tmp)
            self.assertEqual(rc, 0)
            manifest = json.loads((out_dir / "manifest.json").read_text())
            self.assertEqual((manifest["total"], manifest["kept"]), (2, 1))
            first, second = manifest["items"]
            self.assertEqual(first["sha256"], digest)
            self.assertEqual(second["skipped"], "duplicate")
            self.assertTrue((out_dir / first["output"]).exists())
            preview = out_dir / "previews" / "panel_01_before_after.webp"
            self.assertTrue(preview.exists())


if __name__ == "__main__":
    unittest.main()
