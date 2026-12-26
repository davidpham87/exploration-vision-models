"""Unit, static-AST, and (when torch installed) LoRA equivalence tests."""

from __future__ import annotations

import ast
import importlib.util
import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

HAS_TORCH = importlib.util.find_spec("torch") is not None


class StaticLimitsTests(unittest.TestCase):
    """Verify AST readability limits on all Step 2 GAN modules."""

    MODULES = (
        "tiny_style_gan.py",
        "gan_losses.py",
        "export_litert.py",
        "train_comic_gans.py",
    )

    def test_file_and_function_limits(self) -> None:
        for name in self.MODULES:
            src = (SCRIPTS_DIR / name).read_text()
            lines = src.splitlines()
            self.assertLessEqual(len(lines), 500, f"{name} > 500L")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    n_lines = node.end_lineno - node.lineno + 1
                    self.assertLessEqual(
                        n_lines, 20, f"{name}:{node.name} is {n_lines}L"
                    )

    def test_build_calibration_payload(self) -> None:
        import export_litert as el

        payload = el.build_calibration_payload("serving_default", "args_0", [1, 2])
        self.assertEqual(payload, {"serving_default": [{"args_0": 1}, {"args_0": 2}]})


@unittest.skipUnless(HAS_TORCH, "torch not installed in local sandbox")
class TorchGanAndLoraTests(unittest.TestCase):
    """Verify forward shapes, lossless LoRA merge, and loss finiteness."""

    def test_lora_merge_matches_adapted_exactly(self) -> None:
        import torch
        import tiny_style_gan as tsg

        torch.manual_seed(0)
        base = tsg.TinyStyleGenerator(base_ch=16, n_blocks=2).eval()
        adapted, n_wrapped = tsg.attach_lora(base, rank=4, alpha=8.0)
        self.assertGreater(n_wrapped, 0)
        for name, p in adapted.named_parameters():
            if "lora_b" in name:
                torch.nn.init.normal_(p, std=0.05)
        merged = tsg.merge_lora_weights(adapted).eval()
        x = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            diff = (adapted(x) - merged(x)).abs().max().item()
        self.assertLess(diff, 1e-5)

    def test_losses_and_edge_blur_finite(self) -> None:
        import torch
        import gan_losses as gl

        x = torch.rand(2, 3, 64, 64) * 2.0 - 1.0
        y = torch.rand(2, 3, 64, 64) * 2.0 - 1.0
        eb = gl.edge_blur_batch(y)
        self.assertEqual(eb.shape, y.shape)
        self.assertTrue(torch.isfinite(gl.tv_loss(x)))
        self.assertTrue(torch.isfinite(gl.yuv_color_loss(x, y)))


if __name__ == "__main__":
    unittest.main()
