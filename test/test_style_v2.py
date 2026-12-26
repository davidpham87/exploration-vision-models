"""Unit, AST-limit, and Torch PBT tests for the 3-track v2 modules."""

from __future__ import annotations

import ast
import importlib.util
import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

HAS_TORCH = importlib.util.find_spec("torch") is not None


class V2StaticLimitsTests(unittest.TestCase):
    """Verify AST readability limits on all v2 shared and track modules."""

    MODULES = (
        "style_backbone_v2.py",
        "losses_v2.py",
        "teacher_pairs_v2.py",
        "eval_v2_tracks.py",
        "run_v2_tracks.py",
        "run_v4_film.py",
        "run_v5_film.py",
    )

    def test_file_and_function_limits(self) -> None:
        for name in self.MODULES:
            src = (SCRIPTS_DIR / name).read_text()
            self.assertLessEqual(len(src.splitlines()), 500, f"{name} > 500L")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    n = node.end_lineno - node.lineno + 1
                    self.assertLessEqual(n, 20, f"{name}:{node.name} is {n}L")

    def test_teacher_styles_distinct(self) -> None:
        import teacher_pairs_v2 as tp

        names = [s["name"] for s in tp.STYLE_SPECS]
        prompts = [s["prompt"] for s in tp.STYLE_SPECS]
        self.assertEqual(len(names), 4)
        self.assertEqual(len(set(names)), 4)
        self.assertEqual(len(set(prompts)), 4)


@unittest.skipUnless(HAS_TORCH, "torch not installed in local sandbox")
class V2TorchTests(unittest.TestCase):
    """Verify FiLM blending, residual skip, TIES/linear merges, and finiteness."""

    def test_film_endpoints_and_blend(self) -> None:
        import torch
        import style_backbone_v2 as sb

        m = sb.StyleGenV2(base_ch=16, n_blocks=2, n_styles=4).eval()
        x = torch.randn(2, 3, 64, 64)
        w0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2)
        w1 = torch.tensor([[0.5, 0.5, 0.0, 0.0]] * 2)
        with torch.no_grad():
            y0, y1 = m(x, w0), m(x, w1)
        self.assertEqual(y0.shape, x.shape)
        self.assertTrue(torch.isfinite(y0).all())
        self.assertTrue(torch.isfinite(y1).all())

    def test_residual_skip_identity(self) -> None:
        import torch
        import style_backbone_v2 as sb

        m = sb.StyleGenV2(base_ch=16, n_blocks=2, n_styles=4, residual=True).eval()
        x = torch.rand(2, 3, 64, 64) * 2.0 - 1.0
        w = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2)
        with torch.no_grad():
            y = m(x, w)
        self.assertTrue(torch.allclose(y, x, atol=1e-5))

    def test_linear_and_ties_merge_identity(self) -> None:
        import torch
        import style_backbone_v2 as sb

        base = {"w": torch.zeros(8, 8)}
        d1 = {"w": torch.ones(8, 8) * 2.0}
        d2 = {"w": torch.ones(8, 8) * -1.0}
        lin = sb.linear_merge_state(base, [d1, d2], [1.0, 0.0])
        self.assertTrue(torch.allclose(lin["w"], d1["w"]))
        ties = sb.ties_merge_state(base, [d1, d2], [0.8, 0.2], density=1.0)
        self.assertTrue(torch.isfinite(ties["w"]).all())


if __name__ == "__main__":
    unittest.main()
