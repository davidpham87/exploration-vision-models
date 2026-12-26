#!/usr/bin/env python3
"""Build a standalone HTML report comparing v2 Tracks 1, 2, and 3 outputs."""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

CSS = """
body{font-family:system-ui,-apple-system,sans-serif;background:#0f1115;color:#eef1f5;margin:0;padding:24px;line-height:1.45}
main{max-width:1280px;margin:0 auto}
h1,h2,h3{margin:0 0 10px}
.sub{color:#9aa4b2;margin-bottom:24px}
.card{background:#171a21;border:1px solid #272c38;border-radius:12px;padding:18px;margin-bottom:20px}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid #272c38}
th{color:#9aa4b2;font-weight:600}
img{max-width:100%;height:auto;border-radius:8px;border:1px solid #272c38;display:block;margin-top:8px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}
.badge{display:inline-block;padding:2px 8px;border-radius:99px;background:#24304a;color:#8ab4ff;font-size:12px}
.note{color:#9aa4b2;font-size:13px;margin-top:6px}
"""


def _data_uri(path: Path) -> str:
    """Encode a local WebP/PNG file as a base64 data URI."""
    mime = "image/webp" if path.suffix.lower() == ".webp" else "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _metrics_rows(rep: Dict[str, Any], v1_diff: float) -> str:
    """Render HTML table rows comparing v1 baseline and Tracks 1-3."""
    rows = [("v1 baseline (LoRA 1x1)", "5400s", f"{v1_diff:.2f}", "-", "-")]
    specs = (("track1", "Track 1: White-Box GAN v2 (ComicsPAP)"),
             ("track2", "Track 2: Paired Teacher->Student Distill"),
             ("track3", "Track 3: FiLM Multi-Style (1 model)"))
    for key, label in specs:
        info = rep.get(key, {})
        m = info.get("metrics", {})
        rows.append((label, f"{info.get('elapsed_sec', '-')}s",
                     str(m.get("inter_style_diff_255", "-")),
                     str(m.get("mean_edge_ratio", "-")),
                     str(m.get("mean_tv", "-"))))
    return "\n".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in rows)


def _export_rows(rep: Dict[str, Any]) -> str:
    """Render HTML table rows for exported LiteRT models."""
    exp = rep.get("export", {})
    out: List[str] = []
    for name, info in sorted(exp.items()):
        if not isinstance(info, dict):
            continue
        sz = info.get("bytes")
        kib = f"{sz / 1024:.1f} KiB" if isinstance(sz, int) else "-"
        st = html.escape(str(info.get("status", "-")))
        err = html.escape(str(info.get("error", ""))[:90])
        out.append(f"<tr><td>{html.escape(name)}</td><td>{st}</td><td>{kib}</td><td>{err}</td></tr>")
    return "\n".join(out)


def _img_card(title: str, note: str, path: Path) -> str:
    """Render a section card with an embedded image if present."""
    if not path.exists():
        return f"<section class='card'><h2>{html.escape(title)}</h2><p class='note'>Missing: {html.escape(path.name)}</p></section>"
    return (
        f"<section class='card'><h2>{html.escape(title)}</h2>"
        f"<p class='note'>{html.escape(note)}</p>"
        f"<img src='{_data_uri(path)}' alt='{html.escape(title)}'/></section>"
    )


def _montage_card(out_dir: Path) -> str:
    """Render 4 VGG-clustered ComicsPAP montages in a responsive grid."""
    items = []
    for idx in range(4):
        p = out_dir / "track1_comics" / f"comic_{idx:02d}_montage.webp"
        if p.exists():
            items.append(f"<div><span class='badge'>comic_{idx:02d}</span><img src='{_data_uri(p)}'/></div>")
    if not items:
        return ""
    return (
        "<section class='card'><h2>Shared Foundation — Track 1 VGG Style Clusters</h2>"
        "<p class='note'>Descreened ComicsPAP clustered by grayscale VGG texture/contrast instead of HSV hue.</p>"
        f"<div class='grid'>{''.join(items)}</div></section>"
    )


IMAGE_SECTIONS: Tuple[Tuple[str, str, str], ...] = (
    ("Shared Foundation — LCM+ControlNet Teacher Targets",
     "Cols: Original, anime_cel, golden_comic, ligne_claire, noir_ink.",
     "teacher_pairs/teacher_samples.webp"),
    ("Track 1 — White-Box GAN v2 (Descreened ComicsPAP)",
     "Cols: Original, comic_00..03 (8 held-out unflipped photos).",
     "track1_comics/track1_comparison.webp"),
    ("Track 2 — Paired Teacher->Student Distillation",
     "Cols: Original, anime_cel, golden_comic, ligne_claire, noir_ink.",
     "track2_distill/track2_comparison.webp"),
    ("Track 3 — FiLM Multi-Style (Single LiteRT Model)",
     "One generator conditioned on one-hot w in Delta^4 across 4 styles.",
     "track3_merge/track3_film_styles.webp"),
    ("Track 3 Morph — FiLM Continuous Blend (0% -> 100%)",
     "Smooth interpolation between anime_cel and golden_comic.",
     "track3_merge/interp_film_0_1.webp"),
    ("Track 3 Morph — Linear Task-Vector Merge (0% -> 100%)",
     "Zero-cost linear interpolation of Track 2 deltas.",
     "track3_merge/interp_linear_0_1.webp"),
    ("Track 3 Morph — TIES Sign-Consensus Merge (0% -> 100%)",
     "Zero-cost TIES merge (top-35% trim, sign election) of Track 2 deltas.",
     "track3_merge/interp_ties_0_1.webp"),
)


def build_html(out_dir: Path, v1_diff: float = 6.5) -> str:
    """Assemble the complete standalone HTML comparison report."""
    rep_p = out_dir / "v2_report.json"
    rep = json.loads(rep_p.read_text()) if rep_p.exists() else {}
    cards = [_metrics_section(rep, v1_diff), _montage_card(out_dir)]
    cards.extend(_img_card(t, n, out_dir / rel) for t, n, rel in IMAGE_SECTIONS)
    cards.append(_export_section(rep))
    title = "Comic Style Transfer v2 — 3 Parallel Tracks"
    sub = "Shared foundation + White-Box GAN v2, Paired Distillation, and FiLM / Linear / TIES Style Merging."
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>"
        f"<style>{CSS}</style></head><body><main><h1>{title}</h1>"
        f"<p class='sub'>{sub}</p>{''.join(cards)}</main></body></html>"
    )


def _metrics_section(rep: Dict[str, Any], v1_diff: float) -> str:
    return (
        "<section class='card'><h2>Quantitative Comparison (8 Held-Out Photos)</h2>"
        "<table><thead><tr><th>Track</th><th>Time</th><th>Inter-Style Diff (/255)</th>"
        "<th>Edge Ratio</th><th>Mean TV</th></tr></thead>"
        f"<tbody>{_metrics_rows(rep, v1_diff)}</tbody></table>"
        "<p class='note'>Higher inter-style diff = less cluster collapse (v1 was ~6.5/255). "
        "Lower TV = smoother flat comic fills without halftone grit.</p></section>"
    )


def _export_section(rep: Dict[str, Any]) -> str:
    return (
        "<section class='card'><h2>Exported LiteRT Models (512x512)</h2>"
        "<table><thead><tr><th>Artifact</th><th>Status</th><th>Size</th><th>Notes</th></tr></thead>"
        f"<tbody>{_export_rows(rep)}</tbody></table></section>"
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--v2-dir", type=Path, required=True)
    p.add_argument("--out-html", type=Path, required=True)
    p.add_argument("--v1-diff", type=float, default=6.5)
    args = p.parse_args()
    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(build_html(args.v2_dir, args.v1_diff), encoding="utf-8")
    print(f"Wrote {args.out_html} ({args.out_html.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
