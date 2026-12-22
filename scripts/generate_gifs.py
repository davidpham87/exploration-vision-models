"""Generate three compact 3D animated GIFs for the LiteRT GAN blog post."""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

OUT_DIR = Path("site/assets/gifs")
BG = "#fcfbf8"
INK = "#1a1a1a"
TEAL = "#1f6f78"
RUST = "#b84a39"
SLATE = "#52606d"
GOLD = "#c48a2c"

STYLE_CMAP = LinearSegmentedColormap.from_list(
    "latex_warm", ["#2b4c6f", "#4c8b94", "#d9c29c", "#b84a39"]
)
MASK_CMAP = LinearSegmentedColormap.from_list(
    "latex_mask", ["#e8e4da", "#6a9997", "#1f6f78"]
)


def make_fig(title, subtitle, size=(5.6, 3.8), dpi=96):
    fig = plt.figure(figsize=size, dpi=dpi, facecolor=BG)
    fig.suptitle(title, fontsize=12, fontweight="bold",
                 family="DejaVu Serif", color=INK, y=0.96)
    fig.text(0.5, 0.895, subtitle, ha="center", fontsize=8.5,
             family="DejaVu Serif", color=SLATE)
    ax = fig.add_subplot(111, projection="3d", facecolor=BG)
    ax.set_position([0.04, 0.04, 0.92, 0.84])
    return fig, ax


def clean_ax(ax, xlim, ylim, zlim, elev=26, azim=-48):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor(BG)
        pane.set_edgecolor("#d6d2c7")
    ax.grid(False)


def fig_to_pil(fig):
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    img = Image.fromarray(buf[:, :, :3], mode="RGB")
    plt.close(fig)
    return img


def save_gif(frames, name, duration_ms=95, colors=72):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    quant = [
        f.quantize(colors=colors, method=Image.Quantize.MEDIANCUT,
                   dither=Image.Dither.FLOYDSTEINBERG)
        for f in frames
    ]
    out_path = OUT_DIR / name
    quant[0].save(
        out_path,
        save_all=True,
        append_images=quant[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    kb = out_path.stat().st_size / 1024.0
    print(f"Saved {out_path} ({len(frames)} frames, {kb:.1f} KB)")


def draw_slab(ax, x0, y0, z0, dx, dy, dz, color, alpha=0.88):
    ax.bar3d(x0, y0, z0, dx, dy, dz, color=color, alpha=alpha,
             edgecolor="#ffffff", linewidth=0.35, shade=True)


def render_lora_frame(i, total):
    t = i / total
    merge = 0.0 if t < 0.25 else (1.0 if t > 0.70 else (t - 0.25) / 0.45)
    smooth = merge * merge * (3.0 - 2.0 * merge)
    x = np.linspace(-1, 1, 12)
    X, Y = np.meshgrid(x, x)
    base = 0.45 * np.exp(-(X**2 + Y**2) / 0.9) + 0.12 * np.sin(2.5 * X)
    delta = 0.42 * np.outer(np.cos(1.4 * x), np.sin(1.8 * x))
    fig, ax = make_fig(
        "LoRA Low-Rank Merge in 3D",
        "W' = W + (a/r) B A   |   Merge before LiteRT export (0 ms extra)",
    )
    ax.plot_surface(X * 0.95 - 1.55, Y * 0.95, base, cmap="Blues",
                    alpha=0.58, linewidth=0.25, edgecolor="#5b7a99")
    delta_x = 0.05 * (1.0 - smooth) + (-1.55) * smooth
    delta_z = (0.35 * (1.0 - smooth)) + base * smooth
    ax.plot_surface(X * 0.95 + delta_x, Y * 0.95,
                    delta * 0.65 + delta_z, color=RUST,
                    alpha=0.38 + 0.44 * smooth, linewidth=0.2,
                    edgecolor="#7a2c20")
    if smooth < 0.85:
        for k in range(2):
            draw_slab(ax, 1.35 + 0.22 * k, -0.9, 0.0, 0.16, 1.8,
                      0.55 - 0.1 * k, TEAL, 0.85 * (1.0 - 0.6 * smooth))
            draw_slab(ax, 1.85, -0.9 + 0.3 * k, 0.0, 0.9, 0.2,
                      0.45, GOLD, 0.85 * (1.0 - 0.6 * smooth))
    ax.text(-1.55, -1.25, 1.05, "Frozen Base W\n(100% params)",
            ha="center", fontsize=7.5, color=INK, family="DejaVu Serif")
    lbl = "Merged into W'\n(0 extra runtime cost)" if smooth > 0.6 else "Tiny B x A\n(rank r = 2)"
    ax.text(1.75 if smooth < 0.6 else -1.55, 1.25, 0.95, lbl,
            ha="center", fontsize=7.5, color=RUST, family="DejaVu Serif")
    clean_ax(ax, (-2.6, 2.9), (-1.4, 1.4), (-0.4, 1.25),
             elev=26, azim=-52 + 18 * np.sin(2 * np.pi * t))
    return fig_to_pil(fig)


def quantize_arr(z, levels):
    if levels is None:
        return z
    lo, hi = z.min(), z.max()
    norm = (z - lo) / max(hi - lo, 1e-6)
    return np.round(norm * (levels - 1)) / (levels - 1) * (hi - lo) + lo


def quant_stage(i, total):
    stages = [
        (None, "FP32 (smooth continuous ramp)"),
        (256, "INT8 (256 levels: subtle flat-slope steps)"),
        (32, "5-bit (32 levels: visible banding)"),
        (8, "3-bit extreme (8 levels: contour map!)"),
    ]
    idx = min(int((i / total) * len(stages)), len(stages) - 1)
    return stages[idx]


def render_quant_frame(i, total):
    levels, label = quant_stage(i, total)
    grid = np.linspace(-1.6, 1.6, 36)
    X, Y = np.meshgrid(grid, grid)
    base = 0.85 * np.exp(-(X**2 + Y**2) / 1.7) + 0.14 * np.sin(2.0 * X)
    Z = quantize_arr(base, levels)
    fig, ax = make_fig(
        "Quantization Staircase on Color Ramps",
        label,
    )
    ax.plot_surface(X, Y, Z, cmap=STYLE_CMAP, edgecolor="#302b24",
                    linewidth=0.14, antialiased=True, rstride=1, cstride=1)
    ax.contourf(X, Y, Z, zdir="z", offset=-0.42, cmap=STYLE_CMAP,
                levels=14, alpha=0.85)
    clean_ax(ax, (-1.65, 1.65), (-1.65, 1.65), (-0.45, 1.05),
             elev=28, azim=-45 + 360 * (i / total))
    return fig_to_pil(fig)


def blend_factor(t):
    if t < 0.25:
        return 0.0
    if t < 0.55:
        s = (t - 0.25) / 0.30
        return s * s * (3.0 - 2.0 * s)
    if t < 0.80:
        return 1.0
    s = (t - 0.80) / 0.20
    return 1.0 - s * s * (3.0 - 2.0 * s)


def render_mask_frame(i, total):
    t = i / total
    b = blend_factor(t)
    g = np.linspace(-1.0, 1.0, 26)
    X, Y = np.meshgrid(g, g)
    R = np.sqrt(X**2 + Y**2)
    mask = np.clip(1.0 - 1.0 / (1.0 + np.exp(-7.5 * (R - 0.44))), 0.0, 1.0)
    orig = 0.25 + 0.45 * (R < 0.44).astype(float) + 0.08 * np.cos(10 * R)
    style = 0.5 + 0.35 * np.sin(5 * X + 2 * Y) * np.cos(4 * Y)
    merged = mask * orig + (1.0 - mask) * style
    gap = 1.05 * (1.0 - b)
    sub = ("Blended output: sharp subject + painterly bg"
           if b > 0.65 else "Output = mask * original + (1 - mask) * stylized")
    fig, ax = make_fig("Feathered Segmentation Mask Blend", sub)
    ax.plot_surface(X, Y, np.full_like(X, 0.0), facecolors=plt.cm.bone(orig),
                    shade=False, alpha=0.95 - 0.45 * b)
    ax.plot_surface(X, Y, gap + 0.35 * mask * (1.0 - b),
                    facecolors=MASK_CMAP(mask), shade=True,
                    alpha=0.72 * (1.0 - b) + 0.02)
    z_top = 2.0 * gap
    top_vals = style * (1.0 - b) + merged * b
    ax.plot_surface(X, Y, np.full_like(X, z_top),
                    facecolors=STYLE_CMAP(top_vals), shade=False,
                    alpha=0.95 if b > 0.5 else 0.80)
    if b < 0.45:
        ax.text(1.42, 0.0, 0.0, "Original", fontsize=7.5, color=INK, ha="left")
        ax.text(1.42, 0.0, gap + 0.16, "Mask (1->0)",
                fontsize=7.5, color=TEAL, ha="left")
        ax.text(1.42, 0.0, z_top, "GAN Style", fontsize=7.5, color=RUST, ha="left")
    clean_ax(ax, (-1.15, 1.85), (-1.15, 1.15), (-0.1, 2.35),
             elev=24, azim=-40 + 22 * np.sin(2 * np.pi * t))
    return fig_to_pil(fig)


def main():
    lora = [render_lora_frame(i, 32) for i in range(32)]
    save_gif(lora, "lora_low_rank_3d.gif", duration_ms=95, colors=72)
    quant = [render_quant_frame(i, 36) for i in range(36)]
    save_gif(quant, "quantization_3d.gif", duration_ms=110, colors=64)
    mask = [render_mask_frame(i, 32) for i in range(32)]
    save_gif(mask, "mask_blend_3d.gif", duration_ms=100, colors=72)


if __name__ == "__main__":
    main()
