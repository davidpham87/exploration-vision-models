"""Shared White-Box / AnimeGANv3 losses, XDoG ink, and distillation losses."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _gaussian_kernel1d(sigma: float, device: torch.device) -> torch.Tensor:
    """Build normalized 1D Gaussian kernel tensor."""
    radius = max(1, int(round(2.5 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    return k / k.sum()


def gaussian_blur(x: torch.Tensor, sigma: float = 1.2) -> torch.Tensor:
    """Separable 2D Gaussian blur for XDoG and surface smoothing."""
    k1 = _gaussian_kernel1d(sigma, x.device).to(x.dtype)
    pad = k1.numel() // 2
    ch = x.shape[1]
    kx = k1.view(1, 1, 1, -1).expand(ch, 1, 1, -1)
    ky = k1.view(1, 1, -1, 1).expand(ch, 1, -1, 1)
    h = F.conv2d(x, kx, padding=(0, pad), groups=ch)
    return F.conv2d(h, ky, padding=(pad, 0), groups=ch)


def rgb_to_gray(x_m11: torch.Tensor) -> torch.Tensor:
    """Convert [-1, 1] RGB tensor to 1-channel [-1, 1] luminance."""
    r, g, b = x_m11[:, 0:1], x_m11[:, 1:2], x_m11[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def xdog_edges(
    x_m11: torch.Tensor, sigma: float = 0.9, k: float = 1.6,
    p: float = 14.0, eps: float = -0.02, phi: float = 8.0,
) -> torch.Tensor:
    """Differentiable XDoG ink-contour map in [0, 1] (0=ink, 1=paper)."""
    gray = (rgb_to_gray(x_m11) + 1.0) * 0.5
    g1 = gaussian_blur(gray, sigma=sigma)
    g2 = gaussian_blur(gray, sigma=sigma * k)
    dog = (1.0 + p) * g1 - p * g2
    return torch.where(
        dog >= eps, torch.ones_like(dog), 1.0 + torch.tanh(phi * (dog - eps))
    ).clamp(0.0, 1.0)


def guided_surface_smooth(x: torch.Tensor, radius: int = 3, eps: float = 0.04):
    """Fast box-guided self-filter separating flat comic fills from edges."""
    k = 2 * radius + 1
    mean = F.avg_pool2d(x, k, stride=1, padding=radius, count_include_pad=False)
    mean_sq = F.avg_pool2d(
        x * x, k, stride=1, padding=radius, count_include_pad=False
    )
    var = (mean_sq - mean * mean).clamp_min(0.0)
    a = var / (var + eps)
    b = (1.0 - a) * mean
    return a * x + b


def quantize_flat_fills(x_m11: torch.Tensor, levels: float = 7.0) -> torch.Tensor:
    """Soft-quantize smoothed colors into flat cel-shaded regions (STE)."""
    s = guided_surface_smooth(x_m11, radius=3, eps=0.05)
    q = torch.round((s + 1.0) * 0.5 * levels) / levels * 2.0 - 1.0
    return (s + (q - s).detach()).clamp(-1.0, 1.0)


def gram_matrix(feat: torch.Tensor) -> torch.Tensor:
    """Channel-normalized Gram matrix."""
    b, c, h, w = feat.shape
    flat = feat.view(b, c, h * w)
    return torch.bmm(flat, flat.transpose(1, 2)) / float(c * h * w)


def tv_loss(x: torch.Tensor) -> torch.Tensor:
    """Anisotropic total variation loss."""
    dy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()
    dx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
    return dy + dx


def color_stats_loss(fake: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
    """Match batch color mean/std to the TARGET style (never lock content!)."""
    f_mean, f_std = fake.mean(dim=(2, 3)), fake.std(dim=(2, 3))
    s_mean, s_std = style.mean(dim=(2, 3)), style.std(dim=(2, 3))
    return F.l1_loss(f_mean, s_mean) + F.l1_loss(f_std, s_std)


def _sobel_mag(x_m11: torch.Tensor) -> torch.Tensor:
    """Gradient magnitude of luminance in [0, inf)."""
    g = (rgb_to_gray(x_m11) + 1.0) * 0.5
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=x_m11.device, dtype=x_m11.dtype,
    ).view(1, 1, 3, 3)
    gx = F.conv2d(g, kx, padding=1)
    gy = F.conv2d(g, kx.transpose(2, 3), padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


def edge_blur_negatives(imgs: torch.Tensor) -> torch.Tensor:
    """Edge-blurred comic negatives for crisp ink outlines."""
    mask = (_sobel_mag(imgs) > 0.22).to(imgs.dtype)
    mask = F.max_pool2d(mask, kernel_size=5, stride=1, padding=2)
    blur = F.avg_pool2d(imgs, kernel_size=5, stride=1, padding=2)
    return mask * blur + (1.0 - mask) * imgs


def lsgan_d_loss(
    d_real: torch.Tensor, d_fake: torch.Tensor, d_edge: torch.Tensor | None
) -> torch.Tensor:
    """Least-squares discriminator loss with optional edge-blurred negatives."""
    real_l = ((d_real - 1.0) ** 2).mean()
    if d_edge is None:
        return 0.5 * (real_l + (d_fake ** 2).mean())
    return 0.5 * real_l + 0.25 * (d_fake ** 2).mean() + 0.25 * (d_edge ** 2).mean()


def lsgan_g_loss(d_fake: torch.Tensor) -> torch.Tensor:
    """Least-squares generator adversarial loss."""
    return 0.5 * ((d_fake - 1.0) ** 2).mean()


class VGGFeatures(nn.Module):
    """Shared frozen VGG-16 extractor for losses AND style clustering."""

    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16
        feats = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        self.s1 = nn.Sequential(*list(feats[:4])).eval()
        self.s2 = nn.Sequential(*list(feats[4:9])).eval()
        self.s3 = nn.Sequential(*list(feats[9:16])).eval()
        self.s4 = nn.Sequential(*list(feats[16:23])).eval()
        for p in self.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x_m11: torch.Tensor) -> List[torch.Tensor]:
        x = ((x_m11 + 1.0) * 0.5 - self.mean) / self.std
        f1 = self.s1(x)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        f4 = self.s4(f3)
        return [f1, f2, f3, f4]

    def style_descriptor(self, x_m11: torch.Tensor) -> torch.Tensor:
        """L2-normalized grayscale texture + contrast embedding for clustering."""
        with torch.no_grad():
            gray = rgb_to_gray(x_m11).repeat(1, 3, 1, 1)
            f = self.forward(gray)
            vecs = [t.mean(dim=(2, 3)) for t in f[1:4]]
            stds = [t.std(dim=(2, 3)) for t in f[1:4]]
            raw = torch.cat(vecs + stds, dim=1)
            return F.normalize(raw, dim=1)


def _whitebox_targets(
    vgg: VGGFeatures, content: torch.Tensor, style: torch.Tensor
) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Compute detached reference features, flat-fill target, and XDoG edges."""
    gray_s = rgb_to_gray(style).repeat(1, 3, 1, 1)
    with torch.no_grad():
        fc, fs_g = vgg(content), vgg(gray_s)
        flat = quantize_flat_fills(guided_surface_smooth(content, 3, 0.06))
        ink = xdog_edges(content)
    return fc, fs_g, flat, ink


def whitebox_g_losses(
    vgg: VGGFeatures, fake: torch.Tensor,
    content: torch.Tensor, style: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Compute White-Box / AnimeGANv3 style losses (no content chroma lock)."""
    fc, fs_g, flat_tgt, ink_tgt = _whitebox_targets(vgg, content, style)
    ff = vgg(fake)
    fg = vgg(rgb_to_gray(fake).repeat(1, 3, 1, 1))
    g_style = sum(F.l1_loss(gram_matrix(a), gram_matrix(b)) for a, b in zip(fg[1:], fs_g[1:]))
    surf = F.l1_loss(guided_surface_smooth(fake, 3, 0.04), guided_surface_smooth(flat_tgt, 3, 0.04))
    return {
        "content": F.l1_loss(ff[2], fc[2]), "style": g_style,
        "surface": surf, "ink": F.l1_loss(xdog_edges(fake), ink_tgt),
        "palette": color_stats_loss(fake, style), "tv": tv_loss(fake),
    }


def distill_g_losses(
    vgg: VGGFeatures, fake: torch.Tensor, target: torch.Tensor
) -> Dict[str, torch.Tensor]:
    """Compute paired Teacher->Student distillation losses (L1 + VGG + ink)."""
    ff = vgg(fake)
    with torch.no_grad():
        ft = vgg(target)
        ink_t = xdog_edges(target)
    lpips_l = sum(F.l1_loss(a, b) for a, b in zip(ff, ft)) * 0.25
    return {
        "l1": F.l1_loss(fake, target),
        "percep": lpips_l,
        "ink": F.l1_loss(xdog_edges(fake), ink_t),
        "tv": tv_loss(fake),
    }
