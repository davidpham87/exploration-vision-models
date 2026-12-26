"""Perceptual, color, TV, edge-blur negative, and LSGAN losses."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def gram_matrix(feat: torch.Tensor) -> torch.Tensor:
    """Compute channel-normalized Gram matrix for style loss."""
    b, c, h, w = feat.shape
    flat = feat.view(b, c, h * w)
    return torch.bmm(flat, flat.transpose(1, 2)) / float(c * h * w)


def tv_loss(img: torch.Tensor) -> torch.Tensor:
    """Anisotropic total variation loss for smooth non-noisy fills."""
    dy = (img[:, :, 1:, :] - img[:, :, :-1, :]).abs().mean()
    dx = (img[:, :, :, 1:] - img[:, :, :, :-1]).abs().mean()
    return dy + dx


def _rgb_to_yuv(img_m11: torch.Tensor) -> torch.Tensor:
    """Convert [-1, 1] RGB tensor to [0, 1]-scaled YUV."""
    rgb = (img_m11 + 1.0) * 0.5
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.14713 * r - 0.28886 * g + 0.436 * b
    v = 0.615 * r - 0.51499 * g - 0.10001 * b
    return torch.cat([y, u, v], dim=1)


def yuv_color_loss(fake: torch.Tensor, content: torch.Tensor) -> torch.Tensor:
    """Constrain luminance + chroma drift so skies and skin stay natural."""
    f_yuv = _rgb_to_yuv(fake)
    c_yuv = _rgb_to_yuv(content)
    y_l1 = F.l1_loss(f_yuv[:, 0:1], c_yuv[:, 0:1])
    uv_l1 = F.smooth_l1_loss(f_yuv[:, 1:], c_yuv[:, 1:])
    return y_l1 + 2.0 * uv_l1


def _sobel_edge_mask(imgs: torch.Tensor, thresh: float = 0.25) -> torch.Tensor:
    """Compute a dilated binary mask of strong ink edges in [-1, 1] images."""
    gray = ((imgs + 1.0) * 0.5).mean(dim=1, keepdim=True)
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=imgs.device, dtype=imgs.dtype,
    ).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
    mask = (mag > thresh).to(imgs.dtype)
    return F.max_pool2d(mask, kernel_size=5, stride=1, padding=2)


def edge_blur_batch(imgs: torch.Tensor) -> torch.Tensor:
    """CartoonGAN edge-blurred comic negatives to reward crisp ink lines."""
    mask = _sobel_edge_mask(imgs)
    blurred = F.avg_pool2d(imgs, kernel_size=5, stride=1, padding=2)
    return mask * blurred + (1.0 - mask) * imgs


def lsgan_d_loss(
    d_real: torch.Tensor, d_fake: torch.Tensor, d_edge: torch.Tensor
) -> torch.Tensor:
    """Least-squares discriminator loss with edge-blurred comic negatives."""
    real_l = ((d_real - 1.0) ** 2).mean()
    fake_l = (d_fake ** 2).mean()
    edge_l = (d_edge ** 2).mean()
    return 0.5 * real_l + 0.25 * fake_l + 0.25 * edge_l


def lsgan_g_loss(d_fake: torch.Tensor) -> torch.Tensor:
    """Least-squares generator adversarial loss."""
    return 0.5 * ((d_fake - 1.0) ** 2).mean()


class VGGPerceptualLoss(nn.Module):
    """Frozen VGG-16 perceptual content and multi-scale Gram style loss."""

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
        mean_t = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std_t = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        self.register_buffer("mean", mean_t)
        self.register_buffer("std", std_t)

    def _extract(self, x_m11: torch.Tensor) -> List[torch.Tensor]:
        x = ((x_m11 + 1.0) * 0.5 - self.mean) / self.std
        f1 = self.s1(x)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        f4 = self.s4(f3)
        return [f1, f2, f3, f4]

    def forward(
        self, fake: torch.Tensor, content: torch.Tensor, style: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ff = self._extract(fake)
        with torch.no_grad():
            fc = self._extract(content)
            fs = self._extract(style)
        c_loss = F.l1_loss(ff[2], fc[2])
        s_loss = sum(F.l1_loss(gram_matrix(a), gram_matrix(b))
                     for a, b in zip(ff, fs))
        return c_loss, s_loss
