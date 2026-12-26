"""Tiny LiteRT-friendly style generator, LoRA adapters, and PatchGAN."""

from __future__ import annotations

import copy
import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSepConv(nn.Module):
    """Depthwise 3x3 + pointwise 1x1 conv (~8x fewer MACs than dense 3x3)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch, in_ch, 3, stride=stride, padding=1,
            groups=in_ch, padding_mode="reflect", bias=False,
        )
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class ResBlock(nn.Module):
    """Residual block using depthwise-separable convs and InstanceNorm2d."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv1 = DepthwiseSepConv(ch, ch)
        self.norm1 = nn.InstanceNorm2d(ch, affine=True)
        self.conv2 = DepthwiseSepConv(ch, ch)
        self.norm2 = nn.InstanceNorm2d(ch, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.norm1(self.conv1(x)), inplace=True)
        return x + self.norm2(self.conv2(h))


class UpsampleBlock(nn.Module):
    """Bilinear 2x upsample + depthwise-separable conv (no checkerboards)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = DepthwiseSepConv(in_ch, out_ch)
        self.norm = nn.InstanceNorm2d(out_ch, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(
            x, scale_factor=2.0, mode="bilinear", align_corners=False
        )
        return F.relu(self.norm(self.conv(up)), inplace=True)


class TinyStyleGenerator(nn.Module):
    """Feed-forward style generator (~0.6-1.2 MB FP16) for LiteRT export."""

    def __init__(self, base_ch: int = 32, n_blocks: int = 5) -> None:
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, 7, padding=3, padding_mode="reflect"),
            nn.InstanceNorm2d(c1, affine=True), nn.ReLU(inplace=True),
        )
        self.down1 = nn.Sequential(
            DepthwiseSepConv(c1, c2, stride=2),
            nn.InstanceNorm2d(c2, affine=True), nn.ReLU(inplace=True),
        )
        self.down2 = nn.Sequential(
            DepthwiseSepConv(c2, c3, stride=2),
            nn.InstanceNorm2d(c3, affine=True), nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[ResBlock(c3) for _ in range(n_blocks)])
        self.up1 = UpsampleBlock(c3, c2)
        self.up2 = UpsampleBlock(c2, c1)
        self.head = nn.Conv2d(c1, 3, 7, padding=3, padding_mode="reflect")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.down2(self.down1(self.stem(x)))
        h = self.up2(self.up1(self.blocks(h)))
        return torch.tanh(self.head(h))


class LoRAConv2d(nn.Module):
    """Low-rank adapter wrapping a frozen 1x1 nn.Conv2d layer."""

    def __init__(self, base: nn.Conv2d, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / float(rank)
        self.lora_a = nn.Conv2d(base.in_channels, rank, 1, bias=False)
        self.lora_b = nn.Conv2d(rank, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * self.lora_b(self.lora_a(x))

    def to_merged_conv(self) -> nn.Conv2d:
        """Fold W' = W + (alpha/r) * (B @ A) into a plain nn.Conv2d."""
        merged = copy.deepcopy(self.base)
        b_mat = self.lora_b.weight.squeeze(-1).squeeze(-1)
        a_mat = self.lora_a.weight.squeeze(-1).squeeze(-1)
        delta = (b_mat @ a_mat).unsqueeze(-1).unsqueeze(-1) * self.scale
        with torch.no_grad():
            merged.weight.add_(delta)
        for p in merged.parameters():
            p.requires_grad = True
        return merged


def _replace_pointwise_with_lora(
    module: nn.Module, rank: int, alpha: float
) -> int:
    """Recursively wrap all 1x1 Conv2d children with LoRAConv2d."""
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d) and child.kernel_size == (1, 1):
            setattr(module, name, LoRAConv2d(child, rank=rank, alpha=alpha))
            count += 1
        elif not isinstance(child, LoRAConv2d):
            count += _replace_pointwise_with_lora(child, rank, alpha)
    return count


def attach_lora(
    base_model: nn.Module, rank: int = 8, alpha: float = 16.0
) -> Tuple[nn.Module, int]:
    """Clone base_model, freeze base weights, and attach LoRA on 1x1 convs."""
    adapted = copy.deepcopy(base_model)
    for p in adapted.parameters():
        p.requires_grad = False
    n_wrapped = _replace_pointwise_with_lora(adapted, rank=rank, alpha=alpha)
    return adapted, n_wrapped


def extract_lora_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Return only trainable LoRA parameter tensors for compact saving."""
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if "lora_a" in k or "lora_b" in k
    }


def _merge_children_inplace(module: nn.Module) -> int:
    """Replace LoRAConv2d children with merged plain nn.Conv2d layers."""
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, LoRAConv2d):
            setattr(module, name, child.to_merged_conv())
            count += 1
        else:
            count += _merge_children_inplace(child)
    return count


def merge_lora_weights(adapted: nn.Module) -> nn.Module:
    """Return a clean plain-Conv2d clone with all LoRA adapters folded in."""
    merged = copy.deepcopy(adapted)
    _merge_children_inplace(merged)
    return merged


class PatchDiscriminator(nn.Module):
    """Lightweight 4-layer PatchGAN discriminator (training-only)."""

    def __init__(self, base_ch: int = 48) -> None:
        super().__init__()
        c = base_ch
        self.net = nn.Sequential(
            nn.Conv2d(3, c, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c, c * 2, 4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(c * 2), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 2, c * 4, 4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(c * 4), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 4, 1, 4, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
