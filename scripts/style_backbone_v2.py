"""Shared StyleGenV2 backbone (GroupNorm, U-Net skip, FiLM) and merges."""

from __future__ import annotations

import copy
from typing import Dict, Mapping, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


def _make_norm(ch: int) -> nn.GroupNorm:
    """GroupNorm(1, C) behaves like LayerNorm without InstanceNorm blotches."""
    return nn.GroupNorm(1, ch, affine=True)


class FiLM2d(nn.Module):
    """Linear style-weight-to-(gamma, beta) modulation for continuous merge."""

    def __init__(self, n_styles: int, ch: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(n_styles, ch))
        self.beta = nn.Parameter(torch.zeros(n_styles, ch))

    def forward(
        self, x: torch.Tensor, style_w: torch.Tensor | None
    ) -> torch.Tensor:
        if style_w is None:
            return x
        g = 1.0 + (style_w @ self.gamma).view(x.shape[0], -1, 1, 1)
        b = (style_w @ self.beta).view(x.shape[0], -1, 1, 1)
        return x * g + b


class DepthwiseSepConv(nn.Module):
    """Depthwise 3x3 + pointwise 1x1 conv with reflect padding."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch, in_ch, 3, stride=stride, padding=1,
            groups=in_ch, padding_mode="reflect", bias=False,
        )
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class ResBlockV2(nn.Module):
    """Residual block using GroupNorm(1, C) and optional FiLM modulation."""

    def __init__(self, ch: int, n_styles: int = 0) -> None:
        super().__init__()
        self.conv1 = DepthwiseSepConv(ch, ch)
        self.norm1 = _make_norm(ch)
        self.film1 = FiLM2d(n_styles, ch) if n_styles > 0 else None
        self.conv2 = DepthwiseSepConv(ch, ch)
        self.norm2 = _make_norm(ch)
        self.film2 = FiLM2d(n_styles, ch) if n_styles > 0 else None

    def forward(
        self, x: torch.Tensor, sw: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = self.norm1(self.conv1(x))
        if self.film1 is not None:
            h = self.film1(h, sw)
        h = self.norm2(self.conv2(F.silu(h, inplace=True)))
        if self.film2 is not None:
            h = self.film2(h, sw)
        return x + h


class UpBlockV2(nn.Module):
    """Bilinear 2x upsample + optional skip fusion + GroupNorm + FiLM."""

    def __init__(
        self, in_ch: int, skip_ch: int, out_ch: int, n_styles: int = 0
    ) -> None:
        super().__init__()
        self.conv = DepthwiseSepConv(in_ch + skip_ch, out_ch)
        self.norm = _make_norm(out_ch)
        self.film = FiLM2d(n_styles, out_ch) if n_styles > 0 else None

    def forward(
        self, x: torch.Tensor, skip: torch.Tensor | None,
        sw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        up = F.interpolate(
            x, scale_factor=2.0, mode="bilinear", align_corners=False
        )
        cat = torch.cat([up, skip], dim=1) if skip is not None else up
        h = self.norm(self.conv(cat))
        if self.film is not None:
            h = self.film(h, sw)
        return F.silu(h, inplace=True)


class StyleGenV2(nn.Module):
    """LiteRT-friendly generator with GroupNorm, stem skip, and FiLM option."""

    def __init__(
        self, base_ch: int = 48, n_blocks: int = 5,
        n_styles: int = 0, residual: bool = False,
    ) -> None:
        super().__init__()
        self.n_styles, self.residual = n_styles, residual
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4
        self.stem_conv = nn.Conv2d(3, c1, 7, padding=3, padding_mode="reflect")
        self.stem_norm, self.stem_film = _make_norm(c1), (FiLM2d(n_styles, c1) if n_styles > 0 else None)
        self.down1_conv, self.down1_norm = DepthwiseSepConv(c1, c2, stride=2), _make_norm(c2)
        self.down2_conv, self.down2_norm = DepthwiseSepConv(c2, c3, stride=2), _make_norm(c3)
        self.blocks = nn.ModuleList([ResBlockV2(c3, n_styles=n_styles) for _ in range(n_blocks)])
        self.up1 = UpBlockV2(c3, c2, c2, n_styles=n_styles)
        self.up2 = UpBlockV2(c2, c1, c1, n_styles=n_styles)
        self.head = nn.Conv2d(c1, 3, 7, padding=3, padding_mode="reflect")
        if residual:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def _encode(
        self, x: torch.Tensor, sw: torch.Tensor | None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = self.stem_norm(self.stem_conv(x))
        if self.stem_film is not None:
            s = self.stem_film(s, sw)
        s = F.silu(s, inplace=True)
        d1 = F.silu(self.down1_norm(self.down1_conv(s)), inplace=True)
        d2 = F.silu(self.down2_norm(self.down2_conv(d1)), inplace=True)
        return s, d1, d2

    def forward(
        self, x: torch.Tensor, style_w: torch.Tensor | None = None
    ) -> torch.Tensor:
        sw = style_w if (self.n_styles > 0 and style_w is not None) else None
        s, d1, h = self._encode(x, sw)
        for blk in self.blocks:
            h = blk(h, sw)
        h = self.up2(self.up1(h, d1, sw), s, sw)
        delta = torch.tanh(self.head(h))
        if self.residual:
            return (x + 1.5 * delta).clamp(-1.0, 1.0)
        return delta


class SpectralPatchD(nn.Module):
    """4-layer Spectral-Norm PatchGAN discriminator (training-only)."""

    def __init__(self, base_ch: int = 48) -> None:
        super().__init__()
        c = base_ch
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(3, c, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(c, c * 2, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(c * 2, c * 4, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(c * 4, 1, 4, stride=1, padding=1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def extract_task_delta(
    base_state: Mapping[str, torch.Tensor],
    tuned_state: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Return weight delta (tuned - base) for every shared floating tensor."""
    return {
        k: (tuned_state[k].float() - base_state[k].float()).cpu()
        for k in base_state
        if k in tuned_state and base_state[k].is_floating_point()
    }


def linear_merge_state(
    base_state: Mapping[str, torch.Tensor],
    deltas: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[float],
) -> Dict[str, torch.Tensor]:
    """Merge task vectors linearly: base + sum(w_i * delta_i)."""
    out = {k: v.detach().cpu().clone() for k, v in base_state.items()}
    for k, v in out.items():
        if not v.is_floating_point():
            continue
        acc = torch.zeros_like(v, dtype=torch.float32)
        for d, w in zip(deltas, weights):
            if k in d and abs(w) > 1e-9:
                acc.add_(d[k].float(), alpha=float(w))
        out[k] = (v.float() + acc).to(v.dtype)
    return out


def _trim_topk_tensor(t: torch.Tensor, density: float) -> torch.Tensor:
    """Keep top-`density` fraction by magnitude and zero the rest."""
    flat = t.abs().view(-1)
    n = flat.numel()
    k = max(1, int(round(n * min(1.0, max(0.01, density)))))
    if k >= n:
        return t
    thresh = torch.kthvalue(flat, n - k + 1).values
    return torch.where(t.abs() >= thresh, t, torch.zeros_like(t))


def _ties_combine_tensor(
    items: Sequence[torch.Tensor], weights: Sequence[float], density: float
) -> torch.Tensor:
    """TIES: trim top-k, elect dominant sign, weighted disjoint mean."""
    trimmed = [_trim_topk_tensor(t, density) for t in items]
    weighted_sum = sum(w * t for w, t in zip(weights, trimmed))
    elected = torch.sign(weighted_sum)
    agree = [
        (torch.sign(t) == elected) & (t != 0) for t in trimmed
    ]
    num = sum(w * t * m.float() for w, t, m in zip(weights, trimmed, agree))
    den = sum(abs(w) * m.float() for w, m in zip(weights, agree)).clamp_min(1.0)
    return num / den


def ties_merge_state(
    base_state: Mapping[str, torch.Tensor],
    deltas: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[float],
    density: float = 0.35,
) -> Dict[str, torch.Tensor]:
    """Merge multiple tuned task vectors using TIES sign-consensus merging."""
    out = {k: v.detach().cpu().clone() for k, v in base_state.items()}
    for k, v in out.items():
        if not v.is_floating_point():
            continue
        present = [(d[k].float(), float(w)) for d, w in zip(deltas, weights) if k in d]
        if not present:
            continue
        tensors, ws = zip(*present)
        merged_delta = _ties_combine_tensor(tensors, ws, density)
        out[k] = (v.float() + merged_delta).to(v.dtype)
    return out


def clone_state_cpu(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Return a detached CPU clone of a module's state dict."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def apply_merged_model(
    base_model: nn.Module, state: Mapping[str, torch.Tensor]
) -> nn.Module:
    """Return a fresh copy of base_model loaded with merged state dict."""
    m = copy.deepcopy(base_model).to("cpu").eval()
    m.load_state_dict(state)
    return m
