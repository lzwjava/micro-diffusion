"""A small UNet: the ε-predictor of pixels — the whole "image model" of this repo.

Denoising UNet for 32×32 images, in the DDPM/ADM style:

    x ──conv──► [down: ResBlock ×2 (+Attn) → stride-2 conv] ×3
                                   │
                                   ▼
                          ResBlock + Attn (mid)
                                   │
        x ─► [up: concat-skip → ResBlock ×2 (+Attn) → nearest upsample] ×3
                                   │
                             GroupNorm → SiLU → conv → ε

Conditioning: the timestep and the class label are both embedded into one
``emb`` vector which every ResBlock adds to its hidden state (broadcast over
H, W). Class ``num_classes`` is the *null* label used for classifier-free
guidance, so no separate uncond model is needed.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal embedding of ``t`` (any float tensor) -> [*, dim]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t.float().reshape(-1, 1) * freqs.reshape(1, -1)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:  # odd dim: pad one zero column
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock(nn.Module):
    """GroupNorm → SiLU → conv, plus the conditioning vector, plus a residual."""

    def __init__(self, in_ch: int, out_ch: int, emb_ch: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb = nn.Linear(emb_ch, out_ch)
        self.norm2 = nn.GroupNorm(32, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    """Global self-attention over the H×W grid (multi-head SDPA), residual."""

    def __init__(self, ch: int, heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(32, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        self.heads = heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w).unbind(1)
        q, k, v = (z.transpose(-1, -2) for z in (q, k, v))  # [B, heads, HW, head_dim]
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class Block(nn.Module):
    """ResBlock + optional attention — one 'stage' of the UNet."""

    def __init__(self, in_ch: int, out_ch: int, emb_ch: int, dropout: float, attn: bool):
        super().__init__()
        self.res = ResBlock(in_ch, out_ch, emb_ch, dropout)
        self.attn = AttnBlock(out_ch) if attn else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        return self.attn(self.res(x, emb))


class Downsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, stride=2, padding=1)  # 32 -> 16 -> 8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        self.null_class = cfg.num_classes
        emb_ch = cfg.base_channels * 4

        self.time_embed = nn.Sequential(
            nn.Linear(cfg.base_channels, emb_ch),
            nn.SiLU(),
            nn.Linear(emb_ch, emb_ch),
        )
        self.class_embed = nn.Embedding(cfg.num_classes + 1, emb_ch)  # +1 = null class
        self.conv_in = nn.Conv2d(cfg.in_channels, cfg.base_channels, 3, padding=1)

        # ---- down path
        self.down = nn.ModuleList()
        chans = [cfg.base_channels]
        ch = cfg.base_channels
        for level, mult in enumerate(cfg.channel_mults):
            out_ch = cfg.base_channels * mult
            res = cfg.image_size // (2 ** level)
            for _ in range(cfg.num_res_blocks):
                self.down.append(Block(ch, out_ch, emb_ch, cfg.dropout, res in cfg.attention_resolutions))
                ch = out_ch
                chans.append(ch)
            if level != len(cfg.channel_mults) - 1:
                self.down.append(Downsample(ch))
                chans.append(ch)

        # ---- middle
        self.mid = nn.ModuleList([
            Block(ch, ch, emb_ch, cfg.dropout, attn=True),
            Block(ch, ch, emb_ch, cfg.dropout, attn=False),
        ])

        # ---- up path (mirror of down; skip channels come from ``chans``)
        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(cfg.channel_mults))):
            out_ch = cfg.base_channels * mult
            res = cfg.image_size // (2 ** level)
            for _ in range(cfg.num_res_blocks + 1):
                skip_ch = chans.pop()
                self.up.append(Block(ch + skip_ch, out_ch, emb_ch, cfg.dropout, res in cfg.attention_resolutions))
                ch = out_ch
            if level != 0:
                self.up.append(Upsample(ch))

        self.norm_out = nn.GroupNorm(32, ch)
        self.conv_out = nn.Conv2d(ch, cfg.in_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        emb = self.time_embed(timestep_embedding(t, self.cfg.base_channels)) + self.class_embed(y)

        h = self.conv_in(x)
        skips = [h]
        for blk in self.down:
            h = blk(h, emb) if isinstance(blk, Block) else blk(h)
            skips.append(h)
        for blk in self.mid:
            h = blk(h, emb)
        for blk in self.up:
            if isinstance(blk, Block):
                h = torch.cat([h, skips.pop()], dim=1)
                h = blk(h, emb)
            else:
                h = blk(h)
        return self.conv_out(F.silu(self.norm_out(h)))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    m = UNet()
    x, t, y = torch.randn(2, 3, 32, 32), torch.randint(0, 1000, (2,)), torch.randint(0, 10, (2,))
    print(f"params: {count_params(m) / 1e6:.2f}M", "out:", tuple(m(x, t, y).shape))
