"""Dependency-free PNG encoding (and nearest-neighbour upscaling).

32×32 CIFAR images look like mush in a browser, so every generated tile is
upscaled with ``np.repeat`` (crisp pixels, no blur) before it is encoded.
Writing the PNG ourselves keeps Pillow out of the dependency list.
"""
from __future__ import annotations

import struct
import zlib

import numpy as np


def _chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def encode_png(rgb: np.ndarray, level: int = 6) -> bytes:
    """Encode ``rgb`` (uint8, [H, W, 3]) as a PNG byte string."""
    if rgb.dtype != np.uint8:
        raise TypeError("expected uint8 array")
    h, w = rgb.shape[:2]
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, axis=-1)
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))  # filter 0 per scanline
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(raw, level))
        + _chunk(b"IEND", b"")
    )


def to_uint8(images: np.ndarray) -> np.ndarray:
    """[-1,1] float images [N,H,W,3] or [H,W,3] -> uint8."""
    return np.clip((images + 1.0) * 127.5 + 0.5, 0, 255).astype(np.uint8)


def upscale(rgb: np.ndarray, factor: int) -> np.ndarray:
    """Nearest-neighbour (crisp pixels) upscale."""
    if factor <= 1:
        return rgb
    return np.repeat(np.repeat(rgb, factor, axis=0), factor, axis=1)


def resize(rgb: np.ndarray, factor: int, mode: str = "nearest") -> np.ndarray:
    """Upscale ``[H,W,3]`` uint8 by ``factor`` — 'nearest' (pixels) or 'bilinear' (soft)."""
    if factor <= 1 or mode == "nearest":
        return upscale(rgb, factor)
    import torch
    from torch.nn import functional as F

    t = torch.from_numpy(rgb).permute(2, 0, 1).float()[None] / 255.0
    t = F.interpolate(t, scale_factor=factor, mode=mode, align_corners=False)
    return (t[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255.0 + 0.5).astype(np.uint8)


def grid(tiles: list[np.ndarray], pad: int = 2, pad_value: int = 18, cols: int | None = None) -> np.ndarray:
    """Lay tiles out in a square-ish grid (or ``cols`` wide) with a small separator."""
    n = len(tiles)
    if n == 1:
        return tiles[0]
    cols = cols or int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    th, tw = tiles[0].shape[:2]
    out = np.full((rows * th + (rows + 1) * pad, cols * tw + (cols + 1) * pad, 3), pad_value, np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        y = pad + r * (th + pad)
        x = pad + c * (tw + pad)
        out[y : y + th, x : x + tw] = tile
    return out
