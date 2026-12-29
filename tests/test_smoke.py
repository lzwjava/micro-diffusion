"""CPU smoke tests — no GPU, no checkpoint, no dataset download.

    python -m pytest tests/ -q      (or: python tests/test_smoke.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python tests/test_smoke.py`

from micro_diffusion.config import DiffusionConfig, ModelConfig, model_config_from_dict
from micro_diffusion.diffusion import GaussianDiffusion, make_betas
from micro_diffusion.png import encode_png, grid, to_uint8, upscale
from micro_diffusion.text import resolve
from micro_diffusion.unet import UNet, count_params


def test_schedule_is_monotonic() -> None:
    for schedule in ("cosine", "linear"):
        betas = make_betas(1000, schedule)
        assert betas.shape == (1000,)
        ac = torch.cumprod(1 - betas, dim=0)
        assert torch.all(ac[1:] < ac[:-1])  # signal only decays
        assert 0 < ac[-1] < 0.01  # ... to (almost) nothing


def test_unet_shapes_and_null_class() -> None:
    cfg = ModelConfig(base_channels=32, num_res_blocks=1)
    model = UNet(cfg)
    x = torch.randn(3, 3, 32, 32)
    t = torch.randint(0, 1000, (3,))
    y = torch.tensor([0, 5, model.null_class])
    out = model(x, t, y)
    assert out.shape == x.shape
    assert count_params(model) > 0


def test_loss_and_sampling_improve_the_estimate() -> None:
    torch.manual_seed(0)
    model = UNet(ModelConfig(base_channels=32, num_res_blocks=1))
    diffusion = GaussianDiffusion(DiffusionConfig())
    x0, y = torch.randn(2, 3, 32, 32), torch.tensor([1, 2])
    loss = diffusion.p_losses(model, x0, y, label_dropout=0.0)
    # untrained ε-predictor ≈ "predict zero" ≈ MSE of unit noise
    assert 0.8 < float(loss) < 1.3

    frames = []
    out = diffusion.sample(model, y, steps=4, guidance=1.0, seed=1,
                           on_step=lambda i, total, x0_hat: frames.append(tuple(x0_hat.shape)))
    assert out.shape == x0.shape
    assert out.abs().max() <= 1.0
    assert len(frames) == 4  # one clean-image estimate per DDIM step


def test_png_roundtrip_header() -> None:
    rgb = np.zeros((32, 32, 3), np.uint8)
    rgb[:, :16] = 255
    png = encode_png(upscale(rgb, 4))
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert b"IHDR" in png and b"IEND" in png
    sheet = grid([rgb, rgb, rgb], cols=3)
    assert sheet.shape[0] == 32 + 2 * 2  # pad on both sides


def test_prompt_resolution() -> None:
    assert resolve("a cute cat")[:3] == (3, "cat", "class")
    assert resolve("kitten")[1] == "cat"
    assert resolve("kittn")[2] == "fuzzy"  # typo still lands on cat
    assert resolve("ship on the sea")[1] == "ship"
    assert resolve("blorp")[2] == "default"


def test_model_config_roundtrip() -> None:
    d = dict(model_config_from_dict({"channel_mults": [1, 2, 2], "base_channels": 48}).__dict__)
    assert d["channel_mults"] == (1, 2, 2)
    assert d["base_channels"] == 48


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
