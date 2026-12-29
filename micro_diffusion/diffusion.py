"""The diffusion process: forward noising, training loss, DDIM sampling with CFG.

Everything is ε-prediction in pixel space (no VAE): the model is trained to
predict the noise that was added to a clean image, at a uniformly sampled
timestep. Sampling inverts that process with DDIM, which lets us skip steps
(32 instead of 1000) at essentially no quality cost.
"""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn

from .config import DiffusionConfig


def make_betas(timesteps: int, schedule: str = "cosine") -> torch.Tensor:
    """Variance schedule β_t for t = 1..T (indexed from 0)."""
    if schedule == "linear":
        return torch.linspace(1e-4, 0.02, timesteps)
    if schedule != "cosine":
        raise ValueError(f"unknown schedule {schedule!r}")
    # Nichol & Dhariwal (2021) cosine schedule: slow at the start, no early collapse.
    s = 0.008
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    ac = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi / 2) ** 2
    ac = ac / ac[0]
    betas = 1 - (ac[1:] / ac[:-1])
    return betas.clamp(1e-4, 0.999)


class GaussianDiffusion:
    """Holds the schedule buffers; ``p_losses`` trains, ``sample`` inverts."""

    def __init__(self, cfg: DiffusionConfig = DiffusionConfig(), device: torch.device | str = "cpu"):
        self.cfg = cfg
        self.timesteps = cfg.timesteps
        betas = make_betas(cfg.timesteps, cfg.schedule).to(torch.float64)
        alphas = 1.0 - betas
        ac = torch.cumprod(alphas, dim=0)

        def buf(v):
            return v.to(torch.float32).to(device)

        self.betas = buf(betas)
        self.alphas_cumprod = buf(ac)
        self.sqrt_ac = buf(ac.sqrt())
        self.sqrt_1m_ac = buf((1 - ac).sqrt())
        self.device = torch.device(device)

    # ------------------------------------------------------------------ training
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """x_t = √ᾱ_t·x0 + √(1-ᾱ_t)·ε"""
        return self.sqrt_ac[t][:, None, None, None] * x0 + self.sqrt_1m_ac[t][:, None, None, None] * noise

    def p_losses(
        self,
        model: nn.Module,
        x0: torch.Tensor,
        y: torch.Tensor,
        label_dropout: float = 0.1,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        b = x0.shape[0]
        noise = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=generator)
        t = torch.randint(0, self.timesteps, (b,), device=x0.device)
        x_t = self.q_sample(x0, t, noise)
        # classifier-free guidance needs to see the null label sometimes
        if label_dropout > 0:
            drop = torch.rand(b, device=x0.device) < label_dropout
            y = y.masked_fill(drop, model.null_class)
        eps = model(x_t, t, y)
        return F.mse_loss(eps.float(), noise.float())

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        y: torch.Tensor,
        steps: int = 32,
        guidance: float = 2.5,
        seed: int | None = None,
        generator: torch.Generator | None = None,
        on_step: Callable[[int, int, torch.Tensor], None] | None = None,
    ) -> torch.Tensor:
        """DDIM sample for class labels ``y``.

        Returns images in [-1, 1] with shape [B, 3, H, W]. ``on_step(i, total, x0_hat)``
        is called with the current *estimate of the clean image* (used for the
        live "watch it denoise" stream in the UI).
        """
        device = y.device
        b = y.shape[0]
        if generator is None and seed is not None:
            generator = torch.Generator(device=device).manual_seed(int(seed) & 0x7FFFFFFF)

        steps = max(1, min(int(steps), self.timesteps))
        # evenly spaced descending timesteps, e.g. 999, 967, ... 0
        t_seq = torch.linspace(0, self.timesteps - 1, steps, device=device).round().long().flip(0)

        cfg_enabled = guidance != 1.0
        mcfg = model.cfg
        shape = (b, mcfg.in_channels, mcfg.image_size, mcfg.image_size)
        x = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)

        for i, t_cur in enumerate(t_seq.tolist()):
            if cfg_enabled:
                x_in = torch.cat([x, x], dim=0)
                y_in = torch.cat([y.new_full((b,), model.null_class), y], dim=0)
                tt = torch.full((2 * b,), t_cur, device=device, dtype=torch.long)
                eps_u, eps_c = model(x_in, tt, y_in).chunk(2)
                eps = eps_u + guidance * (eps_c - eps_u)
            else:
                tt = torch.full((b,), t_cur, device=device, dtype=torch.long)
                eps = model(x, tt, y)

            ac_t = self.alphas_cumprod[t_cur]
            x0 = (x - self.sqrt_1m_ac[t_cur] * eps) / self.sqrt_ac[t_cur]
            x0 = x0.clamp(-1.0, 1.0)

            if i == len(t_seq) - 1:
                x = x0
            else:
                t_prev = t_seq[i + 1]
                x = self.sqrt_ac[t_prev] * x0 + self.sqrt_1m_ac[t_prev] * eps
            if on_step is not None:
                on_step(i, len(t_seq), x0)
        return x
