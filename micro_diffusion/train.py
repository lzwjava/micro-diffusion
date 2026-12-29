"""Training loop: DDPM ε-prediction on CIFAR-10, with EMA weights for sampling.

One step is: sample a batch, sample timesteps, add noise, predict it, MSE, step.
The noise schedule is *cosine* and the sampler is DDIM, so a 40-epoch run on a
single GTX 1080 already produces recognizable classes.
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch

from .config import DiffusionConfig, ModelConfig, TrainConfig
from .data import CLASSES, Cifar10
from .diffusion import GaussianDiffusion
from .png import encode_png, grid, to_uint8, upscale
from .unet import UNet, count_params


class EMA:
    """Exponential moving average of the weights — the thing we actually sample from."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(d).add_(v.detach().float(), alpha=1 - d)
            else:
                s.copy_(v)

    def copy_to(self, model: torch.nn.Module) -> None:
        model.load_state_dict({k: v for k, v in self.shadow.items()}, strict=True)


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    ema: EMA,
    mcfg: ModelConfig,
    dcfg: DiffusionConfig,
    step: int,
    optim: torch.optim.Optimizer | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": ema.shadow,
            "raw_model": model.state_dict(),
            "model_cfg": {k: list(v) if isinstance(v, tuple) else v for k, v in vars(mcfg).items()},
            "diffusion_cfg": vars(dcfg).copy(),
            "classes": CLASSES,
            "step": step,
        },
        path,
    )


def _preview(ema_model: UNet, diffusion: GaussianDiffusion, device, path: Path, step: int) -> None:
    n = len(CLASSES)
    y = torch.arange(n, device=device)
    imgs = diffusion.sample(ema_model, y, steps=24, guidance=2.5, seed=1234)
    tiles = [upscale(to_uint8(im), 4) for im in imgs.float().cpu().numpy().transpose(0, 2, 3, 1)]
    sheet = grid(tiles[:8]) if n > 8 else grid(tiles)
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / f"step_{step:07d}.png").write_bytes(encode_png(sheet))


def train(cfg: TrainConfig) -> Path:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")
    mcfg = ModelConfig(base_channels=cfg.base_channels, num_res_blocks=cfg.num_res_blocks)
    dcfg = DiffusionConfig()

    ds = Cifar10(cfg.data_root, train=True)
    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=True,
        pin_memory=device.type == "cuda",
        persistent_workers=cfg.num_workers > 0,
    )

    model = UNet(mcfg).to(device)
    ema = EMA(model, cfg.ema_decay)
    diffusion = GaussianDiffusion(dcfg, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.99), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
    # no LR schedule: short runs are dominated by the early transient anyway, and a
    # constant LR keeps the loss curve readable in the logs

    start_step = 0
    if cfg.resume and Path(cfg.resume).exists():
        ckpt = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["raw_model"])
        ema.shadow = {k: v.float() for k, v in ckpt["model"].items()}
        start_step = int(ckpt.get("step", 0))
        print(f"resumed from {cfg.resume} @ step {start_step}")

    params = count_params(model)
    steps_per_epoch = len(dl)
    total_steps = cfg.epochs * steps_per_epoch
    print(
        f"micro-diffusion | {params/1e6:.2f}M params | {len(ds)} images | "
        f"{steps_per_epoch} steps/epoch × {cfg.epochs} epochs = {total_steps} steps | "
        f"batch {cfg.batch_size} | device {device}"
    )

    step = start_step
    t0 = time.time()
    running, running_n = 0.0, 0
    for epoch in range(cfg.epochs):
        model.train()
        for x, y in dl:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cfg.amp and device.type == "cuda"):
                loss = diffusion.p_losses(model, x, y, label_dropout=cfg.label_dropout)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            ema.update(model)

            step += 1
            running += float(loss.detach())
            running_n += 1

            if step % cfg.log_every == 0:
                dt = time.time() - t0
                rate = running_n / max(dt, 1e-9)
                eta = (total_steps - step) / max(rate, 1e-9) / 60
                print(
                    f"epoch {epoch+1}/{cfg.epochs} step {step}/{total_steps} "
                    f"loss {running/running_n:.4f} | {rate:.2f} steps/s | eta {eta:.1f} min",
                    flush=True,
                )
                t0, running, running_n = time.time(), 0.0, 0

            if cfg.sample_every and step % cfg.sample_every == 0:
                ema_model = copy.deepcopy(model)
                ema.copy_to(ema_model)
                ema_model.eval()
                _preview(ema_model, diffusion, device, Path(cfg.sample_dir), step)
                del ema_model
                torch.cuda.empty_cache()

            # periodic checkpoints let the server keep serving the newest EMA
            # weights while the run is still going
            if cfg.save_every and step % cfg.save_every == 0:
                save_checkpoint(cfg.out, model, ema, mcfg, dcfg, step)
                print(f"checkpoint @ step {step} -> {cfg.out}", flush=True)

    out = save_checkpoint(cfg.out, model, ema, mcfg, dcfg, step)
    print(f"saved {out}")
    _preview_final = copy.deepcopy(model)
    ema.copy_to(_preview_final)
    _preview(_preview_final, diffusion, device, Path(cfg.sample_dir), step)
    return Path(cfg.out)


if __name__ == "__main__":  # pragma: no cover
    train(TrainConfig())
