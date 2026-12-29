"""Configuration dataclasses shared by training, sampling and serving."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class ModelConfig:
    """Shape of the UNet. Stored inside the checkpoint so serving always matches."""

    image_size: int = 32
    in_channels: int = 3
    base_channels: int = 96
    channel_mults: tuple[int, ...] = (1, 2, 2)
    num_res_blocks: int = 2
    attention_resolutions: tuple[int, ...] = (16, 8)
    num_classes: int = 10
    dropout: float = 0.1


@dataclass
class DiffusionConfig:
    """Noise schedule used for training *and* sampling."""

    timesteps: int = 1000
    schedule: str = "cosine"  # "cosine" | "linear"


@dataclass
class TrainConfig:
    data_root: str = "data"
    base_channels: int = 64
    num_res_blocks: int = 2
    batch_size: int = 128
    lr: float = 2e-4
    epochs: int = 40
    num_workers: int = 8
    label_dropout: float = 0.1
    ema_decay: float = 0.999
    grad_clip: float = 1.0
    amp: bool = True
    seed: int = 0
    device: str = "cuda"
    out: str = "checkpoints/cifar10.pt"
    log_every: int = 50
    sample_every: int = 2000
    save_every: int = 2000
    sample_dir: str = "samples"
    resume: str | None = None


@dataclass
class EngineArgs:
    """Runtime knobs for ``python -m micro_diffusion serve``."""

    checkpoint: str = "checkpoints/cifar10.pt"
    device: str = "cuda"
    dtype: str = "auto"  # auto -> fp16 on CUDA (Pascal has no bf16), fp32 on CPU
    default_steps: int = 32
    default_guidance: float = 2.5
    max_batch: int = 4
    scale: int = 8  # upscale factor for display (32px -> 256px)
    upscale: str = "nearest"  # "nearest" (~10 KB/image) or "bilinear" (smooth, ~130 KB)
    seed: int | None = None
    served_model_name: str = "micro-diffusion-cifar10"
    host: str = "127.0.0.1"
    port: int = 8000
    warmup: bool = True
    reload: bool = True  # hot-reload the checkpoint when training overwrites it
    queue_timeout: float = 45.0  # seconds to wait for the single GPU slot before 503

    @property
    def as_dict(self) -> dict:
        return asdict(self)


def model_config_from_dict(d: dict) -> ModelConfig:
    d = dict(d)
    for key in ("channel_mults", "attention_resolutions"):
        if key in d:
            d[key] = tuple(d[key])
    known = {f for f in ModelConfig.__dataclass_fields__}
    return ModelConfig(**{k: v for k, v in d.items() if k in known})
