"""micro-diffusion: a minimal, from-scratch text-to-image diffusion model.

Public surface is intentionally tiny — the interesting code lives in
``unet.py`` (the ε-predictor), ``diffusion.py`` (the process) and
``engine.py`` (serving).
"""
from .config import DiffusionConfig, EngineArgs, ModelConfig, TrainConfig
from .diffusion import GaussianDiffusion, make_betas
from .unet import UNet, count_params

__all__ = [
    "DiffusionConfig",
    "EngineArgs",
    "ModelConfig",
    "TrainConfig",
    "GaussianDiffusion",
    "make_betas",
    "UNet",
    "count_params",
]
__version__ = "0.1.0"
