"""Serving engine: checkpoint -> images, one GPU at a time.

The API server is async but PyTorch work is not, so every generation runs in a
worker thread behind a single lock. One request owns the GPU at a time — the
honest design for an 8 GB card — and the lock is what makes the live frame
callbacks safe to push into an ``asyncio`` queue.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .config import DiffusionConfig, EngineArgs, ModelConfig, model_config_from_dict
from .data import CLASSES
from .diffusion import GaussianDiffusion
from .png import encode_png, grid, resize, to_uint8
from .text import resolve
from .unet import UNet, count_params


@dataclass
class GeneratedImage:
    image_id: str
    png: bytes  # upscaled RGB PNG
    native: np.ndarray  # uint8 [32,32,3]
    seed: int
    steps: int
    guidance: float
    class_id: int
    class_name: str


class EngineBusy(RuntimeError):
    """Queued behind another generation for longer than ``queue_timeout``."""


class ClientGone(RuntimeError):
    """The streaming client disconnected; stop burning GPU on its request."""


@dataclass
class GenerationResult:
    prompt: str
    class_id: int
    class_name: str
    match: str
    images: list[GeneratedImage]
    seconds: float
    steps: int
    guidance: float
    frames: int = 0
    seed: int = 0
    upscale: str = "nearest"


class DiffusionEngine:
    def __init__(self, args: EngineArgs):
        self.args = args
        self.device = torch.device(
            args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        self.lock = threading.Lock()
        self.model: UNet | None = None
        self.diffusion: GaussianDiffusion | None = None
        self.model_cfg = ModelConfig()
        self.diffusion_cfg = DiffusionConfig()
        self.checkpoint_step = 0
        self.ampere = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
        self.dtype = self._pick_dtype()
        self.params = 0
        self.runs = 0
        self.images_generated = 0
        self._ckpt_sig: tuple[int, int] | None = None

    def _pick_dtype(self) -> torch.dtype:
        if self.args.dtype == "float32" or self.device.type != "cuda":
            return torch.float32
        return torch.float16  # Pascal (sm_61) has fast fp16 and no bf16

    # ------------------------------------------------------------------ loading
    def load(self) -> None:
        ckpt_path = Path(self.args.checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"checkpoint not found: {ckpt_path} — train one first: python -m micro_diffusion train"
            )
        st = ckpt_path.stat()
        self._ckpt_sig = (st.st_mtime_ns, st.st_size)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.model_cfg = model_config_from_dict(ckpt.get("model_cfg", {}))
        self.diffusion_cfg = DiffusionConfig(**ckpt.get("diffusion_cfg", {}))
        self.checkpoint_step = int(ckpt.get("step", 0))

        self.model = UNet(self.model_cfg)
        self.model.load_state_dict(ckpt["model"], strict=True)
        self.model.to(self.device).eval()
        self.params = count_params(self.model)
        self.diffusion = GaussianDiffusion(self.diffusion_cfg, device=self.device)

        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        print(
            f"loaded {ckpt_path} @ step {self.checkpoint_step} | "
            f"{self.params/1e6:.2f}M params | {self.device} {self.dtype} | "
            f"{len(CLASSES)} classes"
        )
        if self.args.warmup:
            t0 = time.time()
            self.generate("warmup", n=1, steps=4, guidance=1.0, seed=0)
            print(f"warmup done in {time.time() - t0:.2f}s")

    def _maybe_reload(self) -> None:
        """Pick up a checkpoint that training rewrote underneath us (cheap stat)."""
        if not self.args.reload or self.model is None:
            return
        path = Path(self.args.checkpoint)
        try:
            st = path.stat()
        except FileNotFoundError:
            return
        sig = (st.st_mtime_ns, st.st_size)
        if sig == self._ckpt_sig:
            return
        self._ckpt_sig = sig
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            model = UNet(model_config_from_dict(ckpt.get("model_cfg", {})))
            model.load_state_dict(ckpt["model"], strict=True)
        except Exception as exc:  # partially-written file, shape change, …
            print(f"checkpoint reload skipped: {type(exc).__name__}: {exc}")
            return
        self.model = model.to(self.device).eval()
        self.model_cfg = model.cfg
        self.checkpoint_step = int(ckpt.get("step", 0))
        self.params = count_params(self.model)
        dcfg = DiffusionConfig(**ckpt.get("diffusion_cfg", {}))
        if dcfg != self.diffusion_cfg:
            self.diffusion_cfg = dcfg
            self.diffusion = GaussianDiffusion(dcfg, device=self.device)
        print(f"hot-reloaded checkpoint @ step {self.checkpoint_step}", flush=True)

    @property
    def ready(self) -> bool:
        return self.model is not None

    def describe(self) -> dict:
        return {
            "model": self.args.served_model_name,
            "checkpoint": str(self.args.checkpoint),
            "step": self.checkpoint_step,
            "params": self.params,
            "device": str(self.device),
            "dtype": str(self.dtype).replace("torch.", ""),
            "image_size": self.model_cfg.image_size,
            "classes": CLASSES,
            "runs": self.runs,
            "images_generated": self.images_generated,
        }

    # ----------------------------------------------------------------- serving
    def generate(
        self,
        prompt: str,
        n: int = 1,
        steps: int | None = None,
        guidance: float | None = None,
        seed: int | None = None,
        on_frame: Callable[[int, int, bytes], None] | None = None,
        emit_frames: bool = True,
        should_stop: Callable[[], bool] | None = None,
        upscale: str | None = None,
    ) -> GenerationResult:
        assert self.model is not None and self.diffusion is not None, "call load() first"
        n = max(1, min(int(n), self.args.max_batch))
        steps = int(steps or self.args.default_steps)
        steps = max(2, min(steps, self.diffusion_cfg.timesteps))
        guidance = float(self.args.default_guidance if guidance is None else guidance)
        seed = int(seed) if seed is not None else int(np.random.default_rng().integers(0, 1 << 31))

        class_id, class_name, match = resolve(prompt)
        y = torch.full((n,), class_id, device=self.device, dtype=torch.long)
        frame_every = max(1, steps // 8) if emit_frames else 0
        frame_scale = max(1, min(4, self.args.scale))  # frames are previews: keep them tiny
        render_mode = upscale or self.args.upscale
        frame_count = 0
        start = time.time()

        def _on_step(i: int, total: int, x0_hat: torch.Tensor) -> None:
            nonlocal frame_count
            if should_stop is not None and should_stop():
                raise ClientGone("client disconnected")
            if not on_frame or not frame_every or (i + 1) % frame_every != 0 and i + 1 != total:
                return
            tiles = [
                resize(to_uint8(im), frame_scale, "nearest")
                for im in x0_hat.float().cpu().numpy().transpose(0, 2, 3, 1)
            ]
            on_frame(i + 1, total, encode_png(grid(tiles), level=3))
            frame_count += 1

        # one request owns the GPU at a time; a wedged request can never hang the
        # queue forever, the waiter gives up instead
        if not self.lock.acquire(timeout=self.args.queue_timeout):
            raise EngineBusy(f"GPU busy: waited {self.args.queue_timeout:.0f}s behind another generation")
        try:
            with torch.no_grad(), torch.autocast(
                "cuda", dtype=self.dtype, enabled=self.device.type == "cuda"
            ):
                self._maybe_reload()
                out = self.diffusion.sample(
                    self.model, y, steps=steps, guidance=guidance, seed=seed, on_step=_on_step
                )
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                native = to_uint8(out.float().cpu().numpy().transpose(0, 2, 3, 1))
        finally:
            self.lock.release()

        images = []
        for im in native:
            image_id = uuid.uuid4().hex
            images.append(
                GeneratedImage(
                    image_id=image_id,
                    png=encode_png(resize(im, self.args.scale, render_mode)),
                    native=im,
                    seed=seed,
                    steps=steps,
                    guidance=guidance,
                    class_id=class_id,
                    class_name=class_name,
                )
            )
        self.runs += 1
        self.images_generated += n
        result = GenerationResult(
            prompt=prompt,
            class_id=class_id,
            class_name=class_name,
            match=match,
            images=images,
            seconds=time.time() - start,
            steps=steps,
            guidance=guidance,
            frames=frame_count,
            seed=seed,
            upscale=render_mode,
        )
        print(
            f"generated {n}x {class_name} ({match}) in {result.seconds:.2f}s "
            f"[{steps} steps, cfg {guidance:g}, seed {seed}]",
            flush=True,
        )
        return result
