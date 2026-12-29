"""CLI: ``python -m micro_diffusion {train,serve,sample}``."""
from __future__ import annotations

import argparse
import time
from dataclasses import fields

from .config import EngineArgs, TrainConfig


def _train_args(p: argparse.ArgumentParser) -> None:
    d = TrainConfig()
    p.add_argument("--data-root", type=str, default=d.data_root)
    p.add_argument("--base-channels", type=int, default=d.base_channels)
    p.add_argument("--num-res-blocks", type=int, default=d.num_res_blocks)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--num-workers", type=int, default=d.num_workers)
    p.add_argument("--label-dropout", type=float, default=d.label_dropout)
    p.add_argument("--ema-decay", type=float, default=d.ema_decay)
    p.add_argument("--grad-clip", type=float, default=d.grad_clip)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--device", type=str, default=d.device)
    p.add_argument("--out", type=str, default=d.out)
    p.add_argument("--log-every", type=int, default=d.log_every)
    p.add_argument("--sample-every", type=int, default=d.sample_every)
    p.add_argument("--save-every", type=int, default=d.save_every)
    p.add_argument("--sample-dir", type=str, default=d.sample_dir)
    p.add_argument("--resume", type=str, default=None)


def _engine_args(p: argparse.ArgumentParser) -> None:
    d = EngineArgs()
    p.add_argument("--checkpoint", type=str, default=d.checkpoint)
    p.add_argument("--device", type=str, default=d.device)
    p.add_argument("--dtype", type=str, default=d.dtype, choices=["auto", "float16", "float32"])
    p.add_argument("--default-steps", type=int, default=d.default_steps)
    p.add_argument("--default-guidance", type=float, default=d.default_guidance)
    p.add_argument("--max-batch", type=int, default=d.max_batch)
    p.add_argument("--scale", type=int, default=d.scale)
    p.add_argument("--upscale", type=str, default=d.upscale, choices=["bilinear", "nearest"])
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--served-model-name", type=str, default=d.served_model_name)
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--no-reload", action="store_true")
    p.add_argument("--queue-timeout", type=float, default=d.queue_timeout)


def main() -> None:
    parser = argparse.ArgumentParser(description="micro-diffusion: a minimal text-to-image diffusion model")
    sub = parser.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("train", help="train the UNet on CIFAR-10")
    _train_args(tr)

    sv = sub.add_parser("serve", help="run the web UI + API server")
    _engine_args(sv)
    sv.add_argument("--host", type=str, default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)

    sm = sub.add_parser("sample", help="generate images offline into PNG files")
    _engine_args(sm)
    sm.add_argument("--prompt", type=str, default="cat")
    sm.add_argument("--n", type=int, default=4)
    sm.add_argument("--steps", type=int, default=None)
    sm.add_argument("--guidance", type=float, default=None)
    sm.add_argument("--out", type=str, default="samples/out.png")

    args = parser.parse_args()
    if args.command == "train":
        from .train import train

        cfg = TrainConfig(**{k.replace("-", "_"): v for k, v in vars(args).items()
                             if k.replace("-", "_") in {f.name for f in fields(TrainConfig)}})
        cfg.amp = not args.no_amp
        train(cfg)
        return

    eargs = EngineArgs(**{k.replace("-", "_"): v for k, v in vars(args).items()
                          if k.replace("-", "_") in {f.name for f in fields(EngineArgs)}})
    eargs.warmup = not args.no_warmup
    eargs.reload = not args.no_reload
    eargs.host = getattr(args, "host", eargs.host)
    eargs.port = getattr(args, "port", eargs.port)

    if args.command == "serve":
        from .api_server import run_server

        run_server(eargs)
    elif args.command == "sample":
        from pathlib import Path

        from .engine import DiffusionEngine
        from .png import encode_png, grid, resize

        eng = DiffusionEngine(eargs)
        eng.load()
        t0 = time.time()
        res = eng.generate(args.prompt, n=args.n, steps=args.steps, guidance=args.guidance,
                           seed=args.seed, emit_frames=False)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tiles = [resize(im.native, eargs.scale, eargs.upscale) for im in res.images]
        out.write_bytes(encode_png(tiles[0] if len(tiles) == 1 else grid(tiles, pad=0)))
        print(f"{res.prompt!r} -> {res.class_name} ({res.match}) | {args.n} img in {time.time()-t0:.2f}s -> {out}")


if __name__ == "__main__":
    main()
