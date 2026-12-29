#!/usr/bin/env python
"""Generate the sample sheets in docs/ (used by the README).

    python scripts/make_samples.py --checkpoint checkpoints/cifar10.pt

Writes:
    docs/samples_grid.png     one row of generated samples per class (5 columns × 2 rows)
    docs/cifar10_reference.png  real CIFAR-10 images the model was trained on
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from micro_diffusion.config import EngineArgs
from micro_diffusion.data import CLASSES, reference_grid
from micro_diffusion.engine import DiffusionEngine
from micro_diffusion.png import encode_png, grid, resize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/cifar10.pt")
    ap.add_argument("--out", default="docs")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--guidance", type=float, default=2.5)
    ap.add_argument("--per-class", type=int, default=2)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    engine = DiffusionEngine(EngineArgs(checkpoint=args.checkpoint, warmup=False))
    engine.load()

    tiles = []
    for i, name in enumerate(CLASSES):
        res = engine.generate(name, n=args.per_class, steps=args.steps,
                              guidance=args.guidance, seed=1000 + i, emit_frames=False)
        tiles.extend(resize(im.native, 8, engine.args.upscale) for im in res.images)
        print(f"{name:11s} {res.seconds:.2f}s  {res.class_name}")
    cols = args.per_class * 5
    (out / "samples_grid.png").write_bytes(encode_png(grid(tiles, cols=cols, pad=3)))

    if Path(args.data_root).exists() or (Path(args.data_root) / "cifar10.npz").exists():
        ref = reference_grid(args.data_root, per_class=args.per_class)
        (out / "cifar10_reference.png").write_bytes(encode_png(resize(ref, 4, "nearest")))
        print(f"wrote {out/'cifar10_reference.png'}")
    print(f"wrote {out/'samples_grid.png'}")


if __name__ == "__main__":
    main()
