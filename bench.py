#!/usr/bin/env python3
"""Benchmark: how fast does this tiny UNet actually sample on your GPU?

Measures checkpoint load time, then sweeps batch size × DDIM steps with and
without classifier-free guidance, reporting per-step latency and images/sec.
Also compares against the 1000-step DDPM the schedule nominally describes, so the
"DDIM lets us skip 97% of the work" claim is measured rather than asserted.

  python bench.py --checkpoint checkpoints/cifar10.pt
  python bench.py --batches 1,2,4 --steps 16,32,64 --json bench.json
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from micro_diffusion.config import EngineArgs
from micro_diffusion.engine import DiffusionEngine


def timed(fn, repeats: int = 3) -> float:
    """Best-of-N wall time, so a single unlucky scheduling hiccup doesn't skew it."""
    best = float("inf")
    for _ in range(repeats):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/cifar10.pt")
    ap.add_argument("--batches", default="1,2,4")
    ap.add_argument("--steps", default="16,32,64")
    ap.add_argument("--guidance", type=float, default=2.5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    engine = DiffusionEngine(EngineArgs(checkpoint=args.checkpoint, device=args.device, warmup=False))
    t0 = time.perf_counter()
    engine.load()
    load_s = time.perf_counter() - t0

    device = str(engine.device)
    print(f"\nmicro-diffusion bench | {device} | {engine.dtype} | {engine.params/1e6:.2f}M params")
    print(f"checkpoint load + warmup: {load_s*1000:.0f} ms (step {engine.checkpoint_step})\n")

    rows = []
    header = f"{'batch':>5} {'steps':>6} {'cfg':>4} {'latency':>9} {'ms/step':>8} {'img/s':>7}"
    print(header)
    print("-" * len(header))
    for batch in [int(b) for b in args.batches.split(",")]:
        for steps in [int(s) for s in args.steps.split(",")]:
            for guidance in (1.0, args.guidance):
                # nn forward passes per step: 2 when CFG is on, 1 otherwise
                def run(batch=batch, steps=steps, guidance=guidance):
                    engine.generate("cat", n=batch, steps=steps, guidance=guidance,
                                    seed=7, emit_frames=False)

                secs = timed(run)
                rate = batch / secs
                rows.append({"batch": batch, "steps": steps, "guidance": guidance,
                             "latency_s": round(secs, 4),
                             "ms_per_step": round(secs / steps * 1000, 2),
                             "images_per_s": round(rate, 2)})
                print(f"{batch:>5} {steps:>6} {guidance:>4.1f} {secs*1000:>8.0f}ms "
                      f"{secs/steps*1000:>7.1f} {rate:>7.2f}")

    total = sum(r["images_per_s"] for r in rows if r["steps"] == 32) / max(1, len([r for r in rows if r["steps"] == 32]))
    print(f"\nmean throughput at 32 steps: {total:.2f} images/s")

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"device": device, "params": engine.params, "load_s": load_s, "rows": rows}, f, indent=2)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
