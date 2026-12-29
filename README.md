# micro-diffusion

A minimal, from-scratch **text-to-image diffusion model** — small enough to read
in one sitting, but it really trains, really samples, and serves a web UI where
you type a word and watch noise turn into a picture.

It is the diffusion sibling of [micro-vllm](https://github.com/lzwjava/micro-vllm):
no `diffusers`, no CLIP, no Stable Diffusion checkpoint — just `torch`, ~1500
lines, a UNet and the math from the DDPM / DDIM papers.

```
type "a horse in the rain"
        │
        ▼
  word → class ("horse")          text.py      synonyms + fuzzy match
        │
        ▼
  32×32 noise ──DDIM 32 steps──► 32×32 image     diffusion.py
        │                             ▲
        └──── UNet ε-predictor ───────┘          unet.py
              (timestep + class, CFG)
```

![micro-diffusion web UI](docs/ui.jpg)

## What it implements

- **Forward process** — cosine (Nichol & Dhariwal) β schedule, `q(x_t | x_0)`.
  The *same* schedule is stored in the checkpoint and reused at sampling time.
- **ε-prediction UNet** — ResBlocks with GroupNorm + SiLU, a sinusoidal timestep
  embedding added to a class embedding, global self-attention at 16×16 and 8×8,
  skip connections. 6.8M parameters.
- **Classifier-free guidance** — labels are dropped to a *null* class 10% of the
  time during training; sampling extrapolates `ε_u + w·(ε_c − ε_u)`, two forward
  passes in one batch.
- **DDIM sampling** — 32 steps instead of 1000 (an ε-prediction model only needs
  a coarse trajectory), with the clean-image estimate emitted at every step so the
  browser can *stream the denoising*.
- **EMA weights** — sampling uses the exponential moving average, not the raw
  weights; checkpoints are saved every N steps mid-run.
- **Text encoder, honestly** — the model is class-conditional on CIFAR-10's ten
  words. A prompt is resolved by exact keyword → synonym → fuzzy match, and the
  API reports which rule fired.
- **No-dependency extras** — CIFAR-10 is parsed from the raw tarball with numpy,
  PNGs are encoded by hand (`zlib` + CRC chunks), so the only real dependency is
  torch. Display tiles are upscaled server-side (`--upscale bilinear|nearest`).
- **OpenAI-compatible API** — `POST /v1/images/generations`
  (`b64_json` / `url`), plus `/api/generate` and an SSE `/api/stream`.
- **Hot reload** — the server stats the checkpoint before every generation and
  swaps in newer EMA weights while training is still running.

## Layout

```
micro_diffusion/
  config.py       ModelConfig / DiffusionConfig / TrainConfig / EngineArgs
  data.py         CIFAR-10 download, npz cache, augmentation, class names
  text.py         word -> class: keywords, synonyms, fuzzy matching
  unet.py         the ε-predictor (ResBlock / AttnBlock / UNet)
  diffusion.py    noise schedule, q_sample, training loss, DDIM + CFG sampler
  train.py        training loop, EMA, periodic checkpoints + preview sheets
  png.py          hand-rolled PNG encoder, upscale, grid
  engine.py       checkpoint loading, single-GPU request lock, generations
  api_server.py   FastAPI: web UI, JSON, SSE, OpenAI-compatible images endpoint
  web/index.html  single-file UI (no build step, no deps)
  __main__.py     CLI: train / sample / serve
bench.py          throughput + latency sweep
tests/            CPU-only smoke tests (python tests/test_smoke.py)
deploy/           supervisor units + Cloudflare tunnel for a GPU box
```

## Samples

Ten classes, two samples each (guidance 2.5, 32 DDIM steps, 40 epochs on one GTX 1080):

![generated samples](docs/samples_grid.jpg)

For reference, the real CIFAR-10 images the model was trained on — same 32×32
budget, which is the honest scale for "a diffusion model in one sitting":

![cifar-10 reference](docs/cifar10_reference.jpg)

## Run

```bash
pip install -r requirements.txt      # torch, numpy, fastapi, uvicorn, pydantic

# 1. train (CIFAR-10 is downloaded automatically; ~85 min on a GTX 1080)
python -m micro_diffusion train --base-channels 64 --batch-size 64 --epochs 40 --no-amp

# 2. generate offline
python -m micro_diffusion sample --prompt "a cat" --n 4 --out samples/cat.png

# 3. serve the UI + API
python -m micro_diffusion serve --checkpoint checkpoints/cifar10.pt --port 8000
```

Open <http://localhost:8000/>, type a word, hit **Generate**:

```bash
curl -s localhost:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a horse in the rain","n":2,"steps":32,"guidance":2.5}' \
  | jq -r '.data[0].b64_json' | base64 -d > horse.png
```

The live denoising stream is SSE — each event is one DDIM step's current estimate
of the image, base64 PNG:

```bash
curl -N 'localhost:8000/api/stream?prompt=ship&steps=32&n=4'
```

The ten words the model knows: `airplane automobile bird cat deer dog frog horse
ship truck`. Everything else is mapped onto the nearest one (`kitten` → cat,
`kittn` → cat via fuzzy match, `blorp` → cat by default). The UI shows which rule
matched, because pretending this is CLIP would be a lie.

## Live demo

<https://diffusion.lzwjava.com/> — deployed on a single **GTX 1080 (8 GB,
sm_61)**, fp16, sharing the card with three other model servers. See
`deploy/README.md` for the supervisor + Cloudflare setup.

## Benchmark

`bench.py` sweeps batch size × DDIM steps, with and without classifier-free
guidance, and reports ms/step and images/second:

```bash
python bench.py --checkpoint checkpoints/cifar10.pt --batches 1,2,4 --steps 16,32,64
```

Measured on the reference box (GTX 1080 8 GB, fp16, 6.8M-param model, sharing the
card with three other model servers):

| batch | steps | CFG | latency | ms/step | images/s |
|------:|------:|----:|--------:|--------:|---------:|
| 1 | 16 | 1.0 | 298 ms | 18.6 | 3.36 |
| 1 | 32 | 2.5 | 597 ms | 18.7 | 1.67 |
| 1 | 64 | 2.5 | 1185 ms | 18.5 | 0.84 |
| 4 | 16 | 2.5 | 345 ms | 21.5 | 11.61 |
| 4 | 32 | 2.5 | 654 ms | 20.4 | 6.11 |
| 4 | 64 | 2.5 | 1276 ms | 19.9 | 3.13 |

A DDIM step costs ~19 ms either way, so batching is almost free: four 32-step
images take 1.3 s, i.e. 0.32 s per image. Classifier-free guidance doubles the
UNet passes but is only ~5% slower in practice, because batch-1 steps are
launch-bound rather than compute-bound.

The bottleneck for the *live* UI is the network, not the GPU: a bilinear 256×256
PNG is ~130 KB while the nearest-neighbour one is ~10 KB, and this box's edge
delivers ~50 KB/s to a distant client. Hence: denoising frames are tiny 128 px
previews, the SSE `done` event carries URLs instead of base64, and `--upscale`
defaults to `nearest` (the UI's "smooth upscale" checkbox opts into bilinear).

## Scope / simplifications vs. Stable Diffusion

- **Pixel space, 32×32** — no VAE, no latent diffusion, no 512px. Generating at
  32×32 keeps a full training run on one consumer card. The UI upscales ×8 for
  display: crisp nearest-neighbour pixels by default (`--upscale bilinear` for
  the smooth version, ~12× the download).
- **Ten classes, not free text** — the "text encoder" is a keyword table. A real
  SDK uses CLIP/T5 embeddings; here the conditioning is one embedding row per
  class, which is what makes the model trainable in an hour.
- **No v-prediction, Min-SNR weighting, or zero-terminal-SNR** — plain ε-MSE with
  a cosine schedule, which is the version that fits in your head.
- **No x0 clip trickery beyond `[-1, 1]`**, no EMA warmup, no exponential LR
  schedule, no classifier-free guidance rescaling.
- **One GPU, one request at a time** — `DiffusionEngine.lock` serializes
  generations; there is no continuous batching (diffusion steps can't interleave
  without holding every request's latents anyway).

## Key knobs

| flag | meaning |
|------|---------|
| `--checkpoint` | trained EMA weights + model shape + schedule |
| `--default-steps` | DDIM steps when the request omits `steps` (32) |
| `--default-guidance` | CFG weight when the request omits `guidance` (2.5) |
| `--max-batch` | cap on images per request (4; each costs 2 UNet passes with CFG) |
| `--scale` | display upscale factor (8 → 256px) |
| `--upscale` | `nearest` (crisp, ~10 KB, default) or `bilinear` (smooth, ~130 KB) |
| `--dtype` | `auto` → fp16 on CUDA (Pascal has no bf16), fp32 on CPU |
| `--queue-timeout` | seconds a request waits for the GPU slot before 503 (45) |
| `--no-reload` | disable hot-reloading the checkpoint while training writes it |
| `--base-channels` | UNet width (64 → 6.8M params, 96 → 15.3M) |
| `--label-dropout` | fraction of labels replaced by the null class (CFG) |
| `--ema-decay` | EMA horizon for the sampled weights (0.999) |
| `--save-every` | checkpoint interval in steps, so the server never lags far |
