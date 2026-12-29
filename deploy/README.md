# Deploying on a GPU box (vast.ai / any systemd-less host)

Target in this repo's reference deployment: a single **GTX 1080 (8 GB, sm_61)**,
CUDA 12.6 wheels, shared with other model servers — so: fp16, small batches, one
request on the GPU at a time.

## 0. Install

```bash
git clone https://github.com/lzwjava/micro-diffusion /workspace/micro-diffusion
cd /workspace/micro-diffusion
source /venv/main/bin/activate
uv pip install -r requirements.txt      # torch, numpy, fastapi, uvicorn, pydantic
python -m micro_diffusion.train --help
```

Torchvision is deliberately not used: `micro_diffusion/data.py` parses the raw
CIFAR-10 tarball with `numpy`, so the only heavy dependency is torch.

## 1. Train (one-off, ~85 min on a 1080)

```bash
export DATA_ROOT=/workspace/micro-diffusion/data
python -m micro_diffusion train \
  --data-root "$DATA_ROOT" \
  --base-channels 64 --num-workers 6 --no-amp \
  --batch-size 64 --epochs 40 \
  --log-every 100 --save-every 2000 --sample-every 2000 \
  --out checkpoints/cifar10.pt --sample-dir samples
```

That is the exact run behind the reference checkpoint: 31 240 steps at
~5.9 steps/s (0.17 s/step), final ε-MSE 0.054. `--batch-size 128` does not fit:
this card has ~3.3 GB spare while the other model servers are loaded, and
`--base-channels 96` (15.3M params) needs even more, so 64/64 is the sweet spot.
fp32 is *faster* than fp16 autocast on Pascal for this model (fewer casts), hence
`--no-amp`.

On a host where cs.toronto.edu is slow, build the dataset cache from the
Hugging Face parquet once instead:

```bash
curl -sL -o /tmp/cifar10.parquet "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/train-00000-of-00001.parquet"
uv pip install pyarrow pillow
python -c "from micro_diffusion.data import cache_from_parquet; cache_from_parquet('/tmp/cifar10.parquet', 'data')"
```

`checkpoints/cifar10.pt` (~54 MB: EMA + raw weights, model shape, schedule, step)
is the only artifact the server needs. Progress preview sheets (`samples/step_*.png`)
are written every `--sample-every` steps; checkpoints every `--save-every` steps,
so the server can hot-reload them while training is still running.

## 2. Serve

```bash
python -m micro_diffusion serve \
  --checkpoint checkpoints/cifar10.pt \
  --device cuda --dtype float16 \
  --host 127.0.0.1 --port 10202 \
  --default-steps 32 --default-guidance 2.5 --max-batch 4 --scale 8
```

Then either forward it (`ssh -L 10202:localhost:10202 gpu-box`, see
`server.sh`) or run it under supervisor:

```bash
cp deploy/microdiffusion.sh              /opt/supervisor-scripts/microdiffusion.sh
cp deploy/microdiffusion.supervisor.conf /etc/supervisor/conf.d/microdiffusion.conf
chmod +x /opt/supervisor-scripts/microdiffusion.sh
supervisorctl reread && supervisorctl update
supervisorctl status microdiffusion
```

## 3. Public URL

`deploy/cloudflared-diffusion.sh` starts a Cloudflare tunnel to port 10202:

* **Named tunnel (stable domain):** create a tunnel in the Cloudflare Zero Trust
  dashboard with ingress `diffusion.lzwjava.com → http://localhost:10202`, drop
  its token in `/etc/cloudflared/diffusion.token`, then install the supervisor
  unit below. The script detects the token and runs the named tunnel.
* **Quick tunnel (zero config):** with no token file it starts a `trycloudflare`
  quick tunnel; the current URL is mirrored to
  `/var/log/micro-diffusion/tunnel-url.txt`.

```bash
cp deploy/cloudflared-diffusion.sh              /opt/supervisor-scripts/cloudflared-diffusion.sh
cp deploy/cloudflared-diffusion.supervisor.conf /etc/supervisor/conf.d/cloudflared-diffusion.conf
chmod +x /opt/supervisor-scripts/cloudflared-diffusion.sh
supervisorctl reread && supervisorctl update
cat /var/log/micro-diffusion/tunnel-url.txt      # quick-tunnel URL, if used
```

### Creating the named tunnel from the API (what this box uses)

The live tunnel is `diffusion` — `3ec69914-2d9a-4809-b414-a150bf16e2aa` in
account `4c073cd42000b12a4d61bb679c0043d4`, zone `lzwjava.com`
(`9239089706465102b36468c12de329b5`), remotely-managed config:

```bash
TOKEN=...                       # cfat_… with Tunnel + DNS + Workers Routes edit
ACC=4c073cd42000b12a4d61bb679c0043d4; ZONE=9239089706465102b36468c12de329b5
TID=$(curl -s -X POST "https://api.cloudflare.com/client/v4/accounts/$ACC/cfd_tunnel" \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"name":"diffusion","config_src":"cloudflare"}' | jq -r .result.id)

curl -s -X PUT "https://api.cloudflare.com/client/v4/accounts/$ACC/cfd_tunnel/$TID/configurations" \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"config":{"ingress":[{"hostname":"diffusion.lzwjava.com","service":"http://localhost:10202"},{"service":"http_status:404"}]}}'

curl -s -X POST "https://api.cloudflare.com/client/v4/zones/$ZONE/dns_records" \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d "{\"type\":\"CNAME\",\"name\":\"diffusion\",\"content\":\"$TID.cfargotunnel.com\",\"proxied\":true}"

# required: the zone has a catch-all `*.lzwjava.com/* -> jekyll-ai-blog` Worker
# route, so every tunnelled hostname needs its own pass-through route
curl -s -X POST "https://api.cloudflare.com/client/v4/zones/$ZONE/workers/routes" \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"pattern":"diffusion.lzwjava.com/*","script":"lzwjava-passthrough"}'

# then on the box:
curl -s "https://api.cloudflare.com/client/v4/accounts/$ACC/cfd_tunnel/$TID/token" \
  -H "Authorization: Bearer $TOKEN" | jq -r .result > /etc/cloudflared/diffusion.token
chmod 600 /etc/cloudflared/diffusion.token
supervisorctl restart cloudflared-diffusion
```

The tunnel's metrics endpoint is `127.0.0.1:20255` — **not** 20254, which the
whisper tunnel already owns on this box.

## 3. Keep the tunnel alive

The box already runs a `cloudflared` watchdog for its other named tunnels; add
this app to it so a frozen QUIC connection is bounced automatically:

```bash
PROGS="... cloudflared-diffusion"          # in /opt/supervisor-scripts/cloudflared-watchdog.sh
    cloudflared-diffusion) echo 20255 ;;   # metrics port from the tunnel script
```

## Notes on serving

* **Payload beats compute on a slow edge.** Denoising frames are 128 px previews
  (~5 KB), the SSE `done` event carries image URLs rather than base64, and the
  default `--upscale nearest` produces ~10 KB PNGs instead of ~130 KB bilinear
  ones. The UI checkbox flips a request to `upscale=bilinear` when the link can
  take it.
* **One generation at a time, but never a dead queue.** Requests wait up to
  `--queue-timeout` (45 s) for the GPU slot and get a `503` instead of hanging;
  a client that disconnects mid-stream sets a flag that stops the sampler at the
  next step (`ClientGone`) instead of burning the card for nobody.
* **Supervisor owns the process.** `supervisorctl restart microdiffusion` reloads
  code; checkpoints are hot-reloaded without a restart (`--no-reload` to disable).

## Notes on the 8 GB card

* `--dtype float16`: Pascal has no bf16 tensor math; fp16 autocast is ~2× faster.
* `--max-batch 4` with CFG means 8 images through the UNet per step — the sweet
  spot before 32×32 activations start fighting the co-tenant models for VRAM.
* One generation at a time (`DiffusionEngine.lock`); concurrent HTTP requests
  queue, they do not OOM.
