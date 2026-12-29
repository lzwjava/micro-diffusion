#!/bin/bash
# micro-diffusion web UI + API as a supervisor service (vast.ai base image).
#
# Install on the GPU box:
#   cp deploy/microdiffusion.sh              /opt/supervisor-scripts/microdiffusion.sh
#   cp deploy/microdiffusion.supervisor.conf /etc/supervisor/conf.d/microdiffusion.conf
#   chmod +x /opt/supervisor-scripts/microdiffusion.sh
#   supervisorctl reread && supervisorctl update
#
# The app binds to 127.0.0.1 by default: reach it over SSH forwarding, or put a
# Cloudflare tunnel in front of it (see deploy/cloudflared-diffusion.sh).

if [ -f /opt/supervisor-scripts/utils/logging.sh ]; then
  . /opt/supervisor-scripts/utils/logging.sh
  . /opt/supervisor-scripts/utils/environment.sh
  # Self-skip unless listed in /etc/portal.yaml (only matters for Vast's own
  # Caddy portal; a Cloudflare tunnel just needs the process to keep running).
  if [ "${MICRO_DIFFUSION_PORTAL_GUARD:-0}" = "1" ]; then
    . /opt/supervisor-scripts/utils/exit_portal.sh "micro-diffusion"
  fi
fi

VENV="${MICRO_DIFFUSION_VENV:-/venv/main}"
HOST="${MICRO_DIFFUSION_BIND_HOST:-127.0.0.1}"
PORT="${MICRO_DIFFUSION_PORT:-10202}"
DIR="${MICRO_DIFFUSION_DIR:-/workspace/micro-diffusion}"
CKPT="${MICRO_DIFFUSION_CKPT:-$DIR/checkpoints/cifar10.pt}"

# 8 GB Pascal card, shared with three other model servers on this box: cap the
# CUDA allocator so a stray batch can't starve the co-tenants.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cd "$DIR" || exit 1

exec "$VENV/bin/python" -m micro_diffusion serve \
  --checkpoint "$CKPT" \
  --device cuda \
  --dtype float16 \
  --host "$HOST" \
  --port "$PORT" \
  --default-steps 32 \
  --default-guidance 2.5 \
  --max-batch 4 \
  --scale 8 \
  --upscale bilinear \
  --served-model-name micro-diffusion-cifar10
