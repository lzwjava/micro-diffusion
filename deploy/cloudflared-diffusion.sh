#!/bin/bash
# Public URL for micro-diffusion.
#
# Two modes, pick one:
#
#  1. NAMED tunnel (stable hostname, e.g. diffusion.lzwjava.com) — preferred.
#     Create a tunnel in the Cloudflare Zero Trust dashboard with ingress
#     diffusion.lzwjava.com -> http://localhost:10202, save its token to
#     /etc/cloudflared/diffusion.token, then run this script: it uses the token.
#
#  2. QUICK tunnel (no config, random https://xxx.trycloudflare.com) — fallback.
#     The URL is printed to the log and mirrored into $URL_FILE.
#
# Both modes are behind Cloudflare's edge but NOT behind Vast's token auth, so
# keep the surface small (the app has no auth of its own).

utils=/opt/supervisor-scripts/utils
[ -f "${utils}/logging.sh" ] && . "${utils}/logging.sh" && . "${utils}/environment.sh"

PORT="${MICRO_DIFFUSION_PORT:-10202}"
URL_FILE="${MICRO_DIFFUSION_URL_FILE:-/var/log/micro-diffusion/tunnel-url.txt}"
mkdir -p "$(dirname "$URL_FILE")"
# 20255, not 20254: the whisper tunnel already owns 20254 on this box.

if [ -f /etc/cloudflared/diffusion.token ]; then
  echo "cloudflared: named tunnel -> localhost:${PORT} (diffusion.lzwjava.com)"
  exec /opt/instance-tools/bin/cloudflared tunnel \
    --no-autoupdate \
    --metrics 127.0.0.1:20255 \
    run --token "$(cat /etc/cloudflared/diffusion.token)"
fi

echo "cloudflared: quick tunnel -> localhost:${PORT} (ephemeral URL)"
while true; do
  /opt/instance-tools/bin/cloudflared tunnel \
    --no-autoupdate \
    --metrics 127.0.0.1:20255 \
    --url "http://127.0.0.1:${PORT}" 2>&1 |
    while IFS= read -r line; do
      echo "$line"
      url=$(printf '%s' "$line" | grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' | tail -1)
      if [ -n "$url" ] && [ "$url" != "$(cat "$URL_FILE" 2>/dev/null)" ]; then
        printf '%s\n' "$url" > "$URL_FILE"
        echo "PUBLIC URL: $url"
      fi
    done
  # quick-tunnel creation is rate limited (HTTP 429 on this shared IP); back off
  # instead of hammering it, and the URL file keeps the last live hostname
  echo "cloudflared: quick tunnel exited, retrying in 120s"
  sleep 120
done
