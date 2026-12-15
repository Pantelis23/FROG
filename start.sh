#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  echo "[err] .venv not found. Run ./setup.sh first." >&2
  exit 1
fi

if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  echo "[..] Ensuring SearXNG container is running..."
  docker compose up -d >/dev/null 2>&1 || true
else
  echo "[!] Docker not running — SearXNG skipped (using ddgs fallback)."
fi

PORT="${PORT:-8000}"
LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"

echo "Starting FROG (Fast Research On-GPU):"
echo "  Local: http://127.0.0.1:${PORT}"
if [ -n "${LAN_IP}" ]; then
  echo "  LAN:   http://${LAN_IP}:${PORT}"
fi

if [ "${1:-}" = "--open" ] && command -v xdg-open >/dev/null 2>&1 && [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
  (sleep 1 && xdg-open "http://127.0.0.1:${PORT}" >/dev/null 2>&1) &
fi

exec .venv/bin/python -m research_agent --serve
