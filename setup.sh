#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "=== FROG (Fast Research On-GPU) Setup (Linux) ==="

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp ".env.example" ".env"
  echo "[ok] Created .env from .env.example"
fi

if [ ! -d ".venv" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv .venv
  else
    python3 -m venv .venv
  fi
  echo "[ok] Created .venv"
fi

if command -v uv >/dev/null 2>&1; then
  uv pip install --python .venv/bin/python -r requirements.txt
else
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi
echo "[ok] Installed Python dependencies"

if command -v ollama >/dev/null 2>&1; then
  if [ "${1:-}" = "--pull" ] || [ "$(ollama list 2>/dev/null | wc -l)" -le 1 ]; then
    echo "[..] Pulling gemma4:e4b (~4.5-5.0 GB, 8 GB VRAM default)..."
    ollama pull gemma4:e4b
  else
    echo "[ok] Ollama models already installed (pass --pull to also pull gemma4:e4b)"
  fi
else
  echo "[!] Ollama not found. Install from https://ollama.com/download/linux"
fi

if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  echo "[..] Starting local SearXNG search container..."
  docker compose up -d
else
  echo "[!] Docker not running or not installed — SearXNG skipped (ddgs fallback enabled)."
fi

echo
echo "[tip] For optimal VRAM usage on Linux, enable Flash Attention + Q8 KV cache in Ollama:"
echo "  sudo systemctl edit ollama"
echo "  [Service]"
echo '  Environment="OLLAMA_FLASH_ATTENTION=1"'
echo '  Environment="OLLAMA_KV_CACHE_TYPE=q8_0"'
echo
echo "Setup complete. Run ./start.sh to launch FROG."
