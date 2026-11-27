# FROG — Fast Research On-GPU

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

100% local research agent tuned for **Windows 11 + 8 GB VRAM (e.g. RTX 5060) + 32 GB RAM**.
Zero cloud LLM APIs, zero paid search keys, zero LangChain bloat.

## Architecture

- **LLM (`Ollama` native on Windows):** Defaults to `gemma4:e4b` (`~4.5–5.0 GB` Q4_K_M) with `num_ctx=16384` so model + KV cache fit comfortably inside 8 GB VRAM (accounting for ~0.5 GB Windows DWM overhead). `setup.ps1` also sets `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` so heavier models like `qwen3.5:9b` stay GPU-resident.
- **Search (`SearXNG` in Docker):** Local metasearch container on `127.0.0.1:8080` aggregating DuckDuckGo, Wikipedia, arXiv, GitHub, StackOverflow, and Brave. Automatically falls back to `ddgs` if Docker isn't running.
- **Fetcher & Extractor:** Parallel `httpx` + `trafilatura` (HTML) + `pypdf` (PDFs/arXiv) with local disk caching and SSRF filtering.
- **Local Docs:** Upload `.pdf`, `.md`, `.txt`, `.csv`, or `.json` files directly via **+ Add Files** in the sidebar (or drop them into `workspace/`).
- **Pipeline (`research_agent/agent.py`):** Deterministic `Plan → Search → Fetch → Gap Check → Cited Synthesis` state machine with multi-turn follow-up threads, background execution (survives closing/refreshing the browser mid-run), Custom depth limits, and VRAM-safe model profiles. Sessions are saved to `reports/` and exportable as `.md`.
- **LAN Access & Mobile UI:** Binds to `0.0.0.0:8000` by default with a responsive mobile drawer UI so you can use it from a phone/laptop on the same Wi-Fi.

## Windows 11 Quick Start

Prerequisites:
1. **Python 3.11+** (check *"Add Python to PATH"* during install)
2. **Ollama** ([ollama.com/download/windows](https://ollama.com/download/windows))
3. **Docker Desktop** (optional, for the local SearXNG container; falls back to `ddgs` if not running)

Then clone (`git clone https://github.com/Pantelis23/FROG.git`) or extract this folder and:
1. Double-click **`setup.bat`** (creates `.venv`, installs dependencies, enables Flash Attention + Q8 KV cache in Ollama, pulls `gemma4:e4b`, and starts SearXNG if Docker is running).
2. Restart the Ollama tray icon once (so the Flash Attention / Q8 KV env vars take effect).
3. Double-click **`start.bat`** — launches the server and opens `http://127.0.0.1:8000` (and prints your LAN URL for phone/tablet access).

*(For LAN access on Windows 11, allow TCP port 8000 once in an Admin PowerShell:)*
```powershell
New-NetFirewallRule -DisplayName "Local Research Agent" -Direction Inbound -Protocol TCP -LocalPort 8000 -Profile Private -Action Allow
```

## CLI Mode

```powershell
.\.venv\Scripts\python.exe -m research_agent "Compare PCIe 5.0 NVMe controllers for thermal throttling" --depth deep
```

## VRAM / Model Tuning (`.env`)

| Model | VRAM (`Q4_K_M`) | Recommended `OLLAMA_NUM_CTX` | Notes |
|---|---:|---:|---|
| `gemma4:e4b` (default) | ~4.5–5.0 GB | `16384` | Best zero-hassle 8 GB daily driver for RAG + long context |
| `qwen3.5:9b` | ~6.6 GB | `8192–12288` | Highest reasoning ceiling under 10B (use Flash Attn + Q8 KV) |
| `ministral-3:8b` | ~5.2 GB | `16384` | Fast dense 8B alternative, solid structured output |
| `qwen3.5:4b` | ~3.2 GB | `32768` | Fast with maximum context headroom for long PDFs |
| `lfm2.5:8b` | ~5.2 GB | `16384` | 8B MoE (1B active) — fastest throughput, weaker dense synthesis |
