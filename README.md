# FROG — Fast Research On-GPU

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

100% local, zero-CDN research agent for **Linux and Windows 11** tuned across **8 / 12 / 16 / 24 GB VRAM** GPUs.
Zero cloud LLM APIs, zero paid search keys, zero LangChain bloat.

## Architecture & Features

- **VRAM-Tiered LLM Profiles (`Ollama`):** Auto-detects installed Ollama models and exposes curated **8 GB, 12 GB, 16 GB, and 24 GB** VRAM profiles (with scaled `num_ctx` and evidence budgets), including:
  - **Thinking models** with collapsible thought-process panels (code-only fences inside `<think>` blocks, math preserved).
  - **Dual-model profiles** that pair a fast utility model for query planning / gap checking with a larger reasoning model for final synthesis.
  - Supports `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` for maximum GPU residency.
- **Search & Retrieval (`SearXNG` + `ddgs` + Offline Mode):**
  - Local `SearXNG` Docker container on `127.0.0.1:8080` aggregating DuckDuckGo, Wikipedia, arXiv, GitHub, StackOverflow, and Brave; automatic `ddgs` fallback when Docker isn't running.
  - **Local-only toggle:** Forces 100% offline workspace-only research with zero network calls (skips SearXNG, `ddgs`, and URL fetching).
  - **Direct URL ingestion:** Paste URLs directly into a prompt to fetch and ground answers on those pages alongside search results.
  - **Domain-aware fetchers:** Dedicated extractors for GitHub repositories/READMEs, arXiv papers/PDFs, and Wikipedia, plus parallel `httpx` + `trafilatura` (HTML) and `pypdf` (PDF).
  - **BM25 chunking & TTL cache:** Long documents and PDFs are ranked with BM25 paragraph selection instead of naive head truncation. Disk cache defaults to a 6-hour TTL (`FROG_CACHE_TTL_S=21600`) with **Fresh fetch** and **Clear cache** controls in the UI.
- **Pipeline (`research_agent/agent.py`):**
  - Deterministic `Plan → Search → Fetch → Gap Check → Cited Synthesis` state machine with current-date awareness (cross-platform OS date injection), multi-turn follow-up threads, live **Stop** cancellation, background execution (survives closing/refreshing the browser), and **Re-synthesize** (re-run synthesis on already-fetched sources with a different model or output mode).
  - **Citation grounding:** Verifies inline `[n]` references against the retrieved source set and flags ungrounded citations.
- **Security Hardening:**
  - Strict SSRF protection blocking loopback, RFC1918, link-local, and metadata IPs across redirects.
  - Prompt-injection sanitization and structural delimiting of untrusted web content before synthesis.
- **Output Modes & Depth Presets:**
  - **Output modes:** `Report (Standard)`, `Graph & Diagram` (interactive pan/zoom/draggable Mermaid flowcharts with per-node click descriptions, SVG, ASCII), `Comparison Table`, `Concise / TL;DR`, and `Math & Technical Spec`.
  - **Depth presets:** `Fast` (2q / 4 src / 1r), `Standard` (3q / 6 src / 2r), `Deep` (4q / 10 src / 2r), `Max` (6q / 15 src / 3r / 6000 chars), plus `Custom`.
- **Zero-CDN Web UI & Parser (`static/`):**
  - Hardened Markdown renderer with XSS sanitization, copy buttons on code blocks, and **zero-CDN LaTeX math** (inline `$...$`, display `$$...$$` / `\[...\]`, `\begin{aligned}`, matrices, `\begin{cases}`).
  - Local file uploads (`.pdf`, `.md`, `.txt`, `.csv`, `.json`) via **+ Add Files** or `workspace/`.
  - Sessions persist in `reports/` with one-click `.md` export. Binds to `0.0.0.0:8000` with a responsive mobile/LAN drawer UI.

## Quick Start

Prerequisites:
1. **Python 3.11+** (or [`uv`](https://docs.astral.sh/uv/) — auto-detected by `setup.sh`)
2. **Ollama** ([ollama.com/download](https://ollama.com/download))
3. **Docker** (optional, for the local SearXNG container; falls back to `ddgs` if unavailable)

### Linux

```bash
git clone https://github.com/Pantelis23/FROG.git
cd FROG
./setup.sh          # creates .venv (via uv if installed), installs deps, starts SearXNG
./start.sh          # launches FROG on http://127.0.0.1:8000 (and prints LAN URL)
```

*(Pass `./setup.sh --pull` to also pull the default `gemma4:e4b` model if you already have other Ollama models installed.)*

For optimal VRAM usage on Linux, enable Flash Attention and Q8 KV cache in Ollama:
```bash
sudo systemctl edit ollama
# Add under [Service]:
# Environment="OLLAMA_FLASH_ATTENTION=1"
# Environment="OLLAMA_KV_CACHE_TYPE=q8_0"
```

### Windows 11

1. Double-click **`setup.bat`** (creates `.venv`, installs dependencies, enables Flash Attention + Q8 KV cache in Ollama, pulls `gemma4:e4b`, and starts SearXNG if Docker Desktop is running).
2. Restart the Ollama tray icon once so the environment variables take effect.
3. Double-click **`start.bat`** — launches the server and opens `http://127.0.0.1:8000`.

*(For LAN access on Windows 11, allow TCP port 8000 once in an Admin PowerShell:)*
```powershell
New-NetFirewallRule -DisplayName "Local Research Agent" -Direction Inbound -Protocol TCP -LocalPort 8000 -Profile Private -Action Allow
```

## CLI Mode

```bash
# Linux
.venv/bin/python -m research_agent "Compare PCIe 5.0 NVMe controllers for thermal throttling" --depth deep

# Windows
.\.venv\Scripts\python.exe -m research_agent "Compare PCIe 5.0 NVMe controllers for thermal throttling" --depth deep
```

Flags: `--depth {fast,standard,deep}`, `--model <ollama_tag>`, `--no-workspace`, `--serve`.

## Tests

```bash
.venv/bin/python -m pytest tests/
node tests/test_markdown_parser.mjs
```

Covers SSRF/URL hardening, prompt-injection stripping, BM25 chunking, domain fetchers, cache TTL, citation grounding, local-only zero-network guarantees, and Markdown/LaTeX/Mermaid parser edge cases and XSS fuzzing.

## VRAM-Tiered Model Profiles

FROG automatically inspects `ollama list` and only displays profiles whose models are installed locally. BF16/FP16 tags are excluded by default unless a 24 GB profile explicitly opts in.

### 8 GB VRAM
| Profile | Ollama Model(s) | `num_ctx` | Evidence Budget | Mode |
|---|---|---:|---:|---|
| Gemma 4 E4B — Balanced RAG *(default)* | `gemma4:e4b` | `16384` | `24k` | Standard |
| Qwen 3.5 9B — Max Reasoning | `qwen3.5:9b` | `10240` | `16k` | Think |
| Qwen3-VL 4B Thinking Q8 — Deep Reasoning | `qwen3-vl:4b-thinking-q8_0` / `qwen3-vl:4b-thinking` | `16384` | `22k` | Think |
| Qwen3-VL 4B Instruct Q8 — Fast Crisp | `qwen3-vl:4b-instruct-q8_0` / `qwen3-vl:4b-instruct` | `16384` | `22k` | Standard |
| LFM 2.5 8B MoE — Ultra Fast | `lfm2.5:8b` / `lfm2.5:8b-a1b-q4_K_M` | `16384` | `22k` | Standard |
| Ministral 3 8B — Fast Dense | `ministral-3:8b` / `ministral:8b` | `16384` | `24k` | Standard |
| Qwen 3.5 4B — Long Context | `qwen3.5:4b` | `24576` | `30k` | Standard |
| Llama 3.1 8B Q4 — Stable Classic | `llama3.1:8b-instruct-q4_0` / `llama3.1:8b` | `12288` | `18k` | Standard |
| Mistral 7B Q4 — Classic | `mistral:7b` | `12288` | `18k` | Standard |
| Llama 3.2 3B Q8 — Lightweight | `llama3.2:3b-instruct-q8_0` / `llama3.2:3b` | `16384` | `20k` | Standard |
| Phi-3 Mini — Compact | `phi3:mini` | `12288` | `16k` | Standard |
| Gemma 2 2B Q8 — Ultra-Light | `gemma2:2b-instruct-q8_0` / `gemma2:2b` | `8192` | `12k` | Standard |
| Gemma 3 1B Q8 — Instant | `gemma3:1b-it-q8_0` / `gemma3:1b` | `12288` | `14k` | Standard |
| Llama 3.2 1B Q8 — Instant | `llama3.2:1b-instruct-q8_0` / `llama3.2:1b` | `12288` | `14k` | Standard |

### 12 GB VRAM
| Profile | Ollama Model(s) | `num_ctx` | Evidence Budget | Mode |
|---|---|---:|---:|---|
| Gemma 4 E2B Q8 — High-Precision Compact | `gemma4:e2b-it-q8_0` / `gemma4:e2b` | `24576` | `32k` | Standard |
| Mistral 7B Instruct Q8 — High Precision | `mistral:7b-instruct-q8_0` | `24576` | `32k` | Standard |
| Qwen3-VL 4B Thinking Q8 — Long Context | `qwen3-vl:4b-thinking-q8_0` / `qwen3-vl:4b-thinking` | `32768` | `38k` | Think |
| LFM 2.5 8B MoE — Long Context | `lfm2.5:8b` / `lfm2.5:8b-a1b-q4_K_M` | `32768` | `38k` | Standard |
| Qwen 3.5 9B — Extended Reasoning | `qwen3.5:9b` | `24576` | `32k` | Think |
| Qwen 3 14B Q4 — Strong Synthesis | `qwen3:14b` / `qwen2.5:14b` | `16384` | `26k` | Think |

### 16 GB VRAM
| Profile | Ollama Model(s) | `num_ctx` | Evidence Budget | Mode |
|---|---|---:|---:|---|
| GPT-OSS 20B — Deep Thinking | `gpt-oss:20b` | `24576` | `36k` | Think |
| Gemma 4 E2B Q8 — Max Context | `gemma4:e2b-it-q8_0` | `32768` | `42k` | Standard |
| Mistral 7B Q8 — Max Context | `mistral:7b-instruct-q8_0` | `32768` | `42k` | Standard |
| Qwen 3 14B — Long Context | `qwen3:14b` / `qwen2.5:14b` | `32768` | `42k` | Think |
| Qwen 3 30B-A3B MoE — Fast Flagship | `qwen3:30b-a3b` / `qwen3:30b` | `24576` | `36k` | Think |

### 24 GB VRAM
| Profile | Ollama Model(s) | `num_ctx` | Evidence Budget | Mode |
|---|---|---:|---:|---|
| GPT-OSS 20B — Ultra-Long Thinking | `gpt-oss:20b` | `49152` | `56k` | Think |
| LFM 2.5 8B BF16 — Unquantized | `lfm2.5:8b-a1b-bf16` | `32768` | `48k` | Standard (BF16) |
| Qwen 3 32B — Heavyweight Reasoning | `qwen3:32b` / `qwen2.5:32b` | `32768` | `48k` | Think |
| Qwen 3 30B-A3B MoE — Max Context | `qwen3:30b-a3b` / `qwen3:30b` | `65536` | `64k` | Think |
| Gemma 3 27B — Dense Flagship | `gemma3:27b` | `32768` | `48k` | Standard |

### Dual-Model Profiles (Fast Utility Planner + Heavy Synthesizer)
Pairs a lightweight installed utility model (`qwen3-vl:4b-instruct`, `llama3.2:3b`, `lfm2.5:8b-a1b-q4_k_m`, or `gemma2:2b`) for query planning and gap checks with a larger synthesis model:

| Tier | Profile | Synthesis Model | `num_ctx` | Evidence Budget | Mode |
|---:|---|---|---:|---:|---|
| 12 GB | `[Dual] Qwen3-VL 4B Thinking + <utility>` | `qwen3-vl:4b-thinking` | `32768` | `32k` | Think |
| 16 GB | `[Dual] GPT-OSS 20B + <utility>` | `gpt-oss:20b` | `32768` | `36k` | Think |
| 24 GB | `[Dual] LFM 2.5 8B BF16 + <utility>` | `lfm2.5:8b-a1b-bf16` | `32768` | `48k` | Standard (BF16) |
| 24 GB | `[Dual] Qwen 3 32B + <utility>` | `qwen3:32b` / `qwen3:30b-a3b` | `32768` | `48k` | Think |

## Configuration (`.env`)

Copy `.env.example` to `.env` to override defaults:
- `OLLAMA_URL` (default `http://127.0.0.1:11434`)
- `OLLAMA_MODEL` (default `gemma4:e4b`)
- `OLLAMA_NUM_CTX` (default `16384`)
- `SEARXNG_URL` (default `http://127.0.0.1:8080`)
- `FROG_CACHE_TTL_S` (default `21600` = 6 hours)
- `HOST` / `PORT` (default `0.0.0.0` / `8000`)
