from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    ollama_url: str = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "gemma4:e4b")
    ollama_num_ctx: int = int(os.getenv("OLLAMA_NUM_CTX", "16384"))
    searxng_url: str = os.getenv("SEARXNG_URL", "http://127.0.0.1:8080").rstrip("/")
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    reports_dir: Path = ROOT_DIR / "reports"
    workspace_dir: Path = ROOT_DIR / "workspace"
    cache_dir: Path = ROOT_DIR / ".cache"

    # Default budgets (scaled up by 12/16/24 GB profiles)
    fetch_timeout_s: float = 12.0
    cache_ttl_s: int = int(os.getenv("FROG_CACHE_TTL_S", "21600"))  # 6 hours default
    max_chars_per_source: int = 5000
    max_total_evidence_chars: int = 24000


DEPTH_PROFILES: dict[str, dict[str, int]] = {
    "fast": {"queries": 2, "results_per_query": 5, "max_sources": 4, "rounds": 1, "chars_per_source": 4500},
    "standard": {"queries": 3, "results_per_query": 6, "max_sources": 6, "rounds": 2, "chars_per_source": 5000},
    "deep": {"queries": 4, "results_per_query": 8, "max_sources": 10, "rounds": 2, "chars_per_source": 5000},
    "max": {"queries": 6, "results_per_query": 10, "max_sources": 15, "rounds": 3, "chars_per_source": 6000},
}

# Hard upper/lower bounds for Custom depth
CUSTOM_LIMITS: dict[str, tuple[int, int]] = {
    "queries": (1, 6),
    "max_sources": (1, 15),
    "rounds": (1, 3),
    "chars_per_source": (1000, 6000),
}

VRAM_TIERS: tuple[int, ...] = (8, 12, 16, 24)

OUTPUT_MODES: dict[str, dict[str, str]] = {
    "report": {
        "label": "Report (Standard)",
        "instruction": (
            "Organize with a short Executive Summary, clear section headings, and key takeaways."
        ),
    },
    "graph": {
        "label": "Graph & Diagram (SVG / Mermaid / ASCII)",
        "instruction": (
            "Present the answer visually first: include at least one clean, interactive diagram using a fenced "
            "```mermaid block (flowchart TD/LR, sequenceDiagram, or pie — keep it focused at 6-12 nodes max with "
            "short 2-4 word labels, grouping items instead of putting 10+ sibling leaves in one flat row). "
            "For every flowchart node ID, add a Mermaid description comment line inside the block using the exact "
            "format `%% desc: NodeID = concise 1-sentence description [n]` so clicking any node in the UI shows its "
            "explanation. You may also use a self-contained fenced ```svg block or ASCII diagram where appropriate. "
            "Follow the diagram with concise, cited bullet explanations."
        ),
    },
    "table": {
        "label": "Comparison Table",
        "instruction": (
            "Structure the answer as ONE clean, consolidated Markdown comparison table (plus at most one compact "
            "Pros/Cons table if helpful) with inline [n] citations inside cells, followed by a brief 3-bullet verdict. "
            "Strict table rules: (1) check ALL provided sources before marking a cell missing — never mark a value missing "
            "in one row if another source or section gives it; (2) use a plain `—` (never verbose 'Not specified in source') "
            "only when genuinely absent from every source, and omit rows where most columns are missing; (3) never repeat "
            "the same attribute across multiple tables; (4) every row must have the exact same number of `|` columns as the header."
        ),
    },
    "brief": {
        "label": "Concise / TL;DR",
        "instruction": (
            "Give a tight, high-signal answer: 1-sentence direct answer followed by 4-7 terse bullet points "
            "with exact facts, numbers, and inline [n] citations. Zero filler or boilerplate."
        ),
    },
    "deep_math": {
        "label": "Math & Technical Spec",
        "instruction": (
            "Present formal definitions, step-by-step derivations, complexity/bounds, and edge cases. "
            "Use LaTeX math ($...$ inline, $$...$$ display, \\begin{aligned} / \\begin{bmatrix} where helpful) "
            "and cite every empirical claim or definition inline with [n]."
        ),
    },
}


# Curated VRAM-tiered model profiles (8 GB, 12 GB, 16 GB, 24 GB).
# Only profiles whose model is actually installed in Ollama are shown in the UI.
# BF16/FP16 tags are excluded unless a profile sets allow_fp16=True (24 GB tier).
MODEL_PROFILES: list[dict] = [
    # ---- 8 GB VRAM tier (≤ ~7.4 GB usable) ----
    {
        "id": "8gb-gemma4-e4b",
        "vram_gb": 8,
        "label": "Gemma 4 E4B — Balanced RAG (16k ctx)",
        "match_prefixes": ("gemma4:e4b",),
        "num_ctx": 16384,
        "max_evidence_chars": 24000,
    },
    {
        "id": "8gb-qwen3.5-9b",
        "vram_gb": 8,
        "label": "Qwen 3.5 9B — Max Reasoning (10k ctx)",
        "match_prefixes": ("qwen3.5:9b",),
        "num_ctx": 10240,
        "max_evidence_chars": 16000,
        "think": True,
    },
    {
        "id": "8gb-qwen3-vl-4b-think",
        "vram_gb": 8,
        "label": "Qwen3-VL 4B Thinking Q8 — Deep Reasoning (16k ctx)",
        "match_prefixes": ("qwen3-vl:4b-thinking-q8_0", "qwen3-vl:4b-thinking"),
        "num_ctx": 16384,
        "max_evidence_chars": 22000,
        "think": True,
    },
    {
        "id": "8gb-qwen3-vl-4b",
        "vram_gb": 8,
        "label": "Qwen3-VL 4B Instruct Q8 — Fast Crisp (16k ctx)",
        "match_prefixes": ("qwen3-vl:4b-instruct-q8_0", "qwen3-vl:4b-instruct"),
        "num_ctx": 16384,
        "max_evidence_chars": 22000,
    },
    {
        "id": "8gb-lfm2.5-8b",
        "vram_gb": 8,
        "label": "LFM 2.5 8B MoE — Ultra Fast (16k ctx)",
        "match_prefixes": ("lfm2.5:8b", "lfm2.5:8b-a1b-q4_K_M"),
        "num_ctx": 16384,
        "max_evidence_chars": 22000,
    },
    {
        "id": "8gb-ministral-8b",
        "vram_gb": 8,
        "label": "Ministral 3 8B — Fast Dense (16k ctx)",
        "match_prefixes": ("ministral-3:8b", "ministral:8b"),
        "num_ctx": 16384,
        "max_evidence_chars": 24000,
    },
    {
        "id": "8gb-qwen3.5-4b",
        "vram_gb": 8,
        "label": "Qwen 3.5 4B — Long Context (24k ctx)",
        "match_prefixes": ("qwen3.5:4b",),
        "num_ctx": 24576,
        "max_evidence_chars": 30000,
    },
    {
        "id": "8gb-llama3.1-8b",
        "vram_gb": 8,
        "label": "Llama 3.1 8B Q4 — Stable Classic (12k ctx)",
        "match_prefixes": ("llama3.1:8b-instruct-q4_0", "llama3.1:8b"),
        "num_ctx": 12288,
        "max_evidence_chars": 18000,
    },
    {
        "id": "8gb-mistral-7b",
        "vram_gb": 8,
        "label": "Mistral 7B Q4 — Classic (12k ctx)",
        "match_prefixes": ("mistral:7b",),
        "exact_only": True,
        "num_ctx": 12288,
        "max_evidence_chars": 18000,
    },
    {
        "id": "8gb-llama3.2-3b-q8",
        "vram_gb": 8,
        "label": "Llama 3.2 3B Q8 — Lightweight (16k ctx)",
        "match_prefixes": ("llama3.2:3b-instruct-q8_0", "llama3.2:3b"),
        "num_ctx": 16384,
        "max_evidence_chars": 20000,
    },
    {
        "id": "8gb-phi3-mini",
        "vram_gb": 8,
        "label": "Phi-3 Mini — Compact (12k ctx)",
        "match_prefixes": ("phi3:mini",),
        "num_ctx": 12288,
        "max_evidence_chars": 16000,
    },
    {
        "id": "8gb-gemma2-2b",
        "vram_gb": 8,
        "label": "Gemma 2 2B Q8 — Ultra-Light (8k ctx)",
        "match_prefixes": ("gemma2:2b-instruct-q8_0", "gemma2:2b"),
        "num_ctx": 8192,
        "max_evidence_chars": 12000,
    },
    {
        "id": "8gb-gemma3-1b",
        "vram_gb": 8,
        "label": "Gemma 3 1B Q8 — Instant (12k ctx)",
        "match_prefixes": ("gemma3:1b-it-q8_0", "gemma3:1b"),
        "num_ctx": 12288,
        "max_evidence_chars": 14000,
    },
    {
        "id": "8gb-llama3.2-1b",
        "vram_gb": 8,
        "label": "Llama 3.2 1B Q8 — Instant (12k ctx)",
        "match_prefixes": ("llama3.2:1b-instruct-q8_0", "llama3.2:1b"),
        "num_ctx": 12288,
        "max_evidence_chars": 14000,
    },
    # ---- 12 GB VRAM tier ----
    {
        "id": "12gb-gemma4-e2b-q8",
        "vram_gb": 12,
        "label": "Gemma 4 E2B Q8 — High-Precision Compact (24k ctx)",
        "match_prefixes": ("gemma4:e2b-it-q8_0", "gemma4:e2b"),
        "num_ctx": 24576,
        "max_evidence_chars": 32000,
    },
    {
        "id": "12gb-mistral-7b-q8",
        "vram_gb": 12,
        "label": "Mistral 7B Instruct Q8 — High Precision (24k ctx)",
        "match_prefixes": ("mistral:7b-instruct-q8_0",),
        "num_ctx": 24576,
        "max_evidence_chars": 32000,
    },
    {
        "id": "12gb-qwen3-vl-4b-think",
        "vram_gb": 12,
        "label": "Qwen3-VL 4B Thinking Q8 — Long Context (32k ctx)",
        "match_prefixes": ("qwen3-vl:4b-thinking-q8_0", "qwen3-vl:4b-thinking"),
        "num_ctx": 32768,
        "max_evidence_chars": 38000,
        "think": True,
    },
    {
        "id": "12gb-lfm2.5-8b",
        "vram_gb": 12,
        "label": "LFM 2.5 8B MoE — Long Context (32k ctx)",
        "match_prefixes": ("lfm2.5:8b", "lfm2.5:8b-a1b-q4_K_M"),
        "num_ctx": 32768,
        "max_evidence_chars": 38000,
    },
    {
        "id": "12gb-qwen3.5-9b",
        "vram_gb": 12,
        "label": "Qwen 3.5 9B — Extended Reasoning (24k ctx)",
        "match_prefixes": ("qwen3.5:9b",),
        "num_ctx": 24576,
        "max_evidence_chars": 32000,
        "think": True,
    },
    {
        "id": "12gb-qwen3-14b",
        "vram_gb": 12,
        "label": "Qwen 3 14B Q4 — Strong Synthesis (16k ctx)",
        "match_prefixes": ("qwen3:14b", "qwen2.5:14b"),
        "num_ctx": 16384,
        "max_evidence_chars": 26000,
        "think": True,
    },
    # ---- 16 GB VRAM tier ----
    {
        "id": "16gb-gpt-oss-20b",
        "vram_gb": 16,
        "label": "GPT-OSS 20B — Deep Thinking (24k ctx)",
        "match_prefixes": ("gpt-oss:20b",),
        "num_ctx": 24576,
        "max_evidence_chars": 36000,
        "think": True,
    },
    {
        "id": "16gb-gemma4-e2b-q8",
        "vram_gb": 16,
        "label": "Gemma 4 E2B Q8 — Max Context (32k ctx)",
        "match_prefixes": ("gemma4:e2b-it-q8_0",),
        "num_ctx": 32768,
        "max_evidence_chars": 42000,
    },
    {
        "id": "16gb-mistral-7b-q8",
        "vram_gb": 16,
        "label": "Mistral 7B Q8 — Max Context (32k ctx)",
        "match_prefixes": ("mistral:7b-instruct-q8_0",),
        "num_ctx": 32768,
        "max_evidence_chars": 42000,
    },
    {
        "id": "16gb-qwen3-14b",
        "vram_gb": 16,
        "label": "Qwen 3 14B — Long Context (32k ctx)",
        "match_prefixes": ("qwen3:14b", "qwen2.5:14b"),
        "num_ctx": 32768,
        "max_evidence_chars": 42000,
        "think": True,
    },
    {
        "id": "16gb-qwen3-30b-a3b",
        "vram_gb": 16,
        "label": "Qwen 3 30B-A3B MoE — Fast Flagship (24k ctx)",
        "match_prefixes": ("qwen3:30b-a3b", "qwen3:30b"),
        "num_ctx": 24576,
        "max_evidence_chars": 36000,
        "think": True,
    },
    # ---- 24 GB VRAM tier ----
    {
        "id": "24gb-gpt-oss-20b",
        "vram_gb": 24,
        "label": "GPT-OSS 20B — Ultra-Long Thinking (48k ctx)",
        "match_prefixes": ("gpt-oss:20b",),
        "num_ctx": 49152,
        "max_evidence_chars": 56000,
        "think": True,
    },
    {
        "id": "24gb-lfm2.5-8b-bf16",
        "vram_gb": 24,
        "label": "LFM 2.5 8B BF16 — Unquantized (32k ctx)",
        "match_prefixes": ("lfm2.5:8b-a1b-bf16",),
        "allow_fp16": True,
        "num_ctx": 32768,
        "max_evidence_chars": 48000,
    },
    {
        "id": "24gb-qwen3-32b",
        "vram_gb": 24,
        "label": "Qwen 3 32B — Heavyweight Reasoning (32k ctx)",
        "match_prefixes": ("qwen3:32b", "qwen2.5:32b"),
        "num_ctx": 32768,
        "max_evidence_chars": 48000,
        "think": True,
    },
    {
        "id": "24gb-qwen3-30b-a3b",
        "vram_gb": 24,
        "label": "Qwen 3 30B-A3B MoE — Max Context (64k ctx)",
        "match_prefixes": ("qwen3:30b-a3b", "qwen3:30b"),
        "num_ctx": 65536,
        "max_evidence_chars": 64000,
        "think": True,
    },
    {
        "id": "24gb-gemma3-27b",
        "vram_gb": 24,
        "label": "Gemma 3 27B — Dense Flagship (32k ctx)",
        "match_prefixes": ("gemma3:27b",),
        "num_ctx": 32768,
        "max_evidence_chars": 48000,
    },
    # ---- Optional Dual-Model Profiles (fast utility planner/filter + heavy synthesizer) ----
    {
        "id": "12gb-dual-qwen3-think",
        "vram_gb": 12,
        "label": "[Dual] Qwen3-VL 4B Thinking + {utility} planner (32k ctx)",
        "match_prefixes": ("qwen3-vl:4b-thinking",),
        "utility_prefixes": ("qwen3-vl:4b-instruct", "llama3.2:3b", "gemma2:2b", "lfm2.5:8b-a1b-q4_k_m"),
        "num_ctx": 32768,
        "max_evidence_chars": 32000,
        "think": True,
    },
    {
        "id": "16gb-dual-gpt-oss-20b",
        "vram_gb": 16,
        "label": "[Dual] GPT-OSS 20B + {utility} planner (32k ctx)",
        "match_prefixes": ("gpt-oss:20b",),
        "utility_prefixes": ("qwen3-vl:4b-instruct", "llama3.2:3b", "lfm2.5:8b-a1b-q4_k_m", "gemma2:2b"),
        "num_ctx": 32768,
        "max_evidence_chars": 36000,
        "think": True,
    },
    {
        "id": "24gb-dual-lfm2.5-bf16",
        "vram_gb": 24,
        "label": "[Dual] LFM 2.5 8B BF16 + {utility} planner (32k ctx)",
        "match_prefixes": ("lfm2.5:8b-a1b-bf16",),
        "utility_prefixes": ("qwen3-vl:4b-instruct", "llama3.2:3b", "lfm2.5:8b-a1b-q4_k_m"),
        "num_ctx": 32768,
        "max_evidence_chars": 48000,
        "allow_fp16": True,
    },
    {
        "id": "24gb-dual-qwen3-32b",
        "vram_gb": 24,
        "label": "[Dual] Qwen 3 32B + {utility} planner (32k ctx)",
        "match_prefixes": ("qwen3:32b", "qwen3:30b-a3b"),
        "utility_prefixes": ("qwen3-vl:4b-instruct", "llama3.2:3b", "lfm2.5:8b-a1b-q4_k_m", "gemma2:2b"),
        "num_ctx": 32768,
        "max_evidence_chars": 48000,
        "think": True,
    },
]

UNSAFE_QUANT_SUBSTRINGS = ("bf16", "fp16", "f16", "f32")


def _pick_model(pool: list[str], prefixes: tuple[str, ...], exact_only: bool = False) -> str | None:
    for prefix in prefixes:
        for m in pool:
            if m.lower() == prefix.lower():
                return m
        if not exact_only:
            for m in pool:
                if m.lower().startswith(prefix.lower()):
                    return m
    return None


def match_installed_profiles(installed_models: list[str], vram_gb: int | None = None) -> list[dict]:
    """Return installed profiles, optionally filtered to a specific VRAM tier (8/12/16/24)."""
    safe_models = [
        m for m in installed_models if not any(u in m.lower() for u in UNSAFE_QUANT_SUBSTRINGS)
    ]
    matched: list[dict] = []
    for prof in MODEL_PROFILES:
        if vram_gb is not None and prof["vram_gb"] != vram_gb:
            continue
        pool = installed_models if prof.get("allow_fp16") else safe_models
        exact_only = bool(prof.get("exact_only", False))
        chosen_tag = _pick_model(pool, prof["match_prefixes"], exact_only=exact_only)
        if not chosen_tag:
            continue
        utility_tag = None
        if prof.get("utility_prefixes"):
            utility_tag = _pick_model(safe_models, prof["utility_prefixes"], exact_only=False)
            if not utility_tag:
                continue
        label = prof["label"].format(utility=utility_tag) if utility_tag else prof["label"]
        entry = {
            "id": prof["id"],
            "vram_gb": prof["vram_gb"],
            "label": label,
            "model": chosen_tag,
            "num_ctx": prof["num_ctx"],
            "max_evidence_chars": prof["max_evidence_chars"],
            "think": bool(prof.get("think", False)),
        }
        if utility_tag:
            entry["utility_model"] = utility_tag
        matched.append(entry)
    return matched


def resolve_profile(depth: str, custom: dict[str, int] | None = None) -> dict[str, int]:
    base = dict(DEPTH_PROFILES.get(depth, DEPTH_PROFILES["standard"]))
    if depth == "custom" and custom:
        for key, (lo, hi) in CUSTOM_LIMITS.items():
            if key in custom and custom[key] is not None:
                base[key] = max(lo, min(hi, int(custom[key])))
        base["results_per_query"] = max(5, min(10, base["max_sources"]))
    return base


def get_settings() -> Settings:
    s = Settings()
    s.reports_dir.mkdir(parents=True, exist_ok=True)
    s.workspace_dir.mkdir(parents=True, exist_ok=True)
    s.cache_dir.mkdir(parents=True, exist_ok=True)
    return s
