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

    # Strict budgets to stay fast inside 8 GB VRAM (16k ctx)
    fetch_timeout_s: float = 12.0
    max_chars_per_source: int = 5000
    max_total_evidence_chars: int = 24000


DEPTH_PROFILES: dict[str, dict[str, int]] = {
    "fast": {"queries": 2, "results_per_query": 5, "max_sources": 4, "rounds": 1, "chars_per_source": 4500},
    "standard": {"queries": 3, "results_per_query": 6, "max_sources": 6, "rounds": 2, "chars_per_source": 5000},
    "deep": {"queries": 4, "results_per_query": 8, "max_sources": 10, "rounds": 2, "chars_per_source": 5000},
}

# Hard upper/lower bounds for Custom depth (protects 8 GB VRAM KV cache & local SearXNG)
CUSTOM_LIMITS: dict[str, tuple[int, int]] = {
    "queries": (1, 6),
    "max_sources": (1, 15),
    "rounds": (1, 3),
    "chars_per_source": (1000, 6000),
}


# Curated 8 GB VRAM-safe model profiles (Windows 11 ~7.4 GB usable after DWM).
# Only profiles whose model is actually installed in Ollama are shown in the UI.
# BF16/FP16 tags are explicitly excluded so a 16 GB checkpoint is never auto-picked.
MODEL_PROFILES: list[dict] = [
    {
        "id": "gemma4-e4b",
        "label": "Gemma 4 E4B — Balanced RAG (16k ctx)",
        "match_prefixes": ("gemma4:e4b",),
        "num_ctx": 16384,
        "max_evidence_chars": 24000,
    },
    {
        "id": "qwen3.5-9b",
        "label": "Qwen 3.5 9B — Max Reasoning (10k ctx)",
        "match_prefixes": ("qwen3.5:9b",),
        "num_ctx": 10240,
        "max_evidence_chars": 16000,
    },
    {
        "id": "ministral-3-8b",
        "label": "Ministral 3 8B — Fast Dense (16k ctx)",
        "match_prefixes": ("ministral-3:8b", "ministral:8b"),
        "num_ctx": 16384,
        "max_evidence_chars": 24000,
    },
    {
        "id": "qwen3.5-4b",
        "label": "Qwen 3.5 4B — Long Context (24k ctx)",
        "match_prefixes": ("qwen3.5:4b",),
        "num_ctx": 24576,
        "max_evidence_chars": 30000,
    },
    {
        "id": "lfm2.5-8b",
        "label": "LFM 2.5 8B MoE — Ultra Fast (16k ctx)",
        "match_prefixes": ("lfm2.5:8b",),
        "num_ctx": 16384,
        "max_evidence_chars": 22000,
    },
    {
        "id": "gemma4-e2b",
        "label": "Gemma 4 E2B — Compact (16k ctx)",
        "match_prefixes": ("gemma4:e2b",),
        "num_ctx": 16384,
        "max_evidence_chars": 22000,
    },
    {
        "id": "qwen3-8b",
        "label": "Qwen 3 8B — Legacy Balanced (16k ctx)",
        "match_prefixes": ("qwen3:8b",),
        "num_ctx": 16384,
        "max_evidence_chars": 22000,
    },
    {
        "id": "llama3.1-8b",
        "label": "Llama 3.1 8B — Stable Classic (12k ctx)",
        "match_prefixes": ("llama3.1:8b",),
        "num_ctx": 12288,
        "max_evidence_chars": 18000,
    },
    {
        "id": "mistral-7b",
        "label": "Mistral 7B — Classic (12k ctx)",
        "match_prefixes": ("mistral:7b",),
        "num_ctx": 12288,
        "max_evidence_chars": 18000,
    },
]

UNSAFE_QUANT_SUBSTRINGS = ("bf16", "fp16", "f16", "f32")


def match_installed_profiles(installed_models: list[str]) -> list[dict]:
    """Return only profiles whose model is installed in Ollama (ignoring fp16/bf16 tags)."""
    safe_models = [
        m for m in installed_models if not any(u in m.lower() for u in UNSAFE_QUANT_SUBSTRINGS)
    ]
    matched: list[dict] = []
    for prof in MODEL_PROFILES:
        chosen_tag = None
        for prefix in prof["match_prefixes"]:
            # Prefer exact match first, then prefix match (e.g. lfm2.5:8b before lfm2.5:8b-a1b-q4_K_M)
            for m in safe_models:
                if m.lower() == prefix.lower():
                    chosen_tag = m
                    break
            if chosen_tag:
                break
            for m in safe_models:
                if m.lower().startswith(prefix.lower()):
                    chosen_tag = m
                    break
            if chosen_tag:
                break
        if chosen_tag:
            matched.append(
                {
                    "id": prof["id"],
                    "label": prof["label"],
                    "model": chosen_tag,
                    "num_ctx": prof["num_ctx"],
                    "max_evidence_chars": prof["max_evidence_chars"],
                }
            )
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
