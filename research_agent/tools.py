from __future__ import annotations

import asyncio
import hashlib
import io
import ipaddress
import json
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import trafilatura
from pypdf import PdfReader

from .config import Settings

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


@dataclass
class SearchHit:
    title: str
    url: str
    snippet: str
    engine: str = ""


@dataclass
class SourceDoc:
    index: int
    title: str
    url: str
    content: str
    origin: str = "web"  # "web" or "local"


def _is_safe_public_url(url: str) -> bool:
    """Reject non-HTTP schemes and loopback/private/link-local hosts."""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        host = parsed.hostname.lower()
        if host in ("localhost", "127.0.0.1", "::1"):
            return False
        infos = socket.getaddrinfo(host, None)
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False
        return True
    except Exception:
        return False


async def searxng_health(settings: Settings) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            r = await client.get(f"{settings.searxng_url}/healthz")
            if r.status_code == 200:
                return {"ok": True, "url": settings.searxng_url}
            return {"ok": False, "url": settings.searxng_url, "status": r.status_code}
    except Exception as e:
        return {"ok": False, "url": settings.searxng_url, "error": str(e)}


async def web_search(
    query: str,
    settings: Settings,
    max_results: int = 6,
) -> tuple[list[SearchHit], str]:
    """Run ddgs (general web) + local SearXNG (Wikipedia, arXiv, Semantic Scholar, Crossref, GitHub, SO) in parallel."""

    async def _searx_query() -> list[SearchHit]:
        out: list[SearchHit] = []
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                r = await client.get(
                    f"{settings.searxng_url}/search",
                    params={
                        "q": query,
                        "format": "json",
                        "language": "en",
                        "categories": "general,science,it",
                    },
                )
                if r.status_code == 200:
                    for item in r.json().get("results", []):
                        url = item.get("url", "").strip()
                        parsed = urlparse(url)
                        if not url or parsed.scheme not in ("http", "https") or not parsed.netloc:
                            continue
                        out.append(
                            SearchHit(
                                title=(item.get("title") or url).strip(),
                                url=url,
                                snippet=(item.get("content") or "").strip()[:400],
                                engine=",".join(item.get("engines", [])[:2]) or "searxng",
                            )
                        )
                        if len(out) >= max_results:
                            break
        except Exception:
            pass
        return out

    def _ddg_sync() -> list[SearchHit]:
        try:
            from ddgs import DDGS
        except ImportError:
            return []
        out: list[SearchHit] = []
        try:
            with DDGS() as ddgs:
                for item in ddgs.text(query, max_results=max_results):
                    url = (item.get("href") or item.get("url") or "").strip()
                    parsed = urlparse(url)
                    if not url or parsed.scheme not in ("http", "https") or not parsed.netloc:
                        continue
                    out.append(
                        SearchHit(
                            title=(item.get("title") or url).strip(),
                            url=url,
                            snippet=(item.get("body") or "").strip()[:400],
                            engine="ddgs",
                        )
                    )
        except Exception:
            return []
        return out

    ddg_hits, searx_hits = await asyncio.gather(asyncio.to_thread(_ddg_sync), _searx_query())

    # Interleave general web (ddgs) and technical/academic (SearXNG), weighting general web 2:1
    hits: list[SearchHit] = []
    seen: set[str] = set()
    di = si = 0
    while len(hits) < max_results and (di < len(ddg_hits) or si < len(searx_hits)):
        for _ in range(2):
            if di < len(ddg_hits) and len(hits) < max_results:
                h = ddg_hits[di]
                di += 1
                if h.url not in seen:
                    seen.add(h.url)
                    hits.append(h)
        if si < len(searx_hits) and len(hits) < max_results:
            h = searx_hits[si]
            si += 1
            if h.url not in seen:
                seen.add(h.url)
                hits.append(h)

    if not hits:
        return [], "none"
    has_ddg = any(h.engine == "ddgs" for h in hits)
    has_sx = any(h.engine != "ddgs" for h in hits)
    backend = "searxng+ddgs" if (has_ddg and has_sx) else ("ddgs" if has_ddg else "searxng")
    return hits, backend


def _clip_head_tail(text: str, limit: int) -> str:
    """Keep first 80% and last 20% of long pages so author/footer/conclusion sections aren't lost."""
    text = text.strip()
    if len(text) <= limit:
        return text
    head = int(limit * 0.80)
    tail = limit - head - 7
    return f"{text[:head].rstrip()}\n[...]\n{text[-tail:].lstrip()}"


def _extract_pdf_bytes(raw: bytes, max_chars: int) -> str:
    reader = PdfReader(io.BytesIO(raw))
    chunks: list[str] = []
    total = 0
    for page in reader.pages[:20]:
        text = (page.extract_text() or "").strip()
        if text:
            chunks.append(text)
            total += len(text)
            if total >= max_chars * 2:
                break
    return _clip_head_tail("\n\n".join(chunks), max_chars)


async def fetch_url(url: str, settings: Settings) -> str:
    """Fetch and extract clean text from HTML or PDF with simple disk caching."""
    cache_key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
    cache_path = settings.cache_dir / f"{cache_key}.json"
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("content"):
                return cached["content"][: settings.max_chars_per_source]
        except Exception:
            pass

    if not await asyncio.to_thread(_is_safe_public_url, url):
        return ""

    try:
        async with httpx.AsyncClient(
            timeout=settings.fetch_timeout_s,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
        ) as client:
            r = await client.get(url)
            r.raise_for_status()
            ctype = (r.headers.get("content-type") or "").lower()
            if "application/pdf" in ctype or url.lower().endswith(".pdf"):
                text = await asyncio.to_thread(
                    _extract_pdf_bytes, r.content, settings.max_chars_per_source
                )
            else:
                text = await asyncio.to_thread(
                    trafilatura.extract,
                    r.text,
                    include_comments=False,
                    include_tables=True,
                    favor_recall=True,
                )
                text = _clip_head_tail(text or "", max(settings.max_chars_per_source, 6000))
    except Exception:
        return ""

    if text:
        try:
            cache_path.write_text(
                json.dumps({"url": url, "content": text}, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass
    return text


def load_workspace_docs(settings: Settings, start_index: int = 1) -> list[SourceDoc]:
    """Load optional local .txt, .md, and .pdf files dropped into workspace/."""
    docs: list[SourceDoc] = []
    idx = start_index
    for path in sorted(settings.workspace_dir.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        ext = path.suffix.lower()
        text = ""
        try:
            if ext in (".txt", ".md", ".csv", ".json"):
                text = path.read_text(encoding="utf-8", errors="ignore").strip()
            elif ext == ".pdf":
                text = _extract_pdf_bytes(path.read_bytes(), settings.max_chars_per_source)
        except Exception:
            continue
        if text:
            docs.append(
                SourceDoc(
                    index=idx,
                    title=f"[Local] {path.name}",
                    url=f"workspace/{path.name}",
                    content=text[: settings.max_chars_per_source],
                    origin="local",
                )
            )
            idx += 1
    return docs
