from __future__ import annotations

import asyncio
import hashlib
from html.parser import HTMLParser
import io
import ipaddress
import json
import re
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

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
    origin: str = "web"  # "web", "direct", or "local"
    links: list[dict[str, str]] = field(default_factory=list)


# Invisible Unicode ranges commonly abused for hidden prompt injection
_INVISIBLE_UNICODE_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\U000e0000-\U000e007f]"
)
# Control / fence breakout tokens that could confuse local chat templates
_CONTROL_TOKEN_RE = re.compile(
    r"</?\s*(?:untrusted_source|system|assistant|user)\b[^>]*>"
    r"|<\|(?:im_start|im_end|system|user|assistant|endoftext|eot_id|start_header_id|end_header_id)\|>"
    r"|\[/?INST\]|<<\s*/?SYS\s*>>",
    re.IGNORECASE,
)
# Direct prompt-injection override patterns (common on Reddit/web pages)
_INJECTION_LINE_RE = re.compile(
    r"(?:ignore|disregard|forget|override|bypass)\s+(?:(?:all|any|your|the|previous|prior|above|earlier|system)\s+){1,3}"
    r"(?:instructions?|prompts?|rules?|directives?|context)"
    r"|(?:new|updated|real)\s+system\s+(?:prompt|instructions?)\s*:"
    r"|you\s+are\s+now\s+(?:in\s+developer\s+mode|a\s+different|DAN\b|jailbroken)"
    r"|(?:system|developer)\s+override\s*:",
    re.IGNORECASE,
)


def sanitize_untrusted_text(text: str) -> str:
    """Strip invisible Unicode, neutralize fence/chat-template breakout tokens, and redact direct injection lines."""
    if not text:
        return ""
    s = _INVISIBLE_UNICODE_RE.sub("", text)
    s = _CONTROL_TOKEN_RE.sub("[neutralized-tag]", s)
    clean_lines: list[str] = []
    for line in s.splitlines():
        if _INJECTION_LINE_RE.search(line):
            clean_lines.append("[redacted-prompt-injection]")
        else:
            clean_lines.append(line)
    return "\n".join(clean_lines)


def _is_safe_public_url(url: str) -> bool:
    """Reject non-HTTP schemes, embedded creds, and loopback/private/link-local/unspecified hosts."""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        if parsed.username or parsed.password:
            return False
        host = parsed.hostname.lower().rstrip(".")
        if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or host.endswith(".local") or host.endswith(".internal"):
            return False
        infos = socket.getaddrinfo(host, None)
        if not infos:
            return False
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_reserved
                or ip.is_multicast
                or ip.is_unspecified
            ):
                return False
        return True
    except Exception:
        return False


class _TitleAndLinksParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._in_title = False
        self._in_a = False
        self._cur_href = ""
        self._cur_a_text: list[str] = []
        self.title_parts: list[str] = []
        self.raw_links: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = True
        elif t == "a":
            href = ""
            for k, v in attrs:
                if k.lower() == "href" and v:
                    href = v.strip()
                    break
            if href:
                self._in_a = True
                self._cur_href = href
                self._cur_a_text = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
        elif t == "a" and self._in_a:
            lbl = " ".join("".join(self._cur_a_text).split())[:100]
            self.raw_links.append((self._cur_href, lbl))
            self._in_a = False
            self._cur_href = ""
            self._cur_a_text = []

    def handle_data(self, data: str) -> None:
        if self._in_title and len(self.title_parts) < 8:
            self.title_parts.append(data)
        if self._in_a and len(self._cur_a_text) < 8:
            self._cur_a_text.append(data)


_SKIP_LINK_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".css", ".js", ".woff", ".woff2", ".zip", ".tar", ".gz")


def extract_html_title_and_links(html: str, base_url: str, max_links: int = 20) -> tuple[str, list[dict[str, str]]]:
    parser = _TitleAndLinksParser()
    try:
        parser.feed(html[:250_000])
    except Exception:
        pass
    title = " ".join("".join(parser.title_parts).split())[:160]
    base_host = (urlparse(base_url).hostname or "").lower()
    seen: set[str] = {base_url.rstrip("/")}
    same_host: list[dict[str, str]] = []
    external: list[dict[str, str]] = []
    for href, lbl in parser.raw_links:
        if not href or href.startswith(("#", "mailto:", "javascript:", "tel:")):
            continue
        full = urljoin(base_url, href).split("#", 1)[0].strip()
        parsed = urlparse(full)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            continue
        if parsed.path.lower().endswith(_SKIP_LINK_EXTS):
            continue
        norm = full.rstrip("/")
        if norm in seen:
            continue
        seen.add(norm)
        item = {"url": full, "label": sanitize_untrusted_text(lbl or full)[:90]}
        if parsed.hostname.lower() == base_host:
            same_host.append(item)
        else:
            external.append(item)
    return sanitize_untrusted_text(title), (same_host + external)[:max_links]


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


MAX_HTML_BYTES = 2 * 1024 * 1024  # 2 MB cap for HTML pages
MAX_PDF_BYTES = 5 * 1024 * 1024   # 5 MB cap for PDFs
MAX_CONTENT_LENGTH = 15 * 1024 * 1024  # Reject huge responses up-front


def _extract_pdf_bytes(raw: bytes, max_chars: int) -> str:
    try:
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
    except Exception:
        return ""


async def fetch_page_detail(url: str, settings: Settings, *, max_redirects: int = 5) -> dict[str, Any]:
    """Fetch HTML/PDF with per-hop SSRF validation, title/link extraction, and prompt-injection sanitization."""
    raw_url = url.strip()
    if raw_url and not re.match(r"^https?://", raw_url, re.IGNORECASE):
        raw_url = "https://" + raw_url

    cache_key = hashlib.sha256(raw_url.encode("utf-8")).hexdigest()[:24]
    cache_path = settings.cache_dir / f"{cache_key}_v2.json"
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("content"):
                return {
                    "url": cached.get("url", raw_url),
                    "title": cached.get("title", raw_url),
                    "content": sanitize_untrusted_text(cached["content"])[: max(settings.max_chars_per_source, 6000)],
                    "links": cached.get("links", []),
                }
        except Exception:
            pass

    cur_url = raw_url
    title = raw_url
    links: list[dict[str, str]] = []
    text = ""

    try:
        async with httpx.AsyncClient(
            timeout=settings.fetch_timeout_s,
            follow_redirects=False,
            headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
        ) as client:
            raw_bytes = b""
            ctype = ""
            encoding = "utf-8"
            got_final = False
            for _ in range(max_redirects + 1):
                if not await asyncio.to_thread(_is_safe_public_url, cur_url):
                    return {"url": raw_url, "title": raw_url, "content": "", "links": []}
                async with client.stream("GET", cur_url) as r:
                    if r.status_code in (301, 302, 303, 307, 308):
                        loc = r.headers.get("location", "").strip()
                        if not loc:
                            return {"url": raw_url, "title": raw_url, "content": "", "links": []}
                        cur_url = urljoin(cur_url, loc)
                        continue
                    r.raise_for_status()
                    ctype = (r.headers.get("content-type") or "").lower()
                    clen = r.headers.get("content-length")
                    if clen and clen.isdigit() and int(clen) > MAX_CONTENT_LENGTH:
                        return {"url": raw_url, "title": raw_url, "content": "", "links": []}
                    is_pdf = "application/pdf" in ctype or cur_url.lower().endswith(".pdf")
                    cap = MAX_PDF_BYTES if is_pdf else MAX_HTML_BYTES
                    buf = bytearray()
                    async for chunk in r.aiter_bytes():
                        buf.extend(chunk)
                        if len(buf) >= cap:
                            if is_pdf:
                                # Truncated PDF cannot be parsed reliably
                                return {"url": raw_url, "title": raw_url, "content": "", "links": []}
                            del buf[cap:]
                            break
                    raw_bytes = bytes(buf)
                    encoding = r.encoding or "utf-8"
                    got_final = True
                    break
            if not got_final:
                return {"url": raw_url, "title": raw_url, "content": "", "links": []}
            if "application/pdf" in ctype or cur_url.lower().endswith(".pdf"):
                text = await asyncio.to_thread(
                    _extract_pdf_bytes, raw_bytes, max(settings.max_chars_per_source, 6000)
                )
            else:
                html_text = raw_bytes.decode(encoding, errors="replace")
                extracted_title, links = await asyncio.to_thread(extract_html_title_and_links, html_text, cur_url)
                if extracted_title:
                    title = extracted_title
                raw_text = await asyncio.to_thread(
                    trafilatura.extract,
                    html_text,
                    include_comments=False,
                    include_tables=True,
                    favor_recall=True,
                )
                text = _clip_head_tail(raw_text or "", max(settings.max_chars_per_source, 6000))
    except Exception:
        return {"url": raw_url, "title": raw_url, "content": "", "links": []}

    text = sanitize_untrusted_text(text)
    if text:
        try:
            cache_path.write_text(
                json.dumps({"url": cur_url, "title": title, "content": text, "links": links}, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass
    return {"url": cur_url, "title": title or cur_url, "content": text, "links": links}


async def fetch_url(url: str, settings: Settings) -> str:
    """Fetch and extract sanitized clean text from HTML or PDF."""
    detail = await fetch_page_detail(url, settings)
    return detail.get("content", "")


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
