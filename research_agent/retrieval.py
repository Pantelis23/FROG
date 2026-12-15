"""Pure-Python Okapi BM25 chunker, query-focused excerpt selector, and citation grounding."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "has", "have", "in", "into", "is", "it", "its", "of", "on", "or", "that",
        "the", "their", "there", "these", "they", "this", "to", "was", "were",
        "what", "when", "where", "which", "who", "will", "with", "would", "can",
        "could", "should", "about", "how", "why", "does", "do", "did", "not",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_+#.-]*", re.IGNORECASE)
_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s+(.+?)\s*$|={2,4}\s*(.+?)\s*={2,4}\s*$|\[(Page\s+\d+)\]\s*$)"
)


@dataclass
class TextChunk:
    index: int
    section: str
    text: str


def tokenize(text: str) -> list[str]:
    """Extract lowercase technical & prose tokens, stripping common stopwords."""
    out: list[str] = []
    for raw in _TOKEN_RE.findall((text or "").lower()):
        tok = raw.strip(".-")
        if len(tok) < 2 or tok in _STOPWORDS:
            continue
        out.append(tok)
    return out


def chunk_document(text: str, chunk_chars: int = 650, overlap_chars: int = 120) -> list[TextChunk]:
    """Split text into heading-aware overlapping chunks."""
    clean = (text or "").strip()
    if not clean:
        return []
    if len(clean) <= chunk_chars:
        return [TextChunk(index=0, section="", text=clean)]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", clean) if p.strip()]
    chunks: list[TextChunk] = []
    cur_section = ""
    buf: list[str] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len
        if not buf:
            return
        body = "\n\n".join(buf).strip()
        if body:
            chunks.append(TextChunk(index=len(chunks), section=cur_section, text=body))
        if overlap_chars > 0 and body:
            tail = body[-overlap_chars:].lstrip()
            buf = [tail] if tail else []
            buf_len = len(tail)
        else:
            buf = []
            buf_len = 0

    for para in paragraphs:
        first_line = para.splitlines()[0].strip()
        hm = _HEADING_RE.match(first_line)
        if hm:
            heading = (hm.group(1) or hm.group(2) or hm.group(3) or "").strip()
            if heading and len(para.splitlines()) == 1:
                if buf_len >= chunk_chars // 2:
                    flush()
                cur_section = heading[:80]
                continue
            elif heading:
                cur_section = heading[:80]

        if len(para) > chunk_chars:
            if buf:
                flush()
            step = max(120, chunk_chars - overlap_chars)
            for pos in range(0, len(para), step):
                piece = para[pos : pos + chunk_chars].strip()
                if piece:
                    chunks.append(TextChunk(index=len(chunks), section=cur_section, text=piece))
                if pos + chunk_chars >= len(para):
                    break
            buf = []
            buf_len = 0
            continue

        if buf and buf_len + len(para) + 2 > chunk_chars:
            flush()
        buf.append(para)
        buf_len += len(para) + 2

    if buf:
        body = "\n\n".join(buf).strip()
        if body and (not chunks or body != chunks[-1].text):
            chunks.append(TextChunk(index=len(chunks), section=cur_section, text=body))

    return chunks


def bm25_rank_chunks(
    chunks: list[TextChunk],
    query: str,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[float, TextChunk]]:
    """Score chunks against query using Okapi BM25 with section-title boost."""
    if not chunks:
        return []
    q_terms = tokenize(query)
    if not q_terms:
        return [(0.0, c) for c in chunks]

    doc_tokens = [tokenize(c.text) for c in chunks]
    sec_tokens = [set(tokenize(c.section)) for c in chunks]
    n_docs = len(chunks)
    avgdl = sum(len(dt) for dt in doc_tokens) / max(n_docs, 1) or 1.0

    df: Counter[str] = Counter()
    tfs: list[Counter[str]] = []
    for dt in doc_tokens:
        tf = Counter(dt)
        tfs.append(tf)
        for term in tf:
            df[term] += 1

    q_unique = list(dict.fromkeys(q_terms))
    scored: list[tuple[float, TextChunk]] = []
    for idx, chunk in enumerate(chunks):
        tf = tfs[idx]
        dl = len(doc_tokens[idx]) or 1
        score = 0.0
        for term in q_unique:
            f = tf.get(term, 0)
            if f > 0:
                idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * ((f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * (dl / avgdl))))
            if term in sec_tokens[idx]:
                score += 0.6
        scored.append((score, chunk))

    scored.sort(key=lambda pair: (-pair[0], pair[1].index))
    return scored


def select_relevant_excerpts(text: str, query: str, max_chars: int) -> str:
    """Select the highest-BM25 passages from a long document, preserving lead context & original order."""
    clean = (text or "").strip()
    if len(clean) <= max_chars:
        return clean

    chunks = chunk_document(clean, chunk_chars=min(650, max(250, max_chars // 4)), overlap_chars=80)
    if len(chunks) <= 1:
        return clean[:max_chars]

    ranked = bm25_rank_chunks(chunks, query)
    chosen: dict[int, TextChunk] = {}
    used = 0

    # Always keep the lead chunk (chunk 0) for entity/context grounding (up to 35% of budget)
    lead = chunks[0]
    lead_budget = int(max_chars * 0.35)
    lead_text = lead.text[:lead_budget]
    chosen[0] = TextChunk(index=0, section=lead.section, text=lead_text)
    used += len(lead_text) + 12

    for score, ch in ranked:
        if ch.index in chosen:
            continue
        header_len = len(ch.section) + 14 if ch.section else 0
        if used + len(ch.text) + header_len + 8 > max_chars:
            # If we still have substantial room left, fit a trimmed slice of this top chunk
            rem = max_chars - used - header_len - 8
            if rem >= 180:
                chosen[ch.index] = TextChunk(index=ch.index, section=ch.section, text=ch.text[:rem].rstrip())
                used = max_chars
            continue
        chosen[ch.index] = ch
        used += len(ch.text) + header_len + 8
        if used >= max_chars - 120:
            break

    # Emit selected chunks in original document order
    ordered = [chosen[k] for k in sorted(chosen.keys())]
    parts: list[str] = []
    prev_idx = -1
    for ch in ordered:
        if prev_idx != -1 and ch.index > prev_idx + 1:
            parts.append("[...]")
        prefix = f"[{ch.section}]\n" if ch.section else ""
        parts.append(f"{prefix}{ch.text}")
        prev_idx = ch.index
    return "\n\n".join(parts)[:max_chars]


def find_best_support_snippet(claim_sentence: str, source_text: str, max_chars: int = 280) -> tuple[str, float]:
    """Find the best-matching passage in source_text for a citing sentence (used for citation hover verification)."""
    if not claim_sentence or not source_text:
        return "", 0.0
    chunks = chunk_document(source_text, chunk_chars=max_chars, overlap_chars=60)
    if not chunks:
        return source_text[:max_chars], 0.0
    ranked = bm25_rank_chunks(chunks, claim_sentence)
    best_score, best_chunk = ranked[0]
    snippet = " ".join(best_chunk.text.split())
    if len(snippet) > max_chars:
        snippet = snippet[: max_chars - 1].rstrip() + "…"
    return snippet, round(best_score, 3)
