from __future__ import annotations

import asyncio
from datetime import datetime
from itertools import zip_longest
import json
import re
from pathlib import Path
from typing import Any, AsyncIterator

from .config import OUTPUT_MODES, Settings, resolve_profile
from .llm import OllamaClient, extract_json
from .tools import SearchHit, SourceDoc, fetch_url, load_workspace_docs, web_search


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return (slug[:48] or "research").rstrip("-")


def session_path(settings: Settings, session_id: str) -> Path:
    safe = Path(session_id).name
    return settings.reports_dir / f"{safe}.json"


def load_session(settings: Settings, session_id: str) -> dict[str, Any] | None:
    p = session_path(settings, session_id)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_session(settings: Settings, session: dict[str, Any]) -> Path:
    p = session_path(settings, session["id"])
    p.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def session_to_markdown(session: dict[str, Any]) -> str:
    lines = [
        f"# {session['title']}",
        "",
        f"*Session `{session['id']}` · Model: `{session.get('model', '')}` · Updated: {session.get('updated_at', '')}*",
        "",
    ]
    for idx, turn in enumerate(session.get("turns", []), 1):
        if idx > 1:
            lines.append("\n---\n")
            lines.append(f"## Follow-up {idx - 1}: {turn['question']}\n")
        lines.append(turn.get("answer", ""))
    sources = session.get("sources", [])
    if sources:
        lines.append("\n\n## All Session Sources\n")
        for s in sources:
            if s.get("origin") == "local":
                lines.append(f"- **[{s['index']}]** {s['title']} (`{s['url']}`)")
            else:
                lines.append(f"- **[{s['index']}]** [{s['title']}]({s['url']})")
    return "\n".join(lines)


class ResearchAgent:
    """
    Deterministic, VRAM-friendly multi-turn local research pipeline.
    Stages per turn: Plan -> Search -> Fetch/Extract -> Gap Check (rounds 2..R) -> Cited Synthesis.
    """

    def __init__(
        self,
        settings: Settings,
        model: str | None = None,
        num_ctx: int | None = None,
        max_evidence_chars: int | None = None,
        think: bool = False,
    ):
        self.settings = settings
        self.llm = OllamaClient(settings, model=model, num_ctx=num_ctx)
        self.max_evidence_chars = max_evidence_chars or settings.max_total_evidence_chars
        self.think = think

    async def _plan_queries(
        self,
        question: str,
        n_queries: int,
        history: list[dict[str, Any]] | None = None,
    ) -> list[str]:
        ctx_block = ""
        if history:
            recent = history[-3:]
            ctx_lines = [
                f"Previous Q: {t['question']}\nPrevious A (excerpt): {t['answer'][:350].replace(chr(10), ' ')}"
                for t in recent
            ]
            past_qs = [q for t in history for q in t.get("queries", [])]
            ctx_block = "Prior conversation context:\n" + "\n---\n".join(ctx_lines) + "\n\n"
            if past_qs:
                ctx_block += (
                    "Queries ALREADY searched (DO NOT repeat these — use new angles, exact quotes, "
                    "or specific sites like github, linkedin, zenodo, arxiv, docs):\n- "
                    + "\n- ".join(past_qs[-10:])
                    + "\n\n"
                )

        today = datetime.now().strftime("%Y-%m-%d")
        year = today[:4]
        prompt = (
            f"Current date: {today} (year {year}).\n"
            f"{ctx_block}"
            f"Break the user's current research question into {n_queries} concrete, diverse web search queries.\n"
            "If this is a follow-up question, resolve pronouns/references using the prior context and search "
            "specifically for the new details requested.\n"
            f"When the user asks for 'latest', 'recent', 'current', or 'new' information, use {year} (or omit the year) "
            "— NEVER use an outdated year like 2023 or 2024.\n"
            "Return ONLY a JSON object: {\"queries\": [\"query 1\", \"query 2\", ...]}.\n"
            "Keep each query concise (3-10 words), specific, and suitable for a search engine.\n\n"
            f"Current Question: {question}"
        )
        try:
            raw = await self.llm.chat(
                [
                    {"role": "system", "content": "You output strict JSON only."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                json_mode=True,
            )
            parsed = extract_json(raw)
            queries = parsed.get("queries", []) if isinstance(parsed, dict) else parsed
            clean = [str(q).strip() for q in queries if str(q).strip()]
            if clean:
                return clean[:n_queries]
        except Exception:
            pass
        return [question]

    async def _gap_check_queries(
        self, question: str, sources: list[SourceDoc], n_queries: int = 2
    ) -> list[str]:
        summary = "\n".join(
            f"[{s.index}] {s.title} ({s.url}): {s.content[:320].replace(chr(10), ' ')}"
            for s in sources[-10:]
        )
        today = datetime.now().strftime("%Y-%m-%d")
        year = today[:4]
        prompt = (
            f"Current date: {today} (year {year}).\n"
            "Given the current research question and the sources gathered so far, identify what key facts, "
            "numbers, or counter-perspectives are still missing.\n"
            f"If generating queries for 'latest' or 'recent' developments, use {year} — never outdated years like 2023/2024.\n"
            f"Return ONLY JSON: {{\"sufficient\": true/false, \"follow_up_queries\": [up to {n_queries} queries]}}.\n\n"
            f"Question: {question}\n\nSources so far:\n{summary}"
        )
        try:
            raw = await self.llm.chat(
                [
                    {"role": "system", "content": "You output strict JSON only."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                json_mode=True,
            )
            parsed = extract_json(raw)
            if isinstance(parsed, dict):
                if parsed.get("sufficient") is True:
                    return []
                qs = [str(q).strip() for q in parsed.get("follow_up_queries", []) if str(q).strip()]
                return qs[:n_queries]
        except Exception:
            pass
        return []

    async def _search_and_fetch(
        self,
        queries: list[str],
        seen_urls: set[str],
        start_index: int,
        max_new_sources: int,
        results_per_query: int,
        chars_per_source: int,
    ) -> tuple[list[SourceDoc], list[SearchHit], str]:
        search_tasks = [web_search(q, self.settings, max_results=results_per_query) for q in queries]
        results = await asyncio.gather(*search_tasks)

        hits: list[SearchHit] = []
        backend_used = "searxng"
        batches: list[list[SearchHit]] = []
        for batch, backend in results:
            backend_used = backend
            batches.append(batch)

        # Round-robin interleave across queries so no single query starves the others
        for row in zip_longest(*batches):
            for h in row:
                if h is not None and h.url not in seen_urls:
                    seen_urls.add(h.url)
                    hits.append(h)

        candidates = hits[: max_new_sources + 4]
        fetched_texts = await asyncio.gather(*(fetch_url(h.url, self.settings) for h in candidates))

        docs: list[SourceDoc] = []
        idx = start_index
        for hit, text in zip(candidates, fetched_texts):
            body = (text.strip() or hit.snippet.strip())[:chars_per_source]
            if len(body) < 80:
                continue
            docs.append(SourceDoc(index=idx, title=hit.title, url=hit.url, content=body))
            idx += 1
            if len(docs) >= max_new_sources:
                break
        return docs, hits, backend_used

    async def _filter_sources(
        self,
        question: str,
        candidates: list[SourceDoc],
        history: list[dict[str, Any]] | None = None,
    ) -> tuple[list[SourceDoc], int]:
        """Drop off-topic or wrong-entity sources (e.g. different person with same first name) before synthesis."""
        if len(candidates) <= 1:
            return candidates, 0
        ctx = ""
        if history:
            ctx = f"Thread topic: {history[0]['question']}\n"
        listing = "\n".join(
            f"[{s.index}] Title: {s.title} | URL: {s.url} | Excerpt: {s.content[:500].replace(chr(10), ' ')}"
            for s in candidates
        )
        today = datetime.now().strftime("%Y-%m-%d")
        prompt = (
            f"Current date: {today}.\n"
            f"{ctx}Current question: {question}\n\n"
            "Inspect each candidate source. KEEP any source that is relevant to the topic, project, or entity "
            "(including About pages, GitHub repositories, documentation, profiles, or related ecosystem pages).\n"
            "ONLY set keep=false when a source is CLEARLY one of the following:\n"
            "- About a DIFFERENT person/company/product that merely shares a first name or partial name.\n"
            "- Completely unrelated topic or generic spam.\n"
            "- Always keep local workspace files ([Local]).\n"
            "When in doubt, KEEP the source.\n"
            "Return ONLY JSON: {\"decisions\": [{\"index\": 1, \"keep\": true/false, \"reason\": \"short reason\"}]}.\n\n"
            f"Candidates:\n{listing}"
        )
        try:
            raw = await self.llm.chat(
                [
                    {"role": "system", "content": "You are a strict fact-checking source filter. Output JSON only."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                json_mode=True,
            )
            parsed = extract_json(raw)
            keep_ids: set[int] = set()
            if isinstance(parsed, dict) and isinstance(parsed.get("decisions"), list):
                for item in parsed["decisions"]:
                    if isinstance(item, dict) and item.get("keep") is True and "index" in item:
                        keep_ids.add(int(item["index"]))
            elif isinstance(parsed, dict) and isinstance(parsed.get("keep"), list):
                keep_ids = {int(x) for x in parsed["keep"]}
            kept = [s for s in candidates if s.origin == "local" or s.index in keep_ids]
            if kept:
                return kept, len(candidates) - len(kept)
        except Exception:
            pass
        return candidates, 0

    def _build_evidence_block(
        self,
        all_sources: list[SourceDoc],
        turn_source_indices: set[int],
        chars_per_source: int,
    ) -> str:
        # Prioritize this turn's newly fetched sources + local docs, then keep compact excerpts of earlier ones
        budget = min(self.max_evidence_chars, max(8000, len(turn_source_indices) * chars_per_source))
        new_srcs = [s for s in all_sources if s.index in turn_source_indices or s.origin == "local"]
        old_srcs = [s for s in all_sources if s not in new_srcs]

        parts: list[str] = []
        used = 0
        per_new = min(chars_per_source, max(1200, int(budget * 0.78) // max(1, len(new_srcs))))
        for s in new_srcs:
            excerpt = s.content[:per_new].strip()
            parts.append(f"### [{s.index}] {s.title}\nURL: {s.url}\n{excerpt}")
            used += len(excerpt)

        rem = max(0, budget - used)
        if old_srcs and rem > 600:
            per_old = max(400, min(1400, rem // len(old_srcs)))
            for s in old_srcs[-8:]:
                excerpt = s.content[:per_old].strip()
                parts.append(f"### [{s.index}] {s.title} (from earlier turn)\nURL: {s.url}\n{excerpt}")
        return "\n\n".join(parts)

    async def run(
        self,
        question: str,
        *,
        depth: str = "standard",
        custom_config: dict[str, int] | None = None,
        include_workspace: bool = True,
        session_id: str | None = None,
        output_mode: str = "report",
    ) -> AsyncIterator[dict[str, Any]]:
        profile = resolve_profile(depth, custom_config)
        chars_per_source = profile.get("chars_per_source", self.settings.max_chars_per_source)

        # Load existing session or initialize a new one
        session = load_session(self.settings, session_id) if session_id else None
        if session is None:
            now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            sid = f"{now_str}_{_slugify(question)}"
            session = {
                "id": sid,
                "title": question,
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "model": self.llm.model,
                "sources": [],
                "turns": [],
            }
        else:
            session["model"] = self.llm.model

        yield {"type": "session", "session_id": session["id"], "title": session["title"]}

        sources: list[SourceDoc] = [
            SourceDoc(
                index=s["index"],
                title=s["title"],
                url=s["url"],
                content=s["content"],
                origin=s.get("origin", "web"),
            )
            for s in session["sources"]
        ]
        seen_urls: set[str] = {s.url for s in sources}
        turn_new_indices: set[int] = set()
        turn_queries: list[str] = []

        # 0. Load local workspace/ docs once on first turn (or any newly added files)
        if include_workspace:
            local_docs = load_workspace_docs(self.settings, start_index=len(sources) + 1)
            added_local = [d for d in local_docs if d.url not in seen_urls]
            for d in added_local:
                d.index = len(sources) + 1
                seen_urls.add(d.url)
                sources.append(d)
                turn_new_indices.add(d.index)
            if added_local:
                yield {
                    "type": "status",
                    "stage": "workspace",
                    "message": f"Loaded {len(added_local)} local file(s) from workspace/",
                }

        # 1. Plan initial queries (aware of prior turns)
        yield {"type": "status", "stage": "plan", "message": "Planning search queries..."}
        queries = await self._plan_queries(question, profile["queries"], history=session["turns"])
        turn_queries.extend(queries)
        yield {"type": "queries", "round": 1, "queries": queries}

        # 2. Multi-round search + fetch
        turn_budget = profile["max_sources"]
        turn_collected = 0
        total_rounds = profile["rounds"]
        backend = "searxng"

        for rnd in range(1, total_rounds + 1):
            if rnd == 1:
                round_queries = queries
                round_cap = turn_budget if total_rounds == 1 else max(2, turn_budget - (total_rounds - 1) * 2)
            else:
                remaining = turn_budget - turn_collected
                if remaining <= 0 or not sources:
                    break
                yield {
                    "type": "status",
                    "stage": "gap_check",
                    "message": f"Checking evidence gaps (round {rnd}/{total_rounds})...",
                }
                round_queries = await self._gap_check_queries(question, sources, n_queries=min(2, profile["queries"]))
                if not round_queries:
                    break
                turn_queries.extend(round_queries)
                yield {"type": "queries", "round": rnd, "queries": round_queries}
                round_cap = remaining if rnd == total_rounds else max(1, remaining // 2)

            yield {
                "type": "status",
                "stage": "search",
                "message": f"Round {rnd}: searching ({len(round_queries)} queries) and reading pages...",
            }
            new_docs, _, backend = await self._search_and_fetch(
                round_queries,
                seen_urls,
                start_index=len(sources) + 1,
                max_new_sources=round_cap,
                results_per_query=profile["results_per_query"],
                chars_per_source=chars_per_source,
            )
            for d in new_docs:
                sources.append(d)
                turn_new_indices.add(d.index)
            turn_collected += len(new_docs)

            yield {
                "type": "sources",
                "backend": backend,
                "sources": [
                    {"index": s.index, "title": s.title, "url": s.url, "origin": s.origin}
                    for s in sources
                ],
            }

        # 2.5 Filter out wrong-entity / off-topic sources fetched during this turn
        new_turn_docs = [s for s in sources if s.index in turn_new_indices]
        if len(new_turn_docs) > 1:
            yield {"type": "status", "stage": "filter", "message": "Verifying source relevance & entity match..."}
            kept_new, dropped_cnt = await self._filter_sources(question, new_turn_docs, history=session["turns"])
            if dropped_cnt > 0:
                kept_ids = {s.index for s in kept_new}
                sources = [s for s in sources if s.index not in turn_new_indices or s.index in kept_ids]
                # Re-index only the newly added sources cleanly to keep contiguous numbering
                base_count = len(sources) - len(kept_new)
                turn_new_indices = set()
                for offset, s in enumerate(kept_new, 1):
                    s.index = base_count + offset
                    turn_new_indices.add(s.index)
                yield {
                    "type": "status",
                    "stage": "filter",
                    "message": f"Filtered out {dropped_cnt} off-topic / wrong-entity source(s).",
                }
                yield {
                    "type": "sources",
                    "backend": backend,
                    "sources": [
                        {"index": s.index, "title": s.title, "url": s.url, "origin": s.origin}
                        for s in sources
                    ],
                }

        # 3. Synthesize answer with conversation history + verified sources
        yield {
            "type": "status",
            "stage": "synthesize",
            "message": f"Synthesizing answer from {len(sources)} source(s) using {self.llm.model}...",
        }

        if not sources:
            fallback = (
                "No web or local sources could be retrieved. Check that SearXNG "
                f"(`{self.settings.searxng_url}`) or internet access is available."
            )
            yield {"type": "token", "text": fallback}
            yield {"type": "done", "session_id": session["id"]}
            return

        evidence = self._build_evidence_block(sources, turn_new_indices, chars_per_source)
        is_followup = len(session["turns"]) > 0
        mode_key = output_mode if output_mode in OUTPUT_MODES else "report"
        mode_instruction = OUTPUT_MODES[mode_key]["instruction"]
        today = datetime.now().strftime("%Y-%m-%d")
        system_msg = (
            f"You are a rigorous local research assistant. Current date: {today}. "
            "Answer the user's question in clear, structured Markdown "
            "using ONLY the provided sources (and prior turns in this research thread).\n"
            "Strict grounding rules:\n"
            f"- Dates up to {today} are real current/past events, not future speculation.\n"
            "- Cite factual claims inline with bracketed numbers matching the source index, e.g. [1], [2].\n"
            "- NEVER conflate different people, organizations, or projects that merely share a first name or partial name. "
            "If a source appears to be about a different entity, IGNORE it completely.\n"
            "- NEVER merge details from unrelated sources or infer connections not explicitly stated in the text.\n"
            "- If sources disagree or information is missing, state that explicitly—never fabricate or pad facts.\n"
            + (
                "- This is a follow-up question: focus directly on answering the specific follow-up without repeating the entire initial report.\n"
                if is_followup and mode_key == "report"
                else f"- Output format ({mode_key}): {mode_instruction}\n"
            )
            + "- Do NOT append a References list; the application displays the verified Sources automatically."
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_msg}]
        for prev in session["turns"][-4:]:
            messages.append({"role": "user", "content": prev["question"]})
            messages.append({"role": "assistant", "content": prev["answer"][:2500]})
        messages.append(
            {
                "role": "user",
                "content": f"Current Question:\n{question}\n\nVerified Sources:\n{evidence}",
            }
        )

        chunks: list[str] = []
        async for token in self.llm.stream_chat(messages, temperature=0.3, think=self.think):
            chunks.append(token)
            yield {"type": "token", "text": token}

        answer_text = "".join(chunks).strip()

        # Persist updated session
        session["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        session["sources"] = [
            {
                "index": s.index,
                "title": s.title,
                "url": s.url,
                "content": s.content,
                "origin": s.origin,
            }
            for s in sources
        ]
        session["turns"].append(
            {
                "question": question,
                "queries": turn_queries,
                "new_source_indices": sorted(turn_new_indices),
                "answer": answer_text,
                "depth": depth,
                "output_mode": mode_key,
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            }
        )
        save_session(self.settings, session)

        yield {"type": "done", "session_id": session["id"]}
