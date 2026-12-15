from __future__ import annotations

import json
import re
from typing import Any, AsyncIterator

import httpx

from .config import Settings

THINK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.S | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def strip_thinking(text: str) -> str:
    s = THINK_RE.sub("", text or "")
    # Also handle stray </think> when a model omits the opening <think> tag
    if "</think>" in s.lower():
        s = re.split(r"</think>\s*", s, maxsplit=1, flags=re.IGNORECASE)[-1]
    return s.strip()


def _try_json_loads(s: str) -> tuple[bool, Any]:
    try:
        return True, json.loads(s)
    except json.JSONDecodeError:
        fixed = _TRAILING_COMMA_RE.sub(r"\1", s)
        if fixed != s:
            try:
                return True, json.loads(fixed)
            except json.JSONDecodeError:
                pass
    return False, None


def extract_json(text: str) -> Any:
    """Extract first valid JSON object or array from noisy model output cleanly."""
    cleaned = strip_thinking(text)
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    candidates = [fenced.group(1).strip(), cleaned] if fenced else [cleaned]

    decoder = json.JSONDecoder()
    for cand in candidates:
        ok, val = _try_json_loads(cand)
        if ok:
            return val
        fixed = _TRAILING_COMMA_RE.sub(r"\1", cand)
        # Scan every '{' first (prefer objects over stray arrays inside prose), then '['
        for opener in ("{", "["):
            pos = 0
            while True:
                idx = fixed.find(opener, pos)
                if idx == -1:
                    break
                try:
                    val, _ = decoder.raw_decode(fixed, idx)
                    return val
                except json.JSONDecodeError:
                    pos = idx + 1
    raise ValueError(f"Could not parse JSON from model output: {cleaned[:200]!r}")


class OllamaClient:
    def __init__(self, settings: Settings, model: str | None = None, num_ctx: int | None = None):
        self.base_url = settings.ollama_url
        self.model = model or settings.ollama_model
        self.num_ctx = num_ctx or settings.ollama_num_ctx

    async def health(self) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                r = await client.get(f"{self.base_url}/api/tags")
                r.raise_for_status()
                models = [m["name"] for m in r.json().get("models", [])]
                return {"ok": True, "models": models, "default_model": self.model}
        except Exception as e:
            return {"ok": False, "error": str(e), "models": [], "default_model": self.model}

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        json_mode: bool = False,
        think: bool = False,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": think,
            "options": {
                "temperature": temperature,
                "num_ctx": self.num_ctx,
            },
        }
        if json_mode:
            payload["format"] = "json"
        async with httpx.AsyncClient(timeout=180.0) as client:
            r = await client.post(f"{self.base_url}/api/chat", json=payload)
            if r.status_code == 400 and "think" in r.text:
                payload.pop("think", None)
                r = await client.post(f"{self.base_url}/api/chat", json=payload)
            r.raise_for_status()
            return r.json().get("message", {}).get("content", "")

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.3,
        think: bool = False,
        max_think_chars: int = 8000,
    ) -> AsyncIterator[str]:
        options: dict[str, Any] = {
            "temperature": 0.6 if think else temperature,
            "num_ctx": self.num_ctx,
            "repeat_penalty": 1.18 if think else 1.1,
            "repeat_last_n": 128,
        }
        if think:
            options["top_p"] = 0.95
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "think": think,
            "options": options,
        }
        loop_tripped = False
        async with httpx.AsyncClient(timeout=300.0) as client:
            async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as r:
                if r.status_code == 400:
                    body = await r.aread()
                    if b"think" in body:
                        payload.pop("think", None)
                        async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as r2:
                            r2.raise_for_status()
                            async for chunk in self._iter_stream(r2, include_thinking=think, max_think_chars=max_think_chars):
                                if chunk == "\u0000LOOP_ABORT\u0000":
                                    loop_tripped = True
                                    break
                                yield chunk
                        if not loop_tripped:
                            return
                else:
                    r.raise_for_status()
                    async for chunk in self._iter_stream(r, include_thinking=think, max_think_chars=max_think_chars):
                        if chunk == "\u0000LOOP_ABORT\u0000":
                            loop_tripped = True
                            break
                        yield chunk

        # If thinking got stuck in a repetition loop before producing the answer,
        # automatically re-run synthesis with think=False so the user still gets a clean answer.
        if loop_tripped:
            fallback_payload = {
                "model": self.model,
                "messages": messages,
                "stream": True,
                "think": False,
                "options": {
                    "temperature": temperature,
                    "num_ctx": self.num_ctx,
                    "repeat_penalty": 1.15,
                    "repeat_last_n": 128,
                },
            }
            async with httpx.AsyncClient(timeout=300.0) as client:
                async with client.stream("POST", f"{self.base_url}/api/chat", json=fallback_payload) as r3:
                    if r3.status_code == 400:
                        body = await r3.aread()
                        if b"think" in body:
                            fallback_payload.pop("think", None)
                            async with client.stream("POST", f"{self.base_url}/api/chat", json=fallback_payload) as r4:
                                r4.raise_for_status()
                                async for chunk in self._iter_stream(r4, include_thinking=False):
                                    yield chunk
                            return
                    r3.raise_for_status()
                    async for chunk in self._iter_stream(r3, include_thinking=False):
                        yield chunk

    @staticmethod
    def _has_repetition_loop(text: str, window: int = 120) -> bool:
        """Detect when a thinking model repeats the same 120-char block >= 2 extra times."""
        if len(text) < window * 3:
            return False
        tail = text[-window:]
        if not tail.strip():
            return False
        # Check if the tail already appeared at least twice earlier in text
        first = text.find(tail, 0, len(text) - window)
        if first == -1:
            return False
        second = text.find(tail, first + 1, len(text) - window)
        return second != -1

    async def _iter_stream(
        self,
        response: httpx.Response,
        *,
        include_thinking: bool = False,
        max_think_chars: int = 8000,
    ) -> AsyncIterator[str]:
        if include_thinking:
            opened_api_think = False
            think_buf = ""
            content_buf = ""
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                msg = data.get("message", {}) or {}
                th = msg.get("thinking", "")
                if th:
                    if not opened_api_think:
                        yield "<think>\n"
                        opened_api_think = True
                    think_buf += th
                    yield th
                    if len(think_buf) >= max_think_chars or self._has_repetition_loop(think_buf):
                        yield "\n[Stopped repetitive thinking loop — generating direct answer]\n</think>\n\n"
                        yield "\u0000LOOP_ABORT\u0000"
                        return
                token = msg.get("content", "")
                if token:
                    if opened_api_think:
                        yield "\n</think>\n\n"
                        opened_api_think = False
                    content_buf += token
                    yield token
                    # Also catch inline <think>...</think> loops (models that emit <think> in content)
                    if "<think>" in content_buf and "</think>" not in content_buf:
                        inline_th = content_buf.split("<think>", 1)[1]
                        if len(inline_th) >= max_think_chars or self._has_repetition_loop(inline_th):
                            yield "\n[Stopped repetitive thinking loop — generating direct answer]\n</think>\n\n"
                            yield "\u0000LOOP_ABORT\u0000"
                            return
            if opened_api_think:
                yield "\n</think>\n\n"
            return

        in_think = False
        buf = ""
        async for line in response.aiter_lines():
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            token = data.get("message", {}).get("content", "")
            if not token:
                continue
            buf += token
            while buf:
                if in_think:
                    end = buf.find("</think>")
                    if end == -1:
                        buf = buf[-8:]
                        break
                    buf = buf[end + len("</think>") :].lstrip("\n")
                    in_think = False
                else:
                    start = buf.find("<think>")
                    if start != -1:
                        if start > 0:
                            yield buf[:start]
                        buf = buf[start + len("<think>") :]
                        in_think = True
                    else:
                        # Keep last 7 chars in case "<think>" splits across tokens
                        if len(buf) > 7:
                            yield buf[:-7]
                            buf = buf[-7:]
                        break
        if buf and not in_think:
            yield buf
