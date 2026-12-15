from __future__ import annotations

import json
import re
from typing import Any, AsyncIterator

import httpx

from .config import Settings

THINK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.S)


def strip_thinking(text: str) -> str:
    return THINK_RE.sub("", text).strip()


def extract_json(text: str) -> Any:
    """Extract first JSON object or array from model output cleanly."""
    cleaned = strip_thinking(text)
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fenced:
        cleaned = fenced.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = cleaned.find(opener)
        end = cleaned.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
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
    ) -> AsyncIterator[str]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "think": think,
            "options": {
                "temperature": temperature,
                "num_ctx": self.num_ctx,
            },
        }
        async with httpx.AsyncClient(timeout=300.0) as client:
            async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as r:
                if r.status_code == 400:
                    body = await r.aread()
                    if b"think" in body:
                        payload.pop("think", None)
                        async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as r2:
                            r2.raise_for_status()
                            async for chunk in self._iter_stream(r2, include_thinking=think):
                                yield chunk
                        return
                    r.raise_for_status()
                r.raise_for_status()
                async for chunk in self._iter_stream(r, include_thinking=think):
                    yield chunk

    async def _iter_stream(self, response: httpx.Response, *, include_thinking: bool = False) -> AsyncIterator[str]:
        if include_thinking:
            opened_api_think = False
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
                    yield th
                token = msg.get("content", "")
                if token:
                    if opened_api_think:
                        yield "\n</think>\n\n"
                        opened_api_think = False
                    yield token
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
