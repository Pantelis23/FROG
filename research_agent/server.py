from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import re
from typing import Any, AsyncIterator
import uuid

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel

from .agent import ResearchAgent, load_session, session_path, session_to_markdown
from .config import CUSTOM_LIMITS, DEPTH_PROFILES, OUTPUT_MODES, ROOT_DIR, VRAM_TIERS, get_settings, match_installed_profiles
from .llm import OllamaClient
from .retrieval import find_best_support_snippet
from .tools import clear_cache, searxng_health

app = FastAPI(title="Local Research Agent")
STATIC_INDEX = ROOT_DIR / "static" / "index.html"
ALLOWED_EXTS = {
    ".pdf", ".md", ".txt", ".csv", ".json",
    ".py", ".c", ".h", ".cpp", ".rs", ".js", ".ts", ".kr", ".yaml", ".yml", ".toml",
}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB


@dataclass
class ResearchJob:
    job_id: str
    question: str
    session_id: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False
    cancelled: bool = False
    task: asyncio.Task[None] | None = None
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)


JOBS: dict[str, ResearchJob] = {}


class CustomDepth(BaseModel):
    queries: int | None = None
    max_sources: int | None = None
    rounds: int | None = None
    chars_per_source: int | None = None


class ResearchRequest(BaseModel):
    question: str
    depth: str = "standard"
    output_mode: str = "report"
    custom: CustomDepth | None = None
    profile_id: str | None = None
    model: str | None = None
    include_workspace: bool = True
    session_id: str | None = None
    fresh_fetch: bool = False
    local_only: bool = False


class ResynthesizeRequest(BaseModel):
    session_id: str
    selected_indices: list[int] | None = None
    output_mode: str = "report"
    profile_id: str | None = None
    model: str | None = None


class GroundingRequest(BaseModel):
    source_index: int
    sentence: str


def _list_workspace_files() -> list[dict[str, Any]]:
    settings = get_settings()
    files = []
    for p in sorted(settings.workspace_dir.iterdir()):
        if p.is_file() and not p.name.startswith("."):
            files.append({"name": p.name, "size": p.stat().st_size})
    return files


async def _resolve_agent(settings, profile_id: str | None, model: str | None) -> ResearchAgent:
    chosen_model = model or None
    num_ctx = None
    max_evidence_chars = None
    think = False
    utility_model = None
    if profile_id:
        ollama_info = await OllamaClient(settings).health()
        profiles = match_installed_profiles(ollama_info.get("models", []))
        chosen = next((p for p in profiles if p["id"] == profile_id), None)
        if chosen:
            chosen_model = chosen["model"]
            num_ctx = chosen["num_ctx"]
            max_evidence_chars = chosen["max_evidence_chars"]
            think = bool(chosen.get("think", False))
            utility_model = chosen.get("utility_model") or None
    return ResearchAgent(
        settings,
        model=chosen_model,
        num_ctx=num_ctx,
        max_evidence_chars=max_evidence_chars,
        think=think,
        utility_model=utility_model,
    )


async def _run_job(job: ResearchJob, req: ResearchRequest) -> None:
    settings = get_settings()
    agent = await _resolve_agent(settings, req.profile_id, req.model)
    custom_dict = req.custom.model_dump(exclude_none=True) if req.custom else None
    try:
        async for ev in agent.run(
            req.question.strip(),
            depth=req.depth,
            custom_config=custom_dict,
            include_workspace=req.include_workspace,
            session_id=req.session_id,
            output_mode=req.output_mode,
            fresh_fetch=req.fresh_fetch,
            local_only=req.local_only,
        ):
            if ev.get("type") == "session":
                job.session_id = ev.get("session_id")
            async with job.cond:
                job.events.append(ev)
                job.cond.notify_all()
    except asyncio.CancelledError:
        job.cancelled = True
        async with job.cond:
            job.events.append({"type": "stopped", "message": "Stopped by user."})
            job.cond.notify_all()
    except Exception as e:
        async with job.cond:
            job.events.append({"type": "error", "message": str(e)})
            job.cond.notify_all()
    finally:
        async with job.cond:
            job.done = True
            job.cond.notify_all()
        if len(JOBS) > 30:
            for old_id in list(JOBS.keys())[:-30]:
                if JOBS[old_id].done:
                    JOBS.pop(old_id, None)


async def _run_resynth_job(job: ResearchJob, req: ResynthesizeRequest) -> None:
    settings = get_settings()
    agent = await _resolve_agent(settings, req.profile_id, req.model)
    try:
        async for ev in agent.resynthesize(
            req.session_id,
            selected_indices=req.selected_indices,
            output_mode=req.output_mode,
        ):
            if ev.get("type") == "session":
                job.session_id = ev.get("session_id")
            async with job.cond:
                job.events.append(ev)
                job.cond.notify_all()
    except asyncio.CancelledError:
        job.cancelled = True
        async with job.cond:
            job.events.append({"type": "stopped", "message": "Stopped by user."})
            job.cond.notify_all()
    except Exception as e:
        async with job.cond:
            job.events.append({"type": "error", "message": str(e)})
            job.cond.notify_all()
    finally:
        async with job.cond:
            job.done = True
            job.cond.notify_all()
        if len(JOBS) > 30:
            for old_id in list(JOBS.keys())[:-30]:
                if JOBS[old_id].done:
                    JOBS.pop(old_id, None)


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> dict:
    settings = get_settings()
    ollama = await OllamaClient(settings).health()
    searx = await searxng_health(settings)
    ws_files = _list_workspace_files()
    profiles = match_installed_profiles(ollama.get("models", [])) if ollama.get("ok") else []
    return {
        "ollama": ollama,
        "searxng": searx,
        "profiles": profiles,
        "vram_tiers": list(VRAM_TIERS),
        "output_modes": {k: v["label"] for k, v in OUTPUT_MODES.items()},
        "workspace_files": ws_files,
        "num_ctx": settings.ollama_num_ctx,
        "depth_profiles": DEPTH_PROFILES,
        "custom_limits": {k: {"min": v[0], "max": v[1]} for k, v in CUSTOM_LIMITS.items()},
    }


@app.post("/api/workspace/upload")
async def upload_workspace_files(files: list[UploadFile] = File(...)) -> dict:
    settings = get_settings()
    saved: list[str] = []
    for f in files:
        orig_name = f.filename or ""
        if "\x00" in orig_name or "%00" in orig_name:
            raise HTTPException(status_code=400, detail="Invalid filename")
        raw_name = Path(orig_name).name
        safe_name = re.sub(r"[^a-zA-Z0-9._ -]", "_", raw_name).strip()
        if not safe_name or safe_name.startswith("."):
            raise HTTPException(status_code=400, detail=f"Invalid filename: {raw_name}")
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTS))}",
            )
        data = await f.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"{safe_name} exceeds 25 MB limit")
        dest = (settings.workspace_dir / safe_name).resolve()
        if dest.parent != settings.workspace_dir.resolve():
            raise HTTPException(status_code=400, detail="Invalid upload path")
        dest.write_bytes(data)
        saved.append(safe_name)
    return {"saved": saved, "workspace_files": _list_workspace_files()}


@app.delete("/api/workspace/{name}")
async def delete_workspace_file(name: str) -> dict:
    settings = get_settings()
    target = (settings.workspace_dir / Path(name).name).resolve()
    if target.parent != settings.workspace_dir.resolve() or not target.exists() or target.name.startswith("."):
        raise HTTPException(status_code=404, detail="File not found")
    target.unlink()
    return {"deleted": target.name, "workspace_files": _list_workspace_files()}


@app.get("/api/sessions")
async def list_sessions() -> list[dict]:
    settings = get_settings()
    items = []
    for p in sorted(settings.reports_dir.glob("*.json"), reverse=True)[:50]:
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
            items.append(
                {
                    "id": s["id"],
                    "title": s.get("title", p.stem),
                    "turns": len(s.get("turns", [])),
                    "sources": len(s.get("sources", [])),
                    "updated_at": s.get("updated_at", ""),
                }
            )
        except Exception:
            continue
    return items


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str) -> dict:
    settings = get_settings()
    session = load_session(settings, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    slim = dict(session)
    slim["sources"] = [
        {"index": s["index"], "title": s["title"], "url": s["url"], "origin": s.get("origin", "web")}
        for s in session.get("sources", [])
    ]
    return slim


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str) -> dict:
    settings = get_settings()
    try:
        p = session_path(settings, session_id).resolve()
    except ValueError:
        raise HTTPException(status_code=404, detail="Session not found")
    if p.parent != settings.reports_dir.resolve() or not p.exists():
        raise HTTPException(status_code=404, detail="Session not found")
    p.unlink()
    return {"deleted": session_id}


@app.get("/api/sessions/{session_id}/source/{index}")
async def get_session_source(session_id: str, index: int) -> dict:
    settings = get_settings()
    session = load_session(settings, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    for s in session.get("sources", []):
        if s.get("index") == index:
            return s
    raise HTTPException(status_code=404, detail="Source not found")


@app.get("/api/sessions/{session_id}/download")
async def download_session(session_id: str) -> PlainTextResponse:
    settings = get_settings()
    session = load_session(settings, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    md = session_to_markdown(session)
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", session_id).strip("_") or "session"
    fname = f"{safe_id}.md"
    return PlainTextResponse(
        md,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


MAX_QUESTION_CHARS = 8000


@app.post("/api/cache/clear")
async def clear_fetch_cache() -> dict:
    settings = get_settings()
    removed = clear_cache(settings)
    return {"cleared": removed}


@app.post("/api/sessions/{session_id}/grounding")
async def get_citation_grounding(session_id: str, req: GroundingRequest) -> dict:
    settings = get_settings()
    session = load_session(settings, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    for s in session.get("sources", []):
        if s.get("index") == req.source_index:
            snippet, score = find_best_support_snippet(req.sentence[:600], s.get("content", ""))
            return {
                "index": req.source_index,
                "title": s.get("title", ""),
                "url": s.get("url", ""),
                "snippet": snippet,
                "score": score,
            }
    raise HTTPException(status_code=404, detail="Source not found")


@app.post("/api/research/resynthesize")
async def start_resynthesize_job(req: ResynthesizeRequest) -> dict:
    settings = get_settings()
    session = load_session(settings, req.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    job_id = uuid.uuid4().hex[:12]
    q = (session.get("turns") or [{}])[-1].get("question", "Re-synthesize")
    job = ResearchJob(job_id=job_id, question=q, session_id=req.session_id)
    JOBS[job_id] = job
    job.task = asyncio.create_task(_run_resynth_job(job, req))
    return {"job_id": job_id}


@app.post("/api/research/start")
async def start_research_job(req: ResearchRequest) -> dict:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty")
    if len(question) > MAX_QUESTION_CHARS:
        raise HTTPException(status_code=400, detail=f"Question exceeds {MAX_QUESTION_CHARS} character limit")
    job_id = uuid.uuid4().hex[:12]
    job = ResearchJob(job_id=job_id, question=question, session_id=req.session_id)
    JOBS[job_id] = job
    job.task = asyncio.create_task(_run_job(job, req))
    return {"job_id": job_id}


@app.post("/api/jobs/{job_id}/stop")
async def stop_research_job(job_id: str) -> dict:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if not job.done and job.task is not None and not job.task.done():
        job.cancelled = True
        job.task.cancel()
        return {"job_id": job_id, "stopping": True}
    return {"job_id": job_id, "stopping": False}


@app.get("/api/jobs/{job_id}/stream")
async def stream_job(job_id: str) -> StreamingResponse:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    async def event_gen() -> AsyncIterator[str]:
        idx = 0
        while True:
            async with job.cond:
                while idx >= len(job.events) and not job.done:
                    await job.cond.wait()
                batch = job.events[idx:]
                idx = len(job.events)
                finished = job.done and idx >= len(job.events)
            for ev in batch:
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            if finished:
                break

    return StreamingResponse(event_gen(), media_type="text/event-stream")
