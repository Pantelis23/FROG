from __future__ import annotations

import argparse
import asyncio
import sys

from .agent import ResearchAgent
from .config import get_settings


async def _run_cli(question: str, depth: str, model: str | None, no_workspace: bool) -> int:
    settings = get_settings()
    agent = ResearchAgent(settings, model=model)
    async for ev in agent.run(question, depth=depth, include_workspace=not no_workspace):
        t = ev["type"]
        if t == "status":
            print(f"[{ev['stage']}] {ev['message']}", file=sys.stderr)
        elif t == "queries":
            print(f"[round {ev['round']}] queries: {', '.join(ev['queries'])}", file=sys.stderr)
        elif t == "sources":
            print(
                f"[sources via {ev['backend']}] {len(ev['sources'])} source(s) loaded",
                file=sys.stderr,
            )
        elif t == "token":
            print(ev["text"], end="", flush=True)
        elif t == "done":
            print("", flush=True)
            if ev.get("session_id"):
                print(f"\n[saved] reports/{ev['session_id']}.json", file=sys.stderr)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Local Research Agent (Ollama + local SearXNG)")
    ap.add_argument("question", nargs="?", help="Research question (omit to start web UI)")
    ap.add_argument("--depth", choices=["fast", "standard", "deep"], default="standard")
    ap.add_argument("--model", default=None, help="Override OLLAMA_MODEL")
    ap.add_argument("--no-workspace", action="store_true", help="Ignore files in workspace/")
    ap.add_argument("--serve", action="store_true", help="Run local web UI server")
    args = ap.parse_args()

    if args.serve or not args.question:
        import uvicorn

        s = get_settings()
        uvicorn.run("research_agent.server:app", host=s.host, port=s.port, reload=False)
        return 0

    return asyncio.run(_run_cli(args.question, args.depth, args.model, args.no_workspace))


if __name__ == "__main__":
    raise SystemExit(main())
