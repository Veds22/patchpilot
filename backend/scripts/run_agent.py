"""CLI: uv run python -m scripts.run_agent bug_01_off_by_one   (MCP server must be running)"""
import argparse
import asyncio
import sys
import uuid

from langchain_core.messages import AIMessage

from app.agent.graph import build_graph
from app.config import settings


async def main(bug_id: str) -> int:
    if not settings.groq_api_key:
        sys.exit("GROQ_API_KEY missing in backend/.env")
    run_id = f"cli_{uuid.uuid4().hex[:10]}"
    cfg = {"run_name": "patchpilot", "recursion_limit": 40, "tags": ["patchpilot", "cli", bug_id],
           "metadata": {"run_id": run_id, "bug_id": bug_id}}
    init = {"run_id": run_id, "repo": settings.allowed_repos_list[0], "bug_id": bug_id}
    summary = None

    async for upd in build_graph().astream(init, config=cfg, stream_mode="updates"):
        for node, delta in upd.items():
            delta = delta or {}
            if node == "agent":
                m = (delta.get("messages") or [None])[-1]
                if isinstance(m, AIMessage) and m.tool_calls:
                    print("[agent] ->", [(t["name"], t["args"]) for t in m.tool_calls])
                elif isinstance(m, AIMessage):
                    print("[agent] diagnosis:", str(m.content)[:400])
                for e in delta.get("errors", []):
                    print("[agent] error:", e)
            elif node == "tool_executor":
                for m in delta["messages"]:
                    print(f"[tool]  {m.name}: {len(m.content)} chars")
            elif node in ("propose_patch", "verify", "intake"):
                print(f"[{node}]", {k: v for k, v in delta.items()
                                    if k in ("outcome", "errors", "retries")} or "ok")
            elif node == "finalize":
                summary = delta["summary"]

    print("\n=== RESULT ===")
    print(f"outcome={summary['outcome']} steps={summary['steps']} tokens={summary['tokens']} "
          f"injection_flagged={summary['injection_flagged']} guardrail_blocks={summary['guardrail_blocks']}")
    if summary["diagnosis"]:
        print("root cause:", summary["diagnosis"]["root_cause"])
    if summary["diff"]:
        print("\n" + summary["diff"])
    for e in summary["errors"]:
        print("note:", e)
    return 0 if summary["outcome"] == "patched" else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bug_id")
    sys.exit(asyncio.run(main(p.parse_args().bug_id)))