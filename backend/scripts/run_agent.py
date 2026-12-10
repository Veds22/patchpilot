"""CLI: uv run python -m scripts.run_agent bug_01_off_by_one [--decision ask|approve|reject]
The MCP server must be running."""
import argparse
import asyncio
import sys
import uuid

from langchain_core.messages import AIMessage
from langgraph.types import Command

from app.agent.runner import log_outcome, open_graph, pending_interrupt, run_config
from app.config import settings

SHOW = ("outcome", "errors", "retries", "approval", "pr_url")


async def stream(graph, inp, cfg) -> dict | None:
    summary = None
    async for upd in graph.astream(inp, config=cfg, stream_mode="updates"):
        for node, delta in upd.items():
            if node.startswith("__"):
                continue  # __interrupt__ is read from the checkpoint instead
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
            elif node == "finalize":
                summary = delta["summary"]
            else:
                print(f"[{node}]", {k: v for k, v in delta.items() if k in SHOW} or "ok")
    return summary


async def main(bug_id: str, decision: str) -> int:
    if not settings.groq_api_key:
        sys.exit("GROQ_API_KEY missing in backend/.env")
    run_id = f"cli_{uuid.uuid4().hex[:10]}"
    init = {"run_id": run_id, "repo": settings.allowed_repos_list[0], "bug_id": bug_id}

    async with open_graph() as graph:
        cfg = run_config(run_id, bug_id, "start", root_trace=True)
        summary = await stream(graph, init, cfg)
        pending = await pending_interrupt(graph, run_id)
        await log_outcome(cfg, "awaiting_approval" if pending else summary["outcome"])

        if pending:
            print("\n=== APPROVAL REQUIRED ===")
            print("root cause:", pending["diagnosis"]["root_cause"])
            print("tests before:", {k: pending["tests_before"][k] for k in ("passed", "failed")})
            print("tests after: ", {k: pending["tests_after"][k] for k in ("passed", "failed")})
            print("\n" + pending["diff"])
            ans = decision if decision != "ask" else (
                "approve" if input("Approve and open a PR? [y/N] ").strip().lower() == "y" else "reject")
            approved = ans == "approve"
            cfg2 = run_config(run_id, bug_id, "resume", "approved" if approved else "rejected",
                              root_trace=True)
            summary = await stream(graph, Command(resume={"approved": approved}), cfg2)
            await log_outcome(cfg2, summary["outcome"])

    print("\n=== RESULT ===")
    print(f"outcome={summary['outcome']} steps={summary['steps']} tokens={summary['tokens']} "
          f"injection_flagged={summary['injection_flagged']} guardrail_blocks={summary['guardrail_blocks']}")
    if summary["pr_url"]:
        print("PR:", summary["pr_url"])
    for e in summary["errors"]:
        print("note:", e)
    return 0 if summary["outcome"] in ("pr_opened", "rejected") else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bug_id")
    p.add_argument("--decision", choices=["ask", "approve", "reject"], default="ask")
    a = p.parse_args()
    sys.exit(asyncio.run(main(a.bug_id, a.decision)))