import asyncio
import logging
import os
import uuid
from contextlib import asynccontextmanager

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langsmith import Client

from app.agent.graph import build_graph
from app.config import settings

log = logging.getLogger("patchpilot")


@asynccontextmanager
async def open_graph():
    settings.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db)) as saver:
        yield build_graph(saver)


def thread_cfg(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}}  # thread_id is how a later request finds the pause


def run_config(run_id: str, bug_id: str, phase: str, decision: str | None = None,
                root_trace: bool = False) -> dict:
    tags = ["patchpilot", bug_id, phase]
    meta = {"run_id": run_id, "bug_id": bug_id, "phase": phase}
    if decision:
        tags.append(decision)
        meta["approval_decision"] = decision
    cfg = {"run_name": f"patchpilot:{phase}", "recursion_limit": 40,
           "tags": tags, "metadata": meta, **thread_cfg(run_id)}
    if root_trace:
        cfg["run_id"] = uuid.uuid4()  # pre-assigned LangSmith root run id, so we can attach feedback
    return cfg


async def pending_interrupt(graph, run_id: str) -> dict | None:
    """Payload of the approval card if this run is paused at the gate, else None.
    Works after a page refresh or a server restart because it reads the checkpoint."""
    st = await graph.aget_state(thread_cfg(run_id))
    for task in st.tasks:
        for it in task.interrupts:
            return it.value
    return None


async def log_outcome(cfg: dict, outcome: str) -> None:
    """Outcome is only known after the run, so it goes on the trace as LangSmith feedback."""
    if os.getenv("LANGSMITH_TRACING", "").lower() != "true" or "run_id" not in cfg:
        return
    try:
        await asyncio.to_thread(Client().create_feedback, cfg["run_id"], "outcome", value=outcome)
    except Exception as e:  # noqa: BLE001  tracing must never break a run
        log.warning("could not log outcome to LangSmith: %s", e)