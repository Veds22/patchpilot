import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    run_id: str
    repo: str
    bug_id: str
    messages: Annotated[list[AnyMessage], add_messages]
    step_count: int            # tool executions so far (the step limit counts these)
    tokens: int
    retries: int               # verify -> agent loops used (budget: 1)
    guardrail_blocks: int      # proposals rejected by the path/diff guardrails
    injection_flagged: bool
    verified: bool             # tests pass on the patched tree; the approval gate is next
    approval: str | None       # "approved" | "rejected"
    pr_url: str | None
    baseline: dict[str, Any]
    final_tests: dict[str, Any]
    diagnosis: dict[str, Any] | None
    patch: dict[str, Any] | None
    errors: Annotated[list[str], operator.add]
    outcome: str | None
    summary: dict[str, Any]