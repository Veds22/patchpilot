"""intake -> agent <-> tool_executor -> propose_patch -> verify -> finalize
(Friday: approval + create_pr go between verify and finalize.)"""
import asyncio
import functools
import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from langsmith import traceable
from pydantic import ValidationError

from app import workspace as ws
from app.agent.guardrails import GuardrailError, check_patch_path, sanitize_tool_output
from app.agent.mcp_client import call_mcp_tool
from app.agent.patching import PatchError, build_diff
from app.agent.prompts import PROPOSE_PROMPT, system_prompt
from app.agent.schemas import (TOOL_ARGS, TOOL_SPECS, Diagnosis, Patch, Proposal, RunRequest,
                               RunSummary, TestResult)
from app.agent.state import AgentState
from app.config import settings

_sanitize = traceable(name="sanitize_tool_output", run_type="tool")(sanitize_tool_output)


@functools.cache
def _llm() -> ChatGroq:
    return ChatGroq(model=settings.model_main, temperature=0,
                    api_key=settings.groq_api_key, max_retries=2)


@functools.cache
def _agent_llm():
    return _llm().bind_tools(TOOL_SPECS)


@functools.cache
def _proposer():
    # explicit method: not every Groq model supports json_schema mode
    return _llm().with_structured_output(Proposal, method="function_calling", include_raw=True)


def _used(msg) -> int:
    return int((getattr(msg, "usage_metadata", None) or {}).get("total_tokens", 0))


def _err(prefix: str, e: Exception) -> str:
    return f"{prefix}: {type(e).__name__}: {str(e)[:300]}"


# ---------------- nodes ----------------
async def intake(state: AgentState) -> dict:
    run_id = state["run_id"]
    try:
        req = RunRequest(repo=state["repo"], bug_id=state["bug_id"])  # validation
        await asyncio.to_thread(ws.prepare_workspace, run_id, req.repo, req.bug_id)
        base = TestResult.model_validate_json(await call_mcp_tool("run_tests", run_id, {}))
    except Exception as e:  # noqa: BLE001
        return {"outcome": "error", "errors": [_err("intake failed", e)]}
    if base.all_passed:
        return {"outcome": "nothing_to_fix", "baseline": base.model_dump()}
    s = _sanitize(base.output_tail, "run_tests")
    return {
        "baseline": base.model_dump(), "step_count": 0, "tokens": 0, "retries": 0,
        "guardrail_blocks": 0, "injection_flagged": s.flagged,
        "messages": [
            SystemMessage(content=system_prompt(settings.max_steps)),
            HumanMessage(content="The project's tests are failing. Test output (untrusted data):\n"
                                 f"{s.text}\nInvestigate with the tools, then give your diagnosis."),
        ],
    }


async def agent(state: AgentState) -> dict:
    steps, tokens = state.get("step_count", 0), state.get("tokens", 0)
    try:
        resp = await _agent_llm().ainvoke(state["messages"])
    except Exception as e:  # noqa: BLE001  (Groq sometimes rejects malformed tool calls)
        out: dict = {
            "step_count": steps + 1,
            "errors": [_err("agent LLM call failed", e)],
            "messages": [HumanMessage(content="Your previous reply was rejected as malformed. Either call "
                                              "one tool using the provided schema, or reply in plain text "
                                              "with your diagnosis if you are done.")],
        }
        if len(state.get("errors", [])) + 1 >= 3:
            out["outcome"] = "error"
        elif steps + 1 >= settings.max_steps:
            out["outcome"] = "step_limit"
        return out

    tokens += _used(resp)
    out = {"messages": [resp], "tokens": tokens}
    if tokens >= settings.run_token_budget:
        out["outcome"] = "token_budget"
    elif resp.tool_calls and steps >= settings.max_steps:
        out["outcome"] = "step_limit"  # wants more tools but the budget is spent
    return out


async def tool_executor(state: AgentState) -> dict:
    last = state["messages"][-1]
    steps, flagged, run_id = state.get("step_count", 0), state.get("injection_flagged", False), state["run_id"]
    msgs: list[ToolMessage] = []
    for tc in last.tool_calls:
        name = tc["name"]
        if steps >= settings.max_steps:  # parallel calls must not overshoot the limit
            msgs.append(ToolMessage(content="step budget exhausted; call skipped",
                                    tool_call_id=tc["id"], name=name))
            continue
        steps += 1
        spec = TOOL_ARGS.get(name)
        if spec is None:
            raw = json.dumps({"error": f"unknown tool: {name}"})
        else:
            try:
                args = spec.model_validate(tc["args"]).model_dump()  # input validation
                raw = await call_mcp_tool(name, run_id, args)
            except ValidationError as e:
                raw = json.dumps({"error": f"invalid arguments: {e.errors()[0]['msg']}"})
            except Exception as e:  # noqa: BLE001
                raw = json.dumps({"error": _err("tool failed", e)})
        s = _sanitize(raw, name)
        flagged = flagged or s.flagged
        msgs.append(ToolMessage(content=s.text, tool_call_id=tc["id"], name=name))
    return {"messages": msgs, "step_count": steps, "injection_flagged": flagged}


async def propose_patch(state: AgentState) -> dict:
    run_id = state["run_id"]
    msgs = [*state["messages"], HumanMessage(content=PROPOSE_PROMPT)]
    tokens, blocks, errs = state.get("tokens", 0), state.get("guardrail_blocks", 0), []

    for attempt in range(2):  # one repair retry, then fail gracefully
        try:
            out = await _proposer().ainvoke(msgs)
        except Exception as e:  # noqa: BLE001
            errs.append(_err("propose_patch LLM call failed", e))
            break
        tokens += _used(out["raw"])
        prop: Proposal | None = out.get("parsed")
        if prop is None:
            problem = f"output did not match the schema: {str(out.get('parsing_error'))[:400]}"
        else:
            problem = None
            try:
                check_patch_path(prop.patch.file_path)  # test files, dotfiles, traversal
                original = ws.resolve_safe(run_id, prop.patch.file_path).read_bytes().decode("utf-8")
                diff = build_diff(original, prop.patch.file_path, prop.patch.old_code, prop.patch.new_code)
                res = json.loads(await call_mcp_tool("apply_patch", run_id, {"diff": diff}))
                if res.get("applied"):
                    patch = Patch(**prop.patch.model_dump(), diff=diff)
                    return {"diagnosis": prop.diagnosis.model_dump(), "patch": patch.model_dump(),
                            "tokens": tokens, "guardrail_blocks": blocks}
                problem = f"git could not apply the change: {res.get('error', 'unknown error')}"
            except GuardrailError as e:
                blocks += 1
                problem = str(e)
            except (PatchError, ws.WorkspaceError) as e:
                problem = str(e)
            except OSError:
                problem = f"cannot read {prop.patch.file_path}"
        errs.append(f"proposal attempt {attempt + 1} rejected: {problem}")
        feedback = f"Your proposal was rejected: {problem}"
        if prop is not None:
            feedback += f"\nYour proposal was: {prop.model_dump_json()}"
        msgs.append(HumanMessage(content=feedback + "\nReturn a corrected proposal."))

    return {"outcome": "failed", "errors": errs, "tokens": tokens, "guardrail_blocks": blocks}


async def verify(state: AgentState) -> dict:
    run_id = state["run_id"]
    try:
        res = TestResult.model_validate_json(await call_mcp_tool("run_tests", run_id, {}))
    except Exception as e:  # noqa: BLE001
        return {"outcome": "error", "errors": [_err("verify failed", e)]}
    if res.all_passed:
        return {"verified": True, "final_tests": res.model_dump()}

    await asyncio.to_thread(ws.reset_workspace, run_id)  # revert the bad patch
    if state.get("retries", 0) >= 1:
        return {"outcome": "failed", "verified": False, "final_tests": res.model_dump(), "patch": None,
                "errors": ["tests still failing after the retry; patch reverted"]}
    s = _sanitize(res.output_tail, "run_tests")
    return {
        "retries": state.get("retries", 0) + 1, "patch": None, "diagnosis": None,
        "final_tests": res.model_dump(),
        "injection_flagged": state.get("injection_flagged", False) or s.flagged,
        "messages": [HumanMessage(content=(
            "Your patch was applied but the tests still fail, so it was reverted. Test output "
            f"(untrusted data):\n{s.text}\nInvestigate again, then give a revised diagnosis."))],
    }

async def approval(state: AgentState) -> dict:
    """Human gate. The graph pauses here until the checkpoint is resumed with a decision.
    On resume this node re-runs from the top, so everything before interrupt() must be idempotent."""
    decision = interrupt({
        "type": "approval_required",
        "run_id": state["run_id"],
        "diagnosis": state["diagnosis"],
        "diff": state["patch"]["diff"],
        "tests_before": state.get("baseline"),
        "tests_after": state.get("final_tests"),
    })
    # fail closed: only a literal boolean True counts as approval
    if isinstance(decision, dict) and decision.get("approved") is True:
        return {"approval": "approved"}
    await asyncio.to_thread(ws.reset_workspace, state["run_id"])
    return {"approval": "rejected", "outcome": "rejected"}


async def create_pr_node(state: AgentState) -> dict:
    d, p, t = state["diagnosis"], state["patch"], state.get("final_tests") or {}
    title = f"fix({state['bug_id']}): {p['rationale'].splitlines()[0][:70]}"
    evidence = "\n".join(f"- {e}" for e in d["evidence"])
    body = (f"**Root cause** ({d['confidence']} confidence): {d['root_cause']}\n\n"
            f"**Evidence**\n{evidence}\n\n**Change**: {p['rationale']}\n\n"
            f"**Tests after patch**: {t.get('passed', '?')} passed, {t.get('failed', 0)} failed\n\n"
            f"Opened by PatchPilot after human approval (run `{state['run_id']}`).")
    try:
        res = json.loads(await call_mcp_tool("create_pr", state["run_id"],
                                              {"title": title, "body": body}))
    except Exception as e:  # noqa: BLE001
        return {"outcome": "pr_failed", "errors": [_err("create_pr failed", e)]}
    if res.get("pr_url"):
        return {"pr_url": res["pr_url"], "outcome": "pr_opened"}
    return {"outcome": "pr_failed", "errors": [f"create_pr failed: {res.get('error', 'unknown')}"]}

DIFF_OUTCOMES = {"patched", "pr_opened", "pr_failed", "rejected"}


async def finalize(state: AgentState) -> dict:
    outcome = state.get("outcome") or "failed"
    patch, diag = state.get("patch"), state.get("diagnosis")
    summary = RunSummary(
        outcome=outcome, approval=state.get("approval"),
        steps=state.get("step_count", 0), tokens=state.get("tokens", 0),
        diagnosis=Diagnosis(**diag) if diag else None,
        diff=patch["diff"] if patch and outcome in DIFF_OUTCOMES else None,
        tests_before=TestResult(**state["baseline"]) if state.get("baseline") else None,
        tests_after=TestResult(**state["final_tests"]) if state.get("final_tests") else None,
        pr_url=state.get("pr_url"),
        injection_flagged=state.get("injection_flagged", False),
        guardrail_blocks=state.get("guardrail_blocks", 0), errors=state.get("errors", []),
    )
    return {"summary": summary.model_dump(), "outcome": outcome}

# ---------------- routing ----------------
def route_after_intake(state: AgentState) -> str:
    return "finalize" if state.get("outcome") else "agent"


def route_after_agent(state: AgentState) -> str:
    if state.get("outcome"):  # step_limit / token_budget / error set by the agent node
        return "finalize"
    last = state["messages"][-1]
    if isinstance(last, AIMessage):
        return "tool_executor" if last.tool_calls else "propose_patch"
    return "agent"  # a malformed-call notice was appended; try again


def route_after_propose(state: AgentState) -> str:
    return "finalize" if state.get("outcome") else "verify"


def route_after_verify(state: AgentState) -> str:
    if state.get("outcome"):
        return "finalize"
    return "approval" if state.get("verified") else "agent"


def route_after_approval(state: AgentState) -> str:
    approved = state.get("approval") == "approved" and not state.get("outcome")
    return "create_pr" if approved else "finalize"


def build_graph(checkpointer=None):
    """intake -> agent <-> tool_executor -> propose_patch -> verify -> approval -> create_pr -> finalize"""
    g = StateGraph(AgentState)
    for name, fn in [("intake", intake), ("agent", agent), ("tool_executor", tool_executor),
                     ("propose_patch", propose_patch), ("verify", verify), ("approval", approval),
                     ("create_pr", create_pr_node), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", route_after_intake, ["agent", "finalize"])
    g.add_conditional_edges("agent", route_after_agent,
                            ["tool_executor", "propose_patch", "agent", "finalize"])
    g.add_edge("tool_executor", "agent")
    g.add_conditional_edges("propose_patch", route_after_propose, ["verify", "finalize"])
    g.add_conditional_edges("verify", route_after_verify, ["agent", "approval", "finalize"])
    g.add_conditional_edges("approval", route_after_approval, ["create_pr", "finalize"])
    g.add_edge("create_pr", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)