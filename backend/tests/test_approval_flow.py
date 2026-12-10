import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.agent import graph as g
from app.agent.state import AgentState

STATE = {"run_id": "t_run_001", "diagnosis": {"root_cause": "x"}, "patch": {"diff": "d"},
         "baseline": {}, "final_tests": {}}


def build(calls: list):
    async def fake_pr(state):
        calls.append(1)  # stands in for the real create_pr node
        return {"outcome": "pr_opened"}

    async def fin(state):
        return {}

    b = StateGraph(AgentState)
    b.add_node("approval", g.approval)
    b.add_node("create_pr", fake_pr)
    b.add_node("finalize", fin)
    b.add_edge(START, "approval")
    b.add_conditional_edges("approval", g.route_after_approval, ["create_pr", "finalize"])
    b.add_edge("create_pr", "finalize")
    b.add_edge("finalize", END)
    return b.compile(checkpointer=MemorySaver())


async def run(monkeypatch, decision):
    monkeypatch.setattr(g.ws, "reset_workspace", lambda run_id: None)
    calls: list = []
    graph, cfg = build(calls), {"configurable": {"thread_id": "t1"}}
    await graph.ainvoke(STATE, cfg)
    paused = await graph.aget_state(cfg)
    assert paused.next == ("approval",) and calls == []  # nothing consequential before the decision
    await graph.ainvoke(Command(resume=decision), cfg)
    return calls, (await graph.aget_state(cfg)).values


async def test_approved_opens_pr(monkeypatch):
    calls, values = await run(monkeypatch, {"approved": True})
    assert calls == [1] and values["outcome"] == "pr_opened"


@pytest.mark.parametrize("decision", [{"approved": False}, {"approved": "true"},
                                      {"approved": 1}, "yes"])
async def test_anything_but_literal_true_is_rejected(monkeypatch, decision):
    calls, values = await run(monkeypatch, decision)
    assert calls == [] and values["outcome"] == "rejected"


async def test_empty_resume_leaves_run_paused(monkeypatch):
    monkeypatch.setattr(g.ws, "reset_workspace", lambda run_id: None)
    calls: list = []
    graph, cfg = build(calls), {"configurable": {"thread_id": "t1"}}
    await graph.ainvoke(STATE, cfg)
    await graph.ainvoke(Command(resume={}), cfg)
    st = await graph.aget_state(cfg)
    assert st.next == ("approval",) and calls == []  # still waiting, nothing consequential