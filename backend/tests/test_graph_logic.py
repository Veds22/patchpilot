import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from app.agent.graph import route_after_agent, route_after_verify
from app.agent.schemas import ReadFileArgs

CALL = AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"path": "a.py"}, "id": "1"}])


def test_tool_call_goes_to_executor():
    assert route_after_agent({"messages": [CALL]}) == "tool_executor"


def test_plain_text_goes_to_proposal():
    assert route_after_agent({"messages": [AIMessage(content="root cause is X")]}) == "propose_patch"


def test_step_limit_outcome_short_circuits():
    assert route_after_agent({"messages": [CALL], "outcome": "step_limit"}) == "finalize"


def test_verify_routing():
    assert route_after_verify({}) == "agent"
    assert route_after_verify({"outcome": "patched"}) == "finalize"


def test_llm_cannot_supply_run_id():
    with pytest.raises(ValidationError):
        ReadFileArgs.model_validate({"path": "a.py", "run_id": "someone_else"})