from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator


# ---------- run request ----------
class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    repo: str = Field(pattern=r"^[\w.-]+/[\w.-]+$")
    bug_id: str = Field(pattern=r"^bug_[a-z0-9_]{1,40}$")


# ---------- tool args: what the LLM may send. run_id is injected by the executor ----------
class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")  # an LLM-supplied run_id is rejected


class ListFilesArgs(_Args):
    pass


class ReadFileArgs(_Args):
    path: str = Field(min_length=1, max_length=200, description="Relative path, e.g. windows.py")


class SearchCodeArgs(_Args):
    query: str = Field(min_length=1, max_length=100, description="Substring to search for")


class RunTestsArgs(_Args):
    pass


TOOL_ARGS: dict[str, type[_Args]] = {
    "list_files": ListFilesArgs,
    "read_file": ReadFileArgs,
    "search_code": SearchCodeArgs,
    "run_tests": RunTestsArgs,
}


def _spec(name: str, desc: str, model: type[_Args]) -> dict:
    return {"type": "function",
            "function": {"name": name, "description": desc, "parameters": model.model_json_schema()}}


# Only investigation tools are bound to the LLM. apply_patch/create_pr are never LLM-callable.
TOOL_SPECS = [
    _spec("list_files", "List all files in the project under test.", ListFilesArgs),
    _spec("read_file", "Read one project file (output has 'N: ' line-number prefixes).", ReadFileArgs),
    _spec("search_code", "Case-insensitive substring search over .py files.", SearchCodeArgs),
    _spec("run_tests", "Run the project's pytest suite and return the results.", RunTestsArgs),
]


# ---------- results ----------
class TestResult(BaseModel):
    __test__ = False  # stop pytest trying to collect this class
    passed: int = 0
    failed: int = 0
    errors: int = 0
    exit_code: int
    timed_out: bool = False
    output_tail: str = ""

    @computed_field
    @property
    def all_passed(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


# ---------- LLM structured output ----------
class Diagnosis(BaseModel):
    root_cause: str = Field(min_length=10, max_length=400)
    evidence: list[str] = Field(min_length=1, max_length=5,
                                description="Short facts, e.g. 'windows.py:3 range() stops one early'")
    confidence: Literal["low", "medium", "high"]


class PatchEdit(BaseModel):
    """What the LLM produces. The unified diff is computed by us, not by the model."""
    file_path: str = Field(min_length=1, max_length=200)
    old_code: str = Field(min_length=1, max_length=2000,
                          description="Exact existing lines to replace, verbatim, no 'N: ' prefixes")
    new_code: str = Field(max_length=2000, description="Replacement lines")
    rationale: str = Field(min_length=5, max_length=300)

    @model_validator(mode="after")
    def _changes_something(self):
        if self.old_code == self.new_code:
            raise ValueError("new_code is identical to old_code")
        return self


class Patch(PatchEdit):
    diff: str


class Proposal(BaseModel):
    diagnosis: Diagnosis
    patch: PatchEdit


Outcome = Literal["patched", "pr_opened", "pr_failed", "rejected", "failed", "step_limit",
                  "token_budget", "nothing_to_fix", "error"]


class RunSummary(BaseModel):
    outcome: Outcome
    approval: Literal["approved", "rejected"] | None = None
    steps: int
    tokens: int
    diagnosis: Diagnosis | None = None
    diff: str | None = None
    tests_before: TestResult | None = None
    tests_after: TestResult | None = None
    pr_url: str | None = None
    injection_flagged: bool = False
    guardrail_blocks: int = 0
    errors: list[str] = []