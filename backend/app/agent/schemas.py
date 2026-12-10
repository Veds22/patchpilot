from pydantic import BaseModel, computed_field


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