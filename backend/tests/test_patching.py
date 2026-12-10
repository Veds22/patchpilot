import pytest

from app.agent.guardrails import validate_diff
from app.agent.patching import PatchError, build_diff

ORIG = "def f(n):\n    return n - 1\n"


def test_diff_is_valid_and_passes_guardrails():
    d = build_diff(ORIG, "f.py", "    return n - 1", "    return n")
    assert d.startswith("--- a/f.py\n+++ b/f.py\n")
    assert "-    return n - 1" in d and "+    return n" in d
    assert validate_diff(d, 4000) == ["f.py"]


def test_strips_line_number_prefixes():
    d = build_diff(ORIG, "f.py", "2:     return n - 1", "2:     return n")
    assert "+    return n\n" in d


@pytest.mark.parametrize("old", ["return n + 1", "return"])  # missing / ambiguous below
def test_not_found_or_noop(old):
    with pytest.raises(PatchError):
        build_diff(ORIG, "f.py", old, "return n") if old != "return" else build_diff(
            "return 1\nreturn 2\n", "f.py", old, "yield")


def test_noop_rejected():
    with pytest.raises(PatchError):
        build_diff(ORIG, "f.py", "    return n - 1", "    return n - 1")