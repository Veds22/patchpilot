"""LLMs are unreliable at unified-diff arithmetic, so the model gives exact old/new text
and we compute the diff deterministically."""
import difflib
import re


class PatchError(ValueError):
    pass


_LINE_NO = re.compile(r"^\d+: ?")


def _strip_line_numbers(s: str) -> str:
    """Models sometimes copy read_file's 'N: ' prefixes. Strip them if EVERY non-blank line has one."""
    lines = s.splitlines(keepends=True)
    nonblank = [ln for ln in lines if ln.strip()]
    if nonblank and all(_LINE_NO.match(ln) for ln in nonblank):
        return "".join(_LINE_NO.sub("", ln, count=1) for ln in lines)
    return s


def build_diff(original: str, file_path: str, old_code: str, new_code: str) -> str:
    old, new = _strip_line_numbers(old_code), _strip_line_numbers(new_code)
    n = original.count(old) if old else 0
    if n == 0:
        raise PatchError("old_code was not found in the file. Copy it exactly from read_file "
                         "output (same indentation), without line-number prefixes.")
    if n > 1:
        raise PatchError(f"old_code matches {n} places; include more surrounding lines so it is unique.")
    updated = original.replace(old, new, 1)
    if updated == original:
        raise PatchError("the change produces no difference")
    return "".join(difflib.unified_diff(
        original.splitlines(keepends=True), updated.splitlines(keepends=True),
        fromfile=f"a/{file_path}", tofile=f"b/{file_path}"))