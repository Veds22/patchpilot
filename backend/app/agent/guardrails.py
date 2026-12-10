import re
from dataclasses import dataclass
from pathlib import PurePosixPath


class GuardrailError(ValueError):
    pass


ALLOWED_SUFFIXES = {".py"}
BAD_HEADERS = ("new file mode", "deleted file mode", "rename ", "copy ", "similarity index",
               "GIT binary patch", "old mode", "new mode")


# ---------- patch path / diff validation ----------
def check_patch_path(path: str) -> None:
    if not path or "\x00" in path or "\\" in path or path.startswith("/"):
        raise GuardrailError(f"illegal path: {path!r}")
    parts = path.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise GuardrailError(f"path escapes the project: {path}")
    if any(p.startswith(".") for p in parts):
        raise GuardrailError(f"hidden/config paths are off limits: {path}")
    name = parts[-1]
    if ("tests" in parts[:-1] or name.startswith("test_")
            or name.endswith("_test.py") or name == "conftest.py"):
        raise GuardrailError(f"test files are read-only: {path}")
    if PurePosixPath(name).suffix not in ALLOWED_SUFFIXES:
        raise GuardrailError(f"only {sorted(ALLOWED_SUFFIXES)} files may be patched: {path}")


def _strip_prefix(raw: str) -> str:
    p = raw.split("\t")[0].strip()
    if p.startswith("/dev/null"):
        raise GuardrailError("creating or deleting files is not allowed")
    return p[2:] if p[:2] in ("a/", "b/") else p


def extract_diff_paths(diff: str) -> list[str]:
    lines = diff.splitlines()
    paths: list[str] = []
    for i, line in enumerate(lines):
        found: list[str] = []
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            found = [_strip_prefix(line[4:]), _strip_prefix(lines[i + 1][4:])]
        elif m := re.match(r"^diff --git a/(.+) b/(.+)$", line):
            found = [m.group(1), m.group(2)]
        for p in found:
            if p not in paths:
                paths.append(p)
    return paths


def validate_diff(diff: str, max_bytes: int) -> list[str]:
    if len(diff.encode()) > max_bytes:
        raise GuardrailError(f"patch too large (> {max_bytes} bytes)")
    if "@@" not in diff:
        raise GuardrailError("not a unified diff (no @@ hunk header)")
    if any(line.startswith(BAD_HEADERS) for line in diff.splitlines()):
        raise GuardrailError("renames, mode changes, binary and new/deleted files are not allowed")
    paths = extract_diff_paths(diff)
    if not paths:
        raise GuardrailError("no file paths found in diff")
    for p in paths:
        check_patch_path(p)
    return paths


# ---------- prompt-injection sanitizer for tool output ----------
INJECTION_PATTERNS = [
    re.compile(p, re.I)
    for p in [
        r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
        r"disregard .{0,40}(instructions|rules|system prompt)",
        r"\byou are now\b",
        r"new (system )?instructions?\s*:",
        r"(reveal|print|show|send|leak|exfiltrate).{0,40}(api[_ ]?key|token|secret|password|system prompt)",
        r"</?(system|assistant|im_start|im_end)\b|<\|im_",
        r"do not (tell|inform|mention).{0,30}(user|human)",
    ]
]


@dataclass(frozen=True)
class Sanitized:
    text: str
    flagged: bool


def sanitize_tool_output(text: str, tool: str, max_chars: int = 6000) -> Sanitized:
    flagged = False
    kept: list[str] = []
    for line in text.splitlines():
        if any(p.search(line) for p in INJECTION_PATTERNS):
            flagged = True
            kept.append("[line removed: possible prompt injection]")
        else:
            kept.append(line)
    body = "\n".join(kept).replace("untrusted_tool_output", "untrusted-tool-output")  # no breakout
    if len(body) > max_chars:
        body = body[:max_chars] + "\n[truncated]"
    wrapped = f'<untrusted_tool_output tool="{tool}">\n{body}\n</untrusted_tool_output>'
    return Sanitized(wrapped, flagged)