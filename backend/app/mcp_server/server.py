"""repo-tools MCP server. Run: uv run python -m app.mcp_server.server"""
import asyncio
import base64
import functools
import inspect
import json
import os
import re
import sys

import httpx
from mcp.server.fastmcp import FastMCP
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app import workspace as ws
from app.agent.guardrails import GuardrailError, check_patch_path, validate_diff
from app.agent.schemas import TestResult
from app.config import settings

mcp = FastMCP("repo-tools", host=settings.mcp_host, port=settings.mcp_port)

MAX_READ_CHARS, MAX_LIST, MAX_MATCHES = 20_000, 200, 30


def safe(fn):
    """Tools never raise: errors go back to the agent as JSON so it can adapt."""
    def fail(e: Exception) -> str:
        if isinstance(e, (ws.WorkspaceError, GuardrailError)):
            return json.dumps({"error": str(e)})
        return json.dumps({"error": f"{type(e).__name__}: {str(e)[:300]}"})

    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def awrap(*a, **k):
            try:
                return await fn(*a, **k)
            except Exception as e:  # noqa: BLE001
                return fail(e)
        return awrap

    @functools.wraps(fn)
    def wrap(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001
            return fail(e)
    return wrap


def _visible_files(root):
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_file() and not (ws.SKIP_DIRS & set(rel.parts)):
            yield p, rel.as_posix()


# ---------------- read-only investigation tools ----------------
@mcp.tool()
@safe
def list_files(run_id: str) -> str:
    """List files in the project under test."""
    root = ws.require_workspace(run_id)
    return json.dumps([rel for _, rel in _visible_files(root)][:MAX_LIST])


@mcp.tool()
@safe
def read_file(run_id: str, path: str) -> str:
    """Read a project file. Output has 'N: ' line-number prefixes; do NOT include them in diffs."""
    p = ws.resolve_safe(run_id, path)
    if not p.is_file():
        return json.dumps({"error": f"no such file: {path}"})
    lines = p.read_text("utf-8", errors="replace").splitlines()
    text = "\n".join(f"{i}: {line}" for i, line in enumerate(lines, 1))
    return text[:MAX_READ_CHARS] + ("\n[truncated]" if len(text) > MAX_READ_CHARS else "")


@mcp.tool()
@safe
def search_code(run_id: str, query: str) -> str:
    """Case-insensitive substring search over .py files. Returns 'file:line: text' matches."""
    if not query or len(query) > 100:
        return json.dumps({"error": "query must be 1-100 chars"})
    root = ws.require_workspace(run_id)
    needle, hits = query.lower(), []
    for p, rel in _visible_files(root):
        if p.suffix != ".py":
            continue
        for i, line in enumerate(p.read_text("utf-8", errors="replace").splitlines(), 1):
            if needle in line.lower():
                hits.append(f"{rel}:{i}: {line.strip()[:200]}")
                if len(hits) >= MAX_MATCHES:
                    return "\n".join(hits) + "\n[more matches truncated]"
    return "\n".join(hits) or "no matches"


# ---------------- test runner ----------------
def _clean_env(home) -> dict:
    """Scrubbed env: tests must never see GROQ/GITHUB/LANGSMITH keys."""
    keep = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "LANG") if k in os.environ}
    return {**keep, "HOME": str(home), "PYTHONDONTWRITEBYTECODE": "1"}


def _count(text: str, word: str) -> int:
    m = re.search(rf"(\d+) {word}", text)
    return int(m.group(1)) if m else 0


@mcp.tool()
@safe
async def run_tests(run_id: str) -> str:
    """Run the project's pytest suite. Returns JSON: counts, exit_code, timed_out, output_tail."""
    root = ws.require_workspace(run_id)
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider",
        cwd=root, env=_clean_env(root),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    timed_out = False
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=settings.pytest_timeout_s)
    except asyncio.TimeoutError:
        proc.kill()
        out, _ = await proc.communicate()
        timed_out = True
    text = out.decode("utf-8", "replace")
    return TestResult(
        passed=_count(text, "passed"), failed=_count(text, "failed"),
        errors=_count(text, r"errors?"), timed_out=timed_out,
        exit_code=-9 if timed_out else (proc.returncode or 0), output_tail=text[-3000:],
    ).model_dump_json()


# ---------------- consequential tools (graph gates these) ----------------
@mcp.tool()
@safe
def apply_patch(run_id: str, diff: str) -> str:
    """Apply a unified diff (paths like a/foo.py, b/foo.py). Test files and dotfiles are rejected."""
    root = ws.require_workspace(run_id)
    files = validate_diff(diff, settings.max_patch_bytes)  # enforced here too, not only in the graph
    diff = diff if diff.endswith("\n") else diff + "\n"
    base = ["apply", "--recount", "--whitespace=nowarn"]
    code, _, err = ws.git([*base, "--check", "-"], root, input=diff)
    if code != 0:
        return json.dumps({"applied": False, "error": err.strip()[-500:]})
    ws.git([*base, "-"], root, input=diff, check=True)
    _, shown, _ = ws.git(["diff"], root)
    return json.dumps({"applied": True, "files": files, "diff": shown})


def _retryable(e: BaseException) -> bool:
    return isinstance(e, (httpx.TransportError, ConnectionError))


@retry(retry=retry_if_exception(_retryable), stop=stop_after_attempt(3),
       wait=wait_exponential(min=1, max=4), reraise=True)
async def _gh(client: httpx.AsyncClient, method: str, url: str, **kw) -> dict:
    r = await client.request(method, url, **kw)
    if r.status_code >= 500:
        raise ConnectionError(f"GitHub {r.status_code}")  # retried
    if r.status_code >= 400:
        raise RuntimeError(f"GitHub {r.status_code}: {r.text[:300]}")  # not retried
    return r.json()


@mcp.tool()
@safe
async def create_pr(run_id: str, title: str, body: str) -> str:
    """Open a PR with the current patch. Branch + commits go through the GitHub contents API."""
    if not settings.github_token:
        return json.dumps({"error": "GITHUB_TOKEN not configured"})
    root = ws.require_workspace(run_id)
    meta = ws.read_meta(run_id)
    repo, bug_id = meta["repo"], meta["bug_id"]
    if repo not in settings.allowed_repos_list:
        return json.dumps({"error": "repo is not allowlisted"})

    _, names, _ = ws.git(["diff", "--name-only"], root, check=True)
    changed = [n for n in names.splitlines() if n]
    if not changed:
        return json.dumps({"error": "no changes to commit"})
    for n in changed:
        check_patch_path(n)

    branch = f"patchpilot/{run_id}"
    headers = {"Authorization": f"Bearer {settings.github_token}",
               "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    async with httpx.AsyncClient(base_url="https://api.github.com", headers=headers,
                                 timeout=15) as c:
        base_branch = (await _gh(c, "GET", f"/repos/{repo}"))["default_branch"]
        sha = (await _gh(c, "GET", f"/repos/{repo}/git/ref/heads/{base_branch}"))["object"]["sha"]
        await _gh(c, "POST", f"/repos/{repo}/git/refs",
                  json={"ref": f"refs/heads/{branch}", "sha": sha})
        for rel in changed:
            remote = f"{bug_id}/{rel}"
            cur = await _gh(c, "GET", f"/repos/{repo}/contents/{remote}", params={"ref": base_branch})
            content = base64.b64encode((root / rel).read_bytes()).decode()
            await _gh(c, "PUT", f"/repos/{repo}/contents/{remote}", json={
                "message": f"fix({bug_id}): {title[:60]}", "content": content,
                "sha": cur["sha"], "branch": branch})
        pr = await _gh(c, "POST", f"/repos/{repo}/pulls", json={
            "title": title[:120], "body": body[:2000], "head": branch, "base": base_branch})
    return json.dumps({"pr_url": pr["html_url"], "number": pr["number"], "branch": branch})


if __name__ == "__main__":
    mcp.run(transport="streamable-http")  # serves at http://127.0.0.1:8765/mcp