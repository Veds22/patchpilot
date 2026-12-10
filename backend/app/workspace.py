"""Per-run sandbox directory: shallow clone -> copy bug folder -> local git repo.

workdir/<run_id>/src       the working copy the agent reads/patches (own git repo, baseline commit)
workdir/<run_id>/meta.json {repo, bug_id} so tools never take these from the LLM
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

from app.config import settings

RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,40}$")
BUG_ID_RE = re.compile(r"^bug_[a-z0-9_]{1,40}$")
REPO_RE = re.compile(r"^[\w.-]+/[\w.-]+$")
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}


class WorkspaceError(ValueError):
    pass


def git(args: list[str], cwd: Path, input: str | None = None, check: bool = False,
        timeout: int = 30) -> tuple[int, str, str]:
    # bytes in/out: text mode would turn \n into \r\n on Windows and break `git apply`
    r = subprocess.run(
        ["git", "-c", "core.autocrlf=false", *args], cwd=cwd, timeout=timeout,
        input=input.encode() if input is not None else None, capture_output=True,
    )
    out, err = r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")
    if check and r.returncode != 0:
        raise WorkspaceError(f"git {args[0]} failed: {err.strip()[-300:]}")
    return r.returncode, out, err


def check_run_id(run_id: str) -> None:
    if not RUN_ID_RE.match(run_id):
        raise WorkspaceError("invalid run_id")


def run_dir(run_id: str) -> Path:
    check_run_id(run_id)
    return settings.workdir.resolve() / run_id


def src_dir(run_id: str) -> Path:
    return run_dir(run_id) / "src"


def require_workspace(run_id: str) -> Path:
    root = src_dir(run_id)
    if not root.is_dir():
        raise WorkspaceError("workspace not found (was the run prepared?)")
    return root


def resolve_safe(run_id: str, rel_path: str) -> Path:
    root = require_workspace(run_id)
    p = (root / rel_path).resolve()
    if not p.is_relative_to(root):
        raise WorkspaceError("path escapes workspace")
    if SKIP_DIRS & set(p.relative_to(root).parts):
        raise WorkspaceError("path not accessible")
    return p


def read_meta(run_id: str) -> dict:
    return json.loads((run_dir(run_id) / "meta.json").read_text())


def prepare_workspace(run_id: str, repo: str, bug_id: str) -> Path:
    check_run_id(run_id)
    if not BUG_ID_RE.match(bug_id):
        raise WorkspaceError("invalid bug_id")
    if not REPO_RE.match(repo) or repo not in settings.allowed_repos_list:
        raise WorkspaceError("repo is not allowlisted")

    base = run_dir(run_id)
    if base.exists():
        shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True)
    clone = base / "clone"
    git(["clone", "--depth", "1", "--quiet", f"https://github.com/{repo}.git", str(clone)],
        cwd=base, check=True, timeout=60)
    if not (clone / bug_id).is_dir():
        raise WorkspaceError(f"unknown bug: {bug_id}")

    src = base / "src"
    shutil.copytree(clone / bug_id, src, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    shutil.rmtree(clone, ignore_errors=True)

    git(["init", "-q", "-b", "main"], src, check=True)
    git(["add", "-A"], src, check=True)
    git(["-c", "user.name=patchpilot", "-c", "user.email=patchpilot@localhost",
         "commit", "-q", "-m", "baseline"], src, check=True)
    (base / "meta.json").write_text(json.dumps({"repo": repo, "bug_id": bug_id}))
    return src


def reset_workspace(run_id: str) -> None:
    """Throw away a failed patch (used by the verify node's single retry)."""
    git(["checkout", "--", "."], require_workspace(run_id), check=True)