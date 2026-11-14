#!/usr/bin/env python3
"""Codex as a bounded CPU-only worker (research/n5/plans/2026-11-09_codex_task.md; CLAUDE.md 'The engineering workflow').

  python3 tools/codex_task.py TASK.json [--dry-run]     # run one task; prints one JSON result
  python3 tools/codex_task.py --cleanup TASK_ID         # remove its worktree and branch (the artifacts are kept)

The task runs in its own git worktree OUTSIDE the checkout (~/.cache/carthage-codex/<id>/wt, branch agent/<id>, from the
base resolved to a commit id), through `codex exec --sandbox workspace-write --ignore-user-config` (model and effort read
once from ~/.codex/config.toml; network off; .git read-only in the sandbox, so Codex cannot commit) with a minimal
environment. The result is "worker_completed" / "worker_failed" / "out_of_scope" (a path outside files_allowed changed)
with verification "pending": only the orchestrator accepts, after its own review, tests and tier1. Never merges."""
import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = Path.home()
WORK = HOME / ".cache/carthage-codex"
KEYS = {"task_id", "objective", "constraints", "acceptance_criteria", "files_allowed", "base", "timeout_s"}
CAP = 20 << 20  # bytes kept per artifact (events, log, diff)
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["status", "summary", "changed_files", "tests_run", "known_issues"],
          "properties": {"status": {"type": "string", "enum": ["completed", "blocked", "failed"]},
                         "summary": {"type": "string"},
                         "changed_files": {"type": "array", "items": {"type": "string"}},
                         "tests_run": {"type": "array", "items": {"type": "string"}},
                         "known_issues": {"type": "array", "items": {"type": "string"}}}}


class TaskError(ValueError):
    pass


def _strs(v, what):
    if not isinstance(v, list) or not v or not all(isinstance(x, str) and x.strip() for x in v):
        raise TaskError(f"{what} must be a non-empty list of non-empty strings")
    return v


def validate(t: dict) -> dict:
    if not isinstance(t, dict) or set(t) - KEYS:
        raise TaskError(f"unknown keys {sorted(set(t) - KEYS) if isinstance(t, dict) else t}")
    if not isinstance(t.get("task_id"), str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", t["task_id"]):
        raise TaskError("task_id must be a slug [a-z0-9_-]")
    if not isinstance(t.get("objective"), str) or not t["objective"].strip():
        raise TaskError("objective must be a non-empty string")
    for k in ("constraints", "acceptance_criteria", "files_allowed"):
        _strs(t.get(k), k)
    for f in t["files_allowed"]:
        parts = f.rstrip("/").split("/")
        if f.startswith("/") or ".." in parts or "." in parts or parts[0] in (".git", "") or "\\" in f:
            raise TaskError(f"files_allowed entry {f!r} must be a repository-relative path (no .., no .git)")
    base = t.get("base", "HEAD")
    if not isinstance(base, str) or not re.fullmatch(r"[A-Za-z0-9_./~^-]+", base) or base.startswith("-"):
        raise TaskError(f"bad base {base!r}")
    timeout = t.get("timeout_s", 3600)
    if type(timeout) is not int or timeout < 1:
        raise TaskError("timeout_s must be a positive integer")
    return {**t, "base": base, "timeout_s": timeout}


def out_of_scope(changed: list[str], allowed: list[str]) -> list[str]:
    """Changed paths not equal to an allowed file nor under an allowed directory (an entry ending in '/')."""
    ok = lambda p: any(p == a or (a.endswith("/") and p.startswith(a)) for a in allowed)  # noqa: E731
    return sorted(p for p in changed if not ok(p))


def changed_paths(porcelain_z: str) -> list[str]:
    """Every path in `git status --porcelain=v1 -z` output (NUL-separated, so no name can fake a separator); a rename
    or copy entry is followed by its original path, and both count."""
    out, fields, i = set(), porcelain_z.split("\0"), 0
    while i < len(fields):
        f = fields[i]
        if len(f) > 3:
            out.add(f[3:])
            if f[0] in "RC" or f[1] in "RC":
                i += 1
                if i < len(fields) and fields[i]:
                    out.add(fields[i])
        i += 1
    return sorted(out)


def prompt(t: dict) -> str:
    li = lambda xs: "\n".join(f"- {x}" for x in xs)  # noqa: E731
    return (f"Task {t['task_id']}: {t['objective']}\n\nHard constraints:\n{li(t['constraints'])}\n"
            f"- Modify ONLY these paths (a trailing / means the directory): {', '.join(t['files_allowed'])}\n"
            "- Do not commit, do not create branches, do not touch .git: the orchestrator reviews and commits.\n"
            "- Do NOT run anything on the GPU (no CUDA binaries, no GPU tests, no nvidia-smi): the GPU is reserved; "
            "CPU-only builds and tests are fine.\n"
            "- Follow AGENTS.md / CLAUDE.md in the repository.\n\n"
            f"Before reporting, check each acceptance criterion:\n{li(t['acceptance_criteria'])}\n\n"
            "Report with the required JSON schema: status completed only if every criterion holds; list every file "
            "you changed, every test command you ran, and every known issue honestly.")


def codex_argv(wt: Path, schema: Path, out: Path, model: str, effort: str) -> list[str]:
    return ["codex", "exec", "-C", str(wt), "--sandbox", "workspace-write", "--ignore-user-config", "-m", model,
            "-c", f"model_reasoning_effort={json.dumps(effort)}", "--json", "--output-schema", str(schema),
            "-o", str(out), "-"]


def worker_env() -> dict:
    """Only what the Codex CLI needs to run and find its login (~/.codex): no other credentials, no CARTHAGE_*."""
    keep = ("HOME", "PATH", "LANG", "LC_ALL", "TERM", "USER", "TMPDIR", "CODEX_HOME")
    return {k: os.environ[k] for k in keep if k in os.environ}


def result(task_id: str, report, changed: list[str], allowed: list[str], events_ok: bool, meta: dict) -> dict:
    oos = out_of_scope(changed, allowed)
    good = events_ok and isinstance(report, dict) and report.get("status") == "completed"
    status = "out_of_scope" if oos else "worker_completed" if good else "worker_failed"
    return {"task_id": task_id, "status": status, "verification": "pending", "changed_files": changed,
            "out_of_scope": oos, "report": report, **meta}


def _run(argv, env=None, cwd=None, timeout=600, stdin=None):
    try:
        p = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, errors="replace", start_new_session=True)
    except OSError as e:
        return 127, "", str(e)
    try:
        out, err = p.communicate(stdin, timeout=timeout)
        try:  # no straggler of the group outlives the command (Codex worker r2 #4)
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        return p.returncode, out, err
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = p.communicate()
        return 124, out, err + f"\ncodex_task: killed after {timeout} s"


def _git_bytes(cwd: Path, *a: str) -> tuple[int, bytes]:
    try:
        r = subprocess.run(["git", *a], cwd=cwd, capture_output=True, timeout=600)
        return r.returncode, r.stdout
    except (OSError, subprocess.TimeoutExpired):
        return 1, b""


def git(*a: str, cwd: str | Path = ROOT, timeout: int = 600):
    return _run(["git", *a], cwd=cwd, timeout=timeout)


def _settings() -> tuple[str, str]:
    c = tomllib.loads((HOME / ".codex/config.toml").read_text())
    return str(c.get("model", "")), str(c.get("model_reasoning_effort", "high"))


def _capable() -> str | None:
    rc, out, err = _run(["codex", "exec", "--help"], timeout=60)
    need = ("--ignore-user-config", "--output-schema", "--sandbox", "--json", "--output-last-message")
    miss = [f for f in need if f not in out + err]
    return None if rc == 0 and not miss else f"codex exec lacks {miss or 'a working --help'}"


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # one JSON result on every path, usage errors included
        print(json.dumps({"status": "error", "error": f"usage: {message}"}, indent=1))
        sys.exit(2)


def main(argv: list[str]) -> int:
    try:
        return _main(argv)
    except OSError as e:  # an artifact write, a full disk: still one JSON result
        print(json.dumps({"status": "error", "error": f"{type(e).__name__}: {e}"}, indent=1))
        return 2


def _main(argv: list[str]) -> int:
    ap = _Parser(description="Codex as a bounded worker in its own worktree")
    ap.add_argument("task", nargs="?", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cleanup", metavar="TASK_ID")
    a = ap.parse_args(argv)

    def emit(obj, rc):
        print(json.dumps(obj, indent=1))
        return rc

    if a.cleanup and (a.dry_run or a.task):  # cleanup is destructive: never mixed with a run or a dry run
        return emit({"status": "error", "error": "--cleanup takes only a task id"}, 2)
    if a.cleanup:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", a.cleanup):
            return emit({"status": "error", "error": "bad task id"}, 2)
        art = WORK / a.cleanup
        wt = art / "wt"
        r1 = git("worktree", "remove", "--force", str(wt)) if wt.exists() else (0, "", "")
        # only the branch this tool created, still at the commit it was created on (the sandbox cannot commit), never a
        # pre-existing or recreated agent/<id>; the marker is consumed (Codex worker r1 #1 / r2 #1)
        marker = art / "created_branch"
        oid = marker.read_text().strip() if marker.is_file() else ""
        if oid:
            marker.unlink()  # consumed by the first cleanup, whatever happens next (Codex worker r3 #2)
        # atomic compare-and-delete: the ref goes only if it still holds the commit this tool created it at (r3 #1)
        r2 = (git("update-ref", "-d", f"refs/heads/agent/{a.cleanup}", oid) if oid else (0, "", "not ours: kept"))
        ours = bool(oid)
        ok = r1[0] == 0 and r2[0] == 0
        return emit({"status": "cleaned" if ok else "error", "worktree_removed": r1[0] == 0,
                     "branch_deleted": ours and r2[0] == 0, "errors": [r1[2].strip(), r2[2].strip()],
                     "artifacts_kept": str(art)}, 0 if ok else 1)
    try:
        t = validate(json.loads(a.task.read_text()))
    except (OSError, ValueError, AttributeError) as e:  # TaskError and JSON errors are ValueErrors
        return emit({"status": "error", "error": f"invalid task: {e}"}, 2)
    art = WORK / t["task_id"]
    wt = art / "wt"
    try:
        model, effort = _settings()
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as e:
        return emit({"status": "error", "error": f"~/.codex/config.toml unreadable: {e}"}, 2)
    rc, oid, err = git("rev-parse", "--verify", "--end-of-options", f"{t['base']}^{{commit}}")
    if rc:
        return emit({"status": "error", "error": f"base {t['base']!r} is not a commit: {err.strip()}"}, 2)
    oid = oid.strip()
    p = prompt(t)
    meta: dict[str, object] = {"base_oid": oid, "model": model, "effort": effort, "prompt_sha256": hashlib.sha256(p.encode()).hexdigest(),
            "worktree": str(wt), "branch": f"agent/{t['task_id']}", "artifacts": str(art),
            "cleanup": f"python3 tools/codex_task.py --cleanup {t['task_id']}"}
    cmd = codex_argv(wt, art / "schema.json", art / "report.json", model, effort)
    if a.dry_run:
        return emit({"status": "dry_run", "task_id": t["task_id"], "codex_argv": cmd, "prompt": p, **meta}, 0)
    if (why := _capable()) is not None:
        return emit({"status": "error", "error": why}, 2)
    try:
        art.mkdir(parents=True)  # atomic: a second run of the same task id is refused, never mixed
    except FileExistsError:
        return emit({"status": "error", "error": f"{art} exists: clean it up first ({meta['cleanup']})"}, 2)
    rc, _, err = git("worktree", "add", "-b", f"agent/{t['task_id']}", str(wt), oid)
    if rc:
        return emit({"status": "error", "error": f"git worktree add failed: {err.strip()}", **meta}, 2)
    (art / "created_branch").write_text(oid + "\n")
    (art / "schema.json").write_text(json.dumps(SCHEMA))
    (art / "prompt.txt").write_text(p)
    vr = _run(["codex", "--version"], timeout=60)
    meta["codex_version"] = vr[1].strip()
    rc, out, err = _run(cmd, env=worker_env(), cwd=str(wt), timeout=t["timeout_s"], stdin=p)
    (art / "events.jsonl").write_text(out[-CAP:])
    (art / "codex.log").write_text(err[-CAP:])
    events = []
    for line in out.splitlines():
        try:
            events.append(json.loads(line).get("type"))
        except (ValueError, AttributeError):
            pass
    events_ok = rc == 0 and "turn.completed" in events and "turn.failed" not in events
    try:
        report = json.loads((art / "report.json").read_text())
    except (OSError, ValueError):
        report = None
    s1, porcelain, _ = git("status", "--porcelain=v1", "-z", "--untracked-files=all", cwd=str(wt))
    changed = changed_paths(porcelain)
    s2 = git("add", "--intent-to-add", "--all", cwd=str(wt))[0]  # untracked files show in the diff (index only)
    s3, diff = _git_bytes(wt, "diff", "--binary", "HEAD")
    s5, diff2 = _git_bytes(wt, "diff", "--binary", "HEAD")
    if s5 or diff2 != diff:  # the content moved while it was collected (Codex worker r3 #3)
        s3 = s3 or 1
    s4, again, _ = git("status", "--porcelain=v1", "-z", "--untracked-files=all", cwd=str(wt))
    if s4 or changed_paths(again) != changed:  # the tree moved while it was collected (Codex worker r2 #4)
        s4 = s4 or 1
    (art / "diff.patch").write_bytes(diff)  # complete and byte-exact: the orchestrator applies it (r3 #4)
    if s1 or s2 or s3 or s4:  # a failed git step never reads as "no changes" (Codex worker r1 #3)
        events_ok = False
        meta["git_error"] = {"status": s1, "add": s2, "diff": s3, "recheck": s4}
    meta.update({"codex_rc": rc, "events": sorted(set(e for e in events if e)), "diff": str(art / "diff.patch")})
    r = result(t["task_id"], report, changed, t["files_allowed"], events_ok, meta)
    (art / "result.json").write_text(json.dumps(r, indent=1) + "\n")
    return emit(r, 0 if r["status"] == "worker_completed" else 1)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
