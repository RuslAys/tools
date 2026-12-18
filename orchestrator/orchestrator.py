#!/usr/bin/env python3
"""Minimal multi-agent orchestrator for spec writing, coding, and review loops."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
from typing import Any, Callable
import uuid

from adapters import (
    AgentChoice,
    Role,
    RunResult,
    SessionNotFoundError,
    UsageLimitError,
    drain_terminated_process,
    git_toplevel,
    is_session_not_found_error,
    parse_turn,
    parse_verdict,
    redact_command,
    run_agent,
    terminate_process_group,
)

CANONICAL_AGENTS = ("claude", "codex", "agy")
_UNSET = object()

VERDICT_SCHEMA = Path(__file__).resolve().parent / "verdict.schema.json"
TURN_SCHEMA = Path(__file__).resolve().parent / "turn.schema.json"
DEFAULT_PROJECT_FILE = Path(".orchestrator") / "project.md"
GIT_RUN_EXCLUDE_PATHSPECS = (
    "--",
    ".",
    ":(exclude).orchestrator/runs",
    ":(glob,exclude)**/.orchestrator/runs/**",
)
MAX_INLINE_DIFF_CHARS = 16_000
MAX_HUMAN_ROUNDS = 10
DEFAULT_MAX_ROUNDS = 6
HANDOFF_INSTRUCTION = (
    "If you need a user decision, clarification, or manual action before finishing, "
    "set status='needs_human' and list concrete items in `questions` instead of guessing. "
    "Never ask the user to paste passwords, API keys, tokens, or secrets into your prompt; "
    "if authentication is required, instruct them to run the separate login/auth flow outside "
    "this prompt and confirm once complete. Never echo private user replies verbatim in `summary`. "
    "Otherwise complete the task and set status='done' with `questions: []`."
)

_SECRET_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----", re.DOTALL),
    re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(
        r"(?i)\b((?:api|access|refresh|auth|client|session|private)[_-]?(?:key|token|secret)|password|passwd|pwd|secret|token)\s*([:=])\s*['\"]?[^\s'\"]+['\"]?"
    ),
    re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9]{12,}|github_pat_[A-Za-z0-9_]{12,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|glpat-[A-Za-z0-9_-]{12,}|npm_[A-Za-z0-9]{12,})\b"),
)


class HumanInputRequired(RuntimeError):
    """Raised when an agent requests human input that cannot be answered interactively."""


def _resolve_input_path(path: Path, cwd: Path, label: str) -> Path:
    path = path.expanduser()
    if path.is_absolute():
        resolved = path
    elif (cwd / path).exists():
        resolved = (cwd / path).resolve()
    elif path.exists():
        resolved = path.resolve()
    else:
        resolved = cwd / path
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return resolved


def _load_project_context(
    cwd: Path,
    extra_dirs: tuple[Path, ...] = (),
    project_text: str | None = None,
    project_file: Path | None = None,
) -> tuple[str, Path | None]:
    """Build project context from explicit flags or <cwd>/.orchestrator/project.md."""
    sections = [f"Working directory: `{cwd}`"]
    if extra_dirs:
        dirs_list = ", ".join(f"`{d}`" for d in extra_dirs)
        sections.append(f"Additional directories: {dirs_list}")

    resolved_file: Path | None = None
    file_content = None
    if project_file is not None:
        resolved_file = _resolve_input_path(project_file, cwd, "Project context file")
        file_content = resolved_file.read_text(encoding="utf-8").strip()
    elif (cwd / DEFAULT_PROJECT_FILE).is_file():
        resolved_file = (cwd / DEFAULT_PROJECT_FILE).resolve()
        file_content = resolved_file.read_text(encoding="utf-8").strip()

    if file_content:
        sections.append(file_content)
    if project_text and project_text.strip():
        sections.append(project_text.strip())

    return "Project context:\n" + "\n\n".join(sections) + "\n\n", resolved_file


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (slug[:40] or "task").strip("-")


def _git_run(cwd: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)


def _git_output(cwd: Path, args: list[str]) -> str | None:
    proc = _git_run(cwd, args)
    return proc.stdout.strip() if proc.returncode == 0 else None


def _git_require(cwd: Path, args: list[str], *, strip: bool = True) -> str:
    proc = _git_run(cwd, args)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"git {' '.join(args)} failed in {cwd}: {err}")
    return proc.stdout.strip() if strip else proc.stdout.rstrip("\r\n")


def _resolve_git_ref(cwd: Path, ref: str, *, require_commit: bool = True) -> str:
    if not ref.strip():
        raise ValueError("--base must be a non-empty git ref")
    proc = _git_run(cwd, ["rev-parse", "--verify", f"{ref}^{{commit}}"])
    if proc.returncode == 0:
        return proc.stdout.strip()
    if not require_commit:
        tree_proc = _git_run(cwd, ["rev-parse", "--verify", f"{ref}^{{tree}}"])
        if tree_proc.returncode == 0:
            return tree_proc.stdout.strip()
    err = (proc.stderr or proc.stdout).strip()
    raise ValueError(f"Invalid git base ref {ref!r} in {cwd}: {err}")


def _git_empty_tree(cwd: Path) -> str:
    # Works for both SHA-1 and SHA-256 repositories.
    return _git_require(cwd, ["hash-object", "-t", "tree", "/dev/null"])


def _discover_repos(cwd: Path, extra_dirs: tuple[Path, ...]) -> tuple[list[Path], list[Path]]:
    """Return (distinct_git_roots, non_git_dirs) across cwd and extra_dirs."""
    roots: list[Path] = []
    non_git: list[Path] = []
    for target in (cwd, *extra_dirs):
        root = git_toplevel(target)
        if root is not None:
            if root not in roots:
                roots.append(root)
        elif target not in non_git:
            non_git.append(target)
    return roots, non_git


def _truncate_diff(
    diff: str, limit: int, *, hint: str = "inspect remaining files in workspace directly"
) -> str:
    if len(diff) <= limit:
        return diff
    return f"{diff[:limit]}\n... [diff truncated; {hint}]"


def _split_git_diff_sections(diff: str) -> list[str]:
    if not diff:
        return []
    return [part for part in re.split(r"(?m)(?=^diff --git )", diff) if part]


def _split_file_hunks(section: str) -> tuple[str, list[str]]:
    parts = re.split(r"(?m)(?=^@@ )", section)
    return parts[0], parts[1:]


def _diff_metadata_lines(header: str) -> tuple[str, ...]:
    prefixes = (
        "old mode ",
        "new mode ",
        "deleted file mode ",
        "new file mode ",
        "rename from ",
        "rename to ",
        "copy from ",
        "copy to ",
        "Binary files ",
    )
    return tuple(line for line in header.splitlines() if line.startswith(prefixes))


def _unique_staged_diff(staged_diff: str, working_diff: str) -> str:
    """Return only staged file metadata/hunks not already present verbatim in working_diff."""
    if not staged_diff:
        return ""
    working_by_file: dict[str, tuple[str, str, set[str]]] = {}
    for sec in _split_git_diff_sections(working_diff):
        first_line = sec.splitlines()[0]
        w_header, hunks = _split_file_hunks(sec)
        working_by_file[first_line] = (sec, w_header, {h.rstrip("\r\n") for h in hunks})

    unique_parts: list[str] = []
    for sec in _split_git_diff_sections(staged_diff):
        first_line = sec.splitlines()[0]
        work_entry = working_by_file.get(first_line)
        if work_entry is None:
            unique_parts.append(sec)
            continue
        work_sec, work_header, work_hunks = work_entry
        if sec.rstrip("\r\n") == work_sec.rstrip("\r\n"):
            continue
        header, staged_hunks = _split_file_hunks(sec)
        if not staged_hunks:
            unique_parts.append(sec)
            continue
        distinct_hunks = [h for h in staged_hunks if h.rstrip("\r\n") not in work_hunks]
        meta_differs = _diff_metadata_lines(header) != _diff_metadata_lines(work_header)
        if distinct_hunks or meta_differs:
            unique_parts.append(header + "".join(distinct_hunks))
    return "".join(unique_parts).strip()


def _allocate_diff_budgets(len_working: int, len_staged: int, total: int) -> tuple[int, int]:
    """Preserve the full working-tree patch whenever it fits, then spend remaining budget on staged diffs."""
    if len_working <= total:
        return len_working, max(total - len_working, 0)
    if len_staged == 0:
        return total, 0
    half = max(total // 2, 1)
    staged_limit = min(len_staged, half)
    return max(total - staged_limit, 1), staged_limit


def _collect_git_context(
    cwd: Path, base_sha: str | None, *, strict_base: bool = False, diff_budget: int = MAX_INLINE_DIFF_CHARS
) -> str:
    if strict_base and (base_sha is None or not base_sha.strip()):
        raise ValueError("--base must be a non-empty git ref")

    if git_toplevel(cwd) is None:
        if strict_base:
            raise ValueError(f"Cannot resolve --base {base_sha!r}: {cwd} is not a git repository")
        return "(Not a git repository; inspect workspace files directly.)"

    # Repo discovery succeeded; fail loudly if git status itself fails (e.g. corrupt index).
    # Exclude .orchestrator/runs so run ledgers never appear in review diffs or untracked lists.
    status = _git_require(
        cwd, ["status", "--short", "--untracked-files=all", *GIT_RUN_EXCLUDE_PATHSPECS], strip=False
    )
    untracked = [line[3:] for line in status.splitlines() if line.startswith("?? ")]
    parts = [f"git status --short:\n{status or '(clean)'}"]

    if base_sha is not None:
        resolved_base = _resolve_git_ref(cwd, base_sha, require_commit=strict_base)
        raw_diff = _git_require(cwd, ["diff", resolved_base, *GIT_RUN_EXCLUDE_PATHSPECS])
        raw_staged = _git_require(cwd, ["diff", "--cached", resolved_base, *GIT_RUN_EXCLUDE_PATHSPECS])
        unique_staged = _unique_staged_diff(raw_staged, raw_diff)
        working_limit, staged_limit = _allocate_diff_budgets(
            len(raw_diff), len(unique_staged), diff_budget
        )
        stat = _git_require(cwd, ["diff", resolved_base, "--stat", *GIT_RUN_EXCLUDE_PATHSPECS])
        diff = (
            _truncate_diff(
                raw_diff,
                working_limit,
                hint=f"inspect remaining changes directly with `git diff {resolved_base}`",
            )
            if raw_diff
            else ""
        )
        if stat:
            parts.append(f"git diff {base_sha} --stat:\n{stat}")
        if diff:
            parts.append(f"git diff {base_sha}:\n```diff\n{diff}\n```")
        if unique_staged:
            staged_stat = _git_require(
                cwd, ["diff", "--cached", resolved_base, "--stat", *GIT_RUN_EXCLUDE_PATHSPECS]
            )
            if staged_stat:
                parts.append(f"git diff --cached {base_sha} --stat:\n{staged_stat}")
            staged_hint = f"inspect staged changes directly with `git diff --cached {resolved_base}`"
            if staged_limit > 0:
                staged_diff = _truncate_diff(unique_staged, staged_limit, hint=staged_hint)
                parts.append(f"Staged diff (git diff --cached {base_sha}):\n```diff\n{staged_diff}\n```")
            else:
                parts.append(
                    f"Staged diff (git diff --cached {base_sha}): "
                    f"[omitted due to inline diff budget; {staged_hint}]"
                )
    else:
        half = max(diff_budget // 2, 1)
        staged_stat = _git_require(cwd, ["diff", "--cached", "--stat", *GIT_RUN_EXCLUDE_PATHSPECS])
        staged_diff = _truncate_diff(
            _git_require(cwd, ["diff", "--cached", *GIT_RUN_EXCLUDE_PATHSPECS]),
            half,
            hint="inspect staged changes directly with `git diff --cached`",
        )
        unstaged_stat = _git_require(cwd, ["diff", "--stat", *GIT_RUN_EXCLUDE_PATHSPECS])
        unstaged_diff = _truncate_diff(
            _git_require(cwd, ["diff", *GIT_RUN_EXCLUDE_PATHSPECS]),
            half,
            hint="inspect remaining unstaged changes directly with `git diff`",
        )
        if staged_stat:
            parts.append(f"git diff --cached --stat:\n{staged_stat}")
        if staged_diff:
            parts.append(f"Staged diff (git diff --cached):\n```diff\n{staged_diff}\n```")
        if unstaged_stat:
            parts.append(f"git diff --stat:\n{unstaged_stat}")
        if unstaged_diff:
            parts.append(f"Unstaged diff (git diff):\n```diff\n{unstaged_diff}\n```")

    if untracked:
        listed = ", ".join(f"`{p}`" for p in untracked)
        parts.append(f"Untracked files (inspect directly in workspace): {listed}")

    return "\n\n".join(parts)


def _collect_workspace_changes(
    cwd: Path,
    extra_dirs: tuple[Path, ...],
    *,
    repo_baselines: dict[Path, str | None] | None = None,
    base_ref: str | None = None,
    strict_base: bool = False,
) -> str:
    if strict_base and (base_ref is None or not base_ref.strip()):
        raise ValueError("--base must be a non-empty git ref")

    roots, non_git = _discover_repos(cwd, extra_dirs)
    cwd_root_path = git_toplevel(cwd)
    if strict_base and cwd_root_path is None:
        raise ValueError(f"Cannot resolve --base {base_ref!r}: {cwd} is not a git repository")

    if not roots:
        return "(Not a git repository; inspect workspace files directly.)"

    per_repo_budget = max(MAX_INLINE_DIFF_CHARS // len(roots), 2_000)
    sections: list[str] = []

    for root in roots:
        if repo_baselines is not None:
            # Repos initialized during the run have no prior baseline; diff against the empty tree.
            ref = repo_baselines[root] if root in repo_baselines else _git_empty_tree(root)
            strict = False
        else:
            is_primary = root == cwd_root_path
            ref = base_ref if is_primary else None
            strict = strict_base and is_primary
        ctx = _collect_git_context(root, ref, strict_base=strict, diff_budget=per_repo_budget)
        if len(roots) > 1 or non_git:
            sections.append(f"Repository `{root}`:\n{ctx}")
        else:
            sections.append(ctx)

    for folder in non_git:
        sections.append(f"Non-git directory `{folder}`: inspect workspace files directly.")

    return "\n\n".join(sections)


def _run_verify(cmd: str, cwd: Path, timeout_s: float) -> tuple[bool, str]:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        shell=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        terminate_process_group(proc)
        drained, stdout, stderr = drain_terminated_process(proc)
        # POSIX cannot confirm cleanup of detached redirected children after a verify timeout;
        # stop the run rather than launching the fixer concurrently.
        detail = " (detached child processes still hold stdio open)" if not drained else ""
        partial = "\n".join(p for p in (stdout.strip(), stderr.strip()) if p)
        msg = f"Verification command timed out after {timeout_s}s{detail}; stopping run: {cmd}"
        raise RuntimeError(f"{msg}\n{partial[-4000:]}" if partial else msg) from exc
    except BaseException:
        terminate_process_group(proc)
        drain_terminated_process(proc)
        raise
    # Kill any lingering background children in the verification group before returning.
    terminate_process_group(proc)
    combined = "\n".join(p for p in (stdout.strip(), stderr.strip()) if p)
    return proc.returncode == 0, combined[-4000:]


class RunLedger:
    """Persists step history to .orchestrator/runs/<id>.json after every turn."""

    def __init__(self, cwd: Path, task_kind: str, label: str, meta: dict[str, Any]):
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = uuid.uuid4().hex[:8]
        self.path = cwd / ".orchestrator" / "runs" / f"{ts}-{run_id}-{task_kind}-{_slugify(label)}.json"
        self.data: dict[str, Any] = {
            "run_id": run_id,
            "started_at": ts,
            "task": task_kind,
            "status": "running",
            "meta": meta,
            "steps": [],
        }

    def record(self, step: dict[str, Any], *, flush: bool = True) -> None:
        self.data["steps"].append(step)
        if flush:
            self.save()

    def finish(self, status: str, *, flush: bool = True) -> None:
        self.data["status"] = status
        self.data["finished_at"] = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        if flush:
            self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2) + "\n", encoding="utf-8")

    def cleanup(self, extra_ledger: Path | None = None) -> None:
        runs_dir = self.path.parent
        targets: list[Path] = [self.path]
        if extra_ledger is not None:
            targets.append(extra_ledger)
        for path in targets:
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        for directory in (runs_dir, runs_dir.parent):
            try:
                directory.rmdir()
            except OSError:
                break


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _format_feedback(verdict: dict[str, Any]) -> str:
    if verdict["blocking"]:
        return json.dumps(verdict["blocking"], indent=2)
    return json.dumps(
        {"summary": verdict["summary"], "non_blocking": verdict["non_blocking"]},
        indent=2,
    )


def _print_verdict(round_num: int, max_rounds: int, verdict: dict[str, Any]) -> None:
    tag = "APPROVED" if verdict["approved"] else f"CHANGES REQUESTED ({len(verdict['blocking'])} blocking)"
    _log(f"[review {round_num}/{max_rounds}] {tag}: {verdict['summary']}")
    for idx, item in enumerate(verdict["blocking"], 1):
        loc = f" ({item['location']})" if item["location"] else ""
        _log(f"  {idx}.{loc} {item['issue']} -> {item['suggested_fix']}")


def _build_rerun_command(ledger_path: Path, new_max_rounds: int) -> str:
    script = Path(__file__).resolve()
    return shlex.join(["python3", str(script), "resume", str(ledger_path), "--max-rounds", str(new_max_rounds)])


def _alternative_agents(failed_name: str, prefer_avoid: str | None = None) -> list[str]:
    others = [a for a in CANONICAL_AGENTS if a != failed_name]
    if prefer_avoid and prefer_avoid in others:
        others.sort(key=lambda a: a == prefer_avoid)
    return others


def _print_usage_limit_handoff(
    *,
    exc: UsageLimitError,
    step_name: str,
    failed_agent: AgentChoice,
    author: AgentChoice,
    reviewer: AgentChoice,
    fixer: AgentChoice,
    ledger_path: Path,
    dry_run: bool,
) -> None:
    if step_name.startswith("review-"):
        alts = _alternative_agents(failed_agent.name, prefer_avoid=author.name)
        flag_builder = lambda alt: ["--reviewer", alt]
    elif step_name.startswith("fix"):
        alts = _alternative_agents(failed_agent.name, prefer_avoid=reviewer.name)
        flag_builder = lambda alt: ["--fixer", alt]
    else:
        alts = _alternative_agents(failed_agent.name, prefer_avoid=reviewer.name)
        if fixer.same_session_target(author):
            flag_builder = lambda alt: ["--author", alt, "--fixer", alt]
        else:
            flag_builder = lambda alt: ["--author", alt]

    _log(f"\n[usage-limit] {exc.agent} hit its usage/quota limit during step '{step_name}':")
    _log(f"  Detail: {exc.detail}")
    if dry_run:
        _log("  (dry-run: no ledger saved)")
        return
    script = str(Path(__file__).resolve())
    _log(f"  Ledger: {ledger_path}")
    _log("  Rerun with another agent:")
    primary = shlex.join(["python3", script, "resume", str(ledger_path), *flag_builder(alts[0])])
    _log(f"    {primary}")
    if len(alts) > 1:
        alt_cmd = shlex.join(["python3", script, "resume", str(ledger_path), *flag_builder(alts[1])])
        _log(f"    (or: {alt_cmd})")


def _print_review_usage_limit_handoff(
    *,
    exc: UsageLimitError,
    failed_reviewer: AgentChoice,
    cwd: Path,
    extra_dirs: tuple[Path, ...],
    prompt: str | None,
    spec_path: Path | None,
    base_ref: str | None,
    project_text: str | None,
    project_file: Path | None,
) -> None:
    alts = _alternative_agents(failed_reviewer.name)
    script = str(Path(__file__).resolve())

    def build_cmd(alt: str) -> str:
        argv = ["python3", script, "review"]
        if prompt:
            argv.append(prompt)
        argv += ["--dir", str(cwd), "--reviewer", alt]
        for d in extra_dirs:
            argv += ["--add-dir", str(d)]
        if spec_path:
            argv += ["--spec", str(spec_path)]
        if base_ref is not None:
            argv += ["--base", base_ref]
        if project_text:
            argv += ["--project", project_text]
        if project_file:
            argv += ["--project-file", str(project_file)]
        return shlex.join(argv)

    _log(f"\n[usage-limit] {exc.agent} hit its usage/quota limit during one-shot review:")
    _log(f"  Detail: {exc.detail}")
    _log("  Rerun with another agent:")
    _log(f"    {build_cmd(alts[0])}")
    if len(alts) > 1:
        _log(f"    (or: {build_cmd(alts[1])})")


def _print_limit_handoff(
    *,
    max_rounds: int,
    ledger_path: Path,
    dry_run: bool,
    verdict: dict[str, Any] | None = None,
    verify_cmd: str | None = None,
    verify_output: str | None = None,
) -> None:
    suggested = max_rounds + 2
    _log(f"\n[human-decision] Stopped after {max_rounds} review round(s) — what's left:")
    if verdict is not None:
        if verdict["summary"]:
            _log(f"  Summary: {verdict['summary']}")
        if verdict["blocking"]:
            _log(f"  Blocking issues ({len(verdict['blocking'])}):")
            for idx, item in enumerate(verdict["blocking"], 1):
                loc = f" ({item['location']})" if item["location"] else ""
                _log(f"    {idx}.{loc} {item['issue']}")
        elif verdict["non_blocking"]:
            _log("  Unresolved notes:")
            for idx, note in enumerate(verdict["non_blocking"][:5], 1):
                _log(f"    {idx}. {note}")
    elif verify_cmd is not None:
        _log(f"  Failing verify gate: {verify_cmd}")
        tail = [line for line in (verify_output or "").splitlines() if line.strip()][-5:]
        for line in tail:
            _log(f"    {line}")

    if dry_run:
        _log("  (dry-run: no ledger saved)")
        return
    _log(f"  Ledger: {ledger_path}")
    _log("  Rerun the review loop with a new limit:")
    _log(f"    {_build_rerun_command(ledger_path, suggested)}")


def _step_record(
    name: str, result: RunResult, extra: dict[str, Any] | None = None, *, dry_run: bool = False
) -> dict[str, Any]:
    safe_cmd = redact_command(result.cmd)
    if dry_run:
        _log(f"  dry-run cmd: {shlex.join(safe_cmd)}")
    entry: dict[str, Any] = {
        "step": name,
        "agent": result.agent,
        "duration_s": result.duration_s,
        "session_id": result.session_id,
        "cmd": safe_cmd,
    }
    if extra:
        entry.update(extra)
    return entry


def _sanitize_decision_text(text: str) -> str:
    cleaned = text
    for idx, pat in enumerate(_SECRET_PATTERNS):
        if idx == 1:
            cleaned = pat.sub(r"\1 [REDACTED]", cleaned)
        elif idx == 2:
            cleaned = pat.sub(r"\1\2[REDACTED]", cleaned)
        else:
            cleaned = pat.sub("[REDACTED]", cleaned)
    return " ".join(cleaned.split())


def _scrub_private_text(text: str, private_replies: list[str]) -> str:
    """Scrub secret patterns and any private user replies from persisted/logged text."""
    cleaned = _sanitize_decision_text(text)
    for secret in private_replies:
        raw = secret.strip()
        if not raw:
            continue
        cleaned = cleaned.replace(raw, "[REDACTED]")
        for tok in raw.split():
            if len(tok) >= 6:
                cleaned = cleaned.replace(tok, "[REDACTED]")
    return cleaned


def _scrub_turn(
    turn: dict[str, Any], private_replies: list[str], *, suppress_free_text: bool = False
) -> dict[str, Any]:
    if suppress_free_text:
        return {
            "status": turn["status"],
            "summary": "[suppressed: prior private session]" if turn["summary"] else "",
            "questions": [
                f"[suppressed question {idx}: prior private session; inspect session directly]"
                for idx in range(1, len(turn["questions"]) + 1)
            ] if turn["status"] == "needs_human" else [],
        }
    if not private_replies:
        return turn
    return {
        "status": turn["status"],
        "summary": _scrub_private_text(turn["summary"], private_replies),
        "questions": [_scrub_private_text(q, private_replies) for q in turn["questions"]],
    }


def _format_decisions_block(decisions: list[str]) -> str:
    if not decisions:
        return ""
    lines = "\n".join(f"- {d}" for d in decisions)
    return f"Approved user decisions for this run:\n{lines}\n\n"


def _prompt_human(
    agent_label: str, turn: dict[str, Any], input_fn: Callable[[str], str] | None
) -> tuple[str | None, str | None]:
    """Prompt user for a private reply and an optional approved decision summary to share."""
    _log(f"\n[{agent_label}] Needs your input:")
    if turn["summary"]:
        _log(f"  {turn['summary']}")
    for idx, q in enumerate(turn["questions"], 1):
        _log(f"  {idx}. {q}")
    _log("  (Do not paste secrets/tokens here; complete any auth/login in another shell and confirm.)")

    if input_fn is None:
        if not sys.stdin.isatty():
            return None, None
        reader = input
    else:
        reader = input_fn

    reply: str | None = None
    while True:
        try:
            candidate = reader("Your reply (or 'q' to stop): ").strip()
        except (EOFError, KeyboardInterrupt, StopIteration):
            return None, None
        if not candidate:
            _log("  (empty reply ignored; type your response or 'q' to stop)")
            continue
        if candidate.lower() in ("q", "quit", "abort"):
            return None, None
        reply = candidate
        break

    # Explicitly opt in to sharing a sanitized summary with reviewers/resumed runs.
    approved_summary: str | None = None
    try:
        share = reader(
            "Share a decision summary with reviewers/resumed runs? "
            "(Enter to keep private, 'y' to share reply, or type summary): "
        ).strip()
    except (EOFError, KeyboardInterrupt, StopIteration):
        share = ""

    if share and share.lower() not in ("n", "no"):
        if share.lower() in ("y", "yes"):
            asked = turn["questions"] or ([turn["summary"]] if turn["summary"] else [])
            asked_txt = "; ".join(_sanitize_decision_text(q) for q in asked)
            sanitized = _sanitize_decision_text(reply)
            approved_summary = f"{asked_txt} -> {sanitized}" if asked_txt else sanitized
        else:
            approved_summary = _sanitize_decision_text(share)

    return reply, approved_summary


def _run_interactive_step(
    *,
    step_name: str,
    agent: AgentChoice,
    role: Role,
    prompt: str,
    cwd: Path,
    extra_dirs: tuple[Path, ...],
    ledger: RunLedger,
    decisions: list[str],
    private_replies: list[str],
    prior_private_session: bool = False,
    resume_id: str | None = None,
    pending_turn: dict[str, Any] | None = None,
    timeout_s: int = 600,
    dry_run: bool = False,
    runner: Callable[..., RunResult] = run_agent,
    input_fn: Callable[[str], str] | None = None,
    max_human_rounds: int = MAX_HUMAN_ROUNDS,
) -> tuple[RunResult | None, str | None]:
    """Run an author/fixer step, relaying needs_human questions to the terminal until done."""
    current_prompt = f"{prompt}\n\n{HANDOFF_INSTRUCTION}"
    current_resume = resume_id
    current_private_input: str | None = None
    history: list[tuple[list[str], str]] = []
    start_turn_idx = 0

    def _collect_human_turn(turn: dict[str, Any], human_idx: int) -> None:
        nonlocal current_prompt, current_private_input
        reply, approved_summary = _prompt_human(agent.label(), turn, input_fn)
        if reply is None:
            sid_hint = f" (resume manually with session_id={current_resume})" if current_resume else ""
            raise HumanInputRequired(
                f"{agent.label()} requires human input and no reply was provided{sid_hint}"
            )

        # Keep raw replies out of ledgers; scrub from any echoed agent summaries when kept private.
        if approved_summary is None:
            private_replies.append(reply)
            ledger.data["meta"]["has_private_replies"] = True
        else:
            decisions.append(approved_summary)
            ledger.data["meta"]["approved_decisions"] = list(decisions)
            if approved_summary != reply:
                private_replies.append(reply)
                ledger.data["meta"]["has_private_replies"] = True

        ledger.record(
            {
                "step": f"{step_name}-human-{human_idx}",
                "reply_received": True,
                "decision_shared": approved_summary is not None,
            },
            flush=not dry_run,
        )
        asked = turn["questions"] or ([turn["summary"]] if turn["summary"] else [])
        history.append((asked, reply))
        if current_resume:
            current_prompt = f"Continue and complete the task.\n\n{HANDOFF_INSTRUCTION}"
            current_private_input = reply
        else:
            qa_lines = []
            for idx, (qs, ans) in enumerate(history, 1):
                q_text = "; ".join(qs) if qs else "(see prior summary)"
                qa_lines.append(f"Q{idx}: {q_text}\nA{idx}: {ans}")
            current_prompt = f"{prompt}\n\nContinue and complete the task.\n\n{HANDOFF_INSTRUCTION}"
            current_private_input = "Previous Q&A with the user:\n" + "\n\n".join(qa_lines)

    if pending_turn is not None:
        if dry_run:
            qs = "; ".join(pending_turn.get("questions", [])) or pending_turn.get("summary", "")
            _log(
                f"  [dry-run] pending human input for {step_name} ({agent.label()}, "
                f"session={current_resume or 'new'}): {qs}"
            )
            current_prompt = (
                f"Continue and complete the task.\n\n{HANDOFF_INSTRUCTION}"
                if current_resume
                else f"{prompt}\n\nContinue and complete the task.\n\n{HANDOFF_INSTRUCTION}"
            )
            current_private_input = "[dry-run reply]"
            start_turn_idx = 1
        else:
            # Persist the restored checkpoint before prompting so re-pausing preserves turn and session.
            ledger.record(
                {
                    "step": step_name,
                    "agent": agent.label(),
                    "session_id": current_resume,
                    "turn": pending_turn,
                    "restored": True,
                },
                flush=True,
            )
            _collect_human_turn(pending_turn, 1)
            start_turn_idx = 1

    for turn_idx in range(start_turn_idx, max_human_rounds + 1):
        sub_step = step_name if turn_idx == 0 else f"{step_name}-reply-{turn_idx}"
        call_kwargs: dict[str, Any] = {
            "extra_dirs": extra_dirs,
            "schema_path": TURN_SCHEMA,
            "resume_id": current_resume,
            "timeout_s": timeout_s,
            "dry_run": dry_run,
        }
        if current_private_input is not None:
            call_kwargs["private_input"] = current_private_input
        used_prior_private = prior_private_session and bool(current_resume)
        res = runner(agent, role, current_prompt, cwd, **call_kwargs)
        current_private_input = None
        turn = _scrub_turn(parse_turn(res), private_replies, suppress_free_text=used_prior_private)
        if res.session_id:
            current_resume = res.session_id
        ledger.record(
            _step_record(sub_step, res, {"turn": turn, "session_id": current_resume}, dry_run=dry_run),
            flush=not dry_run,
        )

        if turn["status"] == "done":
            if turn["summary"] and not dry_run and not used_prior_private:
                _log(f"[{step_name}:{agent.label()}] {turn['summary']}")
            return res, current_resume

        if turn_idx >= max_human_rounds:
            raise HumanInputRequired(
                f"{agent.label()} still requested human input after {max_human_rounds} Q&A rounds"
            )

        _collect_human_turn(turn, turn_idx + 1)

    raise AssertionError("unreachable")


def _scrub_exception(
    exc: Exception, private_replies: list[str], *, suppress_free_text: bool = False
) -> Exception:
    """Return an exception of the same type with any private replies redacted from its message."""
    if suppress_free_text and not isinstance(exc, HumanInputRequired):
        if isinstance(exc, UsageLimitError):
            return UsageLimitError(exc.agent, exc.role, "[suppressed: prior private session]")
        msg = "Step failed (error details suppressed: prior private session)"
        try:
            return type(exc)(msg)
        except TypeError:
            return RuntimeError(msg)
    if not private_replies:
        return exc
    if isinstance(exc, UsageLimitError):
        detail = _scrub_private_text(exc.detail, private_replies)
        return UsageLimitError(exc.agent, exc.role, detail)
    scrubbed = _scrub_private_text(str(exc), private_replies)
    if scrubbed == str(exc):
        return exc
    try:
        return type(exc)(scrubbed)
    except TypeError:
        return RuntimeError(scrubbed)


def _run_review_step(
    *,
    step_name: str,
    reviewer: AgentChoice,
    full_prompt: str,
    resumed_prompt: str,
    cwd: Path,
    extra_dirs: tuple[Path, ...],
    reviewer_session: str | None,
    fresh_reviewer: bool,
    ledger: RunLedger,
    timeout_s: int,
    dry_run: bool,
    runner: Callable[..., RunResult],
) -> tuple[RunResult, str | None]:
    """Run a read-only review turn, falling back to a fresh full-context review if resume fails to restore the session."""
    requested_session = None if fresh_reviewer else reviewer_session
    prompt = resumed_prompt if requested_session else full_prompt
    res: RunResult | None = None
    fallback_reason: str | None = None
    try:
        res = runner(
            reviewer,
            "review",
            prompt,
            cwd,
            extra_dirs=extra_dirs,
            schema_path=VERDICT_SCHEMA,
            resume_id=requested_session,
            timeout_s=timeout_s,
            dry_run=dry_run,
        )
    except RuntimeError as exc:
        if (
            not dry_run
            and requested_session
            and not isinstance(exc, UsageLimitError)
            and (isinstance(exc, SessionNotFoundError) or is_session_not_found_error(str(exc)))
        ):
            fallback_reason = "session not found"
        else:
            raise

    if res is not None and not dry_run and requested_session and res.session_id != requested_session:
        fallback_reason = f"got session {res.session_id!r}"

    if fallback_reason is not None:
        _log(
            f"[reviewer:{reviewer.label()}] Could not restore session {requested_session!r} "
            f"({fallback_reason}); running a fresh review"
        )
        ledger.data["meta"]["initial_reviewer_session_id"] = None
        ledger.record(
            {
                "step": f"{step_name}-session-reset",
                "agent": reviewer.label(),
                "session_id": None,
                "session_reset": True,
                "reason": fallback_reason,
            },
            flush=not dry_run,
        )
        res = runner(
            reviewer,
            "review",
            full_prompt,
            cwd,
            extra_dirs=extra_dirs,
            schema_path=VERDICT_SCHEMA,
            resume_id=None,
            timeout_s=timeout_s,
            dry_run=dry_run,
        )

    assert res is not None
    next_session = (
        None
        if fresh_reviewer
        else ((requested_session or res.session_id) if dry_run else res.session_id)
    )
    return res, next_session


def _run_fixer_step(
    *,
    step_name: str,
    fixer: AgentChoice,
    role: Role,
    full_prompt: str,
    resumed_prompt: str,
    cwd: Path,
    extra_dirs: tuple[Path, ...],
    fixer_session: str | None,
    fresh_fixer: bool,
    allow_session_fallback: bool,
    ledger: RunLedger,
    decisions: list[str],
    private_replies: list[str],
    prior_private_session: bool,
    timeout_s: int,
    dry_run: bool,
    runner: Callable[..., RunResult],
    input_fn: Callable[[str], str] | None,
) -> tuple[RunResult | None, str | None]:
    """Run a fixer turn, reusing one session across rounds unless fresh_fixer is set."""
    requested_session = None if fresh_fixer else fixer_session
    prompt = resumed_prompt if requested_session else full_prompt
    steps_before = len(ledger.data["steps"])
    try:
        res, next_sid = _run_interactive_step(
            step_name=step_name,
            agent=fixer,
            role=role,
            prompt=prompt,
            cwd=cwd,
            extra_dirs=extra_dirs,
            ledger=ledger,
            decisions=decisions,
            private_replies=private_replies,
            prior_private_session=prior_private_session,
            resume_id=requested_session,
            timeout_s=timeout_s,
            dry_run=dry_run,
            runner=runner,
            input_fn=input_fn,
        )
    except RuntimeError as exc:
        if (
            not dry_run
            and requested_session
            and allow_session_fallback
            and len(ledger.data["steps"]) == steps_before
            and not isinstance(exc, (UsageLimitError, HumanInputRequired))
            and (isinstance(exc, SessionNotFoundError) or is_session_not_found_error(str(exc)))
        ):
            _log(
                f"[fixer:{fixer.label()}] Could not restore session {requested_session!r} "
                "(session not found); running a fresh fix turn"
            )
            ledger.data["meta"]["initial_fixer_session_id"] = None
            ledger.data["meta"]["fixer_session_reset"] = True
            if ledger.data["meta"].get("initial_session_id") == requested_session:
                ledger.data["meta"]["initial_session_id"] = None
            ledger.record(
                {
                    "step": f"{step_name}-session-reset",
                    "agent": fixer.label(),
                    "session_id": None,
                    "session_reset": True,
                    "reason": "session not found",
                },
                flush=True,
            )
            res, next_sid = _run_interactive_step(
                step_name=step_name,
                agent=fixer,
                role=role,
                prompt=full_prompt,
                cwd=cwd,
                extra_dirs=extra_dirs,
                ledger=ledger,
                decisions=decisions,
                private_replies=private_replies,
                prior_private_session=False,
                resume_id=None,
                timeout_s=timeout_s,
                dry_run=dry_run,
                runner=runner,
                input_fn=input_fn,
            )
        else:
            raise

    next_session = (
        None
        if fresh_fixer
        else ((requested_session or next_sid) if dry_run else next_sid)
    )
    if next_session:
        ledger.data["meta"]["fixer_session_reset"] = False
    return res, next_session


def run_spec(
    *,
    prompt: str,
    out_path: Path,
    author: AgentChoice,
    reviewer: AgentChoice,
    fixer: AgentChoice,
    cwd: Path,
    extra_dirs: tuple[Path, ...] = (),
    project_text: str | None = None,
    project_file: Path | None = None,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    timeout_s: int = 600,
    dry_run: bool = False,
    runner: Callable[..., RunResult] | None = None,
    input_fn: Callable[[str], str] | None = None,
    skip_author: bool = False,
    fresh_reviewer: bool = False,
    fresh_fixer: bool = False,
    initial_author_session: str | None = None,
    initial_fixer_session: str | None | object = _UNSET,
    initial_reviewer_session: str | None = None,
    strict_initial_session: bool = False,
    strict_session_id: str | None = None,
    initial_fixer_session_reset: bool = False,
    initial_pending_turn: dict[str, Any] | None = None,
    initial_pending_fixer_turn: dict[str, Any] | None = None,
    initial_pending_fixer_session: str | None = None,
    initial_pending_fixer_context: str | None = None,
    initial_decisions: list[str] | None = None,
    initial_has_private_replies: bool = False,
    resumed_ledger: Path | None = None,
) -> int:
    active_runner = runner or run_agent
    out_path = out_path.expanduser()
    resolved_out = out_path if out_path.is_absolute() else (cwd / out_path)
    project_block, resolved_project_file = _load_project_context(cwd, extra_dirs, project_text, project_file)
    if not dry_run:
        resolved_out.parent.mkdir(parents=True, exist_ok=True)

    user_decisions = list(initial_decisions or [])
    private_replies: list[str] = []
    if fresh_fixer:
        effective_initial_fixer_session: str | None = None
    elif initial_fixer_session is _UNSET:
        effective_initial_fixer_session = (
            initial_author_session if skip_author and fixer.same_session_target(author) else None
        )
    else:
        effective_initial_fixer_session = (
            str(initial_fixer_session) if initial_fixer_session is not None else None
        )

    effective_strict_session_id = strict_session_id or (
        effective_initial_fixer_session if strict_initial_session else None
    )

    ledger = RunLedger(
        cwd,
        "spec",
        resolved_out.stem,
        {
            "cwd": str(cwd),
            "extra_dirs": [str(d) for d in extra_dirs],
            "project_text": project_text,
            "project_file": str(resolved_project_file) if resolved_project_file else None,
            "project_context": project_block.strip(),
            "prompt": prompt,
            "out": str(resolved_out),
            "author": author.label(),
            "author_effort": author.effort,
            "reviewer": reviewer.label(),
            "reviewer_effort": reviewer.effort,
            "fixer": fixer.label(),
            "fixer_effort": fixer.effort,
            "max_rounds": max_rounds,
            "fresh_reviewer": fresh_reviewer,
            "fresh_fixer": fresh_fixer,
            "resumed_review": skip_author,
            "initial_session_id": initial_author_session,
            "initial_fixer_session_id": effective_initial_fixer_session,
            "initial_reviewer_session_id": None if fresh_reviewer else initial_reviewer_session,
            "strict_session_id": effective_strict_session_id,
            "fixer_session_reset": initial_fixer_session_reset,
            "approved_decisions": list(user_decisions),
            "has_private_replies": initial_has_private_replies,
            "pending_fixer_context": initial_pending_fixer_context,
        },
    )

    current_step = "fix-resume" if initial_pending_fixer_turn is not None else ("review-1" if skip_author else "author")
    current_agent = fixer if initial_pending_fixer_turn is not None else (reviewer if skip_author else author)
    # An attached external session or resumed run has not seen current task/project context yet.
    needs_task_context = skip_author
    fixer_session: str | None = effective_initial_fixer_session
    reviewer_session: str | None = None if fresh_reviewer else initial_reviewer_session
    # Refresh project context on the first review of any resumed run reusing a reviewer session.
    reviewer_needs_project_context = bool(reviewer_session)
    try:
        if skip_author:
            if not dry_run and not resolved_out.exists():
                raise FileNotFoundError(f"Spec file not found for resumed review: {resolved_out}")
            if initial_pending_fixer_turn is not None:
                _log(f"[fixer:{fixer.label()}] Resuming pending spec revision")
                fixer_ctx_block = f"\n{initial_pending_fixer_context}\n" if initial_pending_fixer_context else ""
                resume_fix_prompt = (
                    f"{project_block}"
                    f"Continue addressing the spec review issues in `{resolved_out}`.\n\n"
                    f"Original request:\n{prompt}\n\n"
                    f"{_format_decisions_block(user_decisions)}"
                    f"{fixer_ctx_block}\n"
                    "Update the spec file cleanly without adding unrelated scope."
                )
                _, fix_session = _run_interactive_step(
                    step_name="fix-resume",
                    agent=fixer,
                    role="spec",
                    prompt=resume_fix_prompt,
                    cwd=cwd,
                    extra_dirs=extra_dirs,
                    ledger=ledger,
                    decisions=user_decisions,
                    private_replies=private_replies,
                    prior_private_session=initial_has_private_replies,
                    resume_id=initial_pending_fixer_session,
                    pending_turn=initial_pending_fixer_turn,
                    timeout_s=timeout_s,
                    dry_run=dry_run,
                    runner=active_runner,
                    input_fn=input_fn,
                )
                ledger.data["meta"]["pending_fixer_context"] = None
                if not initial_pending_fixer_session:
                    needs_task_context = False
                if not fresh_fixer and fix_session:
                    fixer_session = fix_session
        else:
            author_prompt = (
                f"{project_block}"
                f"Write a clear, concise engineering specification to `{resolved_out}` for this task:\n\n"
                f"{prompt}\n\n"
                f"{_format_decisions_block(user_decisions)}"
                "Cover: goal & non-goals, interfaces/data contracts, edge cases & failure modes, and "
                "verification plan. Avoid speculative abstractions. Save the spec directly to that file."
            )
            _log(f"[author:{author.label()}] Writing spec -> {resolved_out}")
            _, author_session = _run_interactive_step(
                step_name="author",
                agent=author,
                role="spec",
                prompt=author_prompt,
                cwd=cwd,
                extra_dirs=extra_dirs,
                ledger=ledger,
                decisions=user_decisions,
                private_replies=private_replies,
                prior_private_session=initial_has_private_replies,
                resume_id=initial_author_session,
                pending_turn=initial_pending_turn,
                timeout_s=timeout_s,
                dry_run=dry_run,
                runner=active_runner,
                input_fn=input_fn,
            )
            if not fresh_fixer and fixer.same_session_target(author) and author_session:
                fixer_session = author_session
                ledger.data["meta"]["initial_fixer_session_id"] = author_session
                ledger.data["meta"]["fixer_session_reset"] = False

            if not dry_run and not resolved_out.exists():
                raise RuntimeError(f"Author did not create expected spec file: {resolved_out}")

        for round_num in range(1, max_rounds + 1):
            current_step = f"review-{round_num}"
            current_agent = reviewer
            decisions_block = _format_decisions_block(user_decisions)
            updated_project_block = (
                f"Updated project context (supersedes earlier project context):\n{project_block}"
                if reviewer_needs_project_context
                else ""
            )
            full_review_prompt = (
                f"{project_block}"
                f"Review the specification at `{resolved_out}` against the original request.\n"
                "You are in read-only review mode — do NOT edit any files.\n\n"
                f"Original request:\n{prompt}\n\n"
                f"{decisions_block}"
                "Flag blocking issues only for real defects: ambiguity, missing edge cases or failure "
                "handling, contradictory requirements, security/data-loss risks, or untestable claims. "
                "Put style nits in `non_blocking`. Set `approved: true` only when `blocking` is empty."
            )
            resumed_review_prompt = (
                f"{updated_project_block}"
                f"Re-review the current specification at `{resolved_out}`.\n"
                "Re-read the file and check whether every previous blocking issue is resolved "
                "without introducing new defects.\n"
                "You are in read-only review mode — do NOT edit any files.\n\n"
                f"{decisions_block}"
                "Flag blocking issues only for real defects: ambiguity, missing edge cases or failure "
                "handling, contradictory requirements, security/data-loss risks, or untestable claims. "
                "Put style nits in `non_blocking`. Set `approved: true` only when `blocking` is empty."
            )
            _log(f"[reviewer:{reviewer.label()}] Reviewing spec (round {round_num}/{max_rounds})")
            rev_res, reviewer_session = _run_review_step(
                step_name=current_step,
                reviewer=reviewer,
                full_prompt=full_review_prompt,
                resumed_prompt=resumed_review_prompt,
                cwd=cwd,
                extra_dirs=extra_dirs,
                reviewer_session=reviewer_session,
                fresh_reviewer=fresh_reviewer,
                ledger=ledger,
                timeout_s=timeout_s,
                dry_run=dry_run,
                runner=active_runner,
            )
            reviewer_needs_project_context = False
            verdict = parse_verdict(rev_res)
            ledger.record(
                _step_record(current_step, rev_res, {"verdict": verdict}, dry_run=dry_run),
                flush=not dry_run,
            )
            _print_verdict(round_num, max_rounds, verdict)

            if verdict["approved"]:
                ledger.finish("approved", flush=False)
                if not dry_run:
                    ledger.cleanup(resumed_ledger)
                    _log("Done.")
                return 0

            if round_num == max_rounds:
                ledger.finish("max_rounds_exceeded", flush=not dry_run)
                _print_limit_handoff(
                    max_rounds=max_rounds, ledger_path=ledger.path, dry_run=dry_run, verdict=verdict
                )
                return 1

            current_step = f"fix-{round_num}"
            current_agent = fixer
            full_fix_prompt = (
                f"{project_block}"
                f"Address every blocking review issue in `{resolved_out}`.\n"
                f"\nOriginal request:\n{prompt}\n\n{decisions_block}"
                f"\nBlocking review findings:\n{_format_feedback(verdict)}\n\n"
                "Update the spec file cleanly without adding unrelated scope."
            )
            resumed_fix_prompt = (
                full_fix_prompt
                if needs_task_context
                else (
                    f"Address every blocking review issue in `{resolved_out}`.\n"
                    f"\nBlocking review findings:\n{_format_feedback(verdict)}\n\n"
                    "Update the spec file cleanly without adding unrelated scope."
                )
            )
            _log(f"[fixer:{fixer.label()}] Revising spec (round {round_num}/{max_rounds})")
            _, fixer_session = _run_fixer_step(
                step_name=current_step,
                fixer=fixer,
                role="spec",
                full_prompt=full_fix_prompt,
                resumed_prompt=resumed_fix_prompt,
                cwd=cwd,
                extra_dirs=extra_dirs,
                fixer_session=fixer_session,
                fresh_fixer=fresh_fixer,
                allow_session_fallback=fixer_session != effective_strict_session_id,
                ledger=ledger,
                decisions=user_decisions,
                private_replies=private_replies,
                prior_private_session=initial_has_private_replies,
                timeout_s=timeout_s,
                dry_run=dry_run,
                runner=active_runner,
                input_fn=input_fn,
            )
            if fixer_session:
                needs_task_context = False
    except UsageLimitError as exc:
        suppress_err = initial_has_private_replies and not current_step.startswith("review-")
        safe_exc = _scrub_exception(exc, private_replies, suppress_free_text=suppress_err)
        assert isinstance(safe_exc, UsageLimitError)
        ledger.record(
            {
                "step": current_step,
                "agent": current_agent.label(),
                "error": str(safe_exc),
                "usage_limit": True,
            },
            flush=not dry_run,
        )
        ledger.finish("usage_limit_exceeded", flush=not dry_run)
        _print_usage_limit_handoff(
            exc=safe_exc,
            step_name=current_step,
            failed_agent=current_agent,
            author=author,
            reviewer=reviewer,
            fixer=fixer,
            ledger_path=ledger.path,
            dry_run=dry_run,
        )
        raise safe_exc from None
    except Exception as exc:
        suppress_err = initial_has_private_replies and not current_step.startswith("review-")
        safe_exc = _scrub_exception(exc, private_replies, suppress_free_text=suppress_err)
        ledger.record(
            {
                "step": current_step,
                "agent": current_agent.label(),
                "error": str(safe_exc),
            },
            flush=not dry_run,
        )
        status = "needs_human" if isinstance(safe_exc, HumanInputRequired) else "failed"
        ledger.finish(status, flush=not dry_run)
        raise safe_exc from None

    return 1


def run_code(
    *,
    prompt: str | None,
    spec_path: Path | None,
    verify_cmd: str | None,
    author: AgentChoice,
    reviewer: AgentChoice,
    fixer: AgentChoice,
    cwd: Path,
    extra_dirs: tuple[Path, ...] = (),
    project_text: str | None = None,
    project_file: Path | None = None,
    base_ref: str | None = None,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    timeout_s: int = 600,
    dry_run: bool = False,
    runner: Callable[..., RunResult] | None = None,
    input_fn: Callable[[str], str] | None = None,
    skip_author: bool = False,
    fresh_reviewer: bool = False,
    fresh_fixer: bool = False,
    initial_author_session: str | None = None,
    initial_fixer_session: str | None | object = _UNSET,
    initial_reviewer_session: str | None = None,
    strict_initial_session: bool = False,
    strict_session_id: str | None = None,
    initial_fixer_session_reset: bool = False,
    initial_pending_turn: dict[str, Any] | None = None,
    initial_pending_fixer_turn: dict[str, Any] | None = None,
    initial_pending_fixer_session: str | None = None,
    initial_pending_fixer_context: str | None = None,
    initial_repo_baselines: dict[Path, str | None] | None = None,
    initial_decisions: list[str] | None = None,
    initial_has_private_replies: bool = False,
    resumed_ledger: Path | None = None,
) -> int:
    active_runner = runner or run_agent
    if not prompt and not spec_path:
        raise ValueError("Provide a task prompt, --spec, or both.")

    resolved_spec = _resolve_input_path(spec_path, cwd, "Spec file") if spec_path else None
    project_block, resolved_project_file = _load_project_context(cwd, extra_dirs, project_text, project_file)

    explicit_base_sha: str | None = None
    cwd_root: Path | None = None
    if base_ref is not None:
        if not base_ref.strip():
            raise ValueError("--base must be a non-empty git ref")
        cwd_root = git_toplevel(cwd)
        if cwd_root is None:
            raise ValueError(f"Cannot resolve --base {base_ref!r}: {cwd} is not a git repository")
        explicit_base_sha = _resolve_git_ref(cwd_root, base_ref, require_commit=True)

    if initial_repo_baselines is not None:
        repo_baselines = dict(initial_repo_baselines)
    else:
        repo_roots, non_git_dirs = _discover_repos(cwd, extra_dirs)
        repo_baselines = {}
        has_visible_changes = False
        for root in repo_roots:
            if explicit_base_sha is not None and root == cwd_root:
                repo_baselines[root] = explicit_base_sha
                has_visible_changes = True
            else:
                head = _git_output(root, ["rev-parse", "--verify", "HEAD^{commit}"])
                # Retain starting HEAD (or empty tree for unborn repos) so commits made mid-loop
                # stay in the diff, while _collect_git_context also includes distinct staged patches.
                repo_baselines[root] = head if head else _git_empty_tree(root)
                if head is None:
                    has_visible_changes = True
            dirty_status = _git_require(root, ["status", "--porcelain", *GIT_RUN_EXCLUDE_PATHSPECS])
            if dirty_status:
                has_visible_changes = True
                if not skip_author:
                    _log(
                        f"[warn] Repository `{root}` already has uncommitted changes; review diff will include them."
                    )
        # Prevent attached/skip-author code reviews from approving committed work with an empty diff,
        # while allowing direct file review whenever any exposed directory is outside Git.
        if (
            skip_author
            and explicit_base_sha is None
            and repo_roots
            and not non_git_dirs
            and not has_visible_changes
        ):
            raise ValueError(
                "No uncommitted changes found to review. If the attached session already committed "
                "its work, pass --base <git-ref> (e.g. --base main or --base HEAD~1) so the reviewer "
                "sees those commits."
            )

    task_desc = prompt or f"Implement the specification in `{resolved_spec}`."
    if prompt and resolved_spec:
        task_desc = f"{prompt}\n\nFollow the specification in `{resolved_spec}`."

    user_decisions = list(initial_decisions or [])
    private_replies: list[str] = []
    if fresh_fixer:
        effective_initial_fixer_session: str | None = None
    elif initial_fixer_session is _UNSET:
        effective_initial_fixer_session = (
            initial_author_session if skip_author and fixer.same_session_target(author) else None
        )
    else:
        effective_initial_fixer_session = (
            str(initial_fixer_session) if initial_fixer_session is not None else None
        )

    effective_strict_session_id = strict_session_id or (
        effective_initial_fixer_session if strict_initial_session else None
    )

    ledger = RunLedger(
        cwd,
        "code",
        resolved_spec.stem if resolved_spec else (prompt or "code"),
        {
            "cwd": str(cwd),
            "extra_dirs": [str(d) for d in extra_dirs],
            "project_text": project_text,
            "project_file": str(resolved_project_file) if resolved_project_file else None,
            "project_context": project_block.strip(),
            "prompt": prompt,
            "spec": str(resolved_spec) if resolved_spec else None,
            "verify": verify_cmd,
            "repo_baselines": {str(k): v for k, v in repo_baselines.items()},
            "author": author.label(),
            "author_effort": author.effort,
            "reviewer": reviewer.label(),
            "reviewer_effort": reviewer.effort,
            "fixer": fixer.label(),
            "fixer_effort": fixer.effort,
            "max_rounds": max_rounds,
            "fresh_reviewer": fresh_reviewer,
            "fresh_fixer": fresh_fixer,
            "resumed_review": skip_author,
            "initial_session_id": initial_author_session,
            "initial_fixer_session_id": effective_initial_fixer_session,
            "initial_reviewer_session_id": None if fresh_reviewer else initial_reviewer_session,
            "strict_session_id": effective_strict_session_id,
            "fixer_session_reset": initial_fixer_session_reset,
            "approved_decisions": list(user_decisions),
            "has_private_replies": initial_has_private_replies,
            "pending_fixer_context": initial_pending_fixer_context,
        },
    )

    current_step = "fix-resume" if initial_pending_fixer_turn is not None else ("review-1" if skip_author else "author")
    current_agent: AgentChoice | None = (
        fixer if initial_pending_fixer_turn is not None else (reviewer if skip_author else author)
    )
    # An attached external session or resumed run has not seen current task/project context yet.
    needs_task_context = skip_author
    fixer_session: str | None = effective_initial_fixer_session
    reviewer_session: str | None = None if fresh_reviewer else initial_reviewer_session
    # Refresh project context on the first review of any resumed run reusing a reviewer session.
    reviewer_needs_project_context = bool(reviewer_session)
    try:
        if skip_author:
            if initial_pending_fixer_turn is not None:
                _log(f"[fixer:{fixer.label()}] Resuming pending code fixes")
                fixer_ctx_block = f"\n{initial_pending_fixer_context}\n" if initial_pending_fixer_context else ""
                resume_fix_prompt = (
                    f"{project_block}"
                    "Continue fixing the workspace changes for this task.\n\n"
                    f"Task:\n{task_desc}\n\n"
                    f"{_format_decisions_block(user_decisions)}"
                    f"{fixer_ctx_block}\n"
                    "Keep changes minimal and re-verify affected behavior."
                )
                _, fix_session = _run_interactive_step(
                    step_name="fix-resume",
                    agent=fixer,
                    role="code",
                    prompt=resume_fix_prompt,
                    cwd=cwd,
                    extra_dirs=extra_dirs,
                    ledger=ledger,
                    decisions=user_decisions,
                    private_replies=private_replies,
                    prior_private_session=initial_has_private_replies,
                    resume_id=initial_pending_fixer_session,
                    pending_turn=initial_pending_fixer_turn,
                    timeout_s=timeout_s,
                    dry_run=dry_run,
                    runner=active_runner,
                    input_fn=input_fn,
                )
                ledger.data["meta"]["pending_fixer_context"] = None
                if not initial_pending_fixer_session:
                    needs_task_context = False
                if not fresh_fixer and fix_session:
                    fixer_session = fix_session
        else:
            author_prompt = (
                f"{project_block}"
                f"Implement this task in the workspace:\n\n{task_desc}\n\n"
                f"{_format_decisions_block(user_decisions)}"
                "Make the smallest complete change that satisfies the requirements and add focused tests "
                "for non-trivial behavior."
            )
            _log(f"[author:{author.label()}] Implementing task")
            _, author_session = _run_interactive_step(
                step_name="author",
                agent=author,
                role="code",
                prompt=author_prompt,
                cwd=cwd,
                extra_dirs=extra_dirs,
                ledger=ledger,
                decisions=user_decisions,
                private_replies=private_replies,
                prior_private_session=initial_has_private_replies,
                resume_id=initial_author_session,
                pending_turn=initial_pending_turn,
                timeout_s=timeout_s,
                dry_run=dry_run,
                runner=active_runner,
                input_fn=input_fn,
            )
            if not fresh_fixer and fixer.same_session_target(author) and author_session:
                fixer_session = author_session
                ledger.data["meta"]["initial_fixer_session_id"] = author_session
                ledger.data["meta"]["fixer_session_reset"] = False

        for round_num in range(1, max_rounds + 1):
            decisions_block = _format_decisions_block(user_decisions)
            if verify_cmd and not dry_run:
                current_step = f"verify-{round_num}"
                current_agent = None
                _log(f"[verify {round_num}/{max_rounds}] Running: {verify_cmd}")
                ok, output = _run_verify(verify_cmd, cwd, timeout_s)
                ledger.record(
                    {"step": current_step, "cmd": verify_cmd, "passed": ok, "output": output}
                )
                if not ok:
                    _log(f"[verify {round_num}/{max_rounds}] FAILED; sending output to fixer")
                    if round_num == max_rounds:
                        ledger.finish("verify_failed")
                        _print_limit_handoff(
                            max_rounds=max_rounds,
                            ledger_path=ledger.path,
                            dry_run=dry_run,
                            verify_cmd=verify_cmd,
                            verify_output=output,
                        )
                        return 1
                    current_step = f"fix-verify-{round_num}"
                    current_agent = fixer
                    full_fix_prompt = (
                        f"{project_block}"
                        f"Verification command `{verify_cmd}` failed. Fix the root cause.\n"
                        f"\nTask:\n{task_desc}\n\n{decisions_block}"
                        f"\nCommand output:\n```\n{output}\n```"
                    )
                    resumed_fix_prompt = (
                        full_fix_prompt
                        if needs_task_context
                        else (
                            f"Verification command `{verify_cmd}` failed. Fix the root cause.\n"
                            f"\nCommand output:\n```\n{output}\n```"
                        )
                    )
                    _log(f"[fixer:{fixer.label()}] Fixing verify failure (round {round_num}/{max_rounds})")
                    _, fixer_session = _run_fixer_step(
                        step_name=current_step,
                        fixer=fixer,
                        role="code",
                        full_prompt=full_fix_prompt,
                        resumed_prompt=resumed_fix_prompt,
                        cwd=cwd,
                        extra_dirs=extra_dirs,
                        fixer_session=fixer_session,
                        fresh_fixer=fresh_fixer,
                        allow_session_fallback=fixer_session != effective_strict_session_id,
                        ledger=ledger,
                        decisions=user_decisions,
                        private_replies=private_replies,
                        prior_private_session=initial_has_private_replies,
                        timeout_s=timeout_s,
                        dry_run=dry_run,
                        runner=active_runner,
                        input_fn=input_fn,
                    )
                    if fixer_session:
                        needs_task_context = False
                    continue

            current_step = f"review-{round_num}"
            current_agent = reviewer
            git_ctx = (
                _collect_workspace_changes(cwd, extra_dirs, repo_baselines=repo_baselines)
                if not dry_run
                else "[dry-run git diff]"
            )
            updated_project_block = (
                f"Updated project context (supersedes earlier project context):\n{project_block}"
                if reviewer_needs_project_context
                else ""
            )
            full_review_prompt = (
                f"{project_block}"
                "Review the workspace changes against the task requirements.\n"
                "You are in read-only review mode — do NOT modify any files.\n\n"
                f"Task:\n{task_desc}\n\n"
                f"{decisions_block}"
                f"Current changes:\n{git_ctx}\n\n"
                "Flag blocking issues only for bugs, spec violations, security/data-loss risks, or "
                "missing required tests. Put style nits in `non_blocking`. Set `approved: true` only "
                "when `blocking` is empty."
            )
            spec_reread_line = (
                f"Re-read the specification at `{resolved_spec}` and verify the changes against it.\n"
                if resolved_spec
                else ""
            )
            resumed_review_prompt = (
                f"{updated_project_block}"
                "Re-review the current workspace changes.\n"
                f"{spec_reread_line}"
                "Check whether every previous blocking issue is resolved without introducing new defects.\n"
                "You are in read-only review mode — do NOT modify any files.\n\n"
                f"{decisions_block}"
                f"Current changes:\n{git_ctx}\n\n"
                "Flag blocking issues only for bugs, spec violations, security/data-loss risks, or "
                "missing required tests. Put style nits in `non_blocking`. Set `approved: true` only "
                "when `blocking` is empty."
            )
            _log(f"[reviewer:{reviewer.label()}] Reviewing code (round {round_num}/{max_rounds})")
            rev_res, reviewer_session = _run_review_step(
                step_name=current_step,
                reviewer=reviewer,
                full_prompt=full_review_prompt,
                resumed_prompt=resumed_review_prompt,
                cwd=cwd,
                extra_dirs=extra_dirs,
                reviewer_session=reviewer_session,
                fresh_reviewer=fresh_reviewer,
                ledger=ledger,
                timeout_s=timeout_s,
                dry_run=dry_run,
                runner=active_runner,
            )
            reviewer_needs_project_context = False
            verdict = parse_verdict(rev_res)
            ledger.record(
                _step_record(current_step, rev_res, {"verdict": verdict}, dry_run=dry_run),
                flush=not dry_run,
            )
            _print_verdict(round_num, max_rounds, verdict)

            if verdict["approved"]:
                ledger.finish("approved", flush=False)
                if not dry_run:
                    ledger.cleanup(resumed_ledger)
                    _log("Done.")
                return 0

            if round_num == max_rounds:
                ledger.finish("max_rounds_exceeded", flush=not dry_run)
                _print_limit_handoff(
                    max_rounds=max_rounds, ledger_path=ledger.path, dry_run=dry_run, verdict=verdict
                )
                return 1

            current_step = f"fix-{round_num}"
            current_agent = fixer
            full_fix_prompt = (
                f"{project_block}"
                "Fix every blocking code-review issue below.\n"
                f"\nTask:\n{task_desc}\n\n{decisions_block}"
                f"\nBlocking review findings:\n{_format_feedback(verdict)}\n\n"
                "Keep changes minimal and re-verify affected behavior."
            )
            resumed_fix_prompt = (
                full_fix_prompt
                if needs_task_context
                else (
                    "Fix every blocking code-review issue below.\n"
                    f"\nBlocking review findings:\n{_format_feedback(verdict)}\n\n"
                    "Keep changes minimal and re-verify affected behavior."
                )
            )
            _log(f"[fixer:{fixer.label()}] Applying fixes (round {round_num}/{max_rounds})")
            _, fixer_session = _run_fixer_step(
                step_name=current_step,
                fixer=fixer,
                role="code",
                full_prompt=full_fix_prompt,
                resumed_prompt=resumed_fix_prompt,
                cwd=cwd,
                extra_dirs=extra_dirs,
                fixer_session=fixer_session,
                fresh_fixer=fresh_fixer,
                allow_session_fallback=fixer_session != effective_strict_session_id,
                ledger=ledger,
                decisions=user_decisions,
                private_replies=private_replies,
                prior_private_session=initial_has_private_replies,
                timeout_s=timeout_s,
                dry_run=dry_run,
                runner=active_runner,
                input_fn=input_fn,
            )
            if fixer_session:
                needs_task_context = False
    except UsageLimitError as exc:
        suppress_err = initial_has_private_replies and not current_step.startswith(("review-", "verify-"))
        safe_exc = _scrub_exception(exc, private_replies, suppress_free_text=suppress_err)
        assert isinstance(safe_exc, UsageLimitError)
        failed = current_agent or author
        ledger.record(
            {
                "step": current_step,
                "agent": failed.label(),
                "error": str(safe_exc),
                "usage_limit": True,
            },
            flush=not dry_run,
        )
        ledger.finish("usage_limit_exceeded", flush=not dry_run)
        _print_usage_limit_handoff(
            exc=safe_exc,
            step_name=current_step,
            failed_agent=failed,
            author=author,
            reviewer=reviewer,
            fixer=fixer,
            ledger_path=ledger.path,
            dry_run=dry_run,
        )
        raise safe_exc from None
    except Exception as exc:
        suppress_err = initial_has_private_replies and not current_step.startswith(("review-", "verify-"))
        safe_exc = _scrub_exception(exc, private_replies, suppress_free_text=suppress_err)
        agent_label = current_agent.label() if current_agent else "verify"
        ledger.record(
            {
                "step": current_step,
                "agent": agent_label,
                "error": str(safe_exc),
            },
            flush=not dry_run,
        )
        status = "needs_human" if isinstance(safe_exc, HumanInputRequired) else "failed"
        ledger.finish(status, flush=not dry_run)
        raise safe_exc from None

    return 1


def run_review(
    *,
    prompt: str | None,
    spec_path: Path | None,
    base_ref: str | None,
    reviewer: AgentChoice,
    cwd: Path,
    extra_dirs: tuple[Path, ...] = (),
    project_text: str | None = None,
    project_file: Path | None = None,
    timeout_s: int = 600,
    dry_run: bool = False,
    runner: Callable[..., RunResult] | None = None,
) -> int:
    active_runner = runner or run_agent
    project_block, _ = _load_project_context(cwd, extra_dirs, project_text, project_file)
    target_parts = []
    if spec_path:
        resolved = _resolve_input_path(spec_path, cwd, "Spec file")
        target_parts.append(f"Spec file: `{resolved}`")
    if base_ref is not None:
        # Validate explicit --base upfront even on --dry-run (rejecting empty --base=)
        if not base_ref.strip():
            raise ValueError("--base must be a non-empty git ref")
        if git_toplevel(cwd) is None:
            raise ValueError(f"Cannot resolve --base {base_ref!r}: {cwd} is not a git repository")
        _resolve_git_ref(cwd, base_ref, require_commit=True)
    if base_ref is not None or not spec_path:
        target_parts.append(
            _collect_workspace_changes(
                cwd, extra_dirs, base_ref=base_ref, strict_base=base_ref is not None
            )
            if not dry_run
            else "[dry-run git diff]"
        )
    if prompt:
        target_parts.append(f"Additional focus:\n{prompt}")

    review_prompt = (
        f"{project_block}"
        "Perform a read-only review. Do NOT modify any files.\n\n"
        + "\n\n".join(target_parts)
        + "\n\nFlag real defects in `blocking` and style nits in `non_blocking`."
    )
    _log(f"[reviewer:{reviewer.label()}] Running one-shot review")
    try:
        res = active_runner(
            reviewer,
            "review",
            review_prompt,
            cwd,
            extra_dirs=extra_dirs,
            schema_path=VERDICT_SCHEMA,
            timeout_s=timeout_s,
            dry_run=dry_run,
        )
    except UsageLimitError as exc:
        _print_review_usage_limit_handoff(
            exc=exc,
            failed_reviewer=reviewer,
            cwd=cwd,
            extra_dirs=extra_dirs,
            prompt=prompt,
            spec_path=spec_path,
            base_ref=base_ref,
            project_text=project_text,
            project_file=project_file,
        )
        raise
    if dry_run:
        _log(f"  dry-run cmd: {shlex.join(res.cmd)}")
    verdict = parse_verdict(res)
    print(json.dumps(verdict, indent=2))
    return 0 if verdict["approved"] else 1


def _resolve_resumed_agent(
    saved_raw: str,
    saved_effort: Any,
    agent_override: str | None,
    effort_override: str | None,
) -> AgentChoice:
    saved_choice = AgentChoice.parse(saved_raw)
    target_raw = agent_override or saved_raw
    target_choice = AgentChoice.parse(target_raw)
    if effort_override is not None:
        effort: str | None = effort_override
    elif target_choice.name == saved_choice.name and isinstance(saved_effort, str) and saved_effort.strip():
        effort = saved_effort
    else:
        effort = None
    return AgentChoice.parse(target_raw, effort=effort)


def run_resume(
    *,
    ledger_path: Path,
    max_rounds: int | None = None,
    author_override: str | None = None,
    reviewer_override: str | None = None,
    fixer_override: str | None = None,
    author_effort_override: str | None = None,
    reviewer_effort_override: str | None = None,
    fixer_effort_override: str | None = None,
    fresh_reviewer_override: bool | None = None,
    fresh_fixer_override: bool | None = None,
    timeout_s: int = 600,
    dry_run: bool = False,
    runner: Callable[..., RunResult] | None = None,
    input_fn: Callable[[str], str] | None = None,
) -> int:
    """Resume a spec or code run from a saved ledger with new round limit or agent overrides."""
    active_runner = runner or run_agent
    resolved_ledger = ledger_path.expanduser().resolve()
    if not resolved_ledger.is_file():
        raise FileNotFoundError(f"Ledger file not found: {resolved_ledger}")
    try:
        data = json.loads(resolved_ledger.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid ledger JSON in {resolved_ledger}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("meta"), dict):
        raise ValueError(f"Malformed ledger structure in {resolved_ledger}")

    task = data.get("task")
    if task not in ("spec", "code"):
        raise ValueError(f"Cannot resume task type {task!r}; expected 'spec' or 'code'")

    meta = data["meta"]
    for req_key in ("cwd", "author", "reviewer", "fixer"):
        if not meta.get(req_key):
            raise ValueError(f"Ledger missing required metadata key {req_key!r} in {resolved_ledger}")

    cwd = Path(meta["cwd"]).expanduser().resolve()
    if not cwd.is_dir():
        raise FileNotFoundError(f"Ledger project directory no longer exists: {cwd}")

    extra_dirs: list[Path] = []
    for raw_dir in meta.get("extra_dirs", []):
        p = Path(raw_dir).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Ledger additional directory no longer exists: {p}")
        extra_dirs.append(p)

    author = _resolve_resumed_agent(
        meta["author"], meta.get("author_effort"), author_override, author_effort_override
    )
    reviewer = _resolve_resumed_agent(
        meta["reviewer"], meta.get("reviewer_effort"), reviewer_override, reviewer_effort_override
    )
    fixer = _resolve_resumed_agent(
        meta["fixer"], meta.get("fixer_effort"), fixer_override, fixer_effort_override
    )
    rounds = max_rounds if max_rounds is not None else int(meta.get("max_rounds", DEFAULT_MAX_ROUNDS))
    if rounds < 1:
        raise ValueError("--max-rounds must be >= 1")
    fresh_reviewer = (
        bool(meta.get("fresh_reviewer", False))
        if fresh_reviewer_override is None
        else fresh_reviewer_override
    )
    fresh_fixer = (
        bool(meta.get("fresh_fixer", False))
        if fresh_fixer_override is None
        else fresh_fixer_override
    )

    steps = data.get("steps", [])
    author_completed = bool(meta.get("resumed_review")) or any(
        isinstance(s, dict)
        and str(s.get("step", "")).startswith("author")
        and isinstance(s.get("turn"), dict)
        and s["turn"].get("status") == "done"
        for s in steps
    )

    # Recover the latest author, fixer, and reviewer session IDs separately,
    # any pending needs_human turn on author or fixer, the findings that triggered
    # a pending fixer, and whether any prior session received private user input.
    last_author_session = (
        str(meta["initial_session_id"])
        if meta.get("initial_session_id") and author.same_session_target(meta["author"])
        else None
    )
    fixer_was_reset = bool(meta.get("fixer_session_reset")) and fixer.same_session_target(meta["fixer"])
    if fixer.same_session_target(meta["fixer"]):
        if meta.get("initial_fixer_session_id"):
            last_fixer_session: str | None = str(meta["initial_fixer_session_id"])
        elif (
            not fixer_was_reset
            and meta.get("initial_session_id")
            and fixer.same_session_target(meta["author"])
        ):
            last_fixer_session = str(meta["initial_session_id"])
        else:
            last_fixer_session = None
    elif meta.get("initial_session_id") and fixer.same_session_target(meta["author"]):
        last_fixer_session = str(meta["initial_session_id"])
    else:
        last_fixer_session = None
    last_reviewer_session = (
        str(meta["initial_reviewer_session_id"])
        if meta.get("initial_reviewer_session_id") and reviewer.same_session_target(meta["reviewer"])
        else None
    )
    pending_author_turn: dict[str, Any] | None = None
    pending_fixer_turn: dict[str, Any] | None = None
    pending_fixer_session: str | None = None
    pending_fixer_context: str | None = (
        str(meta["pending_fixer_context"]) if meta.get("pending_fixer_context") else None
    )
    has_private_replies = bool(meta.get("has_private_replies"))
    for step in steps:
        if not isinstance(step, dict):
            continue
        step_name = str(step.get("step", ""))
        step_agent = step.get("agent")
        step_sid = str(step["session_id"]) if step.get("session_id") else None
        if step.get("reply_received") and not step.get("decision_shared"):
            has_private_replies = True
        if step_name.startswith("review-"):
            if reviewer.same_session_target(step_agent):
                if step_sid:
                    last_reviewer_session = step_sid
                elif step.get("session_reset"):
                    last_reviewer_session = None
        elif step_name.startswith("fix"):
            if fixer.same_session_target(step_agent):
                if step_sid:
                    last_fixer_session = step_sid
                    fixer_was_reset = False
                elif step.get("session_reset"):
                    last_fixer_session = None
                    fixer_was_reset = True
            if author.same_session_target(step_agent):
                if step_sid:
                    last_author_session = step_sid
                elif step.get("session_reset"):
                    last_author_session = None
        else:
            if author.same_session_target(step_agent) and step_sid:
                last_author_session = step_sid
            if fixer.same_session_target(step_agent) and step_sid:
                last_fixer_session = step_sid
                fixer_was_reset = False

        if step_name.startswith("review-") and isinstance(step.get("verdict"), dict):
            verdict_obj = step["verdict"]
            if not verdict_obj.get("approved"):
                pending_fixer_context = f"Blocking review findings:\n{_format_feedback(verdict_obj)}"
        elif step_name.startswith("verify-") and step.get("passed") is False:
            pending_fixer_context = (
                f"Verification command `{step.get('cmd', '')}` failed:\n"
                f"```\n{step.get('output', '')}\n```"
            )

        turn_obj = step.get("turn") if isinstance(step.get("turn"), dict) else None
        if not author_completed and step_name.startswith("author") and author.same_session_target(step_agent) and turn_obj:
            if turn_obj.get("status") == "needs_human":
                pending_author_turn = turn_obj
            elif turn_obj.get("status") == "done":
                pending_author_turn = None
        if author_completed and step_name.startswith("fix") and turn_obj:
            if turn_obj.get("status") == "needs_human":
                pending_fixer_turn = turn_obj
                pending_fixer_session = step_sid if fixer.same_session_target(step_agent) else None
            elif turn_obj.get("status") == "done":
                pending_fixer_turn = None
                pending_fixer_session = None
                pending_fixer_context = None

    raw_decisions = meta.get("approved_decisions", [])
    approved_decisions = [str(d) for d in raw_decisions if isinstance(d, str) and d.strip()] if isinstance(raw_decisions, list) else []

    runs_dir_resolved = (cwd / ".orchestrator" / "runs").resolve()
    resumed_ledger = (
        resolved_ledger
        if (
            not ledger_path.expanduser().is_symlink()
            and resolved_ledger.parent == runs_dir_resolved
            and resolved_ledger.suffix == ".json"
        )
        else None
    )

    project_file = Path(meta["project_file"]) if meta.get("project_file") else None
    project_text = meta.get("project_text")
    resumed_reviewer_session = None if fresh_reviewer else last_reviewer_session
    resumed_fixer_session = None if fresh_fixer else last_fixer_session
    if "strict_session_id" in meta:
        resumed_strict_session_id: str | None = (
            str(meta["strict_session_id"]) if meta.get("strict_session_id") else None
        )
    elif "strict_initial_session" in meta:
        resumed_strict_session_id = (
            str(meta.get("initial_fixer_session_id") or meta.get("initial_session_id") or "")
            if meta.get("strict_initial_session")
            else None
        ) or None
    elif meta.get("resumed_review") and meta.get("initial_session_id"):
        # Legacy checkpoint created before strict_session_id existed: preserve strict failure on missing attachment.
        resumed_strict_session_id = str(meta["initial_session_id"])
    else:
        resumed_strict_session_id = None
    resumed_fixer_session_reset = fixer_was_reset and resumed_fixer_session is None

    if task == "spec":
        if not meta.get("prompt") or not meta.get("out"):
            raise ValueError(f"Spec ledger missing 'prompt' or 'out' in {resolved_ledger}")
        return run_spec(
            prompt=meta["prompt"],
            out_path=Path(meta["out"]),
            author=author,
            reviewer=reviewer,
            fixer=fixer,
            cwd=cwd,
            extra_dirs=tuple(extra_dirs),
            project_text=project_text,
            project_file=project_file,
            max_rounds=rounds,
            timeout_s=timeout_s,
            dry_run=dry_run,
            runner=active_runner,
            input_fn=input_fn,
            skip_author=author_completed,
            fresh_reviewer=fresh_reviewer,
            fresh_fixer=fresh_fixer,
            initial_author_session=last_author_session,
            initial_fixer_session=resumed_fixer_session,
            initial_reviewer_session=resumed_reviewer_session,
            strict_session_id=resumed_strict_session_id,
            initial_fixer_session_reset=resumed_fixer_session_reset,
            initial_pending_turn=pending_author_turn,
            initial_pending_fixer_turn=pending_fixer_turn,
            initial_pending_fixer_session=pending_fixer_session,
            initial_pending_fixer_context=pending_fixer_context if pending_fixer_turn else None,
            initial_decisions=approved_decisions,
            initial_has_private_replies=has_private_replies,
            resumed_ledger=resumed_ledger,
        )

    raw_baselines = meta.get("repo_baselines")
    baselines = (
        {Path(k): v for k, v in raw_baselines.items()}
        if isinstance(raw_baselines, dict)
        else None
    )
    return run_code(
        prompt=meta.get("prompt"),
        spec_path=Path(meta["spec"]) if meta.get("spec") else None,
        verify_cmd=meta.get("verify"),
        author=author,
        reviewer=reviewer,
        fixer=fixer,
        cwd=cwd,
        extra_dirs=tuple(extra_dirs),
        project_text=project_text,
        project_file=project_file,
        max_rounds=rounds,
        timeout_s=timeout_s,
        dry_run=dry_run,
        runner=active_runner,
        input_fn=input_fn,
        skip_author=author_completed,
        fresh_reviewer=fresh_reviewer,
        fresh_fixer=fresh_fixer,
        initial_author_session=last_author_session,
        initial_fixer_session=resumed_fixer_session,
        initial_reviewer_session=resumed_reviewer_session,
        strict_session_id=resumed_strict_session_id,
        initial_fixer_session_reset=resumed_fixer_session_reset,
        initial_pending_turn=pending_author_turn,
        initial_pending_fixer_turn=pending_fixer_turn,
        initial_pending_fixer_session=pending_fixer_session,
        initial_pending_fixer_context=pending_fixer_context if pending_fixer_turn else None,
        initial_repo_baselines=baselines,
        initial_decisions=approved_decisions,
        initial_has_private_replies=has_private_replies,
        resumed_ledger=resumed_ledger,
    )


def _add_common_flags(p: argparse.ArgumentParser, *, with_loop: bool) -> None:
    p.add_argument(
        "--dir", "--cwd", dest="cwd", type=Path, default=Path.cwd(), help="Target project directory"
    )
    p.add_argument(
        "--add-dir",
        dest="extra_dirs",
        type=Path,
        action="append",
        default=[],
        help="Additional directory to expose to agents (repeatable)",
    )
    p.add_argument(
        "--project",
        default=None,
        help="Inline description of the project, stack, and constraints",
    )
    p.add_argument(
        "--project-file",
        type=Path,
        default=None,
        help="Path to project context file (default: <dir>/.orchestrator/project.md if present)",
    )
    p.add_argument("--timeout", type=int, default=600, help="Per-step timeout in seconds")
    p.add_argument("--dry-run", action="store_true", help="Print plan without executing agent CLIs")
    if with_loop:
        p.add_argument(
            "--author",
            default=None,
            help="Author agent[:model] (claude|codex|agy; default claude)",
        )
        p.add_argument("--author-effort", default=None, help="Optional reasoning effort for --author")
        p.add_argument(
            "--reviewer",
            default="codex",
            help="Reviewer agent[:model] (claude|codex|agy)",
        )
        p.add_argument("--reviewer-effort", default=None, help="Optional reasoning effort for --reviewer")
        p.add_argument(
            "--fixer",
            default=None,
            help="Fixer agent[:model] (defaults to --author)",
        )
        p.add_argument(
            "--fixer-effort",
            default=None,
            help="Optional reasoning effort for --fixer (inherits --author-effort when --fixer is omitted)",
        )
        p.add_argument(
            "--max-rounds",
            type=int,
            default=DEFAULT_MAX_ROUNDS,
            help=f"Max review/fix rounds (>=1, default {DEFAULT_MAX_ROUNDS})",
        )
        p.add_argument(
            "--skip-author",
            action="store_true",
            help="Skip initial author step and start directly at the review/fix loop",
        )
        p.add_argument(
            "--session",
            default=None,
            help="Attach an existing agent session ID to start the review loop and send fixes back to it (implies --skip-author)",
        )
        p.add_argument(
            "--author-session",
            default=None,
            help="Resume an existing agent session ID for the initial author step without skipping author",
        )
        p.add_argument(
            "--fresh-reviewer",
            action="store_true",
            help="Start a new reviewer session on each review round instead of reusing the same session",
        )
        p.add_argument(
            "--fresh-fixer",
            action="store_true",
            help="Start a new fixer session on each fix round instead of reusing the same session",
        )
    else:
        p.add_argument(
            "--reviewer",
            default="codex",
            help="Reviewer agent[:model] (claude|codex|agy)",
        )
        p.add_argument("--reviewer-effort", default=None, help="Optional reasoning effort for --reviewer")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orchestrator",
        description="Multi-agent spec/code/review orchestrator (claude, codex, agy).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_spec = sub.add_parser("spec", help="Write a spec and run the review/fix loop")
    p_spec.add_argument("prompt", help="What to specify")
    p_spec.add_argument("--out", type=Path, required=True, help="Output spec Markdown path")
    _add_common_flags(p_spec, with_loop=True)

    p_code = sub.add_parser("code", help="Implement code and run verify + review/fix loop")
    p_code.add_argument("prompt", nargs="?", default=None, help="Coding task prompt")
    p_code.add_argument("--spec", type=Path, default=None, help="Optional spec Markdown file")
    p_code.add_argument("--verify", default=None, help="Optional shell command gate before AI review")
    p_code.add_argument(
        "--base",
        default=None,
        help="Optional git base ref to diff against (useful with --skip-author / --session when commits already exist)",
    )
    _add_common_flags(p_code, with_loop=True)

    p_rev = sub.add_parser("review", help="Run a one-shot read-only review and print JSON verdict")
    p_rev.add_argument("prompt", nargs="?", default=None, help="Optional review focus")
    p_rev.add_argument("--spec", type=Path, default=None, help="Spec file to review")
    p_rev.add_argument("--base", default=None, help="Git ref to diff against (defaults to working tree)")
    _add_common_flags(p_rev, with_loop=False)

    p_res = sub.add_parser("resume", help="Rerun a stopped spec/code run from a saved ledger")
    p_res.add_argument("ledger", type=Path, help="Path to .orchestrator/runs/<run>.json")
    p_res.add_argument("--max-rounds", type=int, default=None, help="New max review/fix rounds (>=1)")
    p_res.add_argument("--author", default=None, help="Optional author agent[:model] override")
    p_res.add_argument("--author-effort", default=None, help="Optional author reasoning effort override")
    p_res.add_argument("--reviewer", default=None, help="Optional reviewer agent[:model] override")
    p_res.add_argument("--reviewer-effort", default=None, help="Optional reviewer reasoning effort override")
    p_res.add_argument("--fixer", default=None, help="Optional fixer agent[:model] override")
    p_res.add_argument("--fixer-effort", default=None, help="Optional fixer reasoning effort override")
    p_res.add_argument(
        "--fresh-reviewer",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use a fresh reviewer session per round (or --no-fresh-reviewer to reuse; defaults to ledger setting)",
    )
    p_res.add_argument(
        "--fresh-fixer",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use a fresh fixer session per round (or --no-fresh-fixer to reuse; defaults to ledger setting)",
    )
    p_res.add_argument("--timeout", type=int, default=600, help="Per-step timeout in seconds")
    p_res.add_argument("--dry-run", action="store_true", help="Print plan without executing agent CLIs")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.timeout <= 0:
        raise SystemExit("--timeout must be > 0")
    if getattr(args, "max_rounds", None) is not None and args.max_rounds < 1:
        raise SystemExit("--max-rounds must be >= 1")

    if args.command == "resume":
        try:
            return run_resume(
                ledger_path=args.ledger,
                max_rounds=args.max_rounds,
                author_override=args.author,
                reviewer_override=args.reviewer,
                fixer_override=args.fixer,
                author_effort_override=args.author_effort,
                reviewer_effort_override=args.reviewer_effort,
                fixer_effort_override=args.fixer_effort,
                fresh_reviewer_override=args.fresh_reviewer,
                fresh_fixer_override=args.fresh_fixer,
                timeout_s=args.timeout,
                dry_run=args.dry_run,
            )
        except UsageLimitError:
            return 2
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            _log(f"Error: {exc}")
            return 2

    cwd = args.cwd.expanduser().resolve()
    if not cwd.is_dir():
        raise SystemExit(f"--dir/--cwd does not exist or is not a directory: {cwd}")

    extra_dirs: list[Path] = []
    for raw_dir in args.extra_dirs:
        resolved = raw_dir.expanduser().resolve()
        if not resolved.is_dir():
            raise SystemExit(f"--add-dir does not exist or is not a directory: {resolved}")
        if resolved != cwd and resolved not in extra_dirs:
            extra_dirs.append(resolved)
    extra_dirs_tuple = tuple(extra_dirs)

    try:
        reviewer = AgentChoice.parse(args.reviewer, effort=args.reviewer_effort)
        if args.command == "review":
            return run_review(
                prompt=args.prompt,
                spec_path=args.spec,
                base_ref=args.base,
                reviewer=reviewer,
                cwd=cwd,
                extra_dirs=extra_dirs_tuple,
                project_text=args.project,
                project_file=args.project_file,
                timeout_s=args.timeout,
                dry_run=args.dry_run,
            )

        attached_session: str | None = None
        if args.session is not None:
            attached_session = args.session.strip()
            if not attached_session:
                raise ValueError("--session must be a non-empty session ID")
        author_session_arg: str | None = None
        if args.author_session is not None:
            author_session_arg = args.author_session.strip()
            if not author_session_arg:
                raise ValueError("--author-session must be a non-empty session ID")
        if attached_session is not None and author_session_arg is not None:
            raise ValueError("--author-session cannot be combined with --session.")
        if args.skip_author and author_session_arg is not None:
            raise ValueError(
                "--author-session cannot be combined with --skip-author; use --session to skip "
                "author and send fixes to an existing session."
            )
        skip_author = bool(args.skip_author or attached_session is not None)
        initial_author_session = attached_session or author_session_arg

        # When attaching to an existing session or skipping author, allow specifying only --fixer.
        if args.author is None and args.fixer is not None and skip_author:
            author = AgentChoice.parse(args.fixer, effort=args.fixer_effort or args.author_effort)
            fixer = author
        else:
            author = AgentChoice.parse(args.author or "claude", effort=args.author_effort)
            if args.fixer:
                fixer = AgentChoice.parse(args.fixer, effort=args.fixer_effort)
            elif args.fixer_effort is not None:
                fixer = AgentChoice.parse(author.label(), effort=args.fixer_effort)
            else:
                fixer = author

        if attached_session is not None and not fixer.same_session_target(author):
            raise ValueError(
                "--session belongs to a single agent; match --author and --fixer (or omit one) "
                "so fixes resume that session."
            )
        if attached_session is not None and args.fresh_fixer:
            raise ValueError("--fresh-fixer cannot be combined with --session.")

        if args.command == "spec":
            return run_spec(
                prompt=args.prompt,
                out_path=args.out,
                author=author,
                reviewer=reviewer,
                fixer=fixer,
                cwd=cwd,
                extra_dirs=extra_dirs_tuple,
                project_text=args.project,
                project_file=args.project_file,
                max_rounds=args.max_rounds,
                timeout_s=args.timeout,
                dry_run=args.dry_run,
                skip_author=skip_author,
                fresh_reviewer=args.fresh_reviewer,
                fresh_fixer=args.fresh_fixer,
                initial_author_session=initial_author_session,
                strict_session_id=attached_session,
            )
        if args.command == "code":
            return run_code(
                prompt=args.prompt,
                spec_path=args.spec,
                verify_cmd=args.verify,
                author=author,
                reviewer=reviewer,
                fixer=fixer,
                cwd=cwd,
                extra_dirs=extra_dirs_tuple,
                project_text=args.project,
                project_file=args.project_file,
                base_ref=args.base,
                max_rounds=args.max_rounds,
                timeout_s=args.timeout,
                dry_run=args.dry_run,
                skip_author=skip_author,
                fresh_reviewer=args.fresh_reviewer,
                fresh_fixer=args.fresh_fixer,
                initial_author_session=initial_author_session,
                strict_session_id=attached_session,
            )
    except UsageLimitError:
        return 2
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        _log(f"Error: {exc}")
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
