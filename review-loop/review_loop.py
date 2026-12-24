#!/usr/bin/env python3
"""Minimal multi-agent review loop for spec writing, coding, and review workflows."""

from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import errno
try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
import sys
import tempfile
import threading
from typing import Any, Callable, Sequence
import uuid

from adapters import (
    MAX_AGY_PROMPT_BYTES,
    AgentChoice,
    Role,
    RunResult,
    SessionNotFoundError,
    UsageLimitError,
    drain_terminated_process,
    git_toplevel,
    is_session_not_found_error,
    is_usage_limit_error,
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
DEFAULT_PROJECT_FILE = Path(".review-loop") / "project.md"
GIT_RUN_EXCLUDE_PATHSPECS = (
    "--",
    ".",
    ":(exclude).review-loop/runs",
    ":(glob,exclude)**/.review-loop/runs/**",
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


_LEGACY_AGENT_EXIT_ERROR_RE = re.compile(
    r"^[^\s]+ exited \d+ during (?:spec|code|review) step: (.+)$", re.DOTALL
)


def _is_legacy_usage_limit_step_error(error: Any) -> bool:
    if not isinstance(error, str):
        return False
    m = _LEGACY_AGENT_EXIT_ERROR_RE.match(error.strip())
    return bool(m and is_usage_limit_error(m.group(1)))


def _agy_private_reply_overhead_bytes() -> int:
    # Matches adapters.run_agent's ephemeral reply_file instruction with margin for random tmpdir suffix.
    sample_reply_file = Path(tempfile.gettempdir()) / "review-loop-0123456789abcdef" / "user_reply.txt"
    suffix = (
        f"\n\nRead the user's private reply from `{sample_reply_file}` and apply it "
        "without echoing private values in your summary or output."
    )
    return len(suffix.encode("utf-8"))


def _reference_project_block(
    cwd: Path,
    extra_dirs: tuple[Path, ...],
    resolved_project_file: Path,
    project_text: str | None,
) -> str:
    sections = [
        f"Working directory: `{cwd}`",
        f"Project instructions file (read before making changes): `{resolved_project_file}`",
    ]
    if extra_dirs:
        dirs_list = ", ".join(f"`{d}`" for d in extra_dirs)
        sections.append(f"Additional directories: {dirs_list}")
    if project_text and project_text.strip():
        sections.append(project_text.strip())
    return "Project context:\n" + "\n\n".join(sections) + "\n\n"


def _spill_agy_file(
    stack: contextlib.ExitStack,
    filename: str,
    content: str,
    *,
    dry_run: bool,
) -> tuple[Path, Path]:
    tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="review-loop-ctx-")))
    out_file = tmp_dir / filename
    if not dry_run:
        fd = os.open(str(out_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
    return out_file, tmp_dir


def _fit_agy_full_prompt(
    *,
    fixer: AgentChoice,
    full_prompt: str,
    project_block: str,
    cwd: Path,
    extra_dirs: tuple[Path, ...],
    resolved_project_file: Path | None,
    project_text: str | None,
    stack: contextlib.ExitStack,
    dry_run: bool,
    ctx_text: str = "",
    extra_overhead_bytes: int = 0,
) -> tuple[str, tuple[Path, ...], frozenset[str]]:
    if fixer.name != "agy":
        return full_prompt, (), frozenset()
    overhead = len(f"\n\n{HANDOFF_INSTRUCTION}".encode("utf-8")) + extra_overhead_bytes

    def _fits(text: str) -> bool:
        return len(text.encode("utf-8")) + overhead <= MAX_AGY_PROMPT_BYTES

    if _fits(full_prompt):
        return full_prompt, (), frozenset()
    fitted = full_prompt
    spilled_dirs: list[Path] = []
    spilled_kinds: set[str] = set()
    if resolved_project_file is not None and fitted.startswith(project_block):
        ref_block = _reference_project_block(cwd, extra_dirs, resolved_project_file, project_text)
        fitted = ref_block + fitted[len(project_block) :]
        if _fits(fitted):
            return fitted, (), frozenset()
    if ctx_text and ctx_text in fitted:
        findings_file, tmp_dir = _spill_agy_file(stack, "findings.md", ctx_text, dry_run=dry_run)
        spilled_dirs.append(tmp_dir)
        spilled_kinds.add("findings")
        fitted = fitted.replace(ctx_text, f"Read the full findings from `{findings_file}`.", 1)
        if _fits(fitted):
            return fitted, tuple(spilled_dirs), frozenset(spilled_kinds)
    if resolved_project_file is None and fitted.startswith(project_block) and len(project_block) > 512:
        proj_file, tmp_dir = _spill_agy_file(stack, "project_context.md", project_block, dry_run=dry_run)
        spilled_dirs.append(tmp_dir)
        spilled_kinds.add("project")
        ref_block = _reference_project_block(cwd, extra_dirs, proj_file, None)
        fitted = ref_block + fitted[len(project_block) :]
    return fitted, tuple(spilled_dirs), frozenset(spilled_kinds)


def _compact_project_refresh_note(
    resolved_project_file: Path,
    extra_dirs: tuple[Path, ...],
    project_text: str | None,
) -> str:
    parts = [f"Updated project context: re-read `{resolved_project_file}` before continuing."]
    if extra_dirs:
        dirs_list = ", ".join(f"`{d}`" for d in extra_dirs)
        parts.append(f"Additional directories: {dirs_list}")
    if project_text and project_text.strip():
        parts.append(project_text.strip())
    return "\n\n".join(parts)


def _select_resumed_fixer_prompt(
    *,
    fixer: AgentChoice,
    session_needs_task_context: bool,
    project_context_changed: bool,
    effective_full_prompt: str,
    compact_prompt: str,
    ctx_text: str,
    project_block: str,
    resolved_project_file: Path | None,
    extra_dirs: tuple[Path, ...],
    project_text: str | None,
    stack: contextlib.ExitStack,
    dry_run: bool,
) -> tuple[str, tuple[Path, ...], frozenset[str]]:
    if session_needs_task_context:
        return effective_full_prompt, (), frozenset()
    if not project_context_changed:
        return compact_prompt, (), frozenset()
    if fixer.name != "agy":
        return effective_full_prompt, (), frozenset()
    handoff_overhead = len(f"\n\n{HANDOFF_INSTRUCTION}".encode("utf-8"))

    def _fits(candidate: str) -> bool:
        return len(candidate.encode("utf-8")) + handoff_overhead <= MAX_AGY_PROMPT_BYTES

    if _fits(effective_full_prompt):
        return effective_full_prompt, (), frozenset()
    if resolved_project_file is not None:
        note = _compact_project_refresh_note(resolved_project_file, extra_dirs, project_text)
        for candidate in (
            f"{note}\n\n{compact_prompt}",
            f"Re-read `{resolved_project_file}`.\n\n{compact_prompt}",
            f"Re-read `{resolved_project_file}`.\n{ctx_text}" if ctx_text else "",
        ):
            if candidate and _fits(candidate):
                return candidate, (), frozenset()
    if ctx_text:
        findings_file, tmp_dir = _spill_agy_file(stack, "findings.md", ctx_text, dry_run=dry_run)
        spilled_dirs: list[Path] = [tmp_dir]
        spilled_kinds: set[str] = {"findings"}
        if resolved_project_file is not None:
            note = _compact_project_refresh_note(resolved_project_file, extra_dirs, project_text)
            candidate = f"{note}\n\nRead the full findings from `{findings_file}` and address every issue."
            if _fits(candidate):
                return candidate, tuple(spilled_dirs), frozenset(spilled_kinds)
            return (
                f"Re-read `{resolved_project_file}` and read the full findings from `{findings_file}`.",
                tuple(spilled_dirs),
                frozenset(spilled_kinds),
            )
        inline_proj = f"Updated project context (supersedes earlier project context):\n{project_block.strip()}"
        candidate = f"{inline_proj}\n\nRead the full findings from `{findings_file}` and address every issue."
        if _fits(candidate):
            return candidate, tuple(spilled_dirs), frozenset(spilled_kinds)
        proj_file, proj_dir = _spill_agy_file(stack, "project_context.md", project_block, dry_run=dry_run)
        spilled_dirs.append(proj_dir)
        spilled_kinds.add("project")
        return (
            f"Re-read updated project context from `{proj_file}` and findings from `{findings_file}`.",
            tuple(spilled_dirs),
            frozenset(spilled_kinds),
        )
    return compact_prompt, (), frozenset()


def _build_pending_fixer_continuation(
    *,
    fixer: AgentChoice,
    has_existing_session: bool,
    project_context_changed: bool,
    project_block: str,
    resolved_project_file: Path | None,
    extra_dirs: tuple[Path, ...],
    project_text: str | None,
    stack: contextlib.ExitStack,
    dry_run: bool,
    fresh_verify_context: str | None = None,
    recreate_spilled_findings: str | None = None,
    recreate_spilled_project: bool = False,
) -> tuple[str | None, tuple[Path, ...], frozenset[str]]:
    if not has_existing_session:
        return None, (), frozenset()
    reply_overhead = _agy_private_reply_overhead_bytes() if fixer.name == "agy" else 0

    def _fits_agy_continuation(cont: str) -> bool:
        rendered = f"{cont}\n\nContinue and complete the task.\n\n{HANDOFF_INSTRUCTION}"
        return len(rendered.encode("utf-8")) + reply_overhead <= MAX_AGY_PROMPT_BYTES

    parts: list[str] = []
    spilled_dirs: list[Path] = []
    spilled_kinds: set[str] = set()
    effective_verify = fresh_verify_context
    recreated_findings_note: str | None = None
    if recreate_spilled_findings and not effective_verify:
        findings_file, tmp_dir = _spill_agy_file(
            stack, "findings.md", recreate_spilled_findings, dry_run=dry_run
        )
        spilled_dirs.append(tmp_dir)
        spilled_kinds.add("findings")
        recreated_findings_note = (
            f"The previous temporary findings file expired; a fresh copy is available at `{findings_file}`."
        )
    trailing = "\n\n".join(p for p in (effective_verify, recreated_findings_note) if p) or None
    if project_context_changed:
        inline_proj = f"Updated project context (supersedes earlier project context):\n{project_block.strip()}"
        probe = "\n\n".join(p for p in (inline_proj, trailing) if p)
        if fixer.name != "agy" or _fits_agy_continuation(probe):
            parts.append(inline_proj)
        else:
            fitted_proj: str | None = None
            if resolved_project_file is not None:
                compact_note = _compact_project_refresh_note(resolved_project_file, extra_dirs, project_text)
                for candidate_note in (compact_note, f"Re-read `{resolved_project_file}`."):
                    candidate_probe = "\n\n".join(p for p in (candidate_note, trailing) if p)
                    if _fits_agy_continuation(candidate_probe):
                        fitted_proj = candidate_note
                        break
            if fitted_proj is None and effective_verify:
                verify_file, tmp_dir = _spill_agy_file(
                    stack, "verify_output.md", effective_verify, dry_run=dry_run
                )
                spilled_dirs.append(tmp_dir)
                spilled_kinds.add("findings")
                effective_verify = f"Latest verification failure output is saved at `{verify_file}`."
                trailing = "\n\n".join(p for p in (effective_verify, recreated_findings_note) if p) or None
            if fitted_proj is None:
                if resolved_project_file is not None:
                    compact_note = _compact_project_refresh_note(resolved_project_file, extra_dirs, project_text)
                    candidate_probe = "\n\n".join(p for p in (compact_note, trailing) if p)
                    fitted_proj = (
                        compact_note
                        if _fits_agy_continuation(candidate_probe)
                        else f"Re-read `{resolved_project_file}`."
                    )
                elif _fits_agy_continuation("\n\n".join(p for p in (inline_proj, trailing) if p)):
                    fitted_proj = inline_proj
                else:
                    proj_file, proj_dir = _spill_agy_file(
                        stack, "project_context.md", project_block, dry_run=dry_run
                    )
                    spilled_dirs.append(proj_dir)
                    spilled_kinds.add("project")
                    fitted_proj = f"Re-read updated project context from `{proj_file}`."
            if fitted_proj:
                parts.append(fitted_proj)
    elif recreate_spilled_project:
        proj_file, proj_dir = _spill_agy_file(
            stack, "project_context.md", project_block, dry_run=dry_run
        )
        spilled_dirs.append(proj_dir)
        spilled_kinds.add("project")
        parts.append(
            f"The previous temporary project context file expired; a fresh copy is available at `{proj_file}`."
        )
    if effective_verify:
        parts.append(effective_verify)
    if recreated_findings_note:
        parts.append(recreated_findings_note)
    return ("\n\n".join(parts) if parts else None), tuple(spilled_dirs), frozenset(spilled_kinds)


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
    """Build project context from explicit flags or <cwd>/.review-loop/project.md."""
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
    # Exclude .review-loop/runs so run ledgers never appear in review diffs or untracked lists.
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
    """Persists step history to .review-loop/runs/<id>.json after every turn."""

    def __init__(
        self,
        cwd: Path,
        task_kind: str,
        label: str,
        meta: dict[str, Any],
        *,
        parent_lineage: tuple[str | None, str] | None = None,
    ):
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = uuid.uuid4().hex[:8]
        self.path = cwd / ".review-loop" / "runs" / f"{ts}-{run_id}-{task_kind}-{_slugify(label)}.json"
        self.data: dict[str, Any] = {
            "run_id": run_id,
            "started_at": ts,
            "task": task_kind,
            "status": "running",
            "meta": meta,
            "steps": [],
        }
        self.last_digest: str | None = None
        self.parent_lineage: tuple[str | None, str] | None = (
            parent_lineage
            if (parent_lineage is not None and _is_sha256_hex(parent_lineage[1]))
            else None
        )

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
        encoded = (json.dumps(self.data, indent=2) + "\n").encode("utf-8")
        _atomic_write_bytes(self.path, encoded)
        self.last_digest = hashlib.sha256(encoded).hexdigest()
        if self.parent_lineage is not None:
            _record_lineage_edge(
                self.path.parent,
                parent_run_id=self.parent_lineage[0],
                parent_digest=self.parent_lineage[1],
                child_run_id=self.data["run_id"],
                child_digest=_checkpoint_lineage_digest(self.data),
            )

    def cleanup_targets(
        self,
        extra_ledger: Path | None = None,
        *,
        include_self: bool = True,
        expected_identities: dict[Path, tuple[str | None, str | None]] | None = None,
    ) -> list[Path]:
        targets: list[Path] = []
        seen: set[Path] = set()
        candidates: list[Path | None] = [self.path if include_self else None, extra_ledger]
        for path in candidates:
            if path is None:
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            if not (path.exists() or path.is_symlink()):
                continue
            if expected_identities is not None and path in expected_identities:
                exp_rid, exp_dig = expected_identities[path]
                matched, _ = _checkpoint_matches_identity(
                    path, expected_run_id=exp_rid, expected_digest=exp_dig
                )
                if not matched:
                    continue
            targets.append(path)
        return targets

    def cleanup(
        self,
        extra_ledger: Path | None = None,
        *,
        targets: Sequence[Path] | None = None,
        expected_identities: dict[Path, tuple[str | None, str | None]] | None = None,
    ) -> list[Path]:
        runs_dir = self.path.parent
        to_delete = (
            list(targets)
            if targets is not None
            else self.cleanup_targets(extra_ledger, expected_identities=expected_identities)
        )
        skipped: list[Path] = []
        try:
            for path in to_delete:
                if expected_identities is not None and path in expected_identities:
                    exp_rid, exp_dig = expected_identities[path]
                    matched, _ = _checkpoint_matches_identity(
                        path, expected_run_id=exp_rid, expected_digest=exp_dig
                    )
                    if not matched:
                        skipped.append(path)
                        _log(f"Warning: skipped deleting {path} because its contents changed.")
                        continue
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
        finally:
            _prune_lineage_store(runs_dir)
        for directory in (runs_dir, runs_dir.parent):
            try:
                directory.rmdir()
            except OSError:
                break
        return skipped

    def record_resumed_by(
        self,
        completion_ledger: Path | None,
        *,
        expected_run_id: str | None = None,
        expected_digest: str | None = None,
        verified_ancestors: Sequence[tuple[Path, str | None, str, str]] = (),
    ) -> tuple[str | None, list[tuple[Path, str | None, str, str]]]:
        """Record this run_id in `resumed_by` on the direct local checkpoint and verified ancestors.

        Returns (updated_direct_file_digest, updated_verified_ancestors).
        """
        child_rid = self.data["run_id"]
        updated_direct_digest = expected_digest
        updated_ancestors: list[tuple[Path, str | None, str, str]] = []

        def _append_forward_link(target: Path, payload: dict[str, Any], fallback_digest: str | None) -> str | None:
            raw_list = payload.get("resumed_by")
            resumed_by = [str(x) for x in raw_list if isinstance(x, str) and x.strip()] if isinstance(raw_list, list) else []
            if child_rid in resumed_by:
                return fallback_digest
            resumed_by.append(child_rid)
            payload["resumed_by"] = resumed_by
            encoded = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
            try:
                _atomic_write_bytes(target, encoded)
            except OSError:
                return fallback_digest
            return hashlib.sha256(encoded).hexdigest()

        direct_resolved: Path | None = None
        if completion_ledger is not None and completion_ledger != self.path:
            matched, prior = _checkpoint_matches_identity(
                completion_ledger,
                expected_run_id=expected_run_id,
                expected_digest=expected_digest,
            )
            if matched and prior is not None:
                direct_resolved = completion_ledger.resolve()
                updated_direct_digest = _append_forward_link(completion_ledger, prior, expected_digest)

        for anc_path, anc_rid, anc_ldig, anc_fdig in verified_ancestors:
            if anc_path == self.path or (
                direct_resolved is not None and anc_path.resolve() == direct_resolved
            ):
                continue
            matched, anc_data = _checkpoint_matches_identity(
                anc_path, expected_run_id=anc_rid, expected_digest=anc_fdig
            )
            if not matched or anc_data is None:
                continue
            new_fdig = _append_forward_link(anc_path, anc_data, anc_fdig)
            updated_ancestors.append((anc_path, anc_rid, anc_ldig, new_fdig or anc_fdig))

        return updated_direct_digest, updated_ancestors

    def mark_resumed_approved(
        self,
        completion_ledger: Path | None,
        *,
        expected_run_id: str | None = None,
        expected_digest: str | None = None,
        expected_lineage_digest: str | None = None,
        verified_ancestors: Sequence[tuple[Path, str | None, str, str]] = (),
        verified_ancestor_nodes: Sequence[tuple[str | None, str]] = (),
    ) -> tuple[str | None, list[Path], list[Path], bool]:
        """Atomically record approval on the verified local checkpoint, ancestors, and lineage store.

        Returns (effective_direct_digest, retain_for_unwritable, unrecordable_checkpoints, completion_persisted).
        """
        finished_at = self.data.get("finished_at") or datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%SZ"
        )
        unwritable_entries: list[tuple[Path, str | None, str, dict[str, Any]]] = []
        effective_direct_digest: str | None = None
        completed_nodes: list[tuple[str | None, str]] = []
        seen_nodes: set[tuple[str | None, str]] = set()

        def _add_completed_node(rid: str | None, ldig: str | None) -> None:
            if not _is_sha256_hex(ldig):
                return
            key = (_normalize_run_id(rid), str(ldig))
            if key not in seen_nodes:
                seen_nodes.add(key)
                completed_nodes.append(key)

        def _write_approved(
            target: Path, payload: dict[str, Any], target_rid: str | None, target_ldig: str
        ) -> str | None:
            updated = dict(payload)
            updated["status"] = "approved"
            updated["finished_at"] = finished_at
            updated["completed_by_run_id"] = self.data["run_id"]
            updated["completed_by_ledger"] = self.path.name
            encoded = (json.dumps(updated, indent=2) + "\n").encode("utf-8")
            try:
                _atomic_write_bytes(target, encoded)
            except OSError as exc:
                _log(f"Warning: failed to update resumed checkpoint {target}: {exc}")
                unwritable_entries.append((target, target_rid, target_ldig, payload))
                return None
            return hashlib.sha256(encoded).hexdigest()

        direct_resolved: Path | None = None
        if completion_ledger is not None and completion_ledger != self.path:
            _add_completed_node(expected_run_id, expected_lineage_digest)
            matched, prior = _checkpoint_matches_identity(
                completion_ledger,
                expected_run_id=expected_run_id,
                expected_digest=expected_digest,
            )
            if matched and prior is not None:
                direct_resolved = completion_ledger.resolve()
                if prior.get("status") == "approved":
                    effective_direct_digest = expected_digest
                else:
                    direct_ldig = (
                        expected_lineage_digest
                        if _is_sha256_hex(expected_lineage_digest)
                        else _checkpoint_lineage_digest(prior)
                    )
                    written_digest = _write_approved(
                        completion_ledger, prior, expected_run_id, str(direct_ldig)
                    )
                    effective_direct_digest = written_digest if written_digest is not None else expected_digest

        for anc_path, anc_rid, anc_ldig, anc_fdig in verified_ancestors:
            _add_completed_node(anc_rid, anc_ldig)
            if anc_path == self.path or (
                direct_resolved is not None and anc_path.resolve() == direct_resolved
            ):
                continue
            matched, anc_data = _checkpoint_matches_identity(
                anc_path, expected_run_id=anc_rid, expected_digest=anc_fdig
            )
            if not matched or anc_data is None:
                continue
            if anc_data.get("status") == "approved":
                continue
            _write_approved(anc_path, anc_data, anc_rid, anc_ldig)

        for anc_rid, anc_ldig in verified_ancestor_nodes:
            _add_completed_node(anc_rid, anc_ldig)

        completion_persisted = True
        if completed_nodes:
            completion_persisted = _record_lineage_completions(
                self.path.parent,
                completed_nodes,
                completed_by_run_id=self.data["run_id"],
                completed_by_ledger=self.path.name,
                finished_at=finished_at,
            )

        retain_for_unwritable: list[Path] = []
        unrecordable: list[Path] = []
        if unwritable_entries and not completion_persisted:
            for u_path, u_rid, u_ldig, u_data in unwritable_entries:
                u_meta = u_data.get("meta") if isinstance(u_data.get("meta"), dict) else {}
                verifiable = _find_approved_descendant(
                    self.path.parent,
                    u_path,
                    u_rid,
                    u_ldig,
                    resumed_by=list(_normalized_resumed_by(u_data)),
                    task=u_data.get("task"),
                    meta=u_meta,
                )
                if verifiable:
                    retain_for_unwritable.append(u_path)
                else:
                    unrecordable.append(u_path)

        return effective_direct_digest, retain_for_unwritable, unrecordable, completion_persisted


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


_MUTABLE_LEDGER_FIELDS = frozenset(
    {"status", "finished_at", "resumed_by", "completed_by_run_id", "completed_by_ledger"}
)
LINEAGE_STORE_NAME = ".lineage"
_LINEAGE_THREAD_LOCK = threading.Lock()
_RESUME_THREAD_LOCK = threading.Lock()
_ACTIVE_RESUME_LEDGERS: set[str] = set()


_FLOCK_MARKER = b"flock\n"
_HOLDING_MARKER = b"holding\n"


def _read_lock_marker(fd: int) -> bytes:
    os.lseek(fd, 0, os.SEEK_SET)
    return os.read(fd, 16)


@contextlib.contextmanager
def _resume_lock(resolved_ledger: Path):
    """Prevent overlapping resume runs (plain or --retry-fixer) against the same ledger."""
    key = str(resolved_ledger)
    with _RESUME_THREAD_LOCK:
        if key in _ACTIVE_RESUME_LEDGERS:
            raise ValueError(f"Another resume run is already active for {resolved_ledger}.")
        _ACTIVE_RESUME_LEDGERS.add(key)
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    lock_path = resolved_ledger.parent / f".resume-{digest}.lock"
    fd: int | None = None
    flock_acquired = False
    created_lock = False
    unlinked_lock = False
    try:
        if fcntl is not None:
            while True:
                created_lock = False
                flock_acquired = False
                tmp_path = lock_path.parent / f".resume-tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
                tmp_fd: int | None = None
                tmp_locked = False
                tmp_enolck = False
                try:
                    try:
                        tmp_fd = os.open(str(tmp_path), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                    except OSError as exc:
                        if exc.errno in (errno.EACCES, errno.EROFS):
                            break
                        raise
                    try:
                        fcntl.flock(tmp_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        tmp_locked = True
                        os.write(tmp_fd, _FLOCK_MARKER)
                    except OSError as exc:
                        if exc.errno == errno.ENOLCK:
                            tmp_enolck = True
                            os.write(tmp_fd, _HOLDING_MARKER)
                        else:
                            raise
                    try:
                        os.link(str(tmp_path), str(lock_path))
                        fd = tmp_fd
                        tmp_fd = None
                        flock_acquired = tmp_locked
                        created_lock = True
                    except FileExistsError:
                        if tmp_enolck:
                            raise ValueError(
                                f"Another resume run is already active for {resolved_ledger}."
                            ) from None
                        if tmp_locked:
                            try:
                                fcntl.flock(tmp_fd, fcntl.LOCK_UN)
                            except OSError:
                                pass
                            tmp_locked = False
                        os.close(tmp_fd)
                        tmp_fd = None
                finally:
                    if tmp_fd is not None:
                        if tmp_locked:
                            try:
                                fcntl.flock(tmp_fd, fcntl.LOCK_UN)
                            except OSError:
                                pass
                        try:
                            os.close(tmp_fd)
                        except OSError:
                            pass
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass

                if not created_lock:
                    try:
                        fd = os.open(str(lock_path), os.O_RDWR)
                    except FileNotFoundError:
                        continue
                    except OSError as exc:
                        if exc.errno in (errno.EACCES, errno.EROFS):
                            break
                        raise
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        flock_acquired = True
                    except BlockingIOError:
                        os.close(fd)
                        fd = None
                        raise ValueError(
                            f"Another resume run is already active for {resolved_ledger}."
                        ) from None
                    except OSError as exc:
                        os.close(fd)
                        fd = None
                        if exc.errno == errno.ENOLCK:
                            raise ValueError(
                                f"Another resume run is already active for {resolved_ledger}."
                            ) from None
                        raise

                try:
                    st_fd = os.fstat(fd)
                    st_path = os.stat(str(lock_path))
                except FileNotFoundError:
                    if flock_acquired:
                        try:
                            fcntl.flock(fd, fcntl.LOCK_UN)
                        except OSError:
                            pass
                    os.close(fd)
                    fd = None
                    flock_acquired = False
                    created_lock = False
                    continue
                if (st_fd.st_dev, st_fd.st_ino) != (st_path.st_dev, st_path.st_ino):
                    if flock_acquired:
                        try:
                            fcntl.flock(fd, fcntl.LOCK_UN)
                        except OSError:
                            pass
                    os.close(fd)
                    fd = None
                    flock_acquired = False
                    created_lock = False
                    continue
                if not created_lock and _read_lock_marker(fd) != _FLOCK_MARKER:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
                    os.close(fd)
                    fd = None
                    flock_acquired = False
                    raise ValueError(
                        f"Another resume run is already active for {resolved_ledger}."
                    )
                break
        yield
    finally:
        if fd is not None:
            if flock_acquired or created_lock:
                try:
                    st_fd = os.fstat(fd)
                    st_path = os.stat(str(lock_path))
                    if (st_fd.st_dev, st_fd.st_ino) == (st_path.st_dev, st_path.st_ino):
                        lock_path.unlink()
                        unlinked_lock = True
                except OSError:
                    pass
            if flock_acquired:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            try:
                os.close(fd)
            except OSError:
                pass
        if (
            unlinked_lock
            and lock_path.parent.name == "runs"
            and lock_path.parent.parent.name == ".review-loop"
        ):
            for directory in (lock_path.parent, lock_path.parent.parent):
                try:
                    directory.rmdir()
                except OSError:
                    break
        with _RESUME_THREAD_LOCK:
            _ACTIVE_RESUME_LEDGERS.discard(key)


@contextlib.contextmanager
def _lineage_lock(runs_dir: Path, *, create_dir: bool = False):
    """Serialize cross-process and cross-thread mutations/pruning on runs_dir/.lineage.

    Raises OSError if the cross-process lock cannot be acquired on POSIX systems.
    """
    with _LINEAGE_THREAD_LOCK:
        if create_dir:
            runs_dir.mkdir(parents=True, exist_ok=True)
        if fcntl is None:
            yield
            return
        fd: int | None = None
        try:
            while True:
                if create_dir:
                    runs_dir.mkdir(parents=True, exist_ok=True)
                fd = os.open(str(runs_dir), os.O_RDONLY)
                fcntl.flock(fd, fcntl.LOCK_EX)
                try:
                    st_fd = os.fstat(fd)
                    st_path = os.stat(str(runs_dir))
                except FileNotFoundError:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
                    os.close(fd)
                    fd = None
                    if create_dir:
                        continue
                    raise
                if (st_fd.st_dev, st_fd.st_ino) == (st_path.st_dev, st_path.st_ino):
                    break
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                os.close(fd)
                fd = None
            yield
        finally:
            if fd is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    os.close(fd)
                except OSError:
                    pass


def _normalize_run_id(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _normalized_resumed_by(data: dict[str, Any]) -> set[str]:
    raw = data.get("resumed_by")
    if not isinstance(raw, list):
        return set()
    return {x for x in raw if isinstance(x, str) and x.strip()}


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Atomically write bytes to target via a sibling temp file + os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    orig_mode: int | None = None
    try:
        st = target.lstat()
    except FileNotFoundError:
        st = None
    if st is not None:
        if stat.S_ISLNK(st.st_mode):
            raise PermissionError(f"Refusing to overwrite symlink: {target}")
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"Refusing to overwrite non-regular file: {target}")
        orig_mode = stat.S_IMODE(st.st_mode)
        if not (orig_mode & 0o222) or not os.access(target, os.W_OK):
            raise PermissionError(f"Target file is read-only: {target}")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if orig_mode is not None:
            try:
                os.chmod(tmp_path, orig_mode)
            except OSError:
                pass
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def _is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _checkpoint_lineage_digest(data: dict[str, Any]) -> str:
    """Stable SHA-256 digest of a checkpoint excluding mutable run-tracking fields."""
    stable = {k: v for k, v in data.items() if k not in _MUTABLE_LEDGER_FIELDS}
    canonical = json.dumps(stable, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _load_lineage_store(runs_dir: Path, *, strict: bool = False) -> dict[str, Any]:
    """Load the review-loop-managed lineage/completion store from runs_dir/.lineage.

    When strict=True, an empty store is initialized only when the file is absent;
    any symlink, non-regular file (e.g. FIFO/named pipe), read error, or parse/schema
    error raises OSError or ValueError so callers abort instead of proceeding or overwriting.
    """
    empty: dict[str, Any] = {"version": 1, "edges": [], "completed": []}
    store_path = runs_dir / LINEAGE_STORE_NAME
    try:
        st = store_path.lstat()
    except FileNotFoundError:
        return empty
    except OSError:
        if strict:
            raise
        return empty
    if stat.S_ISLNK(st.st_mode):
        if strict:
            raise PermissionError(f"Refusing to read symlink lineage store: {store_path}")
        return empty
    if not stat.S_ISREG(st.st_mode):
        if strict:
            raise ValueError(f"Lineage store is not a regular file: {store_path}")
        return empty

    try:
        open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        fd = os.open(str(store_path), open_flags)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                if strict:
                    raise ValueError(f"Lineage store is not a regular file: {store_path}")
                return empty
            with os.fdopen(fd, "rb") as f:
                fd = -1
                raw_bytes = f.read()
        finally:
            if fd >= 0:
                os.close(fd)
    except FileNotFoundError:
        return empty
    except OSError:
        if strict:
            raise
        return empty

    try:
        raw = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        if strict:
            raise ValueError(f"Invalid lineage store JSON in {store_path}: {exc}") from exc
        return empty
    if not isinstance(raw, dict):
        if strict:
            raise ValueError(f"Malformed lineage store structure in {store_path}")
        return empty

    raw_edges = raw.get("edges")
    if strict and not isinstance(raw_edges, list):
        raise ValueError(f"Malformed lineage store edges in {store_path}")
    raw_completed = raw.get("completed")
    if strict and not isinstance(raw_completed, list):
        raise ValueError(f"Malformed lineage store completed entries in {store_path}")

    edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[str | None, str, str, str]] = set()
    if isinstance(raw_edges, list):
        for item in raw_edges:
            if not isinstance(item, dict):
                if strict:
                    raise ValueError(f"Malformed lineage store edge entry in {store_path}")
                continue
            p_dig = item.get("parent_digest")
            c_rid = _normalize_run_id(item.get("child_run_id"))
            c_dig = item.get("child_digest")
            raw_p_rid = item.get("parent_run_id")
            p_rid = _normalize_run_id(raw_p_rid)
            p_rid_invalid = ("parent_run_id" not in item) or (raw_p_rid is not None and p_rid is None)
            if p_rid_invalid or not (_is_sha256_hex(p_dig) and c_rid is not None and _is_sha256_hex(c_dig)):
                if strict:
                    raise ValueError(f"Malformed lineage store edge entry in {store_path}")
                continue
            key = (p_rid, p_dig, c_rid, c_dig)
            if key in seen_edges:
                continue
            seen_edges.add(key)
            edges.append(
                {
                    "parent_run_id": p_rid,
                    "parent_digest": p_dig,
                    "child_run_id": c_rid,
                    "child_digest": c_dig,
                }
            )

    completed: list[dict[str, Any]] = []
    seen_completed: set[tuple[str | None, str]] = set()
    if isinstance(raw_completed, list):
        for item in raw_completed:
            if not isinstance(item, dict):
                if strict:
                    raise ValueError(f"Malformed lineage store completed entry in {store_path}")
                continue
            dig = item.get("digest")
            by_rid = _normalize_run_id(item.get("completed_by_run_id"))
            raw_rid = item.get("run_id")
            rid = _normalize_run_id(raw_rid)
            rid_invalid = ("run_id" not in item) or (raw_rid is not None and rid is None)
            if rid_invalid or not (_is_sha256_hex(dig) and by_rid is not None):
                if strict:
                    raise ValueError(f"Malformed lineage store completed entry in {store_path}")
                continue
            key = (rid, dig)
            if key in seen_completed:
                continue
            seen_completed.add(key)
            entry: dict[str, Any] = {
                "run_id": rid,
                "digest": dig,
                "completed_by_run_id": by_rid,
            }
            if isinstance(item.get("completed_by_ledger"), str):
                entry["completed_by_ledger"] = item["completed_by_ledger"]
            if isinstance(item.get("finished_at"), str):
                entry["finished_at"] = item["finished_at"]
            completed.append(entry)

    return {"version": 1, "edges": edges, "completed": completed}


def _save_lineage_store(runs_dir: Path, store: dict[str, Any]) -> bool:
    store_path = runs_dir / LINEAGE_STORE_NAME
    encoded = (json.dumps(store, indent=2) + "\n").encode("utf-8")
    try:
        _atomic_write_bytes(store_path, encoded)
    except OSError as exc:
        _log(f"Warning: failed to update lineage store {store_path}: {exc}")
        return False
    return True


def _record_lineage_edge(
    runs_dir: Path,
    *,
    parent_run_id: str | None,
    parent_digest: str,
    child_run_id: str,
    child_digest: str,
) -> bool:
    if not (_is_sha256_hex(parent_digest) and _is_sha256_hex(child_digest)):
        return False
    p_rid = _normalize_run_id(parent_run_id)
    c_rid = _normalize_run_id(child_run_id)
    if c_rid is None:
        return False
    try:
        with _lineage_lock(runs_dir, create_dir=True):
            store = _load_lineage_store(runs_dir, strict=True)
            updated = False
            for edge in store["edges"]:
                if (
                    edge["parent_run_id"] == p_rid
                    and edge["parent_digest"] == parent_digest
                    and edge["child_run_id"] == c_rid
                ):
                    if edge["child_digest"] == child_digest:
                        return True
                    edge["child_digest"] = child_digest
                    updated = True
                    break
            if not updated:
                store["edges"].append(
                    {
                        "parent_run_id": p_rid,
                        "parent_digest": parent_digest,
                        "child_run_id": c_rid,
                        "child_digest": child_digest,
                    }
                )
            return _save_lineage_store(runs_dir, store)
    except (OSError, ValueError) as exc:
        _log(f"Warning: failed to update lineage store {runs_dir / LINEAGE_STORE_NAME}: {exc}")
        return False


def _record_lineage_completions(
    runs_dir: Path,
    targets: Sequence[tuple[str | None, str]],
    *,
    completed_by_run_id: str,
    completed_by_ledger: str,
    finished_at: str,
) -> bool:
    by_rid = _normalize_run_id(completed_by_run_id)
    if by_rid is None:
        return False
    try:
        with _lineage_lock(runs_dir, create_dir=True):
            store = _load_lineage_store(runs_dir, strict=True)
            existing = {(e["run_id"], e["digest"]): e for e in store["completed"]}
            changed = False
            for rid, dig in targets:
                if not _is_sha256_hex(dig):
                    continue
                key = (_normalize_run_id(rid), dig)
                if key not in existing:
                    entry = {
                        "run_id": key[0],
                        "digest": dig,
                        "completed_by_run_id": by_rid,
                        "completed_by_ledger": completed_by_ledger,
                        "finished_at": finished_at,
                    }
                    store["completed"].append(entry)
                    existing[key] = entry
                    changed = True
            if not changed and (runs_dir / LINEAGE_STORE_NAME).is_file():
                return True
            return _save_lineage_store(runs_dir, store)
    except (OSError, ValueError) as exc:
        _log(f"Warning: failed to update lineage store {runs_dir / LINEAGE_STORE_NAME}: {exc}")
        return False


def _scan_local_ledgers_checked(
    runs_dir: Path,
) -> tuple[list[tuple[Path, dict[str, Any], str | None, str, str]], bool]:
    """Return (ledgers, scan_complete) for valid non-symlink .json ledgers in runs_dir.

    `scan_complete` is False if listing runs_dir or reading any non-symlink .json file
    fails with OSError (for example, a temporarily unreadable checkpoint).
    """
    if not runs_dir.is_dir():
        return [], True
    found: list[tuple[Path, dict[str, Any], str | None, str, str]] = []
    scan_complete = True
    try:
        candidates = list(runs_dir.glob("*.json"))
    except OSError:
        return [], False
    for candidate in candidates:
        try:
            if candidate.is_symlink() or not candidate.is_file():
                continue
            raw_bytes = candidate.read_bytes()
        except OSError:
            scan_complete = False
            continue
        try:
            cand_data = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(cand_data, dict):
            continue
        found.append(
            (
                candidate.resolve(),
                cand_data,
                _normalize_run_id(cand_data.get("run_id")),
                _checkpoint_lineage_digest(cand_data),
                hashlib.sha256(raw_bytes).hexdigest(),
            )
        )
    return found, scan_complete


def _scan_local_ledgers(
    runs_dir: Path,
) -> list[tuple[Path, dict[str, Any], str | None, str, str]]:
    """Return (resolved_path, data, run_id, lineage_digest, file_digest) for valid local ledgers."""
    found, _ = _scan_local_ledgers_checked(runs_dir)
    return found


def _prune_lineage_store(runs_dir: Path) -> None:
    """Prune lineage entries no longer relevant to any surviving local checkpoint in runs_dir."""
    if not runs_dir.is_dir():
        return
    try:
        with _lineage_lock(runs_dir, create_dir=False):
            store_path = runs_dir / LINEAGE_STORE_NAME
            try:
                st = store_path.lstat()
            except OSError:
                return
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                return
            mode = stat.S_IMODE(st.st_mode)
            if not (mode & 0o222) or not os.access(store_path, os.W_OK):
                return
            scanned, scan_complete = _scan_local_ledgers_checked(runs_dir)
            if not scan_complete:
                return
            store = _load_lineage_store(runs_dir, strict=True)
            surviving_nodes: set[tuple[str | None, str]] = {
                (rid, ldig) for _, _, rid, ldig, _ in scanned
            }
            if not surviving_nodes:
                try:
                    store_path.unlink()
                except OSError:
                    pass
                return

            kept_completed = [
                e for e in store["completed"] if (e["run_id"], e["digest"]) in surviving_nodes
            ]

            fwd: dict[tuple[str | None, str], list[tuple[str | None, str]]] = {}
            rev: dict[tuple[str | None, str], list[tuple[str | None, str]]] = {}
            for edge in store["edges"]:
                u = (edge["parent_run_id"], edge["parent_digest"])
                v = (edge["child_run_id"], edge["child_digest"])
                fwd.setdefault(u, []).append(v)
                rev.setdefault(v, []).append(u)

            forward_reachable: set[tuple[str | None, str]] = set(surviving_nodes)
            q = list(surviving_nodes)
            while q:
                cur = q.pop(0)
                for nxt in fwd.get(cur, ()):
                    if nxt not in forward_reachable:
                        forward_reachable.add(nxt)
                        q.append(nxt)

            backward_reachable: set[tuple[str | None, str]] = set(surviving_nodes)
            q = list(surviving_nodes)
            while q:
                cur = q.pop(0)
                for prev in rev.get(cur, ()):
                    if prev not in backward_reachable:
                        backward_reachable.add(prev)
                        q.append(prev)

            kept_edges = [
                edge
                for edge in store["edges"]
                if (edge["parent_run_id"], edge["parent_digest"]) in forward_reachable
                and (edge["child_run_id"], edge["child_digest"]) in backward_reachable
            ]

            if not kept_completed and not kept_edges:
                try:
                    store_path.unlink()
                except OSError:
                    pass
                return

            if len(kept_completed) != len(store["completed"]) or len(kept_edges) != len(store["edges"]):
                _save_lineage_store(
                    runs_dir, {"version": 1, "edges": kept_edges, "completed": kept_completed}
                )
    except (OSError, ValueError):
        return


def _checkpoint_matches_identity(
    path: Path,
    *,
    expected_run_id: str | None,
    expected_digest: str | None,
) -> tuple[bool, dict[str, Any] | None]:
    """Verify a non-symlink ledger file matches its expected run_id and/or SHA-256 file digest."""
    if path.is_symlink() or not path.is_file():
        return False, None
    try:
        raw_bytes = path.read_bytes()
        data = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False, None
    if not isinstance(data, dict):
        return False, None
    actual_digest = hashlib.sha256(raw_bytes).hexdigest()
    actual_rid = data.get("run_id")
    if expected_run_id is not None:
        if actual_rid != expected_run_id:
            return False, None
        if expected_digest is not None and actual_digest != expected_digest:
            return False, None
        return True, data
    if expected_digest is not None:
        if actual_rid is not None or actual_digest != expected_digest:
            return False, None
        return True, data
    return False, None


def _same_workflow_lineage(
    child_task: Any, child_meta: Any, parent_data: dict[str, Any]
) -> bool:
    if parent_data.get("task") != child_task:
        return False
    parent_meta = parent_data.get("meta")
    if not isinstance(child_meta, dict) or not isinstance(parent_meta, dict):
        return False
    try:
        child_cwd = Path(str(child_meta.get("cwd", ""))).expanduser().resolve()
        parent_cwd = Path(str(parent_meta.get("cwd", ""))).expanduser().resolve()
    except (OSError, ValueError):
        return False
    if child_cwd != parent_cwd:
        return False
    if parent_meta.get("prompt") != child_meta.get("prompt"):
        return False
    if child_task == "spec" and parent_meta.get("out") != child_meta.get("out"):
        return False
    if child_task == "code" and parent_meta.get("spec") != child_meta.get("spec"):
        return False
    return True


def _build_verified_lineage_graph(
    store: dict[str, Any],
    nodes: dict[tuple[str | None, str], dict[str, Any]],
) -> tuple[
    dict[tuple[str | None, str], set[tuple[str | None, str]]],
    dict[tuple[str | None, str], set[tuple[str | None, str]]],
]:
    """Build directed verified (parent -> child) and (child -> parent) adjacency maps.

    Every edge requires review-loop-recorded forward evidence: either an entry in the
    review-loop-managed lineage store (.lineage) or a direct mutual link where the child's
    own run_id appears in the parent's `resumed_by` list and the child links to the parent's
    exact (run_id, lineage_digest) with matching workflow lineage.
    """
    forward_adj: dict[tuple[str | None, str], set[tuple[str | None, str]]] = {}
    reverse_adj: dict[tuple[str | None, str], set[tuple[str | None, str]]] = {}
    recorded_child_digests: dict[tuple[tuple[str | None, str], str], set[str]] = {}

    def _add_edge(parent: tuple[str | None, str], child: tuple[str | None, str]) -> None:
        if parent == child:
            return
        forward_adj.setdefault(parent, set()).add(child)
        reverse_adj.setdefault(child, set()).add(parent)

    for edge in store["edges"]:
        p_node = (edge["parent_run_id"], edge["parent_digest"])
        c_node = (edge["child_run_id"], edge["child_digest"])
        recorded_child_digests.setdefault((p_node, edge["child_run_id"]), set()).add(
            edge["child_digest"]
        )
        if p_node in nodes and c_node in nodes:
            if not _same_workflow_lineage(
                nodes[c_node].get("task"), nodes[c_node].get("meta"), nodes[p_node]
            ):
                continue
        _add_edge(p_node, c_node)

    rids_on_disk = {rid for rid, _ in nodes if rid is not None}

    def _parse_link(item: Any) -> tuple[str | None, str] | None:
        if not isinstance(item, dict):
            return None
        dig = item.get("digest")
        if not _is_sha256_hex(dig):
            return None
        return (_normalize_run_id(item.get("run_id")), dig)

    def _can_link_in_ledger(
        p_node: tuple[str | None, str],
        c_node: tuple[str | None, str],
        c_data: dict[str, Any],
    ) -> bool:
        c_rid, c_ldig = c_node
        if c_rid is None or p_node == c_node or p_node not in nodes:
            return False
        p_data = nodes[p_node]
        if c_rid not in _normalized_resumed_by(p_data):
            return False
        recorded = recorded_child_digests.get((p_node, c_rid))
        if recorded is not None and c_ldig not in recorded:
            return False
        return _same_workflow_lineage(c_data.get("task"), c_data.get("meta"), p_data)

    for c_node, c_data in nodes.items():
        c_rid, _ = c_node
        if c_rid is None:
            continue
        c_meta = c_data.get("meta")
        if not isinstance(c_meta, dict):
            continue
        rf_node = _parse_link(c_meta.get("resumed_from"))
        if rf_node is not None and rf_node in nodes:
            if _can_link_in_ledger(rf_node, c_node, c_data):
                _add_edge(rf_node, c_node)
            continue

        # Missing-intermediate fallback (when .lineage is absent and direct parent was deleted):
        # never bypass a parent or intermediate whose run_id still exists on disk.
        if rf_node is None or (rf_node[0] is not None and rf_node[0] in rids_on_disk):
            continue
        raw_chain = c_meta.get("resumed_chain")
        if not isinstance(raw_chain, list):
            continue
        for raw_link in raw_chain:
            link_node = _parse_link(raw_link)
            if link_node is None:
                break
            if link_node in nodes:
                if _can_link_in_ledger(link_node, c_node, c_data):
                    _add_edge(link_node, c_node)
                break
            if link_node[0] is not None and link_node[0] in rids_on_disk:
                # Existing sibling with a mismatched digest breaks the chain.
                break

    return forward_adj, reverse_adj


def _resolve_verified_ancestors(
    runs_dir: Path,
    start_path: Path,
    start_data: dict[str, Any],
    *,
    lineage_store: dict[str, Any] | None = None,
) -> tuple[list[tuple[Path, str | None, str, str]], list[tuple[str | None, str]]]:
    """Find verified local ancestor checkpoints in runs_dir.

    Returns:
      - surviving_ancestors: (resolved_path, run_id, lineage_digest, file_digest) for files on disk
      - all_ancestor_nodes: (run_id, lineage_digest) for all verified ancestors (including missing intermediates)
    """
    if not runs_dir.is_dir():
        return [], []
    start_resolved = start_path.resolve()
    start_rid = _normalize_run_id(start_data.get("run_id"))
    start_ldig = _checkpoint_lineage_digest(start_data)
    start_node = (start_rid, start_ldig)

    store = lineage_store if lineage_store is not None else _load_lineage_store(runs_dir)
    nodes: dict[tuple[str | None, str], dict[str, Any]] = {start_node: start_data}
    files_by_node: dict[tuple[str | None, str], list[tuple[Path, str | None, str, str]]] = {}

    for cand_path, cand_data, cand_rid, cand_ldig, cand_fdig in _scan_local_ledgers(runs_dir):
        if cand_path == start_resolved:
            continue
        c_node = (cand_rid, cand_ldig)
        nodes.setdefault(c_node, cand_data)
        files_by_node.setdefault(c_node, []).append((cand_path, cand_rid, cand_ldig, cand_fdig))

    _, reverse_adj = _build_verified_lineage_graph(store, nodes)

    visited: set[tuple[str | None, str]] = {start_node}
    queue: list[tuple[str | None, str]] = [start_node]
    surviving_ancestors: list[tuple[Path, str | None, str, str]] = []
    all_ancestor_nodes: list[tuple[str | None, str]] = []
    seen_paths: set[Path] = {start_resolved}

    while queue:
        curr = queue.pop(0)
        for parent in reverse_adj.get(curr, ()):
            if parent in visited:
                continue
            visited.add(parent)
            if parent in nodes and not _same_workflow_lineage(
                start_data.get("task"), start_data.get("meta"), nodes[parent]
            ):
                continue
            all_ancestor_nodes.append(parent)
            for cand_path, cand_rid, cand_ldig, cand_fdig in files_by_node.get(parent, ()):
                if cand_path in seen_paths:
                    continue
                seen_paths.add(cand_path)
                surviving_ancestors.append((cand_path, cand_rid, cand_ldig, cand_fdig))
            queue.append(parent)

    return surviving_ancestors, all_ancestor_nodes


def _stream_is_tty(stream: Any) -> bool:
    try:
        return bool(stream and stream.isatty())
    except (AttributeError, ValueError, OSError):
        return False


def _is_interactive_stdin() -> bool:
    try:
        if not _stream_is_tty(sys.stdin):
            return False
        if hasattr(os, "tcgetpgrp") and hasattr(os, "getpgrp"):
            return os.tcgetpgrp(sys.stdin.fileno()) == os.getpgrp()
        return True
    except (AttributeError, ValueError, OSError):
        return False


def _interactive_output_stream() -> Any | None:
    if _stream_is_tty(sys.stderr):
        return sys.stderr
    if _stream_is_tty(sys.stdout):
        return sys.stdout
    return None


def _find_approved_descendant(
    runs_dir: Path,
    target_path: Path,
    run_id: str | None,
    lineage_digest: str,
    *,
    resumed_by: Sequence[str],
    task: Any,
    meta: dict[str, Any],
    lineage_store: dict[str, Any] | None = None,
) -> str | None:
    """Return the run_id of an approved run with a verified lineage path from (run_id, lineage_digest)."""
    if not _is_sha256_hex(lineage_digest) or not runs_dir.is_dir():
        return None
    target_rid = _normalize_run_id(run_id)
    target_node = (target_rid, lineage_digest)
    store = lineage_store if lineage_store is not None else _load_lineage_store(runs_dir)

    completed_by_node: dict[tuple[str | None, str], str] = {
        (entry["run_id"], entry["digest"]): entry["completed_by_run_id"]
        for entry in store["completed"]
    }
    if target_node in completed_by_node:
        return completed_by_node[target_node]

    target_resolved = target_path.resolve()
    target_stub: dict[str, Any] = {
        "run_id": target_rid,
        "task": task,
        "meta": meta,
        "resumed_by": list(resumed_by),
    }
    nodes: dict[tuple[str | None, str], dict[str, Any]] = {target_node: target_stub}
    approved_label_by_node: dict[tuple[str | None, str], str] = {}

    for cand_path, cand_data, cand_rid, cand_ldig, _ in _scan_local_ledgers(runs_dir):
        if cand_path == target_resolved:
            continue
        c_node = (cand_rid, cand_ldig)
        nodes.setdefault(c_node, cand_data)
        if cand_data.get("status") == "approved":
            approved_label_by_node.setdefault(c_node, str(cand_rid or cand_path.name))

    forward_adj, _ = _build_verified_lineage_graph(store, nodes)

    visited: set[tuple[str | None, str]] = {target_node}
    queue: list[tuple[str | None, str]] = [target_node]
    while queue:
        curr = queue.pop(0)
        for nxt in forward_adj.get(curr, ()):
            if nxt in visited:
                continue
            visited.add(nxt)
            if nxt in nodes and not _same_workflow_lineage(
                nodes[nxt].get("task"), nodes[nxt].get("meta"), target_stub
            ):
                continue
            if nxt in completed_by_node:
                return completed_by_node[nxt]
            if nxt in approved_label_by_node:
                return approved_label_by_node[nxt]
            queue.append(nxt)

    return None


def _finish_approved_run(
    ledger: RunLedger,
    *,
    resumed_ledger: Path | None,
    input_fn: Callable[[str], str] | None,
    non_interactive: bool = False,
    expected_identities: dict[Path, tuple[str | None, str | None]] | None = None,
    retain_for_unwritable: Sequence[Path] = (),
    unrecordable_checkpoints: Sequence[Path] = (),
) -> None:
    """Keep approved run files by default, suggest deleting them, and delete only on agreement."""
    _log("Done.")
    if unrecordable_checkpoints:
        paths_str = ", ".join(str(p) for p in unrecordable_checkpoints)
        _log(
            f"Warning: could not record completion for unwritable checkpoint(s): "
            f"{paths_str}; resuming them may re-run this workflow."
        )
    if retain_for_unwritable:
        paths_str = ", ".join(str(p) for p in retain_for_unwritable)
        _log(
            f"Retaining {ledger.path} to preserve completion record for unwritable checkpoint(s): "
            f"{paths_str}"
        )
        return
    targets = ledger.cleanup_targets(
        resumed_ledger,
        include_self=True,
        expected_identities=expected_identities,
    )
    if not targets:
        return
    _log("Saved run file(s):")
    for path in targets:
        _log(f"  {path}")

    prompt_text = "Delete finished run file(s)? [y/N]: "
    out_stream: Any = sys.stderr
    if non_interactive:
        rm_cmd = shlex.join(["rm", "--", *(str(p) for p in targets)])
        _log(f"Suggested cleanup (if no longer needed): {rm_cmd}")
        return
    if input_fn is None:
        out_stream = _interactive_output_stream() if _is_interactive_stdin() else None
        if out_stream is None:
            rm_cmd = shlex.join(["rm", "--", *(str(p) for p in targets)])
            _log(f"Suggested cleanup (if no longer needed): {rm_cmd}")
            return
        try:
            if out_stream is not sys.stderr:
                out_stream.write("Saved run file(s):\n")
                for path in targets:
                    out_stream.write(f"  {path}\n")
            out_stream.write(prompt_text)
            out_stream.flush()
            raw_line = sys.stdin.readline()
        except (EOFError, KeyboardInterrupt, OSError, ValueError):
            try:
                out_stream.write("\n")
                out_stream.flush()
            except OSError:
                pass
            answer = ""
        else:
            if not raw_line:
                try:
                    out_stream.write("\n")
                    out_stream.flush()
                except OSError:
                    pass
                answer = ""
            else:
                answer = raw_line.strip().lower()
    else:
        try:
            answer = input_fn(prompt_text).strip().lower()
        except (EOFError, KeyboardInterrupt, StopIteration):
            answer = ""

    if answer in ("y", "yes"):
        try:
            skipped = ledger.cleanup(targets=targets, expected_identities=expected_identities)
        except OSError as exc:
            msg = f"Warning: failed to delete run file(s): {exc}"
        else:
            if not skipped:
                msg = "Deleted run file(s)."
            elif len(skipped) == len(targets):
                msg = "No run file(s) deleted."
            else:
                msg = "Deleted unchanged run file(s)."
    else:
        msg = "Kept run file(s)."
    _log(msg)
    if out_stream is not sys.stderr:
        try:
            out_stream.write(f"{msg}\n")
            out_stream.flush()
        except OSError:
            pass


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


def _build_rerun_command(
    ledger_path: Path, new_max_rounds: int, *, non_interactive: bool = False
) -> str:
    script = Path(__file__).resolve()
    argv = ["python3", str(script), "resume", str(ledger_path), "--max-rounds", str(new_max_rounds)]
    if non_interactive:
        argv.append("--non-interactive")
    return shlex.join(argv)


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
    non_interactive: bool = False,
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
    ni_flags = ["--non-interactive"] if non_interactive else []
    primary = shlex.join(["python3", script, "resume", str(ledger_path), *flag_builder(alts[0]), *ni_flags])
    _log(f"    {primary}")
    if len(alts) > 1:
        alt_cmd = shlex.join(["python3", script, "resume", str(ledger_path), *flag_builder(alts[1]), *ni_flags])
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
    non_interactive: bool = False,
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
    _log(f"    {_build_rerun_command(ledger_path, suggested, non_interactive=non_interactive)}")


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
    agent_label: str,
    turn: dict[str, Any],
    input_fn: Callable[[str], str] | None,
    *,
    non_interactive: bool = False,
) -> tuple[str | None, str | None]:
    """Prompt user for a private reply and an optional approved decision summary to share."""
    _log(f"\n[{agent_label}] Needs your input:")
    if turn["summary"]:
        _log(f"  {turn['summary']}")
    for idx, q in enumerate(turn["questions"], 1):
        _log(f"  {idx}. {q}")
    _log("  (Do not paste secrets/tokens here; complete any auth/login in another shell and confirm.)")

    if non_interactive:
        return None, None

    if input_fn is None:
        if not _is_interactive_stdin():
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
    resumed_continuation_context: str | None = None,
    timeout_s: int = 600,
    dry_run: bool = False,
    runner: Callable[..., RunResult] = run_agent,
    input_fn: Callable[[str], str] | None = None,
    non_interactive: bool = False,
    max_human_rounds: int = MAX_HUMAN_ROUNDS,
) -> tuple[RunResult | None, str | None]:
    """Run an author/fixer step, relaying needs_human questions to the terminal until done."""
    current_prompt = f"{prompt}\n\n{HANDOFF_INSTRUCTION}"
    current_resume = resume_id
    current_private_input: str | None = None
    continuation_ctx = resumed_continuation_context
    history: list[tuple[list[str], str]] = []
    start_turn_idx = 0

    def _collect_human_turn(turn: dict[str, Any], human_idx: int) -> None:
        nonlocal current_prompt, current_private_input, continuation_ctx
        reply, approved_summary = _prompt_human(
            agent.label(), turn, input_fn, non_interactive=non_interactive
        )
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
            if continuation_ctx:
                current_prompt = (
                    f"{continuation_ctx}\n\n"
                    f"Continue and complete the task.\n\n{HANDOFF_INSTRUCTION}"
                )
                continuation_ctx = None
            else:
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
                f"{continuation_ctx}\n\nContinue and complete the task.\n\n{HANDOFF_INSTRUCTION}"
                if current_resume and continuation_ctx
                else (
                    f"Continue and complete the task.\n\n{HANDOFF_INSTRUCTION}"
                    if current_resume
                    else f"{prompt}\n\nContinue and complete the task.\n\n{HANDOFF_INSTRUCTION}"
                )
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
    non_interactive: bool = False,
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
            non_interactive=non_interactive,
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
                non_interactive=non_interactive,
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
    non_interactive: bool = False,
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
    initial_resume_fixer: bool = False,
    initial_fixer_needs_task_context: bool | None = None,
    initial_project_context_changed: bool = False,
    initial_fixer_spilled_findings: bool = False,
    initial_fixer_spilled_project: bool = False,
    initial_decisions: list[str] | None = None,
    initial_has_private_replies: bool = False,
    resumed_ledger: Path | None = None,
    completion_ledger: Path | None = None,
    resumed_ledger_run_id: str | None = None,
    resumed_ledger_digest: str | None = None,
    resumed_ledger_lineage_digest: str | None = None,
    verified_ancestors: tuple[tuple[Path, str | None, str, str], ...] = (),
    verified_ancestor_nodes: tuple[tuple[str | None, str], ...] = (),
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

    # An attached external session or resumed run has not seen current task/project context yet.
    needs_task_context = (
        skip_author if initial_fixer_needs_task_context is None else initial_fixer_needs_task_context
    )

    spec_chain_nodes: list[tuple[str | None, str]] = []
    if completion_ledger is not None and resumed_ledger_lineage_digest is not None:
        spec_chain_nodes.append((resumed_ledger_run_id, resumed_ledger_lineage_digest))
    for anc_rid, anc_ldig in verified_ancestor_nodes or tuple(
        (rid, ldig) for _, rid, ldig, _ in verified_ancestors
    ):
        node = (anc_rid, anc_ldig)
        if node not in spec_chain_nodes:
            spec_chain_nodes.append(node)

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
            "fixer_needs_task_context": needs_task_context,
            "fixer_project_context_stale": initial_project_context_changed,
            "fixer_spilled_findings": initial_fixer_spilled_findings,
            "fixer_spilled_project": initial_fixer_spilled_project,
            "resumed_from": (
                {"run_id": resumed_ledger_run_id, "digest": resumed_ledger_lineage_digest}
                if completion_ledger is not None and resumed_ledger_lineage_digest is not None
                else None
            ),
            "resumed_chain": [
                {"run_id": n_rid, "digest": n_dig} for n_rid, n_dig in spec_chain_nodes
            ],
        },
        parent_lineage=(
            (resumed_ledger_run_id, resumed_ledger_lineage_digest)
            if completion_ledger is not None and resumed_ledger_lineage_digest is not None
            else None
        ),
    )

    active_direct_digest = resumed_ledger_digest
    active_ancestors: list[tuple[Path, str | None, str, str]] = list(verified_ancestors)
    target_completion = completion_ledger if completion_ledger is not None else resumed_ledger

    resuming_fixer = initial_pending_fixer_turn is not None or initial_resume_fixer
    current_step = "fix-resume" if resuming_fixer else ("review-1" if skip_author else "author")
    current_agent = fixer if resuming_fixer else (reviewer if skip_author else author)
    fixer_session: str | None = effective_initial_fixer_session
    reviewer_session: str | None = None if fresh_reviewer else initial_reviewer_session
    # Refresh project context on the first review of any resumed run reusing a reviewer session.
    reviewer_needs_project_context = bool(reviewer_session)
    try:
        if skip_author:
            if not dry_run and not resolved_out.exists():
                raise FileNotFoundError(f"Spec file not found for resumed review: {resolved_out}")
        if not dry_run and target_completion is not None:
            active_direct_digest, active_ancestors = ledger.record_resumed_by(
                target_completion,
                expected_run_id=resumed_ledger_run_id,
                expected_digest=active_direct_digest,
                verified_ancestors=active_ancestors,
            )
        if skip_author:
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
                with contextlib.ExitStack() as agy_ctx_stack:
                    fit_dirs: tuple[Path, ...] = ()
                    fit_kinds: frozenset[str] = frozenset()
                    if not initial_pending_fixer_session:
                        pending_reply_overhead = (
                            len("\n\nContinue and complete the task.".encode("utf-8"))
                            + _agy_private_reply_overhead_bytes()
                        )
                        resume_fix_prompt, fit_dirs, fit_kinds = _fit_agy_full_prompt(
                            fixer=fixer,
                            full_prompt=resume_fix_prompt,
                            project_block=project_block,
                            cwd=cwd,
                            extra_dirs=extra_dirs,
                            resolved_project_file=resolved_project_file,
                            project_text=project_text,
                            stack=agy_ctx_stack,
                            dry_run=dry_run,
                            ctx_text=initial_pending_fixer_context or "",
                            extra_overhead_bytes=pending_reply_overhead,
                        )
                    spec_continuation, cont_dirs, cont_kinds = _build_pending_fixer_continuation(
                        fixer=fixer,
                        has_existing_session=bool(initial_pending_fixer_session),
                        project_context_changed=initial_project_context_changed,
                        project_block=project_block,
                        resolved_project_file=resolved_project_file,
                        extra_dirs=extra_dirs,
                        project_text=project_text,
                        stack=agy_ctx_stack,
                        dry_run=dry_run,
                        recreate_spilled_findings=(
                            initial_pending_fixer_context if initial_fixer_spilled_findings else None
                        ),
                        recreate_spilled_project=initial_fixer_spilled_project,
                    )
                    all_spill_kinds = fit_kinds | cont_kinds
                    if "findings" in all_spill_kinds:
                        ledger.data["meta"]["fixer_spilled_findings"] = True
                    if "project" in all_spill_kinds:
                        ledger.data["meta"]["fixer_spilled_project"] = True
                    _, fix_session = _run_interactive_step(
                        step_name="fix-resume",
                        agent=fixer,
                        role="spec",
                        prompt=resume_fix_prompt,
                        cwd=cwd,
                        extra_dirs=(*extra_dirs, *fit_dirs, *cont_dirs),
                        ledger=ledger,
                        decisions=user_decisions,
                        private_replies=private_replies,
                        prior_private_session=initial_has_private_replies,
                        resume_id=initial_pending_fixer_session,
                        pending_turn=initial_pending_fixer_turn,
                        resumed_continuation_context=spec_continuation,
                        timeout_s=timeout_s,
                        dry_run=dry_run,
                        runner=active_runner,
                        input_fn=input_fn,
                        non_interactive=non_interactive,
                    )
                ledger.data["meta"]["pending_fixer_context"] = None
                ledger.data["meta"]["fixer_project_context_stale"] = False
                ledger.data["meta"]["fixer_spilled_findings"] = False
                ledger.data["meta"]["fixer_spilled_project"] = False
                if not initial_pending_fixer_session:
                    needs_task_context = False
                    ledger.data["meta"]["fixer_needs_task_context"] = False
                if not fresh_fixer and fix_session:
                    fixer_session = fix_session
            elif initial_resume_fixer:
                _log(f"[fixer:{fixer.label()}] Resuming spec revision with pending findings")
                decisions_block = _format_decisions_block(user_decisions)
                ctx_text = initial_pending_fixer_context or ""
                full_resume_fix_prompt = (
                    f"{project_block}"
                    f"Address every blocking review issue in `{resolved_out}`.\n"
                    f"\nOriginal request:\n{prompt}\n\n{decisions_block}"
                    f"\n{ctx_text}\n\n"
                    "Update the spec file cleanly without adding unrelated scope."
                )
                compact_resume_fix_prompt = (
                    f"Address every blocking review issue in `{resolved_out}`.\n"
                    f"\n{ctx_text}\n\n"
                    "Update the spec file cleanly without adding unrelated scope."
                )
                with contextlib.ExitStack() as agy_ctx_stack:
                    effective_full_spec_prompt, full_spill_dirs, full_kinds = _fit_agy_full_prompt(
                        fixer=fixer,
                        full_prompt=full_resume_fix_prompt,
                        project_block=project_block,
                        cwd=cwd,
                        extra_dirs=extra_dirs,
                        resolved_project_file=resolved_project_file,
                        project_text=project_text,
                        stack=agy_ctx_stack,
                        dry_run=dry_run,
                        ctx_text=ctx_text,
                    )
                    resumed_spec_fix_prompt, res_spill_dirs, res_kinds = _select_resumed_fixer_prompt(
                        fixer=fixer,
                        session_needs_task_context=needs_task_context,
                        project_context_changed=initial_project_context_changed,
                        effective_full_prompt=effective_full_spec_prompt,
                        compact_prompt=compact_resume_fix_prompt,
                        ctx_text=ctx_text,
                        project_block=project_block,
                        resolved_project_file=resolved_project_file,
                        extra_dirs=extra_dirs,
                        project_text=project_text,
                        stack=agy_ctx_stack,
                        dry_run=dry_run,
                    )
                    all_spill_kinds = full_kinds | res_kinds
                    if "findings" in all_spill_kinds:
                        ledger.data["meta"]["fixer_spilled_findings"] = True
                    if "project" in all_spill_kinds:
                        ledger.data["meta"]["fixer_spilled_project"] = True
                    _, fixer_session = _run_fixer_step(
                        step_name="fix-resume",
                        fixer=fixer,
                        role="spec",
                        full_prompt=effective_full_spec_prompt,
                        resumed_prompt=resumed_spec_fix_prompt,
                        cwd=cwd,
                        extra_dirs=(*extra_dirs, *full_spill_dirs, *res_spill_dirs),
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
                        non_interactive=non_interactive,
                    )
                ledger.data["meta"]["pending_fixer_context"] = None
                ledger.data["meta"]["fixer_project_context_stale"] = False
                ledger.data["meta"]["fixer_spilled_findings"] = False
                ledger.data["meta"]["fixer_spilled_project"] = False
                if fixer_session:
                    needs_task_context = False
                    ledger.data["meta"]["fixer_needs_task_context"] = False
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
                non_interactive=non_interactive,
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
                ledger.finish("approved", flush=not dry_run)
                if not dry_run:
                    effective_direct_digest, retain_for_unwritable, unrecordable, _ = (
                        ledger.mark_resumed_approved(
                            target_completion,
                            expected_run_id=resumed_ledger_run_id,
                            expected_digest=active_direct_digest,
                            expected_lineage_digest=resumed_ledger_lineage_digest,
                            verified_ancestors=active_ancestors,
                            verified_ancestor_nodes=verified_ancestor_nodes,
                        )
                    )
                    expected_identities: dict[Path, tuple[str | None, str | None]] = {
                        ledger.path: (ledger.data["run_id"], ledger.last_digest)
                    }
                    cleanup_resumed = (
                        resumed_ledger
                        if (resumed_ledger is not None and effective_direct_digest is not None)
                        else None
                    )
                    if cleanup_resumed is not None:
                        expected_identities[cleanup_resumed] = (
                            resumed_ledger_run_id,
                            effective_direct_digest,
                        )
                    _finish_approved_run(
                        ledger,
                        resumed_ledger=cleanup_resumed,
                        input_fn=input_fn,
                        non_interactive=non_interactive,
                        expected_identities=expected_identities,
                        retain_for_unwritable=retain_for_unwritable,
                        unrecordable_checkpoints=unrecordable,
                    )
                return 0

            if round_num == max_rounds:
                ledger.finish("max_rounds_exceeded", flush=not dry_run)
                _print_limit_handoff(
                    max_rounds=max_rounds,
                    ledger_path=ledger.path,
                    dry_run=dry_run,
                    verdict=verdict,
                    non_interactive=non_interactive,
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
                non_interactive=non_interactive,
            )
            if fixer_session:
                needs_task_context = False
                ledger.data["meta"]["fixer_needs_task_context"] = False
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
            non_interactive=non_interactive,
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
    non_interactive: bool = False,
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
    initial_pending_fixer_verify: dict[str, str] | None = None,
    initial_verify_before_pending_fixer: bool = False,
    initial_resume_fixer: bool = False,
    initial_fixer_needs_task_context: bool | None = None,
    initial_project_context_changed: bool = False,
    initial_fixer_spilled_findings: bool = False,
    initial_fixer_spilled_project: bool = False,
    initial_repo_baselines: dict[Path, str | None] | None = None,
    initial_decisions: list[str] | None = None,
    initial_has_private_replies: bool = False,
    resumed_ledger: Path | None = None,
    completion_ledger: Path | None = None,
    resumed_ledger_run_id: str | None = None,
    resumed_ledger_digest: str | None = None,
    resumed_ledger_lineage_digest: str | None = None,
    verified_ancestors: tuple[tuple[Path, str | None, str, str], ...] = (),
    verified_ancestor_nodes: tuple[tuple[str | None, str], ...] = (),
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

    # An attached external session or resumed run has not seen current task/project context yet.
    needs_task_context = (
        skip_author if initial_fixer_needs_task_context is None else initial_fixer_needs_task_context
    )

    code_chain_nodes: list[tuple[str | None, str]] = []
    if completion_ledger is not None and resumed_ledger_lineage_digest is not None:
        code_chain_nodes.append((resumed_ledger_run_id, resumed_ledger_lineage_digest))
    for anc_rid, anc_ldig in verified_ancestor_nodes or tuple(
        (rid, ldig) for _, rid, ldig, _ in verified_ancestors
    ):
        node = (anc_rid, anc_ldig)
        if node not in code_chain_nodes:
            code_chain_nodes.append(node)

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
            "pending_fixer_turn": dict(initial_pending_fixer_turn) if initial_pending_fixer_turn else None,
            "pending_fixer_session": initial_pending_fixer_session,
            "pending_fixer_context": initial_pending_fixer_context,
            "pending_fixer_verify": dict(initial_pending_fixer_verify) if initial_pending_fixer_verify else None,
            "verify_before_pending_fixer": initial_verify_before_pending_fixer,
            "fixer_needs_task_context": needs_task_context,
            "fixer_project_context_stale": initial_project_context_changed,
            "fixer_spilled_findings": initial_fixer_spilled_findings,
            "fixer_spilled_project": initial_fixer_spilled_project,
            "resumed_from": (
                {"run_id": resumed_ledger_run_id, "digest": resumed_ledger_lineage_digest}
                if completion_ledger is not None and resumed_ledger_lineage_digest is not None
                else None
            ),
            "resumed_chain": [
                {"run_id": n_rid, "digest": n_dig} for n_rid, n_dig in code_chain_nodes
            ],
        },
        parent_lineage=(
            (resumed_ledger_run_id, resumed_ledger_lineage_digest)
            if completion_ledger is not None and resumed_ledger_lineage_digest is not None
            else None
        ),
    )

    active_direct_digest = resumed_ledger_digest
    active_ancestors: list[tuple[Path, str | None, str, str]] = list(verified_ancestors)
    target_completion = completion_ledger if completion_ledger is not None else resumed_ledger

    resuming_fixer = initial_pending_fixer_turn is not None or initial_resume_fixer
    current_step = "fix-resume" if resuming_fixer else ("review-1" if skip_author else "author")
    current_agent: AgentChoice | None = (
        fixer if resuming_fixer else (reviewer if skip_author else author)
    )
    fixer_session: str | None = effective_initial_fixer_session
    reviewer_session: str | None = None if fresh_reviewer else initial_reviewer_session
    # Refresh project context on the first review of any resumed run reusing a reviewer session.
    reviewer_needs_project_context = bool(reviewer_session)
    skip_verify_once = False
    try:
        if not dry_run and target_completion is not None:
            active_direct_digest, active_ancestors = ledger.record_resumed_by(
                target_completion,
                expected_run_id=resumed_ledger_run_id,
                expected_digest=active_direct_digest,
                verified_ancestors=active_ancestors,
            )
        if skip_author:
            if initial_pending_fixer_turn is not None:
                run_pending_fixer = True
                pending_ctx_text = initial_pending_fixer_context
                fresh_verify_context: str | None = None
                if (
                    initial_verify_before_pending_fixer
                    and initial_pending_fixer_verify is not None
                    and not dry_run
                ):
                    effective_verify_cmd = verify_cmd or initial_pending_fixer_verify["cmd"]
                    current_step = "verify-resume"
                    current_agent = None
                    _log(f"[verify-resume] Running: {effective_verify_cmd}")
                    ok, verify_output = _run_verify(effective_verify_cmd, cwd, timeout_s)
                    ledger.record(
                        {
                            "step": current_step,
                            "cmd": effective_verify_cmd,
                            "passed": ok,
                            "output": verify_output,
                        }
                    )
                    if ok:
                        _log("[verify-resume] PASSED; skipping fixer retry")
                        ledger.data["meta"]["pending_fixer_turn"] = None
                        ledger.data["meta"]["pending_fixer_session"] = None
                        ledger.data["meta"]["pending_fixer_context"] = None
                        ledger.data["meta"]["pending_fixer_verify"] = None
                        ledger.data["meta"]["verify_before_pending_fixer"] = False
                        ledger.data["meta"]["fixer_spilled_findings"] = False
                        ledger.data["meta"]["fixer_spilled_project"] = False
                        skip_verify_once = True
                        run_pending_fixer = False
                    else:
                        ledger.data["meta"]["pending_fixer_verify"] = {
                            "cmd": effective_verify_cmd,
                            "output": verify_output,
                        }
                        pending_ctx_text = (
                            f"Verification command `{effective_verify_cmd}` failed:\n"
                            f"```\n{verify_output}\n```"
                        )
                        ledger.data["meta"]["pending_fixer_context"] = pending_ctx_text
                        fresh_verify_context = (
                            f"Latest verification output — command `{effective_verify_cmd}` still failed:\n"
                            f"```\n{verify_output}\n```"
                        )
                if run_pending_fixer:
                    current_step = "fix-resume"
                    current_agent = fixer
                    _log(f"[fixer:{fixer.label()}] Resuming pending code fixes")
                    fixer_ctx_block = f"\n{pending_ctx_text}\n" if pending_ctx_text else ""
                    resume_fix_prompt = (
                        f"{project_block}"
                        "Continue fixing the workspace changes for this task.\n\n"
                        f"Task:\n{task_desc}\n\n"
                        f"{_format_decisions_block(user_decisions)}"
                        f"{fixer_ctx_block}\n"
                        "Keep changes minimal and re-verify affected behavior."
                    )
                    with contextlib.ExitStack() as agy_ctx_stack:
                        fit_dirs: tuple[Path, ...] = ()
                        fit_kinds: frozenset[str] = frozenset()
                        if not initial_pending_fixer_session:
                            pending_reply_overhead = (
                                len("\n\nContinue and complete the task.".encode("utf-8"))
                                + _agy_private_reply_overhead_bytes()
                            )
                            resume_fix_prompt, fit_dirs, fit_kinds = _fit_agy_full_prompt(
                                fixer=fixer,
                                full_prompt=resume_fix_prompt,
                                project_block=project_block,
                                cwd=cwd,
                                extra_dirs=extra_dirs,
                                resolved_project_file=resolved_project_file,
                                project_text=project_text,
                                stack=agy_ctx_stack,
                                dry_run=dry_run,
                                ctx_text=pending_ctx_text or "",
                                extra_overhead_bytes=pending_reply_overhead,
                            )
                        code_continuation, cont_dirs, cont_kinds = _build_pending_fixer_continuation(
                            fixer=fixer,
                            has_existing_session=bool(initial_pending_fixer_session),
                            project_context_changed=initial_project_context_changed,
                            project_block=project_block,
                            resolved_project_file=resolved_project_file,
                            extra_dirs=extra_dirs,
                            project_text=project_text,
                            stack=agy_ctx_stack,
                            dry_run=dry_run,
                            fresh_verify_context=fresh_verify_context,
                            recreate_spilled_findings=(
                                pending_ctx_text if initial_fixer_spilled_findings else None
                            ),
                            recreate_spilled_project=initial_fixer_spilled_project,
                        )
                        all_spill_kinds = fit_kinds | cont_kinds
                        if "findings" in all_spill_kinds:
                            ledger.data["meta"]["fixer_spilled_findings"] = True
                        if "project" in all_spill_kinds:
                            ledger.data["meta"]["fixer_spilled_project"] = True
                        _, fix_session = _run_interactive_step(
                            step_name="fix-resume",
                            agent=fixer,
                            role="code",
                            prompt=resume_fix_prompt,
                            cwd=cwd,
                            extra_dirs=(*extra_dirs, *fit_dirs, *cont_dirs),
                            ledger=ledger,
                            decisions=user_decisions,
                            private_replies=private_replies,
                            prior_private_session=initial_has_private_replies,
                            resume_id=initial_pending_fixer_session,
                            pending_turn=initial_pending_fixer_turn,
                            resumed_continuation_context=code_continuation,
                            timeout_s=timeout_s,
                            dry_run=dry_run,
                            runner=active_runner,
                            input_fn=input_fn,
                            non_interactive=non_interactive,
                        )
                    ledger.data["meta"]["pending_fixer_turn"] = None
                    ledger.data["meta"]["pending_fixer_session"] = None
                    ledger.data["meta"]["pending_fixer_context"] = None
                    ledger.data["meta"]["pending_fixer_verify"] = None
                    ledger.data["meta"]["verify_before_pending_fixer"] = False
                    ledger.data["meta"]["fixer_project_context_stale"] = False
                    ledger.data["meta"]["fixer_spilled_findings"] = False
                    ledger.data["meta"]["fixer_spilled_project"] = False
                    if not initial_pending_fixer_session:
                        needs_task_context = False
                        ledger.data["meta"]["fixer_needs_task_context"] = False
                    if not fresh_fixer and fix_session:
                        fixer_session = fix_session
            elif initial_resume_fixer:
                decisions_block = _format_decisions_block(user_decisions)
                run_resumed_fixer = True
                resumed_verify_failed = False
                effective_verify_cmd: str | None = None
                verify_output = ""
                if initial_pending_fixer_verify is not None:
                    effective_verify_cmd = verify_cmd or initial_pending_fixer_verify["cmd"]
                    if not dry_run:
                        current_step = "verify-resume"
                        current_agent = None
                        _log(f"[verify-resume] Running: {effective_verify_cmd}")
                        ok, verify_output = _run_verify(effective_verify_cmd, cwd, timeout_s)
                        ledger.record(
                            {
                                "step": current_step,
                                "cmd": effective_verify_cmd,
                                "passed": ok,
                                "output": verify_output,
                            }
                        )
                        if ok:
                            _log("[verify-resume] PASSED; skipping fixer retry")
                            ledger.data["meta"]["pending_fixer_context"] = None
                            ledger.data["meta"]["pending_fixer_verify"] = None
                            ledger.data["meta"]["verify_before_pending_fixer"] = False
                            skip_verify_once = True
                            run_resumed_fixer = False
                        else:
                            resumed_verify_failed = True
                            ledger.data["meta"]["pending_fixer_verify"] = {
                                "cmd": effective_verify_cmd,
                                "output": verify_output,
                            }
                            ledger.data["meta"]["pending_fixer_context"] = (
                                f"Verification command `{effective_verify_cmd}` failed:\n"
                                f"```\n{verify_output}\n```"
                            )
                            ledger.data["meta"]["verify_before_pending_fixer"] = True
                    else:
                        resumed_verify_failed = True
                        verify_output = initial_pending_fixer_verify["output"]
                elif verify_cmd:
                    effective_verify_cmd = verify_cmd
                    if dry_run:
                        _log(f"[verify-resume] dry-run cmd: {effective_verify_cmd}")
                    else:
                        current_step = "verify-resume"
                        current_agent = None
                        _log(f"[verify-resume] Running: {effective_verify_cmd}")
                        ok, verify_output = _run_verify(effective_verify_cmd, cwd, timeout_s)
                        ledger.record(
                            {
                                "step": current_step,
                                "cmd": effective_verify_cmd,
                                "passed": ok,
                                "output": verify_output,
                            }
                        )
                        if ok:
                            _log("[verify-resume] PASSED; continuing with saved review findings")
                        else:
                            resumed_verify_failed = True
                            ledger.data["meta"]["pending_fixer_verify"] = {
                                "cmd": effective_verify_cmd,
                                "output": verify_output,
                            }
                            ledger.data["meta"]["pending_fixer_context"] = (
                                f"Verification command `{effective_verify_cmd}` failed:\n"
                                f"```\n{verify_output}\n```"
                            )
                            ledger.data["meta"]["verify_before_pending_fixer"] = True
                if run_resumed_fixer:
                    if resumed_verify_failed:
                        full_resume_fix_prompt = (
                            f"{project_block}"
                            f"Verification command `{effective_verify_cmd}` failed. Fix the root cause.\n"
                            f"\nTask:\n{task_desc}\n\n{decisions_block}"
                            f"\nCommand output:\n```\n{verify_output}\n```"
                        )
                        compact_resume_fix_prompt = (
                            f"Verification command `{effective_verify_cmd}` failed. Fix the root cause.\n"
                            f"\nCommand output:\n```\n{verify_output}\n```"
                        )
                    else:
                        ctx_text = initial_pending_fixer_context or ""
                        full_resume_fix_prompt = (
                            f"{project_block}"
                            "Fix every blocking code-review issue below.\n"
                            f"\nTask:\n{task_desc}\n\n{decisions_block}"
                            f"\n{ctx_text}\n\n"
                            "Keep changes minimal and re-verify affected behavior."
                        )
                        compact_resume_fix_prompt = (
                            "Fix every blocking code-review issue below.\n"
                            f"\n{ctx_text}\n\n"
                            "Keep changes minimal and re-verify affected behavior."
                        )
                    current_step = "fix-resume"
                    current_agent = fixer
                    _log(f"[fixer:{fixer.label()}] Resuming fixes with pending findings")
                    ctx_for_fallback = (
                        f"Verification command `{effective_verify_cmd}` failed.\n```\n{verify_output}\n```"
                        if resumed_verify_failed
                        else (initial_pending_fixer_context or "")
                    )
                    spill_target_in_full = (
                        f"```\n{verify_output}\n```"
                        if resumed_verify_failed
                        else (initial_pending_fixer_context or "")
                    )
                    with contextlib.ExitStack() as agy_ctx_stack:
                        effective_full_code_prompt, full_spill_dirs, full_kinds = _fit_agy_full_prompt(
                            fixer=fixer,
                            full_prompt=full_resume_fix_prompt,
                            project_block=project_block,
                            cwd=cwd,
                            extra_dirs=extra_dirs,
                            resolved_project_file=resolved_project_file,
                            project_text=project_text,
                            stack=agy_ctx_stack,
                            dry_run=dry_run,
                            ctx_text=spill_target_in_full,
                        )
                        resumed_code_fix_prompt, res_spill_dirs, res_kinds = _select_resumed_fixer_prompt(
                            fixer=fixer,
                            session_needs_task_context=needs_task_context,
                            project_context_changed=initial_project_context_changed,
                            effective_full_prompt=effective_full_code_prompt,
                            compact_prompt=compact_resume_fix_prompt,
                            ctx_text=ctx_for_fallback,
                            project_block=project_block,
                            resolved_project_file=resolved_project_file,
                            extra_dirs=extra_dirs,
                            project_text=project_text,
                            stack=agy_ctx_stack,
                            dry_run=dry_run,
                        )
                        all_spill_kinds = full_kinds | res_kinds
                        if "findings" in all_spill_kinds:
                            ledger.data["meta"]["fixer_spilled_findings"] = True
                        if "project" in all_spill_kinds:
                            ledger.data["meta"]["fixer_spilled_project"] = True
                        _, fixer_session = _run_fixer_step(
                            step_name="fix-resume",
                            fixer=fixer,
                            role="code",
                            full_prompt=effective_full_code_prompt,
                            resumed_prompt=resumed_code_fix_prompt,
                            cwd=cwd,
                            extra_dirs=(*extra_dirs, *full_spill_dirs, *res_spill_dirs),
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
                            non_interactive=non_interactive,
                        )
                    ledger.data["meta"]["pending_fixer_context"] = None
                    ledger.data["meta"]["pending_fixer_verify"] = None
                    ledger.data["meta"]["verify_before_pending_fixer"] = False
                    ledger.data["meta"]["fixer_project_context_stale"] = False
                    ledger.data["meta"]["fixer_spilled_findings"] = False
                    ledger.data["meta"]["fixer_spilled_project"] = False
                    if fixer_session:
                        needs_task_context = False
                        ledger.data["meta"]["fixer_needs_task_context"] = False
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
                non_interactive=non_interactive,
            )
            if not fresh_fixer and fixer.same_session_target(author) and author_session:
                fixer_session = author_session
                ledger.data["meta"]["initial_fixer_session_id"] = author_session
                ledger.data["meta"]["fixer_session_reset"] = False

        for round_num in range(1, max_rounds + 1):
            decisions_block = _format_decisions_block(user_decisions)
            run_verify_this_round = bool(verify_cmd and not dry_run and not skip_verify_once)
            skip_verify_once = False
            if run_verify_this_round:
                assert verify_cmd is not None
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
                            non_interactive=non_interactive,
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
                        non_interactive=non_interactive,
                    )
                    if fixer_session:
                        needs_task_context = False
                        ledger.data["meta"]["fixer_needs_task_context"] = False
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
                ledger.finish("approved", flush=not dry_run)
                if not dry_run:
                    effective_direct_digest, retain_for_unwritable, unrecordable, _ = (
                        ledger.mark_resumed_approved(
                            target_completion,
                            expected_run_id=resumed_ledger_run_id,
                            expected_digest=active_direct_digest,
                            expected_lineage_digest=resumed_ledger_lineage_digest,
                            verified_ancestors=active_ancestors,
                            verified_ancestor_nodes=verified_ancestor_nodes,
                        )
                    )
                    expected_identities: dict[Path, tuple[str | None, str | None]] = {
                        ledger.path: (ledger.data["run_id"], ledger.last_digest)
                    }
                    cleanup_resumed = (
                        resumed_ledger
                        if (resumed_ledger is not None and effective_direct_digest is not None)
                        else None
                    )
                    if cleanup_resumed is not None:
                        expected_identities[cleanup_resumed] = (
                            resumed_ledger_run_id,
                            effective_direct_digest,
                        )
                    _finish_approved_run(
                        ledger,
                        resumed_ledger=cleanup_resumed,
                        input_fn=input_fn,
                        non_interactive=non_interactive,
                        expected_identities=expected_identities,
                        retain_for_unwritable=retain_for_unwritable,
                        unrecordable_checkpoints=unrecordable,
                    )
                return 0

            if round_num == max_rounds:
                ledger.finish("max_rounds_exceeded", flush=not dry_run)
                _print_limit_handoff(
                    max_rounds=max_rounds,
                    ledger_path=ledger.path,
                    dry_run=dry_run,
                    verdict=verdict,
                    non_interactive=non_interactive,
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
                non_interactive=non_interactive,
            )
            if fixer_session:
                needs_task_context = False
                ledger.data["meta"]["fixer_needs_task_context"] = False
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
            non_interactive=non_interactive,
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
    retry_fixer: bool = False,
    timeout_s: int = 600,
    dry_run: bool = False,
    runner: Callable[..., RunResult] | None = None,
    input_fn: Callable[[str], str] | None = None,
    non_interactive: bool = False,
) -> int:
    """Resume a spec or code run from a saved ledger with new round limit or agent overrides."""
    resolved_ledger = ledger_path.expanduser().resolve()
    if not resolved_ledger.is_file():
        raise FileNotFoundError(f"Ledger file not found: {resolved_ledger}")
    lock_ctx = contextlib.nullcontext() if dry_run else _resume_lock(resolved_ledger)
    with lock_ctx:
        return _run_resume_impl(
            ledger_path=ledger_path,
            resolved_ledger=resolved_ledger,
            max_rounds=max_rounds,
            author_override=author_override,
            reviewer_override=reviewer_override,
            fixer_override=fixer_override,
            author_effort_override=author_effort_override,
            reviewer_effort_override=reviewer_effort_override,
            fixer_effort_override=fixer_effort_override,
            fresh_reviewer_override=fresh_reviewer_override,
            fresh_fixer_override=fresh_fixer_override,
            retry_fixer=retry_fixer,
            timeout_s=timeout_s,
            dry_run=dry_run,
            runner=runner,
            input_fn=input_fn,
            non_interactive=non_interactive,
        )


def _run_resume_impl(
    *,
    ledger_path: Path,
    resolved_ledger: Path,
    max_rounds: int | None = None,
    author_override: str | None = None,
    reviewer_override: str | None = None,
    fixer_override: str | None = None,
    author_effort_override: str | None = None,
    reviewer_effort_override: str | None = None,
    fixer_effort_override: str | None = None,
    fresh_reviewer_override: bool | None = None,
    fresh_fixer_override: bool | None = None,
    retry_fixer: bool = False,
    timeout_s: int = 600,
    dry_run: bool = False,
    runner: Callable[..., RunResult] | None = None,
    input_fn: Callable[[str], str] | None = None,
    non_interactive: bool = False,
) -> int:
    active_runner = runner or run_agent
    try:
        raw_ledger_bytes = resolved_ledger.read_bytes()
        data = json.loads(raw_ledger_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid ledger JSON in {resolved_ledger}: {exc}") from exc
    ledger_digest = hashlib.sha256(raw_ledger_bytes).hexdigest()
    if not isinstance(data, dict) or not isinstance(data.get("meta"), dict):
        raise ValueError(f"Malformed ledger structure in {resolved_ledger}")

    if data.get("status") == "approved":
        raise ValueError(f"Run ledger is already approved and cannot be resumed: {resolved_ledger}")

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
    raw_pending_fixer_turn = meta.get("pending_fixer_turn")
    pending_fixer_turn: dict[str, Any] | None = (
        dict(raw_pending_fixer_turn)
        if isinstance(raw_pending_fixer_turn, dict) and raw_pending_fixer_turn.get("status") == "needs_human"
        else None
    )
    pending_fixer_session: str | None = (
        str(meta["pending_fixer_session"])
        if pending_fixer_turn is not None
        and meta.get("pending_fixer_session")
        and fixer.same_session_target(meta["fixer"])
        else None
    )
    pending_fixer_context: str | None = (
        str(meta["pending_fixer_context"]) if meta.get("pending_fixer_context") else None
    )
    raw_pending_verify = meta.get("pending_fixer_verify")
    pending_fixer_verify: dict[str, str] | None = (
        {"cmd": str(raw_pending_verify["cmd"]), "output": str(raw_pending_verify.get("output", ""))}
        if isinstance(raw_pending_verify, dict) and isinstance(raw_pending_verify.get("cmd"), str)
        else None
    )
    fixer_session_has_context = (
        not bool(meta["fixer_needs_task_context"])
        if "fixer_needs_task_context" in meta and fixer.same_session_target(meta["fixer"])
        else False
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
                    fixer_session_has_context = False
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
                pending_fixer_verify = None
        elif step_name.startswith("verify-") and step.get("passed") is False:
            verify_step_cmd = str(step.get("cmd", ""))
            verify_step_out = str(step.get("output", ""))
            pending_fixer_context = (
                f"Verification command `{verify_step_cmd}` failed:\n"
                f"```\n{verify_step_out}\n```"
            )
            pending_fixer_verify = {"cmd": verify_step_cmd, "output": verify_step_out}
        elif step_name.startswith("verify-") and step.get("passed") is True:
            had_pending_verify = pending_fixer_verify is not None
            pending_fixer_verify = None
            if step_name == "verify-resume" and had_pending_verify:
                pending_fixer_turn = None
                pending_fixer_session = None
                pending_fixer_context = None

        turn_obj = step.get("turn") if isinstance(step.get("turn"), dict) else None
        if step_name.startswith("author") and fixer.same_session_target(step_agent) and turn_obj:
            if turn_obj.get("status") == "done":
                fixer_session_has_context = True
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
                pending_fixer_verify = None
                if fixer.same_session_target(step_agent):
                    fixer_session_has_context = True

    last_step = next((s for s in reversed(steps) if isinstance(s, dict)), None)
    last_step_name = str(last_step.get("step", "")) if last_step else ""
    fixer_stopped_on_usage_limit = (
        author_completed
        and last_step is not None
        and last_step_name.startswith("fix")
        and (
            bool(last_step.get("usage_limit"))
            or (data.get("status") == "usage_limit_exceeded" and bool(last_step.get("error")))
            or _is_legacy_usage_limit_step_error(last_step.get("error"))
        )
    )
    stopped_retryable_statuses = ("failed", "usage_limit_exceeded", "max_rounds_exceeded", "verify_failed")
    if retry_fixer:
        ledger_status = data.get("status")
        if ledger_status not in stopped_retryable_statuses:
            raise ValueError(
                f"--retry-fixer requires a stopped ledger (status in "
                f"{', '.join(stopped_retryable_statuses)}), got {ledger_status!r}."
            )
        if (
            not author_completed
            or pending_fixer_turn is not None
            or not pending_fixer_context
        ):
            raise ValueError(
                "--retry-fixer requires a stopped ledger with pending review or verification findings "
                "and no pending needs_human fixer turn."
            )
    should_resume_verify_before_fixer = fixer_stopped_on_usage_limit or (
        retry_fixer and pending_fixer_verify is not None
    )
    should_retry_fixer = (
        (fixer_stopped_on_usage_limit or retry_fixer)
        and pending_fixer_turn is None
        and bool(pending_fixer_context)
    )

    raw_decisions = meta.get("approved_decisions", [])
    approved_decisions = [str(d) for d in raw_decisions if isinstance(d, str) and d.strip()] if isinstance(raw_decisions, list) else []

    runs_dir_resolved = (cwd / ".review-loop" / "runs").resolve()
    is_local_checkpoint = (
        resolved_ledger.parent == runs_dir_resolved
        and resolved_ledger.suffix == ".json"
    )
    completion_ledger = resolved_ledger if is_local_checkpoint else None
    resumed_ledger = (
        resolved_ledger
        if (is_local_checkpoint and not ledger_path.expanduser().is_symlink())
        else None
    )
    raw_run_id = data.get("run_id")
    current_run_id = raw_run_id if isinstance(raw_run_id, str) and raw_run_id.strip() else None
    ledger_lineage_digest = _checkpoint_lineage_digest(data)
    raw_resumed_by = data.get("resumed_by")
    current_resumed_by = (
        [str(x) for x in raw_resumed_by if isinstance(x, str) and x.strip()]
        if isinstance(raw_resumed_by, list)
        else []
    )
    if completion_ledger is not None:
        try:
            lineage_store = _load_lineage_store(runs_dir_resolved, strict=True)
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"Cannot verify completion status because lineage store "
                f"{runs_dir_resolved / LINEAGE_STORE_NAME} could not be read: {exc}"
            ) from exc
        completed_by = _find_approved_descendant(
            runs_dir_resolved,
            completion_ledger,
            current_run_id,
            ledger_lineage_digest,
            resumed_by=current_resumed_by,
            task=task,
            meta=meta,
            lineage_store=lineage_store,
        )
        if completed_by:
            raise ValueError(
                f"Run ledger was already completed by approved run {completed_by} and cannot be resumed: "
                f"{resolved_ledger}"
            )
        raw_ancestors, raw_ancestor_nodes = _resolve_verified_ancestors(
            runs_dir_resolved, completion_ledger, data, lineage_store=lineage_store
        )
        verified_ancestors = tuple(raw_ancestors)
        verified_ancestor_nodes = tuple(raw_ancestor_nodes)
    else:
        verified_ancestors = ()
        verified_ancestor_nodes = ()

    project_file = Path(meta["project_file"]) if meta.get("project_file") else None
    project_text = meta.get("project_text")
    project_context_changed = False
    if should_retry_fixer or pending_fixer_turn is not None:
        current_project_block, _ = _load_project_context(cwd, tuple(extra_dirs), project_text, project_file)
        saved_project_context = meta.get("project_context")
        project_context_changed = bool(meta.get("fixer_project_context_stale")) or (
            isinstance(saved_project_context, str)
            and saved_project_context != current_project_block.strip()
        )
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
    resumed_fixer_needs_task_context: bool | None = (
        (True if (not resumed_fixer_session or fresh_fixer) else not fixer_session_has_context)
        if should_retry_fixer
        else None
    )

    resumed_fixer_spilled_findings = bool(
        pending_fixer_turn is not None and meta.get("fixer_spilled_findings")
    )
    resumed_fixer_spilled_project = bool(
        pending_fixer_turn is not None and meta.get("fixer_spilled_project")
    )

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
            non_interactive=non_interactive,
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
            initial_pending_fixer_context=(
                pending_fixer_context if (pending_fixer_turn or should_retry_fixer) else None
            ),
            initial_resume_fixer=should_retry_fixer,
            initial_fixer_needs_task_context=resumed_fixer_needs_task_context,
            initial_project_context_changed=project_context_changed,
            initial_fixer_spilled_findings=resumed_fixer_spilled_findings,
            initial_fixer_spilled_project=resumed_fixer_spilled_project,
            initial_decisions=approved_decisions,
            initial_has_private_replies=has_private_replies,
            resumed_ledger=resumed_ledger,
            completion_ledger=completion_ledger,
            resumed_ledger_run_id=current_run_id,
            resumed_ledger_digest=ledger_digest,
            resumed_ledger_lineage_digest=ledger_lineage_digest,
            verified_ancestors=verified_ancestors,
            verified_ancestor_nodes=verified_ancestor_nodes,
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
        non_interactive=non_interactive,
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
        initial_pending_fixer_context=(
            pending_fixer_context if (pending_fixer_turn or should_retry_fixer) else None
        ),
        initial_pending_fixer_verify=(
            pending_fixer_verify if (pending_fixer_turn or should_resume_verify_before_fixer) else None
        ),
        initial_verify_before_pending_fixer=bool(
            pending_fixer_turn
            and pending_fixer_verify is not None
            and (should_resume_verify_before_fixer or meta.get("verify_before_pending_fixer"))
        ),
        initial_resume_fixer=should_retry_fixer,
        initial_fixer_needs_task_context=resumed_fixer_needs_task_context,
        initial_project_context_changed=project_context_changed,
        initial_fixer_spilled_findings=resumed_fixer_spilled_findings,
        initial_fixer_spilled_project=resumed_fixer_spilled_project,
        initial_repo_baselines=baselines,
        initial_decisions=approved_decisions,
        initial_has_private_replies=has_private_replies,
        resumed_ledger=resumed_ledger,
        completion_ledger=completion_ledger,
        resumed_ledger_run_id=current_run_id,
        resumed_ledger_digest=ledger_digest,
        resumed_ledger_lineage_digest=ledger_lineage_digest,
        verified_ancestors=verified_ancestors,
        verified_ancestor_nodes=verified_ancestor_nodes,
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
        help="Path to project context file (default: <dir>/.review-loop/project.md if present)",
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
        p.add_argument(
            "--non-interactive",
            action="store_true",
            help="Disable interactive stdin prompts (stop cleanly on needs_human and keep approved run files without prompting)",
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
        prog="review-loop",
        description="Multi-agent spec/code/review loop CLI (claude, codex, agy).",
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
    p_res.add_argument("ledger", type=Path, help="Path to .review-loop/runs/<run>.json")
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
    p_res.add_argument(
        "--retry-fixer",
        action="store_true",
        help="Skip the initial review on resume and send saved review or verification findings directly to the fixer",
    )
    p_res.add_argument("--timeout", type=int, default=600, help="Per-step timeout in seconds")
    p_res.add_argument("--dry-run", action="store_true", help="Print plan without executing agent CLIs")
    p_res.add_argument(
        "--non-interactive",
        action="store_true",
        help="Disable interactive stdin prompts (stop cleanly on needs_human and keep approved run files without prompting)",
    )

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
                retry_fixer=args.retry_fixer,
                timeout_s=args.timeout,
                dry_run=args.dry_run,
                non_interactive=args.non_interactive,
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
                non_interactive=args.non_interactive,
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
                non_interactive=args.non_interactive,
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
