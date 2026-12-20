"""Thin subprocess adapters for claude, codex, and agy (Antigravity) CLIs."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time
from typing import Any, Literal

Role = Literal["spec", "code", "review"]
# Well below Linux MAX_ARG_STRLEN (128 KiB) and macOS ARG_MAX.
MAX_AGY_PROMPT_BYTES = 100_000

_USAGE_LIMIT_PATTERNS = (
    re.compile(r"(?i)\b(?:usage|rate|quota|spending|credit|token|request)\s+limit\b"),
    re.compile(r"(?i)\b(?:quota\s+exceeded|exceeded\s+(?:your\s+)?(?:current\s+)?quota|insufficient[_\s]quota)\b"),
    re.compile(r"(?i)\b(?:too\s+many\s+requests|resource[_\s]exhausted|out\s+of\s+(?:credits|quota)|credit\s+balance|budget\s+exceeded)\b"),
    re.compile(
        r"(?i)\b(?:"
        r"hit\s+your\s+limit"
        r"|(?:hit|reached)\s+your\s+(?:\d+[-\s]?(?:hour|hr|day|week|month)|hourly|daily|weekly|monthly|plan|message)\s+limit(?!\s+(?:of|waiting)\b)"
        r"|limit\s+reached"
        r"|usage\s+cap"
        r")\b"
    ),
    re.compile(r"(?i)\b(?:http|status|error|code)\s*[:=]?\s*429\b|\b429\s+too\s+many\s+requests\b"),
)

_SESSION_NOT_FOUND_PATTERNS = (
    re.compile(r"(?i)\bno\s+rollout\s+found\b"),
    re.compile(r"(?i)\bno\s+(?:recorded\s+)?(?:session|conversation|thread)\s+found\b"),
    re.compile(
        r"(?i)\b(?:session|conversation|thread)(?:\s+id)?\s+"
        r"(?:['\"`]?[A-Za-z0-9._:-]+['\"`]?\s+)?(?:not\s+found|does\s+not\s+exist|missing|expired)\b"
    ),
    re.compile(r"(?i)\b(?:unknown|invalid|missing)\s+(?:session|conversation|thread)(?:\s+id)?\b"),
)


class UsageLimitError(RuntimeError):
    """Raised when an agent CLI stops due to quota, rate, credit, or usage limits."""

    def __init__(self, agent: str, role: str, detail: str):
        self.agent = agent
        self.role = role
        self.detail = detail
        super().__init__(f"{agent} hit its usage/quota limit during {role} step: {detail}")


class SessionNotFoundError(RuntimeError):
    """Raised when an agent CLI cannot restore a requested session ID."""

    def __init__(self, agent: str, role: str, session_id: str, detail: str):
        self.agent = agent
        self.role = role
        self.session_id = session_id
        self.detail = detail
        super().__init__(
            f"{agent} could not restore session {session_id!r} during {role} step: {detail}"
        )


def is_usage_limit_error(text: str) -> bool:
    return any(p.search(text) for p in _USAGE_LIMIT_PATTERNS)


def is_session_not_found_error(text: str) -> bool:
    return any(p.search(text) for p in _SESSION_NOT_FOUND_PATTERNS)


def _short_error_detail(raw: str, max_chars: int = 240) -> str:
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    for line in lines:
        if is_usage_limit_error(line):
            return line[:max_chars]
    return (" ".join(lines))[:max_chars] if lines else "usage or quota limit reached"

AGENT_ALIASES = {
    "claude": "claude",
    "codex": "codex",
    "agy": "agy",
    "antigravity": "agy",
}

VALID_EFFORTS: dict[str, tuple[str, ...]] = {
    "claude": ("low", "medium", "high", "xhigh", "max"),
    "codex": ("none", "minimal", "low", "medium", "high", "xhigh"),
    "agy": ("none", "low", "medium", "high", "xhigh", "max"),
}


@dataclass(frozen=True)
class AgentChoice:
    name: str  # canonical: claude | codex | agy
    model: str | None = None
    effort: str | None = None

    @classmethod
    def parse(cls, raw: str, *, effort: str | None = None) -> "AgentChoice":
        name_part, sep, model_part = raw.strip().partition(":")
        canonical = AGENT_ALIASES.get(name_part.lower())
        if not canonical:
            supported = ", ".join(sorted(AGENT_ALIASES))
            raise ValueError(f"Unknown agent {raw!r}. Supported: {supported}")
        norm_effort: str | None = None
        if effort is not None:
            norm_effort = effort.strip().lower()
            allowed = VALID_EFFORTS[canonical]
            if norm_effort not in allowed:
                raise ValueError(
                    f"Invalid effort {norm_effort!r} for {canonical}. Supported: {', '.join(allowed)}"
                )
        model = model_part.strip() if sep and model_part.strip() else None
        return cls(name=canonical, model=model, effort=norm_effort)

    def label(self) -> str:
        return f"{self.name}:{self.model}" if self.model else self.name

    def session_identity(self) -> tuple[str, str | None]:
        return (self.name, self.model)

    def same_session_target(self, other: "AgentChoice | str | None") -> bool:
        if isinstance(other, str):
            try:
                other = AgentChoice.parse(other)
            except ValueError:
                return False
        if not isinstance(other, AgentChoice):
            return False
        return self.session_identity() == other.session_identity()


@dataclass
class RunResult:
    agent: str
    cmd: list[str]
    exit_code: int
    duration_s: float
    text: str
    structured: dict[str, Any] | None = None
    session_id: str | None = None
    stderr: str = ""


def _has_git_marker(path: Path) -> bool:
    cur = path.resolve()
    return any(
        (parent / ".git").exists() or (parent / ".git").is_symlink()
        for parent in (cur, *cur.parents)
    )


def git_toplevel(cwd: Path) -> Path | None:
    """Return resolved Git root, None if genuinely outside Git, or raise on Git errors."""
    env = {**os.environ, "LC_ALL": "C"}
    proc = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        # Strip only trailing line endings so paths ending in spaces stay intact.
        return Path(proc.stdout.rstrip("\r\n")).resolve()
    if "not a git repository" in proc.stderr.lower() and not _has_git_marker(cwd):
        return None
    err = (proc.stderr or proc.stdout).strip()
    raise RuntimeError(f"git rev-parse --show-toplevel failed in {cwd}: {err}")


def _build_command(
    agent: AgentChoice,
    role: Role,
    prompt: str,
    schema_path: Path | None,
    resume_id: str | None,
    timeout_s: int,
    codex_out_path: Path | None,
    extra_dirs: tuple[Path, ...] = (),
    skip_git_check: bool = False,
) -> tuple[list[str], str | None]:
    """Return (argv, stdin_text). stdin_text=None means close stdin (DEVNULL)."""
    if agent.name == "claude":
        perm = {"review": "plan", "spec": "acceptEdits", "code": "auto"}[role]
        cmd = ["claude", "-p", "--output-format", "json", "--permission-mode", perm]
        for d in extra_dirs:
            cmd += ["--add-dir", str(d)]
        if agent.model:
            cmd += ["--model", agent.model]
        if agent.effort:
            cmd += ["--effort", agent.effort]
        if resume_id:
            cmd += ["--resume", resume_id]
        if schema_path:
            compact = json.dumps(json.loads(schema_path.read_text(encoding="utf-8")), separators=(",", ":"))
            cmd += ["--json-schema", compact]
        return cmd, prompt

    if agent.name == "agy":
        # shortcut: passes prompt via -p argv with a 100KB guard; switch to --input-format stream-json once wire schema is verified.
        prompt_bytes = len(prompt.encode("utf-8"))
        if prompt_bytes > MAX_AGY_PROMPT_BYTES:
            raise ValueError(
                f"Antigravity prompt is too large for a CLI argument ({prompt_bytes} bytes > "
                f"{MAX_AGY_PROMPT_BYTES} byte limit). Shorten --project-file or reference files by path."
            )
        mode = {"review": "plan", "spec": "accept-edits", "code": "auto"}[role]
        cmd = [
            "agy",
            "-p",
            prompt,
            "--output-format",
            "json",
            "--mode",
            mode,
            "--print-timeout",
            f"{timeout_s}s",
        ]
        for d in extra_dirs:
            cmd += ["--add-dir", str(d)]
        if agent.model:
            cmd += ["--model", agent.model]
        if agent.effort:
            cmd += ["--effort", agent.effort]
        if resume_id:
            cmd += ["--resume", resume_id]
        if schema_path:
            cmd += ["--json-schema", str(schema_path)]
        return cmd, None

    if agent.name == "codex":
        if resume_id:
            # codex exec resume does not accept -s or --add-dir; enforce read-only via -c on review
            cmd = ["codex", "exec", "resume", resume_id, "--json"]
            if role == "review":
                cmd += ["-c", 'sandbox_mode="read-only"']
        else:
            sandbox = "read-only" if role == "review" else "workspace-write"
            cmd = ["codex", "exec", "-s", sandbox, "--json"]
            # codex --add-dir grants write access; omit during read-only review
            if role != "review":
                for d in extra_dirs:
                    cmd += ["--add-dir", str(d)]
        if skip_git_check:
            cmd.append("--skip-git-repo-check")
        if agent.model:
            cmd += ["-m", agent.model]
        if agent.effort:
            cmd += ["-c", f"model_reasoning_effort={agent.effort}"]
        if schema_path:
            cmd += ["--output-schema", str(schema_path)]
        if codex_out_path:
            cmd += ["-o", str(codex_out_path)]
        cmd.append("-")  # read prompt from stdin to avoid ARG_MAX limits
        return cmd, prompt

    raise ValueError(f"Unsupported agent: {agent.name}")


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if not text:
        return None
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _parse_output(
    agent_name: str,
    stdout: str,
    codex_last_message: str | None,
    expect_structured: bool,
) -> tuple[str, dict[str, Any] | None, str | None]:
    """Extract (text, structured_dict, session_id) from CLI stdout."""
    if agent_name == "codex":
        session_id = None
        last_text = codex_last_message.strip() if codex_last_message else ""
        for line in stdout.splitlines():
            event = _extract_json_object(line)
            if not event:
                continue
            session_id = session_id or event.get("thread_id") or event.get("session_id")
            item = event.get("item")
            if not last_text and isinstance(item, dict) and isinstance(item.get("text"), str):
                last_text = item["text"]
        structured = _extract_json_object(last_text) if expect_structured else None
        return last_text or stdout.strip(), structured, session_id

    # claude and agy emit a single JSON envelope under --output-format json
    envelope = _extract_json_object(stdout)
    if envelope is None:
        return stdout.strip(), None, None

    session_id = (
        envelope.get("session_id")
        or envelope.get("conversation_id")
        or envelope.get("thread_id")
    )
    text_val = envelope.get("result") or envelope.get("response") or envelope.get("text") or ""
    text = text_val if isinstance(text_val, str) else json.dumps(text_val)

    structured = None
    if expect_structured:
        cand = envelope.get("structured_output")
        if isinstance(cand, dict):
            structured = cand
        elif isinstance(cand, str):
            structured = _extract_json_object(cand)
        if structured is None:
            structured = _extract_json_object(text)

    return text.strip(), structured, session_id


def parse_verdict(result: RunResult) -> dict[str, Any]:
    """Validate and normalize reviewer structured output; fail loudly on malformed JSON."""
    data = result.structured or _extract_json_object(result.text)
    if not isinstance(data, dict):
        raise RuntimeError(
            f"Reviewer ({result.agent}) did not return valid JSON verdict. "
            f"Raw output: {result.text[:400]!r}"
        )
    if not isinstance(data.get("approved"), bool) or not isinstance(data.get("blocking"), list):
        raise RuntimeError(f"Reviewer ({result.agent}) verdict missing required fields: {data!r}")

    blocking = []
    for item in data["blocking"]:
        if isinstance(item, dict):
            blocking.append(
                {
                    "location": str(item.get("location", "")),
                    "issue": str(item.get("issue", "")),
                    "suggested_fix": str(item.get("suggested_fix", "")),
                }
            )
        else:
            blocking.append({"location": "", "issue": str(item), "suggested_fix": ""})

    raw_non_blocking = data.get("non_blocking", [])
    if not isinstance(raw_non_blocking, list):
        raise RuntimeError(
            f"Reviewer ({result.agent}) verdict field 'non_blocking' must be a list: {data!r}"
        )
    non_blocking = [str(x) for x in raw_non_blocking]
    summary = str(data.get("summary", ""))
    # Guard against contradictory output: non-empty blocking list always blocks approval.
    approved = bool(data["approved"]) and len(blocking) == 0
    return {
        "approved": approved,
        "summary": summary,
        "blocking": blocking,
        "non_blocking": non_blocking,
    }


def redact_command(cmd: list[str]) -> list[str]:
    """Return a copy of argv with inline prompt text redacted before logging/persisting."""
    if not cmd or cmd[0] != "agy":
        return list(cmd)
    out = list(cmd)
    for idx, arg in enumerate(out):
        if arg in ("-p", "--print", "--prompt") and idx + 1 < len(out):
            out[idx + 1] = "<prompt>"
        elif arg.startswith(("-p=", "--print=", "--prompt=")):
            flag = arg.split("=", 1)[0]
            out[idx] = f"{flag}=<prompt>"
    return out


def parse_turn(result: RunResult) -> dict[str, Any]:
    """Validate and normalize author/fixer turn output; fail loudly on malformed JSON."""
    data = result.structured or _extract_json_object(result.text)
    if not isinstance(data, dict):
        raise RuntimeError(
            f"Agent ({result.agent}) did not return valid JSON turn status. "
            f"Raw output: {result.text[:400]!r}"
        )
    status = data.get("status")
    if status not in ("done", "needs_human"):
        raise RuntimeError(
            f"Agent ({result.agent}) turn status must be 'done' or 'needs_human': {data!r}"
        )
    raw_questions = data.get("questions", [])
    if not isinstance(raw_questions, list):
        raise RuntimeError(
            f"Agent ({result.agent}) turn field 'questions' must be a list: {data!r}"
        )
    questions: list[str] = []
    for item in raw_questions:
        if not isinstance(item, str):
            raise RuntimeError(
                f"Agent ({result.agent}) turn field 'questions' entries must be strings: {data!r}"
            )
        cleaned = item.strip()
        if cleaned:
            questions.append(cleaned)

    raw_summary = data.get("summary", "")
    if not isinstance(raw_summary, str):
        raise RuntimeError(
            f"Agent ({result.agent}) turn field 'summary' must be a string: {data!r}"
        )
    summary = raw_summary.strip()

    # Guard against contradictory output: any non-empty question requires human input.
    if questions:
        status = "needs_human"
    if status == "needs_human" and not questions and not summary:
        raise RuntimeError(
            f"Agent ({result.agent}) requested human input without actionable summary or questions: {data!r}"
        )
    return {"status": status, "summary": summary, "questions": questions}


_PROC_DIR = Path("/proc")


def _parse_proc_stat(stat_path: Path) -> tuple[str, int] | None:
    """Return (state, pgrp) from a Linux /proc/<pid>[/task/<tid>]/stat file."""
    try:
        stat = stat_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    rparen = stat.rfind(")")
    if rparen == -1:
        return None
    fields = stat[rparen + 1 :].split()
    if len(fields) < 3:
        return None
    try:
        return fields[0], int(fields[2])
    except ValueError:
        return None


def _process_has_live_thread(pid_dir: Path) -> bool:
    """Return True if any thread under /proc/<pid>/task is non-zombie (or task dir is unreadable)."""
    task_dir = pid_dir / "task"
    try:
        task_entries = list(os.scandir(task_dir))
    except FileNotFoundError:
        return False
    except OSError:
        return True

    for task_entry in task_entries:
        if not task_entry.name.isdigit():
            continue
        parsed = _parse_proc_stat(task_dir / task_entry.name / "stat")
        if parsed is None:
            continue
        state, _ = parsed
        if state not in ("Z", "X", "x"):
            return True
    return False


def _process_group_alive(pgid: int) -> bool:
    """Return True if any non-zombie process or thread still belongs to process group pgid."""
    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError):
        return False

    proc_dir = _PROC_DIR
    if not proc_dir.is_dir():
        return True

    try:
        entries = list(os.scandir(proc_dir))
    except OSError:
        return True

    readable_stat = False
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid_dir = proc_dir / entry.name
        parsed = _parse_proc_stat(pid_dir / "stat")
        if parsed is None:
            continue
        readable_stat = True
        state, pgrp = parsed
        if pgrp != pgid:
            continue
        if state not in ("Z", "X", "x") or _process_has_live_thread(pid_dir):
            return True

    # Fall back conservatively to the killpg(pgid, 0) result if /proc/<pid>/stat was unreadable.
    return not readable_stat


def terminate_process_group(proc: subprocess.Popen[str], grace_s: float = 0.5) -> None:
    """Terminate an entire process group, escalating to SIGKILL if any child survives SIGTERM."""
    pgid = proc.pid
    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return

    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        proc.poll()
        if not _process_group_alive(pgid):
            return
        time.sleep(0.05)

    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        return

    kill_deadline = time.monotonic() + 2.0
    while time.monotonic() < kill_deadline:
        proc.poll()
        if not _process_group_alive(pgid):
            return
        time.sleep(0.02)


def drain_terminated_process(
    proc: subprocess.Popen[str], drain_timeout_s: float = 1.0
) -> tuple[bool, str, str]:
    """Drain pipes with a hard deadline; returns (cleanly_drained, stdout, stderr)."""
    try:
        stdout, stderr = proc.communicate(timeout=drain_timeout_s)
        return True, stdout or "", stderr or ""
    except subprocess.TimeoutExpired as exc:
        # Close parent pipe ends so nothing blocks further; a detached child still holds stdio open.
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        proc.poll()
        out = exc.output if isinstance(exc.output, str) else ""
        err = exc.stderr if isinstance(exc.stderr, str) else ""
        return False, out, err


def _write_private_file(path: Path, content: str) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(content)


def run_agent(
    agent: AgentChoice,
    role: Role,
    prompt: str,
    cwd: Path,
    *,
    extra_dirs: tuple[Path, ...] = (),
    schema_path: Path | None = None,
    resume_id: str | None = None,
    private_input: str | None = None,
    timeout_s: int = 600,
    dry_run: bool = False,
) -> RunResult:
    """Invoke a local agent CLI non-interactively and return normalized output."""
    if not dry_run and shutil.which(agent.name) is None:
        raise RuntimeError(f"CLI binary {agent.name!r} not found on PATH")

    skip_git_check = agent.name == "codex" and git_toplevel(cwd) is None

    # shortcut: uses --output-format json (waits for completion) instead of live stream-json UI;
    # upgrade to stream-json line parsing if you want real-time tool-call progress in the terminal.
    with tempfile.TemporaryDirectory(prefix="review-loop-") as tmpdir:
        tmp_path = Path(tmpdir)
        codex_out = tmp_path / "codex_last_message.txt" if agent.name == "codex" else None
        effective_prompt = prompt
        effective_extra_dirs = extra_dirs
        if private_input is not None:
            if agent.name == "agy":
                # Keep private user replies out of agy's argv by passing a 0600 ephemeral file.
                reply_file = tmp_path / "user_reply.txt"
                if not dry_run:
                    _write_private_file(reply_file, private_input)
                effective_extra_dirs = (*extra_dirs, tmp_path)
                effective_prompt = (
                    f"{prompt}\n\nRead the user's private reply from `{reply_file}` and apply it "
                    "without echoing private values in your summary or output."
                )
            else:
                # claude and codex read prompts from stdin (never argv).
                effective_prompt = (
                    f"{prompt}\n\nUser's private reply:\n{private_input}\n\n"
                    "Apply this reply without echoing private values in your summary or output."
                )

        cmd, stdin_text = _build_command(
            agent=agent,
            role=role,
            prompt=effective_prompt,
            schema_path=schema_path,
            resume_id=resume_id,
            timeout_s=timeout_s,
            codex_out_path=codex_out,
            extra_dirs=effective_extra_dirs,
            skip_git_check=skip_git_check,
        )
        if dry_run:
            structured_dry: dict[str, Any] | None = None
            if schema_path:
                if role == "review":
                    structured_dry = {
                        "approved": True,
                        "summary": "dry-run",
                        "blocking": [],
                        "non_blocking": [],
                    }
                else:
                    structured_dry = {"status": "done", "summary": "dry-run", "questions": []}
            return RunResult(
                agent=agent.label(),
                cmd=redact_command(cmd),
                exit_code=0,
                duration_s=0.0,
                text="[dry-run]",
                structured=structured_dry,
                session_id="dry-run-session",
            )

        started = time.monotonic()
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
        except OSError as exc:
            raise RuntimeError(f"Failed to launch {agent.label()} during {role} step: {exc}") from exc

        try:
            stdout, stderr = proc.communicate(input=stdin_text, timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            terminate_process_group(proc)
            drained, _, _ = drain_terminated_process(proc)
            if not drained:
                raise RuntimeError(
                    f"{agent.label()} timed out after {timeout_s}s during {role} step and "
                    "detached child processes still hold stdio open; stopping run"
                ) from exc
            raise RuntimeError(
                f"{agent.label()} timed out after {timeout_s}s during {role} step"
            ) from exc
        except BaseException:
            terminate_process_group(proc)
            drain_terminated_process(proc)
            raise
        duration = round(time.monotonic() - started, 2)

        codex_msg = codex_out.read_text(encoding="utf-8") if codex_out and codex_out.exists() else None
        text, structured, session_id = _parse_output(
            agent.name, stdout, codex_msg, expect_structured=schema_path is not None
        )
        envelope = _extract_json_object(stdout) if agent.name != "codex" else None
        envelope_is_error = bool(isinstance(envelope, dict) and envelope.get("is_error") is True)
        if proc.returncode != 0 or envelope_is_error:
            combined_err = "\n".join(p for p in (stderr.strip(), text.strip(), stdout.strip()) if p)
            if is_usage_limit_error(combined_err):
                raise UsageLimitError(agent.label(), role, _short_error_detail(combined_err))
            err_tail = (stderr or text or stdout or "").strip()[-600:]
            if resume_id and is_session_not_found_error(combined_err):
                raise SessionNotFoundError(agent.label(), role, resume_id, err_tail or combined_err[-600:])
            raise RuntimeError(
                f"{agent.label()} exited {proc.returncode} during {role} step: {err_tail}"
            )
        return RunResult(
            agent=agent.label(),
            cmd=redact_command(cmd),
            exit_code=proc.returncode,
            duration_s=duration,
            text=text,
            structured=structured,
            session_id=session_id,
            stderr=stderr,
        )
