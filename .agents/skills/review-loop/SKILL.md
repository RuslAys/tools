---
name: review-loop
description: >-
  Start, monitor, and manage the multi-agent spec/code/review loop CLI
  (`review_loop.py`) across `claude`, `codex`, and `agy` (`antigravity`). Use
  when the user asks to run a spec, coding, or review workflow with
  review-loop, resume a stopped run, switch agents after a usage limit, or
  inspect run ledgers.
---

# Multi-Agent Review Loop Manager

Operate [review_loop.py](../../../review-loop/review_loop.py) (`review-loop/review_loop.py` from the repository root) to run and manage multi-agent **spec**, **code**, and **review** loops across `claude`, `codex`, and `agy` (`antigravity`).

## 1. Confirm Inputs Before Starting

Gather only what is missing (use defaults when the user does not specify):
- **Mode**: `spec` (requires `--out`), `code` (requires prompt and/or `--spec`, optional `--verify`), `review` (one-shot), or `resume` (requires ledger path).
- **Directories & context**: target `--dir` (default `.`), any `--add-dir` paths, and `--project "<summary>"` or `--project-file <path>` (`<dir>/.review-loop/project.md` auto-loads if present).
- **Agents per role**: `--author` (default `claude`), `--reviewer` (default `codex`), `--fixer` (defaults to `--author`), plus optional `--author-effort`, `--reviewer-effort`, `--fixer-effort`. Supports `claude`, `codex`, `agy` (`antigravity`), and optional `:model` (e.g. `--author claude:opus --author-effort high --reviewer codex:gpt-6.2-sol --reviewer-effort high`). For `claude`, use CLI aliases (`fable`, `opus`, `sonnet`) or a full model name (not short versioned names like `opus-5-6`); for `agy`, run `agy models` for exact IDs (e.g. `gemini-4-neon-high`). Prefer distinct agents for author and reviewer.
- **Limits & sessions**: `--max-rounds` (default `6`), `--timeout` (default `600`), optional `--author-session <id>` (resume an existing session for the `spec`/`code` author without skipping it), `--session <id>` (skip author and send fixes to an existing session), and optional `--fresh-reviewer` / `--fresh-fixer` (by default both the reviewer and fixer reuse one session across rounds; pass `--fresh-reviewer` or `--fresh-fixer` for a new session each round).

When paths or flags are uncertain, validate first with `--dry-run` (no tokens spent, no files written).

## 2. Start Commands

```bash
REVIEW_LOOP=review-loop/review_loop.py

# Spec + review/fix loop
python3 "$REVIEW_LOOP" spec "<task>" --out specs/<name>.md \
  --dir <repo> --author claude --reviewer codex --max-rounds 6 --non-interactive

# Code + optional verify gate + review/fix loop (optionally reusing a prior spec/author session)
python3 "$REVIEW_LOOP" code "<task>" --spec specs/<name>.md \
  --dir <repo> --verify "<test cmd>" \
  --author claude [--author-session <session-id>] --reviewer codex --max-rounds 6 --non-interactive

# Start review/fix loop directly on an already-started session (skips author; sends fixes back to --session)
python3 "$REVIEW_LOOP" code "<task>" --dir <repo> \
  --session <session-id> [--base <git-ref>] \
  --fixer claude --reviewer codex --max-rounds 6 --non-interactive

# One-shot read-only review
python3 "$REVIEW_LOOP" review --dir <repo> --reviewer codex

# Resume stopped run with new limit or swapped agent (omit --non-interactive in an interactive terminal to answer a needs_human prompt)
python3 "$REVIEW_LOOP" resume <ledger.json> [--max-rounds N] [--author A] [--author-effort E] [--reviewer R] [--reviewer-effort E] [--fixer F] [--fixer-effort E] [--fresh-reviewer | --no-fresh-reviewer] [--fresh-fixer | --no-fresh-fixer] [--retry-fixer] --non-interactive
```

## 3. Manage Outcomes and Recovery

Run the command and inspect both the exit code and the saved ledger in `<dir>/.review-loop/runs/<ts>-<id>-<task>.json`.

| Exit | Ledger `status` | What to do |
| :--- | :--- | :--- |
| `0` | `approved` | Report completion (target file/diff summary, rounds taken, and the saved run file path(s)). Do **not** delete the run file(s) automatically—ask the user if they want to delete them, and only remove the finished run file(s) (and `.review-loop/runs/` / `.review-loop/` if empty) after the user agrees. |
| `1` | `max_rounds_exceeded` or `verify_failed` | Summarize the remaining blocking issues (or failing verify tail) from `[human-decision]` and present the printed `resume <ledger> --max-rounds <N>` command. Ask the user whether to rerun, raise `--max-rounds`, or swap `--fixer`/`--reviewer`. |
| `2` | `usage_limit_exceeded` | Report the exhausted agent and `[usage-limit]` detail. Present the printed `resume <ledger> --author/--reviewer/--fixer <alt>` (or `review --reviewer <alt>`) command and ask the user before switching agents. Resuming continues from the exhausted actor (author, fixer with its pending findings, or reviewer; in `code` runs with `--verify`, the verification gate runs before retrying a verification-triggered fixer or reviewer, skipping the fixer if verification now passes and routing failures to the fixer first). |
| `2` | `needs_human` | With `--non-interactive` (or in non-TTY shells), `review-loop` stops cleanly instead of hanging. Read the agent's questions from the output/ledger and present them to the user (remind them not to paste secrets—run login/auth commands separately). Because answering in chat does not pass a reply into the CLI (and resuming with `--non-interactive` exits `2` again), tell the user to run `resume <ledger>` in an interactive terminal without `--non-interactive` to enter their reply. |
| `2` | `failed` | Read `steps[-1]["error"]` in the ledger (e.g., verify timeout, malformed JSON, corrupt Git repo, invalid `--base`, oversized `agy` prompt, locked session). Report the root cause and fix preconditions before retrying. If the failure happened at the fixer step after a review or verification finding was saved (for example, a locked session), use `resume <ledger> --retry-fixer --non-interactive` to skip re-running review and send the saved findings straight to the fixer with the saved sessions (in `code` runs with `--verify`, verification still runs first). |

## 4. Guardrails

- **Pass `--non-interactive` in agent/background shells**: tool runners often allocate a PTY (`isatty() == True`), which would otherwise block waiting for stdin on approval cleanup (`Delete finished run file(s)? [y/N]:`) or `needs_human` prompts and prevent background completion notifications. When recovering from `needs_human`, omit `--non-interactive` and have the user run `resume <ledger>` in an interactive terminal to supply their answer.
- **No concurrent edits**: never edit files in `--dir` or `--add-dir` while `review_loop.py` is running.
- **No blind retries**: ask the user before re-running after `max_rounds_exceeded`, `usage_limit_exceeded`, or verification timeouts.
- **No secrets in prompts/flags**: never pass passwords, API keys, or tokens via `--project`, prompts, or CLI flags; instruct the user to authenticate in a separate shell.
- **Git hygiene**: for `code` runs, recommend a clean branch or git worktree when uncommitted edits exist.
- **Self-check**: verify the `review-loop` installation anytime with:
  ```bash
  python3 -m unittest discover -s review-loop -v
  ```
