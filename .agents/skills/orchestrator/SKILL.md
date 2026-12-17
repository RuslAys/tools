---
name: orchestrator
description: >-
  Start, monitor, and manage the multi-agent spec/code/review orchestrator
  (`orchestrator.py`) across `claude`, `codex`, and `agy` (`antigravity`). Use
  when the user asks to run a spec, coding, or review workflow with the
  orchestrator, resume a stopped run, switch agents after a usage limit, or
  inspect run ledgers.
---

# Multi-Agent Orchestrator Manager

Operate [orchestrator.py](../../../orchestrator/orchestrator.py) (`orchestrator/orchestrator.py` from the repository root) to run and manage multi-agent **spec**, **code**, and **review** loops across `claude`, `codex`, and `agy` (`antigravity`).

## 1. Confirm Inputs Before Starting

Gather only what is missing (use defaults when the user does not specify):
- **Mode**: `spec` (requires `--out`), `code` (requires prompt and/or `--spec`, optional `--verify`), `review` (one-shot), or `resume` (requires ledger path).
- **Directories & context**: target `--dir` (default `.`), any `--add-dir` paths, and `--project "<summary>"` or `--project-file <path>` (`<dir>/.orchestrator/project.md` auto-loads if present).
- **Agents per role**: `--author` (default `claude`), `--reviewer` (default `codex`), `--fixer` (defaults to `--author`). Supports `claude`, `codex`, `agy` (`antigravity`), and optional `:model` (e.g. `claude:opus`, `codex:gpt-5.4`, `agy:gemini-4-neon`). Prefer distinct agents for author and reviewer.
- **Limits**: `--max-rounds` (default `3`), `--timeout` (default `600`).

When paths or flags are uncertain, validate first with `--dry-run` (no tokens spent, no files written).

## 2. Start Commands

```bash
ORCH=orchestrator/orchestrator.py

# Spec + review/fix loop
python3 "$ORCH" spec "<task>" --out specs/<name>.md \
  --dir <repo> --author claude --reviewer codex --max-rounds 3

# Code + optional verify gate + review/fix loop
python3 "$ORCH" code "<task>" --spec specs/<name>.md \
  --dir <repo> --verify "<test cmd>" \
  --author claude --reviewer codex --max-rounds 3

# Start review/fix loop directly on an already-started session (skips author; sends fixes back to --session)
python3 "$ORCH" code "<task>" --dir <repo> \
  --session <session-id> [--base <git-ref>] \
  --fixer claude --reviewer codex --max-rounds 3

# One-shot read-only review
python3 "$ORCH" review --dir <repo> --reviewer codex

# Resume stopped run with new limit or swapped agent
python3 "$ORCH" resume <ledger.json> [--max-rounds N] [--author A] [--reviewer R] [--fixer F]
```

## 3. Manage Outcomes and Recovery

Run the command and inspect both the exit code and the saved ledger in `<dir>/.orchestrator/runs/<ts>-<id>-<task>.json`.

| Exit | Ledger `status` | What to do |
| :--- | :--- | :--- |
| `0` | `approved` | Report completion: target file/diff summary, rounds taken, and ledger path. |
| `1` | `max_rounds_exceeded` or `verify_failed` | Summarize the remaining blocking issues (or failing verify tail) from `[human-decision]` and present the printed `resume <ledger> --max-rounds <N>` command. Ask the user whether to rerun, raise `--max-rounds`, or swap `--fixer`/`--reviewer`. |
| `2` | `usage_limit_exceeded` | Report the exhausted agent and `[usage-limit]` detail. Present the printed `resume <ledger> --author/--reviewer/--fixer <alt>` (or `review --reviewer <alt>`) command and ask the user before switching agents. |
| `2` | `needs_human` | In non-TTY shells the orchestrator stops cleanly instead of hanging. Read the agent's questions from the output/ledger, ask the user in chat (remind them not to paste secrets—run login/auth commands separately), then rerun or resume once answered. |
| `2` | `failed` | Read `steps[-1]["error"]` in the ledger (e.g., verify timeout, malformed JSON, corrupt Git repo, invalid `--base`, oversized `agy` prompt). Report the root cause and fix preconditions before retrying. |

## 4. Guardrails

- **No concurrent edits**: never edit files in `--dir` or `--add-dir` while `orchestrator.py` is running.
- **No blind retries**: ask the user before re-running after `max_rounds_exceeded`, `usage_limit_exceeded`, or verification timeouts.
- **No secrets in prompts/flags**: never pass passwords, API keys, or tokens via `--project`, prompts, or CLI flags; instruct the user to authenticate in a separate shell.
- **Git hygiene**: for `code` runs, recommend a clean branch or git worktree when uncommitted edits exist.
- **Self-check**: verify the orchestrator installation anytime with:
  ```bash
  python3 -m unittest discover -s orchestrator -v
  ```
