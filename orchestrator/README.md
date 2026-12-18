# Multi-Agent Orchestrator

Zero-dependency Python orchestrator for **spec writing**, **coding**, and **review loops** across `claude`, `codex`, and `agy` (`antigravity`).

## How it works

1. **Author** (`--author`) runs the task (`spec` or `code`) in write mode using [turn.schema.json](turn.schema.json). If it sets `status: "needs_human"`, the orchestrator prints its questions/actions in your terminal and sends your reply back to the agent (`--resume`) until it finishes.
2. **Optional verify gate** (`--verify`, code mode only) runs tests/lint first; failures go straight to the fixer without spending reviewer tokens.
3. **Reviewer** (`--reviewer`) runs in a **read-only session** with a shared JSON schema ([verdict.schema.json](verdict.schema.json)), reusing the same session across review iterations by default (pass `--fresh-reviewer` to start a new session each round).
4. **Fixer** (`--fixer`, defaults to `--author`) applies blocking fixes, reusing one session across fix iterations by default (inheriting the author's session when using the same agent/model; pass `--fresh-fixer` to start a new fixer session each round). It can also ask you terminal questions if needed and loops up to `--max-rounds` (default `6`).
5. **Max-rounds & usage-limit handoffs**: if `--max-rounds` is exceeded, `--verify` fails on the final round, or any agent hits a usage/quota/rate limit, the orchestrator stops with short details and prints an exact `resume <ledger> ...` (or `review ...`) command to continue with a new round limit or another agent (`--author` / `--reviewer` / `--fixer`).
6. Every step is persisted to `.orchestrator/runs/<timestamp>-<id>-<task>.json` in `--dir` while running (and kept if stopped so `resume` works). Once a run is approved, the run file(s) are kept by default and the CLI suggests deleting them: in an interactive terminal it prompts before removing the finished ledger (and any local checkpoint passed directly to `resume`, plus `.orchestrator/runs/` when empty); in non-interactive runs it prints the saved path(s) and suggested cleanup command without deleting them.

## Agent selection

Pass `claude`, `codex`, `agy` (or alias `antigravity`) to any role, with optional `:model` suffix and optional `--author-effort` / `--reviewer-effort` / `--fixer-effort` flags:

- `claude`, `claude:opus`, `claude:sonnet` (with `--author-effort high`)
- `codex`, `codex:o3`, `codex:gpt-6.2-sol` (with `--reviewer-effort high`)
- `agy`, `antigravity:gemini-4-neon` (with `--reviewer-effort high`)

## Custom directories & project context

Point the orchestrator at any project directory and explain what it is working on:

- `--dir <path>` (alias `--cwd`): primary target directory.
- `--add-dir <path>` (repeatable): expose additional directories (e.g., shared libs or sibling repos) to the agents.
- `--project "<text>"`: inline explanation of the project, stack, and constraints (injected into author, reviewer, and fixer prompts).
- `--project-file <path>`: load project explanation from a Markdown/text file (resolved relative to `--dir` first, then current directory).
- **Auto-discovery**: if `<dir>/.orchestrator/project.md` exists and `--project-file` is not set, it is loaded automatically every run (and can still be supplemented with `--project`).

## Usage

```bash
# Write a spec for a custom project directory with inline project context
python3 orchestrator.py spec "Add OAuth PKCE login" \
  --dir ../billing-api \
  --project "FastAPI + Postgres billing service. Keep zero new dependencies." \
  --out specs/oauth.md \
  --author claude \
  --reviewer agy

# Implement across multiple directories using a project context file
python3 orchestrator.py code \
  --dir ../billing-api \
  --add-dir ../shared-schemas \
  --project-file ARCHITECTURE.md \
  --spec specs/oauth.md \
  --verify "pytest -q" \
  --author codex \
  --reviewer claude \
  --max-rounds 6

# Implement using an existing author session (e.g. reuse the spec writer's session for coding)
python3 orchestrator.py code \
  --dir ../billing-api \
  --spec specs/oauth.md \
  --author claude \
  --author-session <claude-session-id> \
  --reviewer codex \
  --verify "pytest -q"

# Start a review/fix loop on an already-started session (skip author, send fixes back to that session)
python3 orchestrator.py spec "Add OAuth PKCE login" \
  --dir ../billing-api \
  --out specs/oauth.md \
  --session <claude-session-id> \
  --author claude \
  --reviewer codex

# Same for code changes already committed in an existing session (pass --base to diff against)
python3 orchestrator.py code "Implement OAuth PKCE login" \
  --dir ../billing-api \
  --session <codex-session-id> \
  --base main \
  --fixer codex \
  --reviewer claude \
  --verify "pytest -q"

# One-shot read-only review of current git diff with Antigravity
python3 orchestrator.py review --dir ../billing-api --reviewer agy

# Preview exact CLI commands without calling any agent
python3 orchestrator.py spec "Add retry backoff" \
  --dir ../billing-api \
  --project "Go HTTP worker" \
  --out specs/retry.md \
  --author agy --reviewer codex --dry-run
```

## Agent Skill

An AI-agent skill for starting and managing this orchestrator lives at [../.agents/skills/orchestrator/SKILL.md](../.agents/skills/orchestrator/SKILL.md).

To make it available globally across all projects (run from the repository root):

```bash
ln -s "$(pwd)/.agents/skills/orchestrator" ~/.agents/skills/orchestrator
ln -s "$(pwd)/.agents/skills/orchestrator" ~/.gemini/config/skills/orchestrator
```

## Tests

```bash
python3 -m unittest discover -s . -v
```
