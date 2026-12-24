# Multi-Agent Review Loop

Zero-dependency Python CLI for **spec writing**, **coding**, and **review loops** across `claude`, `codex`, and `agy` (`antigravity`).

## How it works

1. **Author** (`--author`) runs the task (`spec` or `code`) in write mode using [turn.schema.json](turn.schema.json). If it sets `status: "needs_human"`, `review-loop` prints its questions/actions in your terminal and sends your reply back to the agent (`--resume`) until it finishes.
2. **Optional verify gate** (`--verify`, code mode only) runs tests/lint first; failures go straight to the fixer without spending reviewer tokens.
3. **Reviewer** (`--reviewer`) runs in a **read-only session** with a shared JSON schema ([verdict.schema.json](verdict.schema.json)), reusing the same session across review iterations by default (pass `--fresh-reviewer` to start a new session each round).
4. **Fixer** (`--fixer`, defaults to `--author`) applies blocking fixes, reusing one session across fix iterations by default (inheriting the author's session when using the same agent/model; pass `--fresh-fixer` to start a new fixer session each round). It can also ask you terminal questions if needed and loops up to `--max-rounds` (default `6`).
5. **Max-rounds & usage-limit handoffs**: if `--max-rounds` is exceeded, `--verify` fails on the final round, or any agent hits a usage/quota/rate limit, `review-loop` stops with short details and prints an exact `resume <ledger> ...` (or `review ...`) command to continue with a new round limit or another agent (`--author` / `--reviewer` / `--fixer`). When resuming after a usage limit, `review-loop` starts from the actor that hit the limit (author, fixer with its pending review/verify findings, or reviewer—in `code` runs with `--verify`, the verification gate still runs before retrying a verification-triggered fixer or reviewer, skipping the fixer if verification now passes and routing failures to the fixer first). For other failed fixer stops where review or verification findings were already recorded (for example, a locked session), pass `--retry-fixer` on `resume` to skip re-running review and send those saved findings directly to the fixer while reusing both saved sessions.
6. Every step is persisted to `.review-loop/runs/<timestamp>-<id>-<task>.json` in `--dir` while running (and kept if stopped so `resume` works). Once a run is approved, the run file(s) are kept by default and the CLI suggests deleting them: in an interactive terminal it prompts before removing the finished ledger (and any local checkpoint passed directly to `resume`, plus `.review-loop/runs/` when empty); in non-interactive runs (or when `--non-interactive` is passed, e.g. under PTY-backed background runners) it prints the saved path(s) and suggested cleanup command without prompting, and stops cleanly on `needs_human` instead of reading stdin.

## Agent selection

Pass `claude`, `codex`, `agy` (or alias `antigravity`) to any role, with optional `:model` suffix and optional `--author-effort` / `--reviewer-effort` / `--fixer-effort` flags:

- `claude`, `claude:fable`, `claude:opus`, `claude:sonnet`, or a full model name (with `--author-effort high`). Check `claude --help` for aliases; short versioned names like `opus-5-6` fail with `unrecognized_model`.
- `codex`, `codex:gpt-6.2-sol`, `codex:o3` (with `--reviewer-effort high`). Passed directly to `codex -m`.
- `agy`, `antigravity:gemini-4-neon-high` (with `--reviewer-effort high`). Run `agy models` for exact IDs (e.g. `gemini-4-neon-{low,medium,high,xhigh}`, `gemini-4-carbon-{low,medium,high}`, `gemini-helium-{low,medium,high,xhigh}`, `gemini-4-hydrogen-{low,medium,high,xhigh}`, `claude-opus-5-5-{low,medium,high}`, `claude-sonnet-5-5-{low,medium,high}`).

## Custom directories & project context

Point `review-loop` at any project directory and explain what it is working on:

- `--dir <path>` (alias `--cwd`): primary target directory.
- `--add-dir <path>` (repeatable): expose additional directories (e.g., shared libs or sibling repos) to the agents.
- `--project "<text>"`: inline explanation of the project, stack, and constraints (injected into author, reviewer, and fixer prompts).
- `--project-file <path>`: load project explanation from a Markdown/text file (resolved relative to `--dir` first, then current directory).
- **Auto-discovery**: if `<dir>/.review-loop/project.md` exists and `--project-file` is not set, it is loaded automatically every run (and can still be supplemented with `--project`).

## Usage

```bash
# Write a spec for a custom project directory with inline project context
python3 review_loop.py spec "Add OAuth PKCE login" \
  --dir ../billing-api \
  --project "FastAPI + Postgres billing service. Keep zero new dependencies." \
  --out specs/oauth.md \
  --author claude \
  --reviewer agy

# Implement across multiple directories using a project context file
python3 review_loop.py code \
  --dir ../billing-api \
  --add-dir ../shared-schemas \
  --project-file ARCHITECTURE.md \
  --spec specs/oauth.md \
  --verify "pytest -q" \
  --author codex \
  --reviewer claude \
  --max-rounds 6

# Implement using an existing author session (e.g. reuse the spec writer's session for coding)
python3 review_loop.py code \
  --dir ../billing-api \
  --spec specs/oauth.md \
  --author claude \
  --author-session <claude-session-id> \
  --reviewer codex \
  --verify "pytest -q"

# Start a review/fix loop on an already-started session (skip author, send fixes back to that session)
python3 review_loop.py spec "Add OAuth PKCE login" \
  --dir ../billing-api \
  --out specs/oauth.md \
  --session <claude-session-id> \
  --author claude \
  --reviewer codex

# Same for code changes already committed in an existing session (pass --base to diff against)
python3 review_loop.py code "Implement OAuth PKCE login" \
  --dir ../billing-api \
  --session <codex-session-id> \
  --base main \
  --fixer codex \
  --reviewer claude \
  --verify "pytest -q"

# One-shot read-only review of current git diff with Antigravity
python3 review_loop.py review --dir ../billing-api --reviewer agy

# Resume a stopped run directly at the fixer with saved review or verify findings (skips initial review)
python3 review_loop.py resume ../billing-api/.review-loop/runs/<run>.json --retry-fixer

# Preview exact CLI commands without calling any agent
python3 review_loop.py spec "Add retry backoff" \
  --dir ../billing-api \
  --project "Go HTTP worker" \
  --out specs/retry.md \
  --author agy --reviewer codex --dry-run
```

## Agent Skill

An AI-agent skill for starting and managing `review-loop` lives at [../.agents/skills/review-loop/SKILL.md](../.agents/skills/review-loop/SKILL.md).

To make it available globally across all projects (run from the repository root):

```bash
ln -s "$(pwd)/.agents/skills/review-loop" ~/.agents/skills/review-loop
ln -s "$(pwd)/.agents/skills/review-loop" ~/.gemini/config/skills/review-loop
```

## Tests

```bash
python3 -m unittest discover -s . -v
```
