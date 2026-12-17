# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Lightweight tools for multi-agent AI workflows. Currently one tool: `orchestrator/`, a zero-dependency Python 3.10+ CLI (stdlib only — do not add third-party deps) that runs spec / code / review / resume loops across the `claude`, `codex`, and `agy` (Antigravity) CLIs. `.agents/skills/orchestrator/SKILL.md` is an agent skill documenting how to drive it; keep it in sync when CLI flags, exit codes, or ledger statuses change.

## Commands

```bash
# All tests (stdlib unittest; ~12s; no real agent CLIs needed)
python3 -m unittest discover -s orchestrator -v

# Single test — run from inside orchestrator/ (modules use flat imports: `from adapters import ...`)
cd orchestrator && python3 -m unittest test_orchestrator.OrchestratorLoopTests.test_spec_loop_resumes_same_fixer_and_approves_round_2

# Preview exact agent CLI invocations without spending tokens or writing files
python3 orchestrator/orchestrator.py spec "task" --out specs/x.md --author claude --reviewer codex --dry-run
```

No build step, linter, or formatter is configured.

## Architecture

Two modules plus two JSON schemas:

- `adapters.py` — per-agent CLI layer. `_build_command` maps `(agent, role)` to argv + stdin. Role (`spec`/`code`/`review`) determines permissions: review is always read-only (`claude --permission-mode plan`, `agy --mode plan`, `codex -s read-only`). Agent-specific quirks live here and are easy to break:
  - `codex exec resume` rejects `-s` and `--add-dir`; codex `--add-dir` grants write access, so it is omitted for review.
  - `agy` takes the prompt via `-p` argv, so prompts are capped at `MAX_AGY_PROMPT_BYTES` (100KB); claude/codex read prompts from stdin.
  - Also: output parsing (`parse_verdict`, `parse_turn`), usage-limit detection (`UsageLimitError`), process-group termination for timeouts, `redact_command`.
- `orchestrator.py` — loop logic and CLI (`build_parser`/`main`). `run_spec`, `run_code`, `run_review`, `run_resume` each implement a mode. Flow: author turn → optional `--verify` gate (code mode; failures go to fixer without calling the reviewer) → reviewer in a fresh read-only session → fixer (resumes the author session when fixer == author agent) → repeat up to `--max-rounds`.
- `turn.schema.json` — structured output for author/fixer turns (`status: done | needs_human`, `questions`). `needs_human` triggers terminal Q&A via `_run_interactive_step`/`_prompt_human`, then resumes the agent session.
- `verdict.schema.json` — reviewer output (`approved`, `blocking`, `non_blocking`).

Key cross-cutting behaviors:

- **Ledger**: `RunLedger` writes `<dir>/.orchestrator/runs/<ts>-<id>-<task>-<slug>.json` after every step. `run_resume` reconstructs state (pending author/fixer turns, sessions, saved review findings, user decisions) from it — changes to ledger fields must stay compatible with resume.
- **Exit codes / statuses**: `0` approved; `1` `max_rounds_exceeded` / `verify_failed`; `2` `usage_limit_exceeded` / `needs_human` / `failed`. Limit handoffs print an exact `resume <ledger> ...` command (`_print_limit_handoff`, `_print_usage_limit_handoff`).
- **Privacy**: human replies are treated as private — scrubbed from ledgers, agy argv, terminal errors, and reviewer git inputs (`_scrub_private_text`, `_scrub_turn`, `_SECRET_PATTERNS`). Many tests assert this; preserve it when touching Q&A or logging paths.
- **Git context**: reviewers receive staged + unstaged + untracked diffs (or diff against `--base`) across `--dir` and every git repo in `--add-dir`, truncated to `MAX_INLINE_DIFF_CHARS`. Corrupt repos/indexes/configs must fail before the reviewer is invoked.
- **Project context**: `--project`, `--project-file`, or auto-loaded `<dir>/.orchestrator/project.md`, injected into all role prompts.

## Testing

Tests never spawn real agents: `run_*` functions accept an injectable `runner` (fake returning `RunResult`) and `input_fn` (fake terminal input). Use the same pattern for new loop tests; tests needing git create temp repos.
