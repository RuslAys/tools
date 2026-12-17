# Repository Guidelines

## Project Structure

- `orchestrator/orchestrator.py` is the CLI entry point and implements the `spec`, `code`, `review`, and `resume` workflows.
- `orchestrator/adapters.py` handles subprocess integration and response parsing for Claude, Codex, and Antigravity (`agy`). The sibling `turn.schema.json` and `verdict.schema.json` define structured agent responses.
- `orchestrator/test_orchestrator.py` covers the adapters and workflow loops. See `orchestrator/README.md` for CLI examples and `.agents/skills/orchestrator/SKILL.md` for the agent workflow.

## Local Development

Use Python 3.10+ and Git. The CLI runs directly from source with the Python standard library. Live runs require the selected agent CLIs on `PATH`.

- `python3 orchestrator/orchestrator.py --help` lists the available subcommands and options.
- `python3 orchestrator/orchestrator.py spec "Add retry backoff" --out specs/retry.md --dry-run` previews the planned agent commands without launching them.
- `python3 -m unittest discover -s orchestrator -v` runs the full unit suite from the repository root.

## Coding Style

Use four spaces, `snake_case` for Python modules and functions, `PascalCase` for classes, and `UPPER_CASE` for constants. Follow nearby type annotations and keep new code compatible with Python 3.10. Preserve the standard-library-only setup and keep schema, parser, and test changes in sync when changing structured responses.

## Testing

Use `unittest.TestCase` and descriptive `test_<behavior>` methods. Mock agent calls with `unittest.mock` and use temporary directories for Git and filesystem scenarios. Add regression tests for changed behavior and run the full suite before opening a pull request.

## Commits and Pull Requests

This checkout has no commit history to establish a convention. Use short, imperative subjects such as `Fix resume after a usage limit`. In the pull request, summarize the behavior change, list the verification commands and results, and link any related issue. Include sample terminal output when the CLI output changes. Keep local `.orchestrator/runs/` ledgers out of commits.
