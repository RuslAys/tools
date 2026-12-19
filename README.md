# tools

Lightweight developer tools for multi-agent AI workflows.

## Contents

- [`review-loop/`](review-loop/README.md) — Zero-dependency Python CLI for running **spec**, **code**, **review**, and **resume** loops across `claude`, `codex`, and `agy` (`antigravity`), with read-only structured reviews, optional verification gates, terminal Q&A handoff, and automatic rerun commands on round or usage limits.
- [`.agents/skills/review-loop/SKILL.md`](.agents/skills/review-loop/SKILL.md) — Agent skill teaching an AI coding assistant how to start, monitor, and recover review-loop runs.

## Quick start

```bash
# Write a spec with Claude, review with Antigravity
python3 review-loop/review_loop.py spec "Add webhook retries" \
  --dir ../my-project --out specs/retries.md \
  --author claude --reviewer agy

# Code with Codex, run tests, review with Claude
python3 review-loop/review_loop.py code --spec specs/retries.md \
  --dir ../my-project --verify "pytest -q" \
  --author codex --reviewer claude

# Run unit tests
python3 -m unittest discover -s review-loop -v
```

## Requirements

- Python 3.10+ (standard library only)
- One or more local agent CLIs on `PATH`: `claude`, `codex`, `agy`

## License

[MIT](LICENSE)
