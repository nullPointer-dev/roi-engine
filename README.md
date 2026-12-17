# Transaction ROI Engine

Scores every transaction a system processes: its outcome, the infra and labour cost it
caused, the value or penalty of that outcome, and its ROI. Everything industry-specific
lives in versioned YAML under `configs/`.

Work in progress. See `docs/PLAN.md` for the build plan and `DECISIONS.md` for design decisions.

```bash
uv sync --all-extras
make test        # lint with: make lint
uv run roi score tests/fixtures/problem_statement
make run         # http://localhost:8000/docs
```
