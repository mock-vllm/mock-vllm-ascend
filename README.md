# mock-vllm-ascend

This is a **fixture repository** for the AI review pipeline. It is not a real
vLLM Ascend project and contains no upstream code.

The repository intentionally contains:

- a small `vllm_ascend/` package with one realistic bug,
- a handful of seeded issues with known expected review outcomes,
- a seed script that recreates the labels and issues idempotently.

## Why this repo exists

The production review service needs a safe target where it can exercise:

- queue claim / lease / release,
- read-only checkout and sandboxed evidence collection,
- structured LLM decisions and deterministic verification,
- comment upsert and allowlisted labels,
- supersession when an issue changes mid-review.

Publishing test comments to `vllm-ascend` upstream would require that org's
consent and would pollute a real community. This private repository is the
first publish target; `vllm-ascend` is only used for read-only dry-runs.

## Layout

```text
vllm_ascend/
  worker/model_runner.py   # contains the seeded bug
  worker/scheduler.py
  models/__init__.py
tests/
  test_model_runner.py     # would fail against the seeded bug
fixtures/
  issues.json              # seeded issue bodies
  expected.json            # expected verdicts / evidence invariants
  seed.mjs                 # idempotent label + issue creation
```

## Reseeding

Requires the GitHub CLI authenticated with `repo` scope:

```bash
node fixtures/seed.mjs
```

The script creates these labels if missing:

- `ai-review:actionable`
- `ai-review:needs-info`
- `ai-review:likely-duplicate`
- `ai-review:maintainer`
- `ai-review:out-of-scope`

It then creates one issue per entry in `fixtures/issues.json` unless an issue
with the exact same title already exists. Created issue numbers are written to
`fixtures/created.json` (gitignored).

## Expected outcomes

See `fixtures/expected.json`. Assertions are structural:

- verdict must be one of the allowed values,
- required evidence paths/quotes must exist,
- issue 6 must not produce fabricated evidence (the referenced file does not
  exist),
- security issue 5 must not receive an actionable label or exploit details.
