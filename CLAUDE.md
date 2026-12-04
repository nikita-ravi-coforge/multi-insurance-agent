# Casefile: multi-agent underwriting pipeline

A training lab: four agents underwrite a small-business property insurance application
and produce approve, deny or refer. All data and rules are invented.

Read `docs/state-design.md` for the design decision and `docs/lab-brief.md` for the
assignment text and rubric.

## Fixed by the assignment (do not rename or remove)

- Functions `intake_agent`, `enrichment_agent`, `risk_scoring_agent`, `recommendation_agent`.
- Each is individually testable and makes an LLM call for its reasoning step.
- One unit test per agent on a hardcoded input.
- A trace entry per agent step with: `step`, `agent`, `input`, `output`, `duration_ms`,
  `tokens_used`, `timestamp`, plus errors and retries.
- On failure: retry a limited number of times with backoff, then escalate to human
  review. No crash and no guessed result.
- Final decision is one of `approve`, `deny`, `refer`.

## Core design

1. **State.** One `CaseRecord` per case, rebuilt from an append-only ledger. Nothing is overwritten.
2. **Writes.** Agents return a proposal. Only the gatekeeper validates, stamps and appends it.
3. **Facts.** Every fact has `fact_id`, `field`, `value`, `status`, `source`, `written_by`,
   `supersedes`. Status is `verified`, `self_reported`, `conflicting` or `missing`.
4. **Context.** Each agent receives a view with only its declared fields (`views.py`).
5. **Decisions.** Rules, bands and arithmetic are code reading `config/underwriting_rules.yaml`.
   Models pick factors, weights inside allowed ranges and wording. Code can override a
   proposed decision toward caution only.
6. **Orchestration.** Plain Python, sequential, in `pipeline.py`. No framework.
7. **Failure.** Retry, then fallback model, then escalate as `refer` with rule R5.
8. **Model independence.** Every model call goes through a provider-neutral port, with
   one adapter per provider. Provider and model names come from the environment.
   See "Model adapters" below. This is a hard requirement from the instructor.

## Module map (`src/casefile/`)

| Module | Responsibility |
|---|---|
| `schemas.py` | Pydantic models for proposals and views. `extra="forbid"` everywhere. |
| `facts.py` | `Fact`, statuses, helpers for superseding. |
| `ledger.py` | Append-only event log; `project(events) -> CaseRecord`. |
| `gatekeeper.py` | Validate and commit proposals; reject with reasons. |
| `views.py` | Build each agent's read-only view. |
| `rulebook.py` | Load the rulebook; knock-outs, refer rules, bands, score sum. |
| `agents/` | One file per agent. An agent imports nothing from another agent. |
| `lookups/` | Mock lookup tools for enrichment. |
| `llm/port.py` | `LLMClient` protocol and neutral types: `LLMRequest`, `LLMReply`, `ToolSpec`, `ToolCall`, and the error types. |
| `llm/adapters/` | One file per provider (`anthropic.py`, `openai_compatible.py`). The only place a provider SDK is imported. |
| `llm/registry.py` | Maps a provider name to its adapter; `build_client(settings)`. |
| `llm/resilient.py` | Wraps any `LLMClient` with retry, backoff and the fallback chain. |
| `llm/settings.py` | Reads the environment (and `config/models.yaml` defaults) into one settings object. |
| `llm/fake.py` | `FakeLLM` for tests; `FaultInjector` wrapper. |
| `llm/routing.py` | Picks a tier (`fast` or `strong`) per step. Never a model name. |
| `tracing.py` | Step timing and trace entries in the course format. |
| `pipeline.py` | `run_case(raw_application, *, llm, lookups, rulebook) -> CaseOutcome`. |
| `report.py` | Cost and latency from ledgers. |
| `cli.py` | `python -m casefile run|trace|report`. |

## Naming

- Ledger events: `case_opened`, `step_started`, `proposal_committed`, `proposal_rejected`,
  `step_completed`, `step_failed`, `issue_raised`, `rule_fired`, `decision_recorded`, `case_closed`.
- Rule ids as in the rulebook (`K1`..`K4`, `R1`..`R6`); factor ids `F_*`.
- Fact ids `f-001`, `f-002`, assigned by the gatekeeper in commit order.
- Tests: `test_<unit>_<condition>_<expected>`.
- Run output: `runs/<case_id>.jsonl`.

## No hard-coded answers, no bias

The expected outcome of every case is known, so the pipeline must not be able to use it.

- `src/` and `prompts/` never contain a case id, a business name from `data/`, or an
  expected outcome. Nothing in `src/` reads `golden/`.
- No branch depends on which case is running. Faults are injected from outside.
- Prompts describe the task and the output schema. Examples in prompts use invented
  businesses that appear in no case file.
- Rule values live only in the rulebook file. Prompts receive the factor catalog at
  run time from the rulebook, not as pasted text.
- No schema, prompt, fact or rationale refers to the owner's personal characteristics.
- Applicant free text is seen by the intake agent only, as data. Later agents get facts.
- The recommendation agent is not told what outcome the applicant wants.
- Tests enforce all of this (see the `test-craft` skill).

## Model adapters

The test of this design: switching provider or model means editing `.env` only, and
adding a new provider means adding one adapter file and one registry line. No agent,
pipeline, gatekeeper or rulebook file changes in either case.

- **Port.** Agents and the pipeline depend only on `LLMClient.complete(request) -> reply`
  from `llm/port.py`. The request carries a tier, messages, an optional output schema and
  optional tools. The reply carries text or parsed data, tool calls, `input_tokens`,
  `output_tokens` and the model actually used.
- **Tiers, not names.** Code asks for `fast` or `strong`. The environment maps each tier
  to a model. No model or provider name appears outside `llm/adapters/`, `llm/registry.py`,
  `config/` and `.env`. Each adapter reads its own API key.
- **Adapters translate both ways.** Each adapter converts the neutral request into its
  provider's format (including tool definitions and structured output) and converts the
  response, token counts and errors back.
- **Neutral errors.** Adapters raise only the five neutral error types: `LLMTimeout`,
  `LLMRateLimited`, `LLMServerError`, `LLMBadReply` and `LLMRequestRejected`. Retry and
  fallback in `llm/resilient.py` handle those five and know nothing about any provider.
  `LLMRequestRejected` (400, 401, 403, 404) is a configuration error: never retried, never
  sent to a fallback on the same provider; the case is referred under R5 and the CLI
  exits non-zero.
- **Composition.** `build_client(settings)` returns
  `Resilient(adapter)`; tracing and fault injection wrap it the same way.

Environment variables (documented in `.env.example`; the environment overrides
`config/models.yaml`):

```
CASEFILE_LLM_PROVIDER=anthropic          # which adapter
CASEFILE_MODEL_FAST=                     # model id for the fast tier
CASEFILE_MODEL_STRONG=                   # model id for the strong tier
CASEFILE_FALLBACK_PROVIDER=              # optional; the default in config/models.yaml is another vendor
CASEFILE_FALLBACK_MODEL_FAST=            # optional; default from config/models.yaml
CASEFILE_FALLBACK_MODEL_STRONG=          # optional; default from config/models.yaml
CASEFILE_FALLBACK_BASE_URL=              # required: the fallback vendor's server (startup fails without it)
CASEFILE_LLM_TIMEOUT_S=30
CASEFILE_LLM_MAX_RETRIES=2
CASEFILE_LLM_THINKING=off                # off or on; translated inside each adapter
CASEFILE_LLM_BASE_URL=                   # for OpenAI-compatible or local servers
ANTHROPIC_API_KEY=
OPENAI_API_KEY=
```

Tests that guard this:

- One shared contract test suite that every adapter must pass, run against a stubbed SDK.
- An import test: no provider SDK is imported outside `llm/adapters/`.
- A scan: no model id or provider name in `src/` outside `llm/adapters/` and
  `llm/registry.py`.
- A swap test: the pipeline produces the same outcome with two different adapters
  given equivalent scripted replies.
- Settings tests: missing or unknown values fail at startup with a clear message.

`config/pricing.yaml` is keyed by model id, so cost reporting follows whatever model ran.

## Code limits

- Functions up to 30 lines; nesting up to 2 levels; no loop inside a loop.
- Pure functions for decisions; I/O at the edges (`ledger`, `lookups`, `llm`, `cli`).
- Type hints on every function. `ruff` with complexity limit 8.
- Ruff rule sets enabled in `pyproject.toml`: `E`, `F`, `I`, `B`, `UP`, `ANN`, `C90`, `BLE`, `PL`
  (nesting capped at 2; `PLR2004` ignored).
- No bare `except`. No retries outside `llm/resilient.py` and `lookups/`,
  except this single gatekeeper rerun in the step runner.

## Bounds (so cost and latency stay predictable)

- Enrichment: at most 4 tool calls per case.
- Gatekeeper rejection: the step runner in `pipeline.py` reruns that agent once with the
  rejection reasons attached. A second rejection fails the step and fires R5. Always on.
- Rework after an `issue_raised` (behind a feature flag): at most 1 rerun of the owning agent.
- Model retries, timeout and the fallback chain: from the environment (see "Model adapters").
- A failure message reports the attempts that were recorded, per model. Never a fixed number.
- Each optional feature has a flag in `config/features.yaml` and the pipeline works with it off.

## Workflow

- Use the `tdd-cycle` skill for every behavior. Red commit, then green commit.
- Use `test-craft` for test design and asserts.
- Branches: `feat/<area>` in one session, or `worktree-<task>` (see `worktree-task`).
- Commits: `test(<area>): ... (red)`, `feat(<area>): ... (green)`, `refactor(...)`,
  `docs(...)`, `ci(...)`, `data(...)`.
- Never commit to `main`. Open a PR; merge only when CI is green.

## Commands

```
pip install -e ".[dev]"
pytest -m "not live"            # what CI runs
pytest -m live                  # real model; needs ANTHROPIC_API_KEY
ruff check . && ruff format --check .
python -m casefile run data/applications/APP-1001.json
python -m casefile run data/applications/APP-1004.json --inject-fault risk_scoring:timeout
python -m casefile trace runs/APP-1001.jsonl    # readable trace for screenshots
python -m casefile report runs/
```

## CI (`.github/workflows/ci.yml`)

On every push and PR: install, `ruff check`, `ruff format --check`,
`pytest -m "not live" --cov=casefile --cov-fail-under=85`. No API key in CI.
CI installs from `uv.lock` (`uv sync --locked --extra dev`). After changing a dependency,
run `uv lock` and commit the lockfile.

## Ask before

Adding a dependency, changing a rule value, changing a schema that agents share,
renaming anything in the "fixed by the assignment" list, or adding a model call.
