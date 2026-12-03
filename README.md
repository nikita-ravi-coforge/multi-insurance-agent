# Casefile

A training lab: four agents (intake, enrichment, risk scoring, recommendation) underwrite
a small-business property insurance application and return `approve`, `deny` or `refer`.
All data and rules are invented.

Each case has an append-only ledger. Agents read a narrow view of the case and return a
proposal; only the gatekeeper can commit it. Rules, score bands and arithmetic are code
that reads `config/underwriting_rules.yaml`. The design is in `docs/state-design.md`.

Status: scaffold only. The pipeline is built phase by phase; see the pull requests.

## Install

Python 3.12 or newer.

```
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # only needed for live runs
```

For the exact versions CI uses, install from the lockfile instead:
`uv sync --locked --extra dev`.

## Test

```
pytest -m "not live"                    # what CI runs; no API key, no network
ruff check . && ruff format --check .
pytest -m live                          # real model; needs an API key in .env
```

## Run

Available once the pipeline phases are merged:

```
python -m casefile run data/applications/APP-1001.json
python -m casefile trace runs/APP-1001.jsonl
python -m casefile report runs/
```

## Models

Code asks for a tier (`fast` or `strong`) and never names a model. Defaults are in
`config/models.yaml`; any `CASEFILE_*` variable in `.env` overrides them, so changing a
model or provider is an `.env` edit only. Prices are in `config/pricing.yaml`, keyed by
model id.

### How many attempts a model call gets

- Attempts on the primary model = 1 + `CASEFILE_LLM_MAX_RETRIES`.
- The fallback model then gets one more attempt. By default each tier falls back to the
  other tier's model, so the fallback is always a different model. Override per tier with
  `CASEFILE_FALLBACK_MODEL_FAST` and `CASEFILE_FALLBACK_MODEL_STRONG`.
- If every attempt fails, the step fails, rule R5 fires and the case is referred to a human.

With the default `CASEFILE_LLM_MAX_RETRIES=2` that is 3 attempts on the primary and 1 on
the fallback, 4 in total.

The final line of a failed run is built from the attempts recorded in the ledger, for
example `failed after 4 attempts (3 on <model>, 1 on fallback <model>)`.

### Thinking

`CASEFILE_LLM_THINKING` is `off` by default, so thinking tokens and their latency are a
deliberate choice. Each adapter translates the setting for its provider.

Separately, a proposal the gatekeeper rejects is sent back to its agent once with the
rejection reasons. A second rejection fails the step and fires R5.

### Known limits of the adapters

- The OpenAI-compatible adapter sends `max_tokens`, which local servers accept. Some newer
  hosted models expect `max_completion_tokens` instead and would reject the request.
- Tool definitions are sent without a strict-schema flag, so a model can return tool
  arguments that do not match the schema. Tool arguments are validated in our code.
- When a real Anthropic client is built, the adapter asks the Models API once per model
  (5 second timeout, cached for the process) which thinking settings that model accepts.
  This never happens with `FakeLLM` or in CI.
- A request the provider rejects outright (status 400, 401, 403 or 404, for example a bad
  key or an unknown model id) is a configuration error. It is not retried; the case is referred under R5.
- Rationale wording is not scanned. The protection against personal characteristics is
  structural: no schema, view or fact has such a field, so no agent after intake ever sees one.
