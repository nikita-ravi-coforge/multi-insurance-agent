# Casefile

A training lab: four agents (intake, enrichment, risk scoring, recommendation) underwrite
a small-business property insurance application and return `approve`, `deny` or `refer`.
All data and rules are invented.

Each case has an append-only ledger. Agents read a narrow view of the case and return a
proposal; only the gatekeeper can commit it. Rules, score bands and arithmetic are code
that reads `config/underwriting_rules.yaml`. The design is in `docs/state-design.md`.

Status: the pipeline runs end to end with retry, fallback and escalation. Later phases
add feature flags, the remaining cases and the cost report; see the pull requests.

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

```
python -m casefile run data/applications/APP-1001.json --as-of 2026-12-03
python -m casefile trace runs/APP-1001.jsonl
python -m casefile trace runs/APP-1001.jsonl --json
```

- `run` reads `.env` from the working directory, calls the configured model and writes the
  ledger to `runs/<case id>.jsonl`. Its last line is the decision.
- `--as-of` is the date the case is evaluated on (claims lookback, building age). The
  default is today. The golden cases are written for 2026-12-03.
- `--runs-dir` puts the ledger somewhere else. A ledger is never overwritten: running a
  case again into the same directory is refused.
- `trace` prints what each agent received and produced, with duration and tokens, rebuilt
  from the ledger. `--json` prints the same entries in the course trace format.
- A case closes as `decided` (approve or deny) or `needs_human_review` (refer).
- Exit codes: 0 when the run ended with a decision, including a referral after a failed
  step; 2 for unusable input or settings; 3 when a provider rejected a request outright
  (a configuration error such as a bad key or an unknown model id). Exit 3 is used even
  when the other vendor answered and the case completed, so a wrong key cannot hide
  behind a working fallback. The ledger is written either way, and stderr names the
  variables to check.

### Failure drills

`--inject-fault STEP:KIND[:COUNT]` wraps the model client from outside and makes the named
step's model calls fail. Nothing in the pipeline knows a fault is being injected.

```
python -m casefile run data/applications/APP-1004.json --as-of 2026-12-03 --runs-dir runs/drill-retry    --inject-fault risk_scoring:timeout:1
python -m casefile run data/applications/APP-1004.json --as-of 2026-12-03 --runs-dir runs/drill-fallback --inject-fault risk_scoring:timeout:3
python -m casefile run data/applications/APP-1004.json --as-of 2026-12-03 --runs-dir runs/drill-escalate --inject-fault risk_scoring:timeout
python -m casefile run data/applications/APP-1004.json --as-of 2026-12-03 --runs-dir runs/drill-rejected --inject-fault risk_scoring:rejected
```

- Steps: `intake`, `enrichment`, `risk_scoring`, `recommendation`.
- Kinds: `timeout`, `rate_limit`, `server_error`, `malformed_reply`, `rejected`.
- With a count, that many calls fail and the next succeeds. Without one, every call fails.
- When every attempt fails the step is recorded as failed, rule R5 fires, the decision is
  `refer`, the status is `needs_human_review` and no score exists. Later steps do not run.
  The last line names the step and counts the attempts per model.
- `rejected` stands for a bad key or an unknown model id. It is never retried on the same
  provider. `rejected:1` rejects the primary only, so the fallback vendor answers.
- Lookup data that cannot be read (missing file, invalid JSON) fails the enrichment step
  the same way. It is not retried, and nothing is guessed in its place.

To see a run without calling a model, replay a case on its scripted replies:

```
python -m tests.replay APP-1001
python -m casefile trace runs/replay/APP-1001.jsonl
```

### Cost and latency

```
python -m casefile report runs/
python -m casefile report runs/ --json
```

- Reads every ledger (`*.jsonl`) directly inside the directory; sub-directories are ignored.
- Per case and per agent: model, model calls, retries, attempts, input and output tokens,
  cost, duration and share of the case; then the slowest step.
- Cost is priced per model call at the model that answered it, from `config/pricing.yaml`
  (`--pricing FILE` reads another price file). Retries and fallbacks are included. A
  model with no price shows `n/a`, never zero.
- Ends with the mean per agent and the mean per case scaled to 1,000 and 10,000 cases,
  with the hours those would take run one after another.

The measured numbers and the real-time versus batch analysis are in `docs/cost-latency.md`.

## Data handling

All data in this lab is invented. The points below describe what the code does with it.

- **What each agent is sent.** Intake receives the whole application except its id.
  Enrichment receives the address, the business type and the applicant's stated values
  for the material fields. Risk scoring receives the facts the scoring factors read and
  the factor catalog. Recommendation receives the score, band, fired rules, chosen
  factors and the facts those factors cite. Tests check that the applicant's notes and
  the business name reach no agent after intake, and that no request contains a case id.
- **Free text goes to the model provider.** The intake request carries the applicant's
  free-text notes, as written, to whichever provider is configured in `.env`.
- **The ledger and the trace keep the raw application in plain text.** Every run writes
  `runs/<case id>.jsonl`, which holds the application, notes included, and every agent's
  input and output. `python -m casefile trace` prints it. `runs/` is git-ignored; it is
  not encrypted and nothing deletes it.
- **There is no PII detection or redaction.** Nothing scans the application, the facts,
  the rationale or the ledger for personal data. The protection that exists is
  structural: no schema, view or fact has a field for an owner's personal
  characteristics, and later agents never receive free text.

## Models

Code asks for a tier (`fast` or `strong`) and never names a model. Defaults are in
`config/models.yaml`; any `CASEFILE_*` variable in `.env` overrides them, so changing a
model or provider is an `.env` edit only. Prices are in `config/pricing.yaml`, keyed by
model id.

### How many attempts a model call gets

- Attempts on the primary model = 1 + `CASEFILE_LLM_MAX_RETRIES`.
- The fallback model then gets one more attempt.
- If every attempt fails, the step fails, rule R5 fires and the case is referred to a human.

### The fallback is on another vendor

By default the primary is Anthropic and the fallback is an OpenAI model deployed on Azure
Foundry, reached through the OpenAI-compatible adapter. An outage at one vendor therefore
does not take the fallback down with it. `config/models.yaml` names the fallback provider
and both fallback models. Two values are per account and live in `.env` only:

```
CASEFILE_FALLBACK_BASE_URL=https://<resource>.services.ai.azure.com/openai/v1/
OPENAI_API_KEY=...
```

- If either is missing, `run` stops before any case runs, exits 2 and names the variable.
- On Azure Foundry a model id is the deployment name. Override the two fallback models
  with `CASEFILE_FALLBACK_MODEL_FAST` and `CASEFILE_FALLBACK_MODEL_STRONG`.
- A request the primary rejects outright (bad key, unknown model id) is not retried on the
  primary, but the other vendor still gets its one attempt, because it has its own key
  and model ids. The case completes, and the rejection is never quiet: it is on the
  attempt line, under ERRORS in the trace, on stderr with the variables to check, and the
  command exits 3. If both vendors reject, the case is referred under R5. On a
  same-provider fallback a rejected request is not sent on.
- To keep the fallback on the primary's provider instead, set `CASEFILE_FALLBACK_PROVIDER`
  to that provider and name both fallback models.
- Tests and CI use a scripted model and need no key and no base URL.

With the default `CASEFILE_LLM_MAX_RETRIES=2` that is 3 attempts on the primary and 1 on
the fallback, 4 in total. This applies to each model call a step makes.

The final line of a failed run is built from the attempts recorded in the ledger, for
example `failed after 4 attempts (3 on <model>, 1 on fallback <model>)`.

### Thinking

`CASEFILE_LLM_THINKING` is `off` by default, so thinking tokens and their latency are a
deliberate choice. Each adapter translates the setting for its provider.

Separately, a proposal the gatekeeper rejects is sent back to its agent once with the
rejection reasons. A second rejection fails the step and fires R5. One such rejection:
intake marking a yes/no or numeric field `missing` when the form states it outright.

### Known limits of the adapters

- The OpenAI-compatible adapter sends `max_completion_tokens`, which current hosted models
  require. An older local server that only knows `max_tokens` would ignore or reject it.
- Tool definitions are sent without a strict-schema flag, so a model can return tool
  arguments that do not match the schema. Tool arguments are validated in our code.
- When a real Anthropic client is built, the adapter asks the Models API once per model
  (5 second timeout, cached for the process) which thinking settings that model accepts.
  This never happens with `FakeLLM` or in CI.
- A request the provider rejects outright (status 400, 401, 403 or 404, for example a bad
  key or an unknown model id) is a configuration error. It is not retried; the case is referred under R5.
- Rationale wording is not scanned. The protection against personal characteristics is
  structural: no schema, view or fact has such a field, so no agent after intake ever sees one.
