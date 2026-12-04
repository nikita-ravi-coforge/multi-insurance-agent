---
name: fault-drill
description: Add or run a simulated failure (timeout, bad reply, lookup error) and prove the pipeline retries, falls back and escalates without crashing. Use for Part 5 work and any change to retry, fallback or escalation code.
---

# Fault drill

The required pattern: catch the specific failure, retry a limited number of times with
backoff, and if it still fails, escalate the case for human review. Never block forever
and never guess a result.

## Where faults come from

Faults are injected from outside the pipeline. Pipeline code never checks a case id.

- **In tests:** script `FakeLLM` or a fake lookup to raise or return garbage.
- **In a demo run:** `python -m casefile run <application.json> --inject-fault <step>:<kind>`
  wraps the real client with the same fault wrapper.

Kinds: `timeout`, `rate_limit`, `server_error`, `malformed_reply`, `rejected`.
`rejected` stands for a bad key or an unknown model id: one attempt, no retry, exit code 3.
`lookup_timeout` is not built: there is no lookup-side fault injector and no retry inside
`lookups/`. Lookup data that cannot be read raises `LookupUnavailable`, which fails the
enrichment step at once and refers the case under R5.
A count can follow: `risk_scoring:timeout:2` fails twice, then succeeds.

## The state path to cover

Write one test per row, using the fake clock so no test sleeps.

| Scenario | Expected |
|---|---|
| Fails once, then succeeds | One retry, step completes, decision unaffected |
| Fails until retries run out, fallback model succeeds | Step completes, trace shows the fallback model |
| Everything fails | Step marked failed, R5 fires, decision is `refer` |
| Malformed reply, then valid | Retry carries the validation error back to the model |
| Malformed reply every time | Step marked failed, R5 fires, decision is `refer` |

## What every drill must assert

- The run returns normally. No exception reaches the caller.
- The attempt count matches the configured limit.
- Backoff grows between attempts (read it from the fake clock).
- Every attempt is in the ledger with its error.
- When the step fails for good: no value exists for that step's output, the case status
  is `needs_human_review`, the decision is `refer`, and the reason names the step.
- Steps after a failed step do not run on invented data.
- The trace entry for the step has `status`, `attempts` and `error` filled in.

## Capturing the Part 5 evidence

1. Run `python -m casefile run data/applications/APP-1004.json --inject-fault risk_scoring:timeout`.
2. Screenshot the terminal: retries, then the escalation, then the final `refer`.
3. Screenshot the handling code and the trace entries for the failed step.

## Rules

- Retry limits, timeout and the fallback chain come from the environment settings.
- Retry and fallback code handles the five neutral error types only. `LLMRequestRejected`
  is never retried and never sent to a fallback on the same provider. It never imports
  or names a provider.
- Retry only on timeouts, rate limits, server errors and validation failures.
  A bug in our own code is not retried.
- Never catch a bare `Exception` to keep the run alive.
