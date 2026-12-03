---
name: test-craft
description: How to design tests and write assertions in this repo. Use when writing, reviewing or fixing any test under tests/, including tests for LLM-backed agents.
---

# Test craft

## Principles this repo follows

These come from the ISTQB testing principles, applied to this project.

| Principle | What it means here |
|---|---|
| Tests show defects, not their absence | A green suite is evidence, not proof. Say what is not covered. |
| Exhaustive testing is impossible | Pick inputs with the techniques below; don't enumerate. |
| Test early | The test exists before the code (`tdd-cycle`). |
| Defects cluster | Spend most tests on the gatekeeper, the rulebook and the retry path. |
| Tests wear out | When a bug escapes, add the case that would have caught it. |
| Testing depends on context | This is a decision pipeline: wrong approvals are the costly error. |
| Passing tests don't mean it's right | Check outcomes against `golden/expectations.yaml`, not only against the code. |

## Choosing inputs

- **Equivalence partitions.** One test per class of input that should behave the same
  (for example: verified fact, self-reported fact, conflicting fact, missing fact).
- **Boundary values.** For every threshold test just below, on and just above it.
  Score bands: 0.349, 0.35, 0.699, 0.70. Year-built tolerance: 5 and 6 years apart.
- **Decision table.** For decision precedence, one row per combination of
  step_failed / knockout / refer_rule / band, and one test per row.
- **State transitions.** For the model call path: ok, retry then ok, retries exhausted
  then fallback ok, everything exhausted then escalate.
- **Error guessing.** Empty strings, numbers as words, wrong casing, extra keys,
  a cited fact id that does not exist, a weight outside its range.

## Test shape

- Arrange, act, assert, separated by blank lines. One act per test.
- One behavior per test. Several asserts are fine when they describe that one outcome.
- Name: `test_<unit>_<condition>_<expected>`, for example
  `test_gatekeeper_weight_outside_range_rejects_proposal`.
- No `if`, `for`, `while` or `try` in a test body. Use `@pytest.mark.parametrize`
  with `ids=` so each case reports separately.
- Fast, isolated, repeatable: no network, no sleeping, no shared state, no reliance on
  test order. Use `tmp_path` for files and a fake clock for backoff.
- Build inputs with the helpers in `tests/builders.py`. A test should show only the
  fields that matter to it.

## Assertions

- Use plain `assert`. pytest rewrites it and prints both sides.
- Assert the specific value, not truthiness: `assert outcome.decision == "refer"`,
  never `assert outcome`.
- For deterministic code, compare whole objects: `assert result == expected`.
  It catches fields you forgot to think about.
- Floats: `assert score == pytest.approx(0.35)`.
- Errors: `with pytest.raises(StepFailed, match="risk_scoring")`.
- Collections: assert the exact set or list when order and content are known.
  Use `in` only when the rest is truly irrelevant.
- Assert on outcomes and recorded events, not on how the code got there.
  The one exception is the retry path, where the number of attempts is the behavior.
- Add a message only when it carries information the values don't.
- Put asserts at the end. No assert, act, assert chains.

## Testing LLM-backed agents

- Every agent takes its client as an argument. Unit tests pass `FakeLLM` with a scripted reply.
- Never assert on model prose. Assert on structure and properties: schema is valid,
  cited fact ids exist, weights are inside their ranges, decision is in the allowed set.
- Test the agent with good replies and with bad ones: malformed JSON, a missing field,
  an out-of-range value, an invented fact id. Each must be rejected, not repaired silently.
- Live tests are marked `@pytest.mark.live`, read expectations from
  `golden/expectations.yaml` and assert ranges and sets, never exact numbers.

## Fairness and leakage tests

These exist because the expected outcomes are known in advance.

- **Leak scan.** No file under `src/` or `prompts/` contains a case id (`APP-` followed
  by digits) or any business name from `data/applications/`.
- **Golden isolation.** Nothing under `src/` imports or opens anything under `golden/`.
- **Renaming.** Changing the business name does not change the decision or the score.
- **Reordering.** Shuffling the keys of the application does not change the outcome.
- **Run order.** Running cases in a different order gives each case the same outcome.
- **Schema.** Models reject unknown fields, and no model has a field for an owner's
  personal characteristics.
- **Citations.** A rationale may cite only fact ids and rule ids that exist in the record.

## Check the test itself

Before you call a test done, break the code on purpose (flip a comparison, change a
threshold) and confirm the test fails. A test that cannot fail is not a test.

## Reviewing a test

Reject it if any of these is true: it would still pass with the implementation deleted,
it asserts on wording, it needs another test to run first, it touches the network,
or its name does not say what breaks when it fails.
