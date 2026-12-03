---
name: golden-case
description: Add or change a mock underwriting case and its expected outcome. Use when creating a new application under data/applications, editing lookup data, or updating golden/expectations.yaml.
---

# Golden case

A case is three things that must agree: the application, the lookup records and the
expectation. Design the case backward from the one behavior it proves.

## Steps

1. **State the behavior** in one line (for example "refer when sprinklers are claimed
   but the property record says none"). If an existing case already proves it, stop.
2. **Pick the next id.** `APP-10NN` for development cases, `APP-20NN` for holdout cases.
3. **Write the application** in `data/applications/<id>.json`. Keep the input realistic
   and a little messy (numbers as words, mixed casing, currency strings).
4. **Add lookup records** keyed the same way as the existing ones:
   `<street lowercased>|<zip>` for claims and property, zip for hazard.
   Leave a record out on purpose only when the case is about `not_found`.
5. **Work out the expectation by hand** from `config/underwriting_rules.yaml`:
   which rules fire, which factors apply, and the score range
   (base score plus the min and max of each applicable factor).
6. **Write the expectation** in `golden/expectations.yaml` as properties:
   `decision`, `must_fire`, `must_not_fire`, `expected_factors`, `score_range`.
   Never write expected wording.
7. **Add scripted model replies** for the fake client under `tests/fixtures/llm/<id>/`.
8. **Run** `pytest tests/cases -k <id>` and the leak scan.
9. **When a live run fails or surprises us, keep it.** Copy the model replies for each
   step from that run's ledger (`runs/<id>.jsonl`) into
   `tests/fixtures/llm/regressions/<short-name>/<step>.json`, add a test that replays
   them through `FakeLLM` and asserts the outcome we want, and commit it red before
   the fix. Name the fixture after the behavior, never after the case id's outcome.

## Rules

- All data is invented. No real businesses, people or addresses.
- No field describes the owner as a person.
- A case never causes a fault by itself. Timeouts and bad replies are injected by the
  test harness or the `--inject-fault` flag (see `fault-drill`).
- Expected outcomes live only in `golden/`. They never appear in `src/`, in `prompts/`
  or in few-shot examples. Examples in prompts use businesses that are in no case file.
- If a live score can land on both sides of a band edge, the case is ambiguous.
  Change the facts until the whole range sits inside one band, and test the edge
  itself at unit level.
- Holdout cases are written after the prompts are frozen and are run once at the end.
  Do not tune prompts against them.
- Changing a rule value means bumping `rulebook_version` and rechecking every range.
