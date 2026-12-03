---
name: tdd-cycle
description: Run one red-green-refactor cycle for a single behavior in this repo. Use whenever adding or changing any behavior in src/casefile, before writing implementation code.
---

# TDD cycle

One cycle covers one behavior. If you can't name the behavior in one sentence, split it.

## Before you start

- Read `CLAUDE.md` for the module map and limits.
- Load the `test-craft` skill for how to design the test and write its asserts.
- Confirm you are on a feature branch or in a worktree, never on `main`.

## Steps

1. **Name the behavior.** Write it as a test name: `test_<unit>_<condition>_<expected>`.
2. **Red.** Write only the test. Use `FakeLLM` for anything that would call a model.
3. **Run it and read the failure.** `pytest path/to/test_file.py::test_name -x`.
   The test must fail because the behavior is missing. A failure from a typo, a bad
   import in the test or a broken fixture does not count; fix the test and rerun.
4. **Commit red.** `git commit -m "test(<area>): <behavior> (red)"`. Do not push yet.
5. **Green.** Write the least code that makes this test pass. No extra branches,
   no options nobody asked for.
6. **Run the full suite.** `pytest -m "not live"` and `ruff check .`. Everything passes.
7. **Commit green.** `git commit -m "feat(<area>): <behavior> (green)"`.
8. **Refactor only if needed**, with tests green before and after.
   `git commit -m "refactor(<area>): <what changed>"`.
9. **Push** only when the branch head is green. CI must pass on every pushed head.

## Limits that trigger a refactor

- A function longer than 30 lines.
- Nesting deeper than 2 levels, or a loop inside a loop. Extract a function.
- A function that both decides and performs I/O. Split them.
- A module that imports from an agent other than itself.
- Any value that also lives in `config/underwriting_rules.yaml`. Read it from the rulebook.

## Never

- Write implementation before a failing test exists for it.
- Weaken or delete a test to get to green. If the test is wrong, say why in the commit.
- Call a real model in a test that is not marked `@pytest.mark.live`.
- Put a case id, a business name or an expected outcome in `src/` or `prompts/`.
- Combine red and green in one commit.

## Done means

- The red and green commits exist in that order.
- `pytest -m "not live"` and `ruff check .` pass locally.
- The new test fails again if you temporarily revert the implementation (check once).
