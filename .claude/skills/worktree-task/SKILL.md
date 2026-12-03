---
name: worktree-task
description: Split work across parallel Claude Code worktrees and merge it back safely. Use when starting parallel agent work, assigning a task to a worktree or subagent, or merging worktree branches.
---

# Worktree task

Worktrees keep files apart. They do not stop two tasks from needing the same file.
That is solved by the split, which comes first.

## When parallel work is allowed

Only after the contracts are merged to `main`: `schemas.py`, `facts.py`, the model port
(`llm/port.py`), `FakeLLM`, `tests/builders.py` and the rulebook. Agent tasks depend on
the port only; they never import an adapter or name a model. Before that, work in one session.

## Ownership map

One writer per path. Anything not listed belongs to the coordinator session.

| Task | Branch | May edit |
|---|---|---|
| intake | `worktree-intake` | `src/casefile/agents/intake.py`, `prompts/intake.md`, `tests/agents/test_intake.py`, `tests/fixtures/llm/*/intake.json` |
| enrichment | `worktree-enrichment` | `src/casefile/agents/enrichment.py`, `src/casefile/lookups/`, `prompts/enrichment.md`, `tests/agents/test_enrichment.py`, `tests/lookups/`, `tests/fixtures/llm/*/enrichment.json` |
| risk scoring | `worktree-risk` | `src/casefile/agents/risk_scoring.py`, `prompts/risk_scoring.md`, `tests/agents/test_risk_scoring.py`, `tests/fixtures/llm/*/risk_scoring.json` |
| recommendation | `worktree-recommendation` | `src/casefile/agents/recommendation.py`, `prompts/recommendation.md`, `tests/agents/test_recommendation.py`, `tests/fixtures/llm/*/recommendation.json` |

**Coordinator only:** `schemas.py`, `facts.py`, `ledger.py`, `gatekeeper.py`, `views.py`,
`rulebook.py`, `pipeline.py`, `llm/`, `config/`, `data/`, `golden/`, `pyproject.toml`,
the lockfile, `.github/`, `CLAUDE.md`, `.claude/`.

If a task needs a change in a coordinator file, it stops and writes the request in its
PR description. It does not edit the file.

## Starting a task

1. Update `main`: `git switch main && git pull`.
2. Start the session: `claude --worktree intake` (creates `.claude/worktrees/intake/`
   on branch `worktree-intake`). For subagents run by one coordinator, use a subagent
   whose frontmatter has `isolation: worktree`.
3. In the worktree, create its own environment: `python -m venv .venv && pip install -e ".[dev]"`.
   Worktrees do not share installed packages. Gitignored files listed in
   `.worktreeinclude` are copied in for you.
4. Give the session this brief, filled in:

   ```
   Task: <one behavior-level goal>
   You may edit only: <paths from the ownership map>
   You must not edit anything else. If you need a change elsewhere, stop and report it.
   Build against the contracts in schemas.py and facts.py as they are on main.
   Follow the tdd-cycle and test-craft skills.
   Done means: red and green commits in order, `pytest -m "not live"` and `ruff check .`
   pass on the full suite, branch pushed, PR opened. Do not merge.
   ```

## While working

- Small commits, in the red then green order.
- Rebase on `main` after any other branch merges: `git fetch && git rebase origin/main`.
- Run the full suite, not only your own tests, before pushing.

## Merging (coordinator)

1. Review the PR diff against the ownership map. Any file outside it is a rejection.
2. CI is green on the PR head.
3. Merge one branch. Run the full suite on `main`.
4. Ask the remaining worktrees to rebase, then merge the next.
5. If two branches conflict twice, the split was wrong. Re-split; don't keep resolving.

## Cleanup

Exit the session and let Claude Code remove an unchanged worktree, or run
`git worktree remove .claude/worktrees/<name>` and `git branch -d worktree-<name>`
after the merge. `git worktree prune` clears stale entries.

## Not for worktrees

The ledger, gatekeeper, pipeline wiring, fault handling and tracing are built in one
session, in order. They depend on each other and gain nothing from parallel work.
