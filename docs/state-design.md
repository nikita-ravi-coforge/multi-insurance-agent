# State and memory design (Part 1)

Written before any pipeline code. All rules and data in this project are invented for a
training lab and are not real underwriting guidance.

## Decision

A **shared case record**, with two constraints borrowed from message passing:

1. Agents never write to the record. Each returns a proposal, and one component (the
   gatekeeper) validates it and appends it to an append-only ledger. The case record is
   rebuilt from that ledger.
2. Agents never read the whole record. Each receives a view containing only the fields
   it has declared.

## Why not plain message passing

- The recommendation agent needs facts from intake and enrichment (for example a
  disclosure conflict), not only the risk score. With message passing every agent in
  between would have to forward data it does not use.
- A failed step needs a place to be recorded so later steps and the final decision can
  see it. With message passing there is no output to hand on.

## Why not a plain shared dictionary

The course material notes that shared state is simpler but riskier, because any agent
can read or write something it should not. The two constraints above remove that risk
while keeping the benefit.

| Risk named in the course | How this design handles it |
|---|---|
| An agent writes something it should not | Agents cannot write. The gatekeeper accepts only the section an agent owns. |
| An agent reads something it should not | Views expose declared fields only. |
| Stale data | Steps run in a fixed order; a view is built at the moment the step starts. A correction marks later steps stale and reruns them. |
| Context bleed between cases | A new ledger and record per case; no module-level state. Tested by running two cases back to back. |
| Unbounded growth | State lives for one case. Views pass facts, not transcripts. |

## Handling inherited mistakes

- Every fact carries its source and a status: `verified`, `self_reported`,
  `conflicting` or `missing`. A later agent can tell a checked value from a claim.
- The gatekeeper rejects a proposal that fails schema, range or cross-field checks, or
  that cites a fact that does not exist. A rejected proposal is logged and never applied.
- Values that can be computed (totals, score sum, band, building age) are computed in code.
- A correction is a new fact that supersedes the old one. Nothing is overwritten, so
  the history of a case can be replayed.
- A validator can raise an issue against the agent that owns a fact. That agent reruns
  once with the issue attached; if the problem remains, the case goes to a human.

## What each agent reads and produces

| Agent | Reads | Produces |
|---|---|---|
| `intake_agent` | The raw application, including free text | Structured applicant facts (`self_reported` or `missing`), a list of missing required fields, an injection flag |
| `enrichment_agent` | Address, zip, business type and the applicant's stated values for material fields | Lookup facts (`verified`), conflicts between stated and looked-up values, lookups that returned nothing |
| `risk_scoring_agent` | Facts and their statuses; the factor catalog from the rulebook. No free text. | Chosen factors, each with a weight inside its allowed range and the fact ids that justify it |
| `recommendation_agent` | Score and band (computed in code), fired rules, factors, conflicts, flags | A proposed decision and a rationale citing rule ids and fact ids |

The brief describes `intake_agent(raw_application)`; here the agent receives an `IntakeView`
that wraps the raw application unchanged, so every agent has the same call shape:
`<name>_agent(view, *, llm, feedback=())`, with `lookups` added for enrichment.

The intake view also lists, per field, the form keys known to hold that field under
another name (`also_called`, from the alias table in `facts.py`), so the model is told
the mapping instead of guessing it. The gatekeeper backs this up: a boolean or number
field may not be marked `missing` when the form already states a value of that type
under the field's name or an alias. Text fields and answers given in words are left to
the agent.

Between risk scoring and recommendation, code sums the score, applies the bands and
evaluates the knock-out and refer rules. After the recommendation, code applies the
decision precedence and can move the decision toward caution only.

## Memory scope

- **Short-term:** the ledger and record for one case, in memory, written to
  `runs/<case_id>.jsonl` as it grows.
- **Long-term:** none is needed for the lab. The ledger file is enough to resume or
  audit a case later, which is where a database would slot in.

## Budgets set before building

Set on 2026-12-03, before any pipeline code, from the prices recorded in
`config/pricing.yaml` and the default tiers in `config/models.yaml`. To be confirmed
against measured traces in Part 4.

| | Target per case |
|---|---|
| Model calls, normal path | 4 agent calls, plus up to 4 enrichment tool turns (8 at most) |
| Model calls, worst case | Each step may be rerun once after a gatekeeper rejection, and each call may be retried per the environment settings |
| Latency | Under 30 seconds end to end |
| Cost, normal path | At most $0.05 |
| Cost, ceiling | At most $0.15, including a rerun and retries; a case above this is reported |

How the cost target was estimated. Token counts are guesses made before building, with
thinking off (the default), so output is the reply only.

| Step | Tier | Calls | Input tokens | Output tokens | Estimated cost |
|---|---|---|---|---|---|
| intake | fast | 1 | 1,500 | 600 | $0.0005 |
| enrichment | fast | up to 5 | 10,000 | 800 | $0.0014 |
| risk_scoring | strong | 1 | 3,000 | 1,000 | $0.0160 |
| recommendation | strong | 1 | 2,500 | 800 | $0.0130 |
| **Total** | | up to 8 | 17,000 | 3,200 | **about $0.03** |

The same token counts with every step on the strong tier come to about $0.07, so the
tier split roughly halves the cost of a case.
