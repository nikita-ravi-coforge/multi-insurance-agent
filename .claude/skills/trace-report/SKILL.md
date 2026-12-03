---
name: trace-report
description: Turn run ledgers into the per-case cost and latency table and the real-time versus batch analysis. Use for Part 4 work or whenever cost, latency or token numbers are needed from runs/.
---

# Trace report

## Inputs

- `runs/<case_id>.jsonl`: the ledger for one run. Step entries carry the course trace
  fields: `step`, `agent`, `input`, `output`, `duration_ms`, `tokens_used`, `timestamp`,
  plus `input_tokens`, `output_tokens`, `model`, `attempts`, `status`, `error`.
- `config/pricing.yaml`: price per million input and output tokens for each model,
  with `checked_on` and `source_url`.

## Steps

1. Check `config/pricing.yaml`. If `checked_on` is more than 30 days old, look up the
   current prices on the provider's pricing page and update the file and its date.
   Never fill prices from memory.
2. Run `python -m casefile report runs/`.
3. For each case, report per agent and in total:
   input tokens, output tokens, cost, duration, attempts.
4. Compute cost per step as
   `input_tokens * input_price + output_tokens * output_price`, per model actually used.
   Retries and fallbacks count; they were paid for.
5. Report the slowest step per case and its share of total duration.
6. Scale up: cost per 1,000 and per 10,000 cases, from the measured mean.
7. Write `docs/cost-latency.md` with the table and the analysis below.

## The analysis must answer

- **Real-time:** is the measured end-to-end latency acceptable for someone waiting on a
  screen? Name the threshold you are judging against and say why.
- **Overnight batch:** how long would N cases take run one after another, and what would
  they cost? Is that acceptable?
- **Conclusion:** one specific recommendation, with the number that drives it.
- **Levers:** which step to speed up or cheapen first, and what running independent
  lookups in parallel would save.

## Rules

- Every number in the write-up comes from a ledger file. Name the run it came from.
- Do the arithmetic in code and test it against a ledger built with fixed token counts.
- Report means with the number of runs behind them. Three runs is three runs.
- State what the numbers leave out (for example network variance, or only one model tier).
