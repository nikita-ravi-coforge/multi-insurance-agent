# Cost and latency

Every number here comes from a ledger file and was computed by
`python -m casefile report`. The arithmetic is tested in `tests/test_report.py`
against ledgers with fixed token counts.

- **Runs measured:** APP-1001, APP-1002 and APP-1003, once each, on 2026-12-04, with the
  final code. Ledgers: `runs/final/`, copied to `docs/evidence/`.
- **Models:** fast tier `claude-haiku-5-5` (intake, enrichment), strong tier
  `claude-sonnet-5-5` (risk scoring, recommendation). Thinking off.
- **Prices:** `config/pricing.yaml`, checked 2026-12-03. Per million tokens: $0.10 in and
  $0.50 out on the fast model, $2.00 in and $10.00 out on the strong model.
- **To reproduce:** `python -m casefile report docs/evidence/`. The drill runs quoted further
  down are under `docs/evidence/drills/`; the Phase 4 runs, made before the intake prompt
  changed, are under `docs/evidence/phase4/`.

## Short answer

Run cases in real time, one at a time, as they arrive: a case takes **8.7 seconds** and
costs **$0.016** on average (3 runs), against a budget of 30 seconds and $0.05. The same
8.7 seconds is what rules out a simple overnight batch at volume: 10,000 cases one after
another take 24.2 hours. That volume needs cases run concurrently, which is not built.

## Measured, per case

| Case | Decision | Model calls | Retries | Input tokens | Output tokens | Cost | Duration | Slowest step (share) |
|---|---|---|---|---|---|---|---|---|
| APP-1001 | approve | 6 | 0 | 15,482 | 1,053 | $0.0154 | 8,840 ms | enrichment (30%) |
| APP-1002 | deny | 6 | 0 | 15,555 | 1,006 | $0.0161 | 8,119 ms | risk_scoring (26%) |
| APP-1003 | refer | 6 | 0 | 15,736 | 1,104 | $0.0173 | 9,216 ms | recommendation (31%) |
| **Mean of 3** | | 6 | 0 | 15,591 | 1,054 | **$0.0163** | **8,725 ms** | |

Every step was accepted by the gatekeeper on its first attempt in all three runs.

## Measured, per agent (mean of the 3 runs)

| Agent | Model | Calls | Input | Output | Cost | Share of cost | Duration | Share of time |
|---|---|---|---|---|---|---|---|---|
| intake | fast | 1 | 3,386 | 443 | $0.0006 | 3% | 1,882 ms | 22% |
| enrichment | fast | 3 | 6,323 | 296 | $0.0008 | 5% | 2,315 ms | 27% |
| risk_scoring | strong | 1 | 3,594 | 163 | $0.0088 | 54% | 2,102 ms | 24% |
| recommendation | strong | 1 | 2,288 | 152 | $0.0061 | 38% | 2,427 ms | 28% |

Cost per step is `input_tokens × input price + output_tokens × output price`, summed
over that step's model calls, each priced at the model that answered it.

Two things stand out:

- **Time is spread evenly.** No step takes more than 31% of a case. The slowest step was
  a different one in each run, so there is no single bottleneck.
- **Cost is not.** The two strong-tier steps are 92% of the cost. Risk scoring alone is
  54%, and most of that is input: 3,594 input tokens at $2.00 per million is $0.0072 of
  its $0.0088.

## Against the budget

The budget is in `docs/state-design.md`, set before any pipeline code was written.

| | Budget | Measured (mean of 3) | Result |
|---|---|---|---|
| Latency, end to end | under 30 s | 8.7 s (range 8.1 to 9.2 s) | within, 3.4 times under |
| Cost, normal path | at most $0.05 | $0.0163 (range $0.0154 to $0.0173) | within, about a third |
| Cost, ceiling with retries | at most $0.15 | highest recorded run $0.0173 | within |
| Model calls, normal path | 8 at most | 6 | within |

Where the estimate was off:

| Step | Estimated cost | Measured cost | Why |
|---|---|---|---|
| intake | $0.0005 | $0.0006 | input was 3,386 tokens, not 1,500: the prompt and field list are longer than guessed |
| enrichment | $0.0014 | $0.0008 | 6,323 input tokens in 3 calls, not 10,000 in 5 |
| risk_scoring | $0.0160 | $0.0088 | output was 163 tokens, not 1,000 |
| recommendation | $0.0130 | $0.0061 | output was 152 tokens, not 800 |
| **Total** | **about $0.03** | **$0.0163** | output was guessed at 3,200 tokens and measured at 1,054 |

The estimate assumed long replies. The replies are short structured objects, and output
is the expensive side, so the real cost is about half the estimate.

## Scale

From the mean of the 3 runs ($0.01625 and 8.725 s per case):

| Cases | Cost | One after another |
|---|---|---|
| 1 | $0.0163 | 8.7 s |
| 1,000 | $16.25 | 2.4 hours |
| 10,000 | $162.51 | 24.2 hours |

## Real time: is 8.7 seconds acceptable for someone waiting?

Yes, with a progress indicator. The threshold used here is the project's own budget of
30 seconds end to end, chosen because the person waiting has just submitted a form and
is waiting for a decision, not typing or clicking. The slowest of the three runs took
9.2 seconds, which is under a third of that.

It is not instant. Roughly 9 seconds is too long to show nothing, so the screen should
say which step is running. The pipeline already writes `step_started` and
`step_completed` events as it goes, so that information exists.

What can break this: a retry. See "Limits" below.

## Overnight batch: does it fit?

It depends on the volume, and the number that decides it is 8.7 seconds per case.

- **1,000 cases:** 2.4 hours one after another, $16.25. This fits an overnight window.
- **10,000 cases:** 24.2 hours one after another, $162.51. This does **not** fit an
  overnight window. It does not fit a day.
- **What fits:** taking 8 hours as the window, one case after another gets through
  about 3,300 cases (28,800 s ÷ 8.725 s).

The cost is not the obstacle: $162.51 for 10,000 cases is $0.016 each at any volume. The
obstacle is wall-clock time.

**What running cases concurrently would do.** Cases are independent of each other: each
has its own ledger, and no case reads another's facts. So N workers, each running cases
one after another, divide the wall-clock time by roughly N. For 10,000 cases:

| Workers | Estimated wall-clock time | Fits 8 hours? |
|---|---|---|
| 1 | 24.2 hours (measured mean × 10,000) | no |
| 2 | about 12.1 hours | no |
| 4 | about 6.1 hours | yes |
| 8 | about 3.0 hours | yes |

The total cost does not change with the number of workers: the same tokens are used.

The division by N holds only while the provider's rate limits allow it. One worker sends
about 107,000 input tokens per minute (15,591 input tokens every 8.725 s), so four
workers send about 430,000 per minute and make about 165 requests per minute. If the
account's limits are below that, requests are refused with a rate-limit error, the
retry-with-backoff path adds waiting, and the speed-up is less than N.

**This is not built and not measured.** The pipeline runs one case at a time
(`run_case` is sequential and the CLI takes one application). There is no worker pool,
no rate-limit budgeting across workers, and no run with more than one case in flight.
The rows for 2, 4 and 8 workers are arithmetic on the single-worker measurement, not
observations. The account's actual rate limits were not checked.

## Conclusion

**Process each case in real time when it is submitted.** The number that drives this is
**8.7 seconds per case**: it is 3.4 times inside the 30-second budget for a person
waiting, and it is also the reason a one-at-a-time overnight batch stops working above
roughly 3,300 cases. Cost does not constrain either mode at $0.016 a case.

If a backlog of 10,000 cases must be cleared in one night, the work to do first is
concurrent workers with a rate-limit budget (at least 4, by the arithmetic above),
measured before it is relied on.

## Levers

**To cut cost, start with risk scoring.** It is 54% of the cost of a case.

- Its cost is mostly input ($0.0072 of $0.0088), and most of that input is the same in
  every case: the prompt and the factor catalog. Reusing that fixed part across cases is
  the first thing to look at. Not built; no saving measured.
- One run shows what the fast model would cost on this step. In the fallback drill
  (`docs/evidence/drills/phase5-b/APP-1004.jsonl`) the fast model answered risk scoring for $0.0004
  instead of $0.0079, and the case cost $0.0068 instead of $0.0144. It scored the case
  0.02 where the strong model scored the same application 0.03
  (`docs/evidence/drills/phase5-intake-fix/APP-1004.jsonl`); both are in the approve band. That is one
  easy case, so it shows the price difference, not that the fast model is good enough.

**To cut time, there is no single step to attack.** The four steps take between 22% and
28% of a case on average.

- Enrichment makes 3 model calls: one that asks for the lookups, one after the results
  come back (in which the model asks for nothing more), and one that writes the
  findings. The middle call took 478 to 742 ms in these runs. Going straight to the
  final call once every lookup has answered would save about 0.6 s, roughly 7% of a
  case. Not built.
- **Running the lookups in parallel would save nothing here.** The model already asks
  for all three lookups in one turn, and the lookups are local mock files: in APP-1001,
  enrichment took 2,656 ms and its three model calls account for 2,648 ms of that, which
  leaves 8 ms for all three lookups together. Against real lookup services that each
  take, say, a second, running them in parallel instead of in sequence would save the
  sum minus the slowest. That case is not measured because no real service exists here.

## Limits of these numbers

- **Three runs only.** One run per case, one after another, on one afternoon. The means
  are means of 3. Network and provider load vary from hour to hour and none of that
  variation is captured. No percentile can be stated from three runs.
- **Three cases only.** All three are short applications of similar size. A longer form
  or longer notes raise intake's input tokens.
- **Thinking tokens are inside output tokens.** Thinking was off for these runs, so
  output is the reply only. With thinking on, the provider bills thinking tokens as
  output tokens: they would be included in the output and cost columns here but could
  not be shown separately, and both cost and duration would rise.
- **A fallback run costs and scores slightly differently.** When the primary model runs
  out of retries, a different model answers. In the one recorded fallback run the case
  cost $0.0068 instead of $0.0144 and scored 0.02 instead of 0.03. The direction of the
  cost change depends on which tier fell back to which: a fast-tier step falling back to
  the strong model costs more.
- **Retries add wait time.** Backoff is 0.5 s, then 1.0 s, before the fallback is tried:
  1.5 s of pure waiting when every primary attempt fails. In the drills this is visible:
  one injected timeout made risk scoring take 2,605 ms (`docs/evidence/drills/phase5-a`), three made it
  take 3,097 ms (`docs/evidence/drills/phase5-b`). Those injected timeouts fail instantly. A real timeout
  waits the full configured 30 s first, so one real timeout on any step already puts the
  case past the 30-second budget, and a step that times out on all 4 attempts would take
  about 121.5 s (4 × 30 s + 1.5 s) before the case is referred. That worst case is
  computed from the settings, not measured.
- **Failed calls are counted as free.** A call that fails records no tokens, so it adds
  duration but no cost. Whether the provider bills anything for a timed-out request was
  not checked.
- **Durations are the steps only.** The total is the sum of the four step durations. It
  leaves out process start-up, reading the rulebook and writing the ledger file.
- **One provider, one pair of models, list prices.** No other model or provider was
  measured.
