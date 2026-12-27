# Paper research roadmap

Research uses a separate file named `bot.research.sqlite3` (or another
`*.research.sqlite3` path locally). It does not use the bot's strategy
database as its experiment store. The authenticated Research Ledger page
reads it without writing or invoking a model. No verdict enables orders.

## Experiment memory and proposal loop

Use the CLI with a new private research directory. In deployment the
dashboard expects the sidecar next to the authoritative ledger.

```sh
python -m scripts.run_research_trials propose --db bot.research.sqlite3
python -m scripts.run_research_trials register --db bot.research.sqlite3 --batch copy-v1 \
  --proposal proposal.json --proposal-sha256 "$PROPOSAL_SHA" \
  --train-start "$TRAIN_START" --train-end "$TRAIN_END" --train-sha256 "$TRAIN_SHA" \
  --validation-start "$VAL_START" --validation-end "$VAL_END" --validation-sha256 "$VAL_SHA"
python -m scripts.run_research_trials score TRIAL_ID --db bot.research.sqlite3 \
  --train train.json --validation validation.json
```

Give the output of `propose` to a model or a human researcher. It contains
the typed allowlist and recent train/validation failure categories only.
It does not contain prices, ordinary trade records, free-text memory,
tokens, or holdout results. Review the one JSON proposal before registering
it. The schema cannot change leverage, order sizes, exits or ordinary
admission and risk rules. The CLI does not call a hosted AI itself.

Example proposal:

```json
{"family":"copy_guard","params":{"confidence_floor":0.65},"hypothesis":"Test whether the guard saves more losses than it misses in winners"}
```

Register completed chronological train and validation windows with whole
UTC hour boundaries (Unix seconds; end exclusive) and independent file
hashes. There are eight registrations or distinct invalid proposals per
named batch. The ledger removes cosmetic renames when identifying duplicate
work; registered inputs, evaluator digest and report are append-only
through the application.

The runner needs at least 90% measured opportunity slots, 7 measured UTC
days, 20 trades in each primary arm and 5 differing opportunities in each
split. It checks base and stressed P&L versus current behavior and cash
(also the simple filter for Kronos), requires positive paired lift after
dropping the best lift day, and caps exit-marked drawdown at the lower of
$10 and the control's observed drawdown. A label of eligible for paper
review is not paper or live approval. Within-hour drawdown is not measured
by this version.

Use `freeze-forward --start UNIX --end UNIX --proposal FILE
--proposal-sha256 SHA --out PLAN` to lock a new plan at least a full day
before it starts. Save the printed digest in an independently timestamped
record before gathering evidence. Use `score-forward --plan PLAN
--plan-sha256 PLAN_SHA --tape TAPE --tape-sha256 TAPE_SHA` after the end.
The scorer does not feed results back into the proposal ledger. An operator
must verify the submission time of the plan and the provenance of the
observation receipts. Historical rehearsal is not prospective evidence.
This is separate from the already pinned December BTC matched study.

## First experiment: copy underperformance guard

A tape is `{"protocol":"research-intrahour-v1","family":"copy_guard","slots":[]}`.
One slot per UTC hour; absent slots remain unmeasured. A candidate must have
`state: "candidate"`, `hour` (Unix seconds), `decision_ms`, `coin`, `side`,
`source: "copy_trade"`, `confidence`, `guard: "allowed"` or
`"underperformance_only"`, and `unchanged_gates: "passed"` backed by
independent shadow evaluation of the normal gates. Use `"unknown"` when
the production guard short-circuited and downstream eligibility was not
observed. Use `state: "no_signal"` only for a recorded evaluation with a
valid decision timestamp. Counts reported by `copy-coverage` are decision
evaluations, not a substitute for these paired slots.

Entry and exit quote objects contain `bid`, `ask`, `bid_qty`, `ask_qty`,
`observed_ms` and `venue_ms`. The offline control honors the recorded guard;
the challenger ignores only the underperformance outcome in the replay.
The same $75 sleeve, quote, displayed-depth limits, exit time and costs
apply. Use `scripts.capture_research_quote --phase entry|exit --input FILE
--sha256 FILE_SHA --out FILE` in a **separate, credential-free** process to
record public quotes to new files at :15 and :40. The collector will not
backfill. These fills are modeled and do not cross a funding boundary.
Place one terminal record per hour in a private assembly directory as
`UNIX_HOUR.json`, and use `run_research_trials assemble --directory DIR
--family copy_guard --start UNIX --end UNIX --out TAPE`. Missing hours stay
missing; the assembler prints the SHA-256 of the new tape.
P&L for rejected opportunities remains unmeasured until those receipts
exist. The report splits avoided losses from winners missed.

### Scheduled evidence collection

The independent `hyperliquid-copy-guard-capture.timer` collects one
BTC, ETH, or SOL candidate per hour. It fixes the earliest fresh ordinary
copy observation from :00 through :09 before requesting prices. It checks
the contemporaneous stage journal and, for an admission, a uniquely
identified paper open whose trade metadata agrees with the decision.
That admission describes the original paper decision, not a promise that
the real bot would fill at :15. Confidence is the original recorded score
in both arms, before downstream changes.

The collector starts its 28-day window at the first whole UTC hour after
initialization. It records public quotes at :15 and :40 for candidates
without a known downstream rejection, including candidates blocked by the
global guard. Those latter prices are **price evidence only**: a matching
quote does not certify what the later gates would have done. The collector
never runs the firewall or an order adapter. An empty journal query does
not prove that no signal occurred. Missed slots are never backfilled.

Link `/opt/hyperliquid-copy-guard-capture/current` to the verified
root-owned release and install the matching files from `deploy/research`.
Start the service once to initialize its private state, then enable the
timer. Neither action restarts a strategy worker. To stop collection,
disable the timer and retain its state. Do not retarget an active plan to
different collector code: its code digest is pinned on initialization.

```sh
sudo python3 -I -B /opt/hyperliquid-copy-guard-capture/current/scripts/collect_copy_guard_evidence.py \
  --state-dir /var/lib/hyperliquid-copy-guard-capture status
sudo python3 -I -B /opt/hyperliquid-copy-guard-capture/current/scripts/collect_copy_guard_evidence.py \
  --state-dir /var/lib/hyperliquid-copy-guard-capture export --start "$START" --end "$END" --out "$TAPE"
```

`status` separates quote pairs with verified admission from price-only
pairs. Exports are append-only inputs for a later research trial, not a
report of trading performance. The dashboard's Research Ledger shows
registered experiments separately from the copy-risk progress counters.

### Copy-risk shadow replay

The paper worker records compact guard inputs for up to 24 eligible copy
observations per hour. These are decision-time aggregates, effective
thresholds, regime, cash and relevant book counts, not wallet addresses,
trading keys, or raw settings dumps. The writer is best-effort, and does
not run any additional external reads or make execution decisions.

The replay checks the global source guard with the same rule for past
results that the bot uses (`money_verdict`). It requires agreement with the actual
guard result, exact code and candidate binding, and capture before price
selection. Without that agreement, the tape slot remains unmeasured.
Only this global guard changes between arms. The replay can prove that a
known independent block still rejects a candidate, for example a blocked
source or a conflicting paper book with no competing signals or rotation.
It cannot approve a guard-blocked candidate when the firewall, sizing, or
other dependent gates were not independently verified. An ordinary verified
paper admission can be carried unchanged into both arms. No P&L is assigned
to the missing counterfactuals.

The separate `hyperliquid-copy-risk-report.timer` reads both inputs
without network access and publishes only aggregate counts to
`/var/lib/hyperliquid-copy-risk/copy_guard_research.json`. The dashboard
Compose overlay mounts this directory read-only and reports unavailable
status until the separate service publishes a fresh report. The existing collector, BTC study
and stock workers do not need to restart with this timer. To inspect the
parity reasons or export the existing observations as a pinned tape, run
`scripts/report_copy_risk_replay.py` with its state and paper DB paths and,
for export, `--export-tape FILE` (new file only). Use that export only for
research. The ordinary registration and forward-holdout gates still apply.

## Kronos

Build a separate, network-disabled CPU environment with the reviewed
[Kronos source](https://github.com/shiyu-coder/Kronos), its locked dependencies,
and approved local model and tokenizer weights. No broker keys or app
ledger should be mounted. The bundle contains only `source/model/*.py`,
`predictor/{config.json,model.safetensors}`,
`tokenizer/{config.json,model.safetensors}`, and its `manifest.json`, which
declares the upstream revision and the exact SHA-256 of every file. Supply
the manifest's independently verified digest as `--bundle-sha256`.

`scripts.record_kronos_shadow` accepts the pinned bundle, a pinned JSON
array of 100 real consecutive closed 15-minute candles with `t` and
`received_ms`, and a pinned BTC baseline decision object with `hour`,
`decision_ms`, `coin`, `side` and `unchanged_gates`. Its forecast record
must complete before :15 on the original hour; outputs are exclusive-create
files. Use the same public-quote collector to attach simulated entry and
exit evidence to those records. Never amend forecasts after the quote.

The `kronos_skip` tape uses exactly the same clock and fills for three
arms: trade the baseline candidate, skip if recent candle direction
disagrees, or skip if the pinned model has insufficient directional edge.
Cash is a fourth benchmark. Model omissions invalidate a paired candidate;
they are not scored as successful skips. Keep the forecast out of execution
and use new forward data rather than assuming pretraining was uncontaminated.

For a historical illustration, run `python -m scripts.demo_kronos --market
reports/matched-btc-market-20261206.sqlite3 --bundle BUNDLE
--bundle-sha256 SHA` in the isolated CPU environment. The four fixed
December 5 UTC slots use only the 100 bars preceding each forecast; the
next 30-minute close is looked up afterwards. This is not a holdout
performance result or an active trading signal.

### Five-minute challenger

This is separate from the 15-minute rehearsal, the active copy collector,
and the frozen BTC study. At :10 it sees 100 completed five-minute bars.
The close of the first forecast bar represents :15, and the last close
represents :40. Forecasts must be committed before :15. Both model
checkpoints use the same reviewed source, the same input bars, and 12
paths each. A path's directional gain and its intrahour range are
separate outputs.

The direction filter requires agreement after a 52 bps stressed modeled
cost hurdle, a median move beyond the hurdle, and prior evidence in the
agreement band. Raw path votes are not calibrated win probabilities. The
volatility study compares forecast-range skips with a trailing-range
filter. The unfiltered candidate, cash, and a momentum filter with its
coverage matched on validation are controls.

`scripts.fetch_kronos_five_minute` captures 14 completed UTC days of
Hyperliquid BTC/ETH five-minute candles with a warm-up. Capture gaps fail
closed. `python -m scripts.run_kronos_intrahour rehearse` requires the
capture and both verified model manifests by SHA-256. It fits agreement
bands on the first seven days, selects comparator thresholds on the next
three, and evaluates the final four. The candle-open fills are explicit
proxies with base and stressed costs; they are not historical quotes and
do not establish an edge.

For a forward paper evaluation, independently timestamp the policy hash
before collecting decisions. `commit` consumes a verified existing
candidate, both model bundles, and a timestamped prefix. Attach public
entry and exit quotes separately with `capture_research_quote`.
`book-score` settles only an original, fresh matched pair with displayed
depth. Two quotes alone cannot establish the realized intrahour range.

The separate [BTC reclaim study](btc-reclaim-study.md) compares two-hour
reversal, continuation, and cash on the same public book events. It uses no
Kronos forecast or execution credentials and keeps its own forward window.
Neither the forecasts nor any of these CLI commands route orders or
change runtime settings.
