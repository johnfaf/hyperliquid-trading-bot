# Private Telegram supervision

The supplied VPS unit is **rehearsal only**. It cannot mount a signing key or a
release review. No TradingView webhook, public port, order relay, environment
switch or Telegram command can turn it live. The paper bot and studies do
not use this worker, its ledger or its Telegram decisions.

## In your existing private bot chat

- `/pilot_status`: current mode, blockers, budget, last weekly scan and tracked position.
- `/pilot_test`: five-minute button test. Both choices are inert, even in a live deployment.
- `/pilot_drill`: rehearsal-only two-card practice with current BTC quotes.
  `/pilot_drill ETH` and `/pilot_drill SOL` select other examples. This is a
  manual long example, never a signal. **Simulate entry** checks the latest
  ask and book depth. Only after acceptance does the bot obtain a new bid
  and offer **Simulate exit**. Each card lasts at most ten minutes. Stale
  books, wide spreads, insufficient depth or a move over 20 bp invalidate
  the simulated fill. The displayed result uses ask-to-bid prices and an
  estimated 0.045% fee each way, not actual account fills, funding or latency.
  An expired or rejected exit leaves the practice record open: repeat
  `/pilot_drill` to quote the same exit again. No stop or real position is
  created. Neither leg enters the forward or strategy ledger.
- On a proposal, **Test approve** simulates acceptance. **Reject** consumes
  the proposal. No reply means no order. In a separately reviewed live
  deployment only, **Approve** covers one displayed IOC and, on entry,
  its displayed automatic reduce-only stop. Never approve unexpected cards.
- `/pilot_exit`: request a new reduce-only exit card for the tracked position.
  A request is not an order. A skipped, expired or rejected exit leaves the
  position open. The exchange stop may trigger without another tap.
- `/pilot_halt`: persistent interlock on this worker. It does not cancel orders,
  close positions, halt the other bots or recall an in-flight request. Inspect
  Hyperliquid directly in an emergency. There is no remote resume command.

## Signals and limits

At Monday 00:10 UTC, after the 00:05 five-minute bar closes, the VPS uses
Binance perpetual closes and six Binance spot breadth votes. It follows
the directional logic in `tradingview/HLTradeMap.pine`, not replay markers,
carry trades or arbitrary chat text. Only the first two minutes after
confirmation are eligible. No backfill. BTC uses the adaptive trail, SOL
also has early protection, and ETH uses a weekly exit. The model anchor is
the Binance bar open, not a Hyperliquid fill. Scheduled exits are proposed
at their due time, not retrospectively executed at a historical price.

One tracked position. Sizing is the lesser of the model weight times capital
and the entry cap, rounded down with a 20 bp price allowance. Skip below
the $10 venue minimum. Never increase quantity to force eligibility. The cap
is a sizing limit on submission, not a limit on fees, funding, future mark
value or price improvement on a short. A proposal expires in at most 90 s.
Recheck both quotes, spread, size, account, current position and time before
sending. No automatic repricing. The rehearsal uses public quotes and tracks
a simulated stop from top of book; it does not simulate actual fills or P&L.

An entry adds a fixed emergency market stop approximately 2% from the IOC
limit, separate from the model's planned exits. It is not a loss guarantee.
A partial IOC can leave **no stop**. An ambiguous response, partial, missing
stop or inventory mismatch requires manual venue inspection. The worker
checks order IDs, fills, position and stop; it halts on unresolved exposure,
never resubmits and never reports an unverified position as protected.
Check the exchange even if Telegram is unavailable. See
[Hyperliquid TP/SL](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/take-profit-and-stop-loss-orders-tp-sl)
and [order errors](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/error-responses).

## Independent forward checks

The rehearsal records eligible weekly quotes independently of the buttons.
For one simulated slot, the largest eligible model weight wins, breaking
ties by ascending symbol. The entry estimate uses the displayed IOC limit,
not a claim of execution. Follow the same exit schedule and check a book
stop proxy every 30 seconds. Mark the simulated exit at the observed bid or
ask, subtract modeled taker fees, and use published hourly funding rates
on approximate entry notional. Missing funding leaves the original exit
quote awaiting pricing. A missed scan or a monitoring gap longer than five
minutes pauses the benchmark for review. No hindsight fills or automatic
promotion. The existing preregistered studies remain separate.

The requested account loss budget and the forward pilot guard are distinct.
The latter uses the lower of the request and the greatest cent amount strictly
below both one entry and 10% of capital. For $100/$12/$20 this is $9.99. The
rehearsal checks closed benchmark losses plus the proposed stop and modeled
fees before admitting another strategy entry. Profits cannot expand this
budget. This is not an exchange stop or a guaranteed maximum loss. A live
release still requires separate approval of compliant limits; the worker
does not silently substitute the derived amount in a live authorization.

## Rehearsal operations

Use one polling consumer only, with no Telegram webhook. A send-only notifier
can coexist. Use a dedicated unprivileged UID and private writable state
directory. The read-only config JSON has `token`, positive numeric `chat`
(the individual Telegram user ID), and `policy` with a lowercase public
`account`, decimal strings `capital_usd`, `entry_usd`, `total_loss_usd`,
and optional `coin` (default ALL). Keep secrets out of Git and logs.
The systemd unit reads RELEASE (absolute immutable code directory), IMAGE
(pinned Docker image ID) and PILOT_UID (uid:gid) from its runtime file.

```sh
sudo systemctl status hyperliquid-telegram-pilot
sudo journalctl -u hyperliquid-telegram-pilot -n 20
sudo touch /var/lib/hyperliquid-telegram-pilot/HALT
```

The worker owns a Linux process lock. Back up the entire state directory,
including SQLite journals. Do not reset or reuse it across modes, policy
changes or accounts. The inbox binds private sender, chat, bot, original
message, text, random reference, deadline and payload digest. Claim commits
before any send. An interrupted claim latches HALT on restart; review the
ledger and reconcile directly with the exchange before manual recovery.
Callbacks are not accepted via free text or forward. See
[Telegram callback queries](https://core.telegram.org/bots/api#callbackquery).

Only polling can retry a failed Telegram request. The client reuses its TLS
connection, retries transient read failures once at the same offset and
backs off on persistent failures. HTTP 429 cooldowns apply to all requests;
409 may indicate a competing poller. Logs include fixed categories, never
raw response bodies, bot URLs or tokens. Check the time of the last successful
poll and the service journal if Docker reports unhealthy. A local operator
can request one BTC practice round by touching `REQUEST_DRILL` in the rehearsal
state directory. The worker consumes this marker and sends only the entry
proposal. It cannot act as approval.

## Separate future live release (not supplied by the service)

Follow [the evidence review](LIVE_AND_STOCK_ROLLOUT.md) first. The existing
mainnet pilot rules require **one** coin, a separate valid named agent, and
a cumulative cutoff strictly below both the entry cap and 10% of capital.
Incompatible rehearsal settings are visible, not a live waiver. The first
release is limited to one entry attempt and its exit, not a rolling trading
mandate. No automatic new ledger, top-up, leverage changes or rearming.
Use a dedicated flat account with exactly the approved perp capital,
isolated 1x, no other orders or writers, and reconcile all fees, funding,
cash movements and fills before any future pilot. A new ledger is not a
way to reset losses. A Telegram tap is necessary but not a strategy review.

The live adapter requires a **separate deployment** with a separate state
directory, an unshared bot, policy `agent` and explicit `--live-release`
directory containing root-controlled read-only `agent.key` (API agent only,
never the master wallet) and `authorization.json`. The authorization binds
integer Telegram `operator` and `bot` IDs, the complete `policy`, booleans
`strategy_review`, `execution_review`, `one_attempt` all true and integer
`expires` (UTC milliseconds). Allow for the entire exit window. An expired
mandate cannot send another order; manage an open position at the venue.

For entry the independent operator must approve the exact immutable
`/opt/hyperliquid-releases/<commit>` and authorization in a root-controlled
`/etc/hyperliquid-mainnet-review` directory. The human reports `strategy.md`
and `execution.md` are bound by raw SHA-256 digests in `approval.json`:
`strategy_sha256`, `execution_sha256`, `authorization_sha256` (canonical
`scripts.pilot_execution.digest` of the parsed authorization), `commit`,
`reviewer`, `expires` (UTC ms), and `decision` equal to
`approve-single-telegram-mainnet-pilot`. This is operator attestation, not
automated validation of report quality. The unattended trading paths continue
to call the unconditional default hold. No release approval, credentials or
live unit are generated by this repository.
