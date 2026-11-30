# Hyperliquid slow-trend quote shadow

**Research only.** This collector runs the unchanged
[four-hour breakout rule](slow-trend-research.md) on BTC and ETH and records
the [public Hyperliquid order book](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/info-endpoint).
It has no broker client, signing credentials, or write access to the bot's
trading database. Its position tracking is hypothetical.

## Protocol

- Arm an empty ledger before the first slot. Arming records a source hash,
  the next four-hour UTC boundary and a 180-day end date. Changing source
  code requires a new ledger; a redeploy must not replace the evaluator
  for an already armed study.
- The VPS timer starts twelve seconds after each UTC four-hour close.
  A decision requires all 240 completed candles. Before requesting a
  quote, persist the decision, timestamp and candle inputs. Persist at
  most one contemporaneous top of book per asset and slot, up to 90
  seconds after the close. The exchange's book timestamp must be at or
  after the recorded decision and at most five seconds old on receipt.
  An interruption or passed window cannot be filled in later.
- Simulate at most one fee-inclusive $75 position per market. A long enters
  at the ask and exits at the bid; a short does the reverse. Both need
  enough size at the quoted level. Use the quote on the scheduled exit
  48 hours later, not a later recovery price. A missing or thin exit
  records unresolved exposure and blocks subsequent simulated entries for
  that market. No entries are accepted too close to the study boundary.
- The quoted case already includes observed spread, plus the 4.5 bp
  per-leg taker fee assumption. Stress adds a further 12 bp adverse
  execution per leg; it does not replace the spread. Use published
  hourly funding rates and their exchange timestamps, with entry midpoint
  as a notional-price proxy. Do not infer funding if a required settlement
  is unavailable. The trace attributes midpoint move, spread and
  modeled execution cost, fees and funding independently.
- A book snapshot with enough displayed depth is not a confirmed fill
  and says nothing about actual routing or subsequent slippage. Cash
  remains the comparison at $0. BTC and ETH results are separate. A
  missing quote, unpriced funding or unresolved exit is not zero P&L.
  No result can enable paper or live orders.

## Operation

The source release is under `/opt/hyperliquid-slow-trend-forward`.
The scheduler is `hyperliquid-slow-trend-forward.timer`. The following
read-only checks do not initiate an order:

```bash
systemctl list-timers hyperliquid-slow-trend-forward.timer
sudo journalctl -u hyperliquid-slow-trend-forward.service -n 20 --no-pager
sudo cat /var/lib/hyperliquid-slow-trend-forward/latest.json
```

`observations.sqlite3` contains the frozen protocol, decisions, quotes
and funding. `trades.json` contains derived simulated events. The first
result is expected to be unmeasured until an entry and its scheduled exit
are both observed and funding reconciles. `--probe` checks the public
endpoints without writing any research row. At study end the service
stops collecting and writes a `closed` marker.

## Matched Scorecard

The separately armed scorecard reads the collector ledger in read-only mode
and is published on the authenticated **Research** dashboard. If the
collector has already started, use `--arm --next-slot` to freeze a new
prospective tranche. Decisions before that boundary are deliberately
excluded from both the scored sample and the controls.

Match each entry, before inspecting outcomes, to an earlier neutral
decision for the same asset in the same four-hour UTC slot and trend
direction. Require a similar trailing candle range, an observed book
at both ends, and a full 48-hour control ending strictly before the entry.
The control cannot reuse or overlap a previous control or signal window.
Apply the same quoted execution, fees, funding, and stress to both legs.

Review requires 30 stressed closes, 20 priced pairs, and at least 95%
coverage of decisions and usable books. Net without the top winner must
beat cash, and exploratory lower bands for net and matched lift must
both be positive. Missing data and unresolved exits prevent a pass.
The dashboard publisher sends one deduplicated, research-only Telegram
alert for a missing capture window or unresolved scheduled exit.
Neither a passing score nor a notification can authorize an order.
