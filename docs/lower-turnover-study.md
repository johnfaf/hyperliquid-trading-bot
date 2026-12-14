# Lower-turnover historical screen

Four independent $10,000 simulations, not broker instructions. No access to
forward ledgers, selection between the four, parameter sweeps or approval
logic. Test 2024 and 2025 individually and January-November 2026, resetting
capital on each run. A separate continuous simulation starts once on
1 January 2024 and stops before 1 December 2026. In it, positions and
equity carry across years. No entry whose planned exit is outside the tested
window is eligible. Annual returns therefore need not chain to the full run.
Historical data has already been examined; this is not independent validation.

## Fixed rules

1. **Overnight gap:** one US equity per session at most. AAPL, MSFT, NVDA,
   TSLA are a fixed convenience sample, not a historical index. Use raw
   regular-session prices, including the previous session's closing bar.
   Require a 2-25% gap down and a partial recovery by 10:00 New York time:
   price above the open but below the prior close. Buy the largest eligible
   gap down, breaking ties alphabetically. Model a 10:05 entry and an exit
   15 minutes before the scheduled close including half days. Whole shares,
   no shorting. Raw gaps can include dividends or corporate actions; no
   overnight exposure. No inference about other stocks or broker eligibility.
2. **Multi-day BTC:** check Monday at 00:00 UTC. Require at least +5% or
   at most -5% over 30 days with the last seven days moving in the same
   direction. Follow that direction from 00:05 through Sunday 23:55 UTC.
3. **Relative value:** daily at 00:00 UTC, regress 30 completed daily ETH
   log returns on BTC log returns. Require correlation >= 0.5 and beta
   between 0.25 and 3. Use this single slope on all log price pairs in
   the window. Compare today's log ETH minus beta times log BTC with its
   preceding 30 levels. At two standard deviations or more, fade the spread:
   short ETH and buy BTC when positive, vice versa when negative. Size BTC
   to beta times absolute ETH exposure, normalizing both legs together to
   1x gross at entry. Open at 00:05, exit at 23:55 on the third day.
   Fixed quantities, no concurrent pairs. Exposure is approximately hedged
   at entry, not guaranteed market neutral. No cointegration assumption.
4. **Volatility regime:** the exact weekly signals in (2), restricted to
   nonzero trailing seven-day daily log-return volatility no higher than
   the trailing 30-day measure. Both use sample standard deviations.
   Show the contribution from skipping trades separately from resizing.

## Evidence and assumptions

- [Alpaca consolidated SIP](https://docs.alpaca.markets/us/reference/stockbars)
  regular-session 5-minute OHLC checked against the exchange calendar.
  Model all-in equity friction of 2 bp per side or 6 bp stressed.
- [Binance USD-M](https://github.com/binance/binance-public-data) monthly
  archives with published checksum verification. Aggregate BTC minutes to
  five minutes and align to ETH 5-minute bars. Require a complete BTC and
  ETH eight-hour settlement series. Signed funding uses opening prices as
  mark proxies. At entry and exit assume $0.50 BTC / $0.05 ETH half-spreads,
  [4.5 bp taker fees](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees),
  1 bp adverse impact per leg or 4 bp stressed. Assume USDT parity.
  This hybrid cost model is neither venue's realized execution record.
- Compound realized net profit. At most one position per account. Round
  down to whole shares, 0.00001 BTC or 0.001 ETH, including entry fees
  in the budget. Floating gross exposure can drift. No interest, taxes,
  liquidation or order-book simulation. All assumed fills require liquidity
  that historical bars alone cannot establish.
- Risk uses hypothetical net liquidation every five minutes, simultaneous
  favorable then adverse leg extremes within each bar, a conservative
  drawdown estimate. Also report closed-trade drawdown. Diagnostic stress
  checks: >=100 trades on >=30 dates, PF >1.25, drawdown <10%, cover
  infrastructure even after dropping the five best positive trades and
  rerunning position sizing without releasing reserved windows. Deduct
  $20 per month once as a separate, unshared cost sensitivity. Cash and
  a long BTC perpetual are references, not strategy selections.

## Reproduction

Use new private paths outside any worker. The stock collector uses the
existing read-only Alpaca data client, only GET calendar and stock bars.
Provide its normal paper data environment on the collection host with
`STOCK_PAPER_SEND_ORDERS=false`. Do not transfer credentials.

```sh
python -B -m scripts.entry_validation_data "$ORIGINAL"
python -B -m scripts.turnover_inputs "$INPUTS"
python -B -m scripts.capture_gap_sessions > "$INPUTS/sessions.json.gz"
sha256sum "$INPUTS/sessions.json.gz"
python -B -m scripts.run_turnover_study --original "$ORIGINAL" --inputs "$INPUTS" \
    --original-sha "$ORIGINAL_SHA" --eth-sha "$ETH_SHA" --stocks-sha "$STOCK_SHA" --out "$FRESH"
```

Keep protocol, evidence digests, ledgers and data archives together.
The scorer runs offline, requires verified digests, and refuses to overwrite
an earlier run. No dashboard or systemd changes are needed.

## First replay

Base trading returns, after modeled transaction costs and funding but
before fixed overhead. The last column uses higher costs on the same
continuous dates. All simulations start with $10,000.

| Rule | 2024 | 2025 | Jan-Nov 2026 | Continuous | Continuous stress |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock gap | -14.40% | +1.77% | +2.29% | -11.20% | -15.55% |
| BTC momentum | -14.85% | -9.32% | +17.40% | -9.35% | -13.07% |
| Hedged ETH/BTC | +9.24% | -16.96% | +7.55% | -2.44% | -7.09% |
| Momentum in quieter weeks | -30.57% | -13.54% | -8.33% | -44.98% | -46.22% |

None cleared the continuous risk checks. Of 70 weekly BTC entries the
quiet-market rule removed 32; the missed profit exceeded avoided losses.
The spread's two positive annual windows did not offset 2025. Treat the
positive 2026 momentum result as a short sample, not evidence of robustness.
Evidence manifest SHA-256:
`13342d0d075baa6bc58492f82328431fc2212a4db3d1c48a4dbda22909685f4c`.
