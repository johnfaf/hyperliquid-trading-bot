# Strategy check

One simulator prices every candle strategy, arena agent and parameter sweep, and one
command says whether a strategy has an edge worth trading. A pass is a reason to start
a small paper trial. It is never permission to trade live.

## Use it

Download history once. It takes a few minutes for ten coins and three years, and every
archive is checked against its published SHA-256.

```bash
python -m scripts.strategy_check download --from 2024-01 --to 2026-11
```

```bash
python -m scripts.strategy_check run --strategies volume_breakout --timeframe 4h --stop 0.04 --target 0.08 --trail 0.03 --holdout 2025-12-24
```

`--strategies` takes candle strategy names, `all`, arena agents as `agent:breakout`, or
`agents`. Agents use their own sizing, exits and risk policy; run them on `1h`, the
timeframe the bot uses. `crash_buyer` has its own rule and size too. `--json report.json`
saves the full numbers.

## What it takes to pass

1. **Profit after costs in both periods**, before and after `--holdout`, with at least
   30 trades in each.
2. **Better than luck in the holdout.** The strategy must beat about 95% of random copies
   of itself, in two separate tests:
   - *random directions*: long and short are swapped in random 3-day blocks;
   - *random dates*: all its trades are moved to other dates. This stops "always long in
     a rising market" from looking like skill.

Checking 14 strategies and keeping the best one makes a lucky winner likely, so the bar
rises with the number checked: 99.6% for 14. If you tried other settings earlier, say so
with `--checked-together`.

Choose `--holdout` honestly. Once you have looked at a holdout and changed the strategy
because of it, it no longer counts as unseen, and you need newer data.

## How trades are priced

| | Rule |
|---|---|
| Entry | Open of the first 5-minute bar after the signal candle closes |
| Stop and target | Walked on 5-minute bars. If both are touched in one bar, the stop wins |
| Gap through a stop | Filled at the open, not at the stop |
| Trailing stop | Moves on bar closes and applies from the next bar |
| Costs | 4.5 bp taker fee and 3 bp slippage per side. A run at double costs is shown too |
| Funding | Signed: with a positive rate longs pay and shorts receive |
| Account | One account for all coins, with position and exposure limits |

The arena charges `PAPER_TRADING_SLIPPAGE_MAX_BPS` (5 bp) and has no funding history, so it
assumes 1 bp per 8 hours against both longs and shorts.

## First results (25 December 2026)

The [crash buyer](crash-buyer.md) passed; its page has the numbers. Everything the bot already
had failed. Ten coins, selection from December 2023, holdout 24 December 2025 to 30 November 2026.

| Checked together | Passed | Best in the holdout | Worst in the holdout |
|---|---|---|---|
| 14 candle strategies, 4h candles, stop 4%, target 8%, trail 3% | 0 | `volume_breakout` +3.8% | `macd_histogram` -41.7% |
| 14 candle strategies, 1h candles, default exits | 0 | `supertrend` -19.4% | `stochastic` -76.7% |
| 10 arena agents, 1h candles | 0 | `momentum_short` -52.1% | `funding_arb` -82.9% |

`volume_breakout` made money in both periods but beat only 63% of random directions and 81%
of random dates, and lost 3.4% at double costs. These holdout dates are now used up for all of
these strategies: judging a changed version needs data from December 2026 on.

## Limits

- Prices and funding are from Binance USD-M futures, because Hyperliquid's API only serves
  the last 5,000 candles. Its prices, funding and liquidity differ, most of all for small coins.
- Fills do not depend on order size, and every fill is a taker fill.
- Copy trading, options flow, Polymarket and the LLM filter can only be checked on what the
  [signal recorder](signal-recorder.md) has kept since it was switched on.
- `src/backtest/backtester.py` (golden-wallet fills) and the dated research studies in
  `src/backtest/` keep their own code. Their results are not comparable with this check.
