# Strategy check

One simulator prices every candle strategy and parameter sweep, and one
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

`--strategies` takes candle strategy names, `all`, the rules of the former Arena as
`agent:breakout`, or `agents`. These use their own sizing, exits and risk policy; run them
on `1h`, the timeframe the bot used. `crash_buyer` has its own rule and size too. `--json report.json`
saves the full numbers. Two strategies have a command of their own that puts them through the same check: the
[index dip buyer](index-dip-buyer.md), which trades stock indices (`python -m scripts.index_dip_buyer check`), and the
[coin dip buyer](coin-dip-buyer.md), which learns from the years before (`python -m scripts.coin_dip_buyer check`).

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

## First results (25 December 2026)

The [crash buyer](crash-buyer.md) passed, and on 1 January 2027 the [index dip buyer](index-dip-buyer.md) did too; their
pages have the numbers. The [coin dip buyer](coin-dip-buyer.md) made money in both periods on 2 January 2027, but
failed: with 20 versions tried, its lead over random trades is not clear enough. Everything the bot already had failed
too. Ten coins, selection from December 2023, holdout 24 December 2025 to 30 November 2026.

| Checked together | Passed | Best in the holdout | Worst in the holdout |
|---|---|---|---|
| 14 candle strategies, 4h candles, stop 4%, target 8%, trail 3% | 0 | `volume_breakout` +3.8% | `macd_histogram` -41.7% |
| 14 candle strategies, 1h candles, default exits | 0 | `supertrend` -19.4% | `stochastic` -76.7% |
| 10 arena agents, 1h candles | 0 | `momentum_short` -52.1% | `funding_arb` -82.9% |

`volume_breakout` made money in both periods but beat only 63% of random directions and 81%
of random dates, and lost 3.4% at double costs. These holdout dates are now used up for all of
these strategies: judging a changed version needs data from December 2026 on.

## A forecast that learned from past prices (27 December 2026)

The bot had a model that learned every six hours from its stored prices where a coin goes in the next one and four
hours. It could trade as soon as it had passed a test of its own. Repeated for 70 dates from 2021 to 2026 with 14
coins, each time with older prices only, and once more with prices that hold nothing to learn (every hour got the
numbers of 200 days earlier):

| | Real prices | Nothing to learn |
|---|---|---|
| Passed its own test on | 67 of 70 dates | 38 of 63 dates |
| Said beforehand that it would be right in | 61% | 64% |
| Was right in, 1 hour ahead, before costs | 58% | 50% |
| Was right in, 4 hours ahead, before costs | 59% | 43% |
| Result of a trade as the bot makes it, after costs | -0.23% (-0.43% to -0.03%) | -0.97% (-1.51% to -0.42%) |

So its own test cannot tell skill from chance. What it did see is what the crash buyer trades on anyway: a call for four
hours ahead, held for just that time, earned +0.79% after costs within a day of a crash (+0.28% to +1.29%), and +0.03%
at all other times (-0.19% to +0.24%). It was taken out together with the price store that only it used. Filling that
store kept the main loop waiting for minutes in every round, so that stops were checked late.

## The Arena and the learned trade size (27 December 2026)

In the Arena ten built-in strategies competed on the last 30 days of prices, and those that had earned money there
could trade on paper. Its own rules, repeated for 14 coins from January 2020 to November 2026 with 4.5 bp fee and 5 bp
slippage per side:

- **All 810,790 trades together lost 0.20% each after costs.** Each of the ten strategies lost money in every single
  year, from -0.17% per trade (`momentum_short`) to -0.28% (`mean_reversion`).
- **Having earned money lately is no reason to trade.** The idea of the Arena was to pick the winners. Its picks did worse:

| What the strategy did with the coin before | Its trades on the next day, after costs |
|---|---|
| Made money in the last 12 days | -0.29% (-0.34% to -0.24%) |
| Lost money in the last 12 days | -0.18% (-0.20% to -0.17%) |
| Made money in the last 30 days | -0.30% |
| Lost money in the last 30 days | -0.19% |

- **Three of the ten were not what their name said.** `contrarian` was a copy of `mean_reversion`, `funding_arb` compared
  two averages and never looked at funding, and `lstm_direction` without its neural network was a vote of simple signs.

The bot also had a trade size that learned from finished trades. Trained four times on the same 100 trades it gave
four different answers, from a quarter of the normal size to double, and it already changed paper trades although its
switch said that it only watched. Both were taken out, together with PyTorch, which only they used. That makes the
bot about 700 MB smaller. The ten rules stay in `src/signals/alpha_arena.py` for this check and for older studies.

## The market forecast (28 December 2026)

A small model said for every coin what the next hour would bring: a crash, nothing much, or a rise. It opened no trades,
but it changed them. If it was more than 40% sure of a crash, every trade in that coin, long or short, was cut to a fifth
of its size, and at 58% copies were refused. Taught again the way the bot did it, once a week and only on the 90 days
before, for 14 coins from April 2020 to November 2026:

- **It was right in 37% of 801,614 hours.** Always saying "nothing much" would have been right in 73%.
- **What it called a crash was none.** It had been taught that a fall of more than one usual hourly move is a crash. That
  is true for 13% of all hours.
- **The trades it cut were no worse than others.** It would have cut every eighth one. The price 18 hours later was
  0.09% higher in these hours and 0.13% in all hours, a difference that chance alone can make (-0.10% to +0.01%).

With Hyperliquid's own funding rates in place of Binance's (December 2024 to November 2026, 214,382 hours) it was right in
39%, and the hours it cut were again no worse than others (-0.06% to +0.06%). Only its rarest statement, at least 58%
sure of a rise, did better than chance there, but not in the longer test. It came in 0.4% of all hours.

The bot also gave it the order book, which nobody publishes for the past, and what options traders did. This test had to
do without both. The forecast was taken out, together with a hedge on other exchanges that only wrote to the log, a
supervision of real positions that knew nothing but this forecast, and 173 MB of packages that nothing else used.

## Polymarket's odds and large trades (28 December 2026)

The bot took a fast move in the odds of a Polymarket question about a coin as a hint, and followed single trades above
$100,000 on Crypto.com. Both publish their past prices and trades, so both ideas could be tested.

**Polymarket's odds**, 2,843 questions about the prices of Bitcoin, Ether, Solana and XRP, 31 October to 24 December 2026,
one look every ten minutes:

- **The rule was wrong.** Every question has two answers whose odds move against each other, and both gave an idea: a buy
  and a sale at the same moment. Only 51% of 815,228 ideas pointed the way that the odds had moved. Coin names were also
  found inside other words, so a question about "presidential" elections was one about the coin TIA.
- **Put right, it still earns nothing.** After odds that moved by 2 points or more, the coin went on by 0.13% in 24 hours
  (-0.04% to +0.33%), after 5 points or more it turned back by 0.19% (-0.43% to +0.06% in the direction of the odds).
  The costs of a trade are 0.19%.
- **The odds follow the price.** In 94% of the cases the coin had moved the same way in the same ten minutes.

**Large trades**, 218,522 trades above $100,000 in Bitcoin, Ether and Solana on Binance's spot market, the largest there
is, on 79 days from October 2024 to November 2026:

| Later | The price in the direction of the trade |
|---|---|
| 1 hour | -0.01% (-0.02% to +0.01%) |
| 10 hours | -0.01% (-0.04% to +0.02%) |
| 24 hours | -0.03% (-0.09% to +0.03%) |

Trades above $1,000,000 did no better (-0.02% after an hour, -0.06% to +0.03%). On Crypto.com, where the bot looked, such
trades hardly ever happen: one in the 1,482,152 trades of two whole days (18 November and 16 December 2026).

Both were taken out. The practice account for [Polymarket's rewards](polymarket-rewards.md) has nothing to do with them
and stays.

## Options traders (28 December 2026)

The bot adds up large option trades of the last 24 hours in Bitcoin and Ether on Deribit, the largest crypto exchange for
options. Bought calls and sold puts are bets on a higher price, the others on a lower one. If at least 65% of the money went
one way, that is an idea. A trade counts from $10,000, and if it is large beside the contracts that are open. Deribit
publishes all past trades, so this was tested on 764 days, 21 November 2024 to 24 December 2026, and 14.9 million trades.
It does not publish how many contracts were open at the time. In their place the test took all contracts that had been
bought and sold in large trades until then. On 27 December 2026, when both were known, that gave the same answer for 203 of
213 trades.

| Reading | Trades | Result per trade after costs |
|---|---|---|
| The rule of the bot | 683 | -0.11% (-0.28% to +0.08%) |
| The same, without a look at the open contracts | 260 | -0.31% (-0.55% to -0.06%) |
| Only trades from $100,000 | 252 | -0.25% (-0.55% to +0.05%) |
| All trades, each by how much its price moves with the coin | 1,824 | -0.18% (-0.30% to -0.06%) |

Each trade was closed as the bot would have: at 2.5% loss, at 7% gain, or after 18 hours. Costs are 0.19%.

- **The lean says nothing about the next day.** 24 hours later the coin had moved 0.07% that way (-0.11% to +0.25%).
- **Very clear leans did better, but that is no proof.** With a confidence of 0.60 or more, which is the case in 3% of all
  hours, the coin went 0.71% that way in 24 hours (+0.14% to +1.34%). Traded as above, with their stops, these 152 ideas
  still lost 0.08% each (-0.41% to +0.30%). Sixty such numbers were compared, so a few lie this far from zero by luck alone.
  The [signal recorder](signal-recorder.md) writes down every lean, so new ones can decide this.

So these ideas stay on paper. Until this test the lean also made other ideas in Bitcoin and Ether weaker by 30% when it was
against them, and up to 30% stronger when it was with them. Both went out: now it is only noted.

The test also showed three faults of the scanner, all repaired: after a start it knew only the last 500 trades instead of
24 hours, with more than 500 large trades in a day it forgot the largest ones, and if Deribit did not say how many contracts
were open, every trade counted as a new bet.

## Ideas from TradingView and other sites (1 January 2027)

Thirty ideas, with the costs that Hyperliquid charges. Their rules were taken as published or written down first, and
nothing was tuned. One passed: the [index dip buyer](index-dip-buyer.md). The others:

| Idea | Tried on | Result after costs |
|---|---|---|
| 15 well-known TradingView scripts with their own settings: SuperTrend, UT Bot, Squeeze Momentum, WaveTrend, Chandelier Exit, Hull Suite, Range Filter, SSL Channel, QQE MOD, Ichimoku, Nadaraya-Watson Envelope, Trendlines with Breaks, Smart Money structure breaks, Bollinger with RSI, Lorentzian Classification | 14 coins, 2020 to November 2026 | 1-hour candles: all 15 lost, 17% to 93% a year since 2023. 4-hour candles: 14 lost. Daily candles: the best, Trendlines with Breaks, fell by up to 50%, and among 90 tries such a result can be luck |
| Following trends in the 20 most traded coins ([a paper of April 2025](https://concretumgroup.com/catching-crypto-trends-a-tactical-approach-for-bitcoin-and-altcoins/)) | 2021 to November 2026 | +5.8% a year until 2023, +0.8% since then, -0.1% since the paper |
| Grid bots, and bots that buy more the deeper it falls | Bitcoin, Ether, Solana, 2020 to 2026 | Like holding the coin with part of the money, with falls of 37% to 95% |
| Pairs of coins that move alike | The 50 most traded, 2020 to 2026 | -10% a year until 2023, and -8% since then |
| Bitcoin from 21:00 to 23:00 UTC | 2020 to 2026 | It rose by 0.06% a day since 2023, and the costs are 0.19% |
| Day trading after two papers of 2023 and 2024 | S&P 500 and Nasdaq-100, since each paper | Opening range: -24% a year in one and -11% in the other. Momentum during the day: -4% and +3% |
| The turn of the month | S&P 500 and Nasdaq-100, since 2009 | +1.7% and +3.3% a year, which luck can do |
| Held only overnight | S&P 500 and Nasdaq-100, since 2013 | -6.5% and -3.2% a year |
| Held above the 200-day average | S&P 500 and Nasdaq-100, since 2013 | +2.9% and +9.9% a year, with falls of 27% and 24% |
| Trends of 12 months in 13 markets, from stocks to gold and currencies | Since 2013 | +1.2% a year, with a fall of 28% |
| What stock markets on Hyperliquid did on the weekend goes on, or comes back, on Monday | 29 weekends of 2026 | Neither, as far as 29 weekends can tell |
| The same stock in two places on Hyperliquid, for the difference in funding | 18 pairs, up to 120 days | -0.5% |
| The crash buyer's rule on US stocks | 2013 to September 2026 | 56 trades in all. With the crash buyer's costs they lost 0.25% each before 2020, and 0.89% since then |

## Limits

- Prices and funding are from Binance USD-M futures, because Hyperliquid's API only serves
  the last 5,000 candles. Its prices, funding and liquidity differ, most of all for small coins. Stock indices and
  stocks were tried on the prices of US funds and shares.
- Fills do not depend on order size, and every fill is a taker fill.
- What copy trading, the options scanner and the LLM filter really said can only be checked on what the
  [signal recorder](signal-recorder.md) has kept since it was switched on.
- `src/backtest/backtester.py` (golden-wallet fills) and the dated research studies in
  `src/backtest/` keep their own code. Their results are not comparable with this check.
