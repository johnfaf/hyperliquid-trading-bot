# Crash buyer

Buys market-wide crashes and sells a day later. It is the only strategy in this repository
that passes the [strategy check](strategy-check.md). **It trades paper money only: it contains
no code that can send an order.**

## The rule

Once a minute it compares each price with its own average over the last hour.

| | |
|---|---|
| Buy when | Bitcoin is at least 2 normal hourly moves below its average, **and** a coin is at least 6 of its own normal moves below its average |
| Coins | The 20 most traded on Hyperliquid, by median daily volume over 30 days |
| Size | 2.5% of the account per coin, one position per coin, so never more than half of the account |
| Sell | After 24 hours |
| Loss limits | Down 15% from the start: half-size buys. Down 30%: sell everything and stop for good |

A normal move is the standard deviation of hourly returns over the last 30 days. In late 2026
that means Bitcoin about 1% below its hourly average and most large coins 4% to 6% below theirs.

The idea is that forced selling in a crash pushes prices too low for a few hours. A coin that
crashes while Bitcoin is calm is left alone: those often keep falling, some by over 90%. There is
no stop-loss, because it would sell into the same crash: in the tests every stop from 5% to 50%
lowered the return, and a 5% stop wiped it out. The small size limits the loss instead.

## Evidence (25 December 2026)

The two thresholds were picked on 2020 to 2022 and then tried on 2023 to November 2026. All 474
coins that were ever among the 50 most traded are included, 87 of which no longer trade.

| Repository's own check, 5-minute prices, 0.15% slippage per side | 2020 to 2022 | 2023 to Nov 2026 |
|---|---|---|
| Return | +51% | +86% |
| Trades, and share won | 428, 69% | 445, 74% |
| Return at double costs | | +78% |
| Random copies that did as well, of 4,000 | | 0 |

A stricter replay used 1-minute prices, bought a full minute after the signal, and started an
account on the first day of each of 72 months. Each account ran for one year:

| | Average | Middle | Worst | Years that lost money |
|---|---|---|---|---|
| As above | +20% | +19% | -18% | 18% |
| Buying and selling each cost 0.5% more | +15% | +12% | -20% | 31% |
| Buying 14 minutes after the signal | +14% | +11% | -17% | 21% |

By calendar year: 2020 +19%, 2021 +57%, 2022 -16%, 2023 +20%, 2024 +31%, 2025 +5%, 2026 +12%
to November. The lowest point any account reached was 25% below its start.

The same trades at Binance spot prices gave similar results, so this is not a quirk of futures.
The bot's own code was replayed through all 196 crash days and made 98% of the same trades.

**Tried and rejected:** the mirror image, selling market-wide spikes (lost money from 2023); buying coins
that crash alone; the weekly trend rule (made money, but 11% of random dates did as well);
long/short portfolios on trend, momentum and funding across 50 coins (failed from 2024); hedged funding on
coins that can be hedged (about 5% a year, and nothing in 2026).

## What could still go wrong

- **These are Binance prices.** What it costs to trade on Hyperliquid in the middle of a crash is
  unknown. The paper account prices every fill from Hyperliquid's live order book to find out.
- The condition that Bitcoin must be falling too, and the 24-hour hold, were settled after seeing
  both periods. Every variant tried made money in both, but no data is left that is completely unseen.
- Results come from 16 to 38 crash days a year. The longest wait between two was 109 days.
- In a long bear market it loses: a crash can continue the next day, as in May 2022 (-11% in one day).
- **Server cost decides whether it pays.** On $2,000, $20 a month is 12% a year: 47% of the one-year
  accounts then lost money. With $5 a month it was 26%.

## Run it

The main bot runs it in the background, in an account of its own. There is nothing to start.

To save the cost of a large server, run it alone. It needs no keys, about 80 MB of memory and
two packages:

```bash
pip install requests numpy
```

```bash
python -m scripts.crash_buyer run
```

It needs about six minutes after a start to load history. Keep it running with systemd, for example:

```ini
[Unit]
Description=Crash buyer (paper)
After=network-online.target

[Service]
WorkingDirectory=/opt/hyperliquid-trading-bot
ExecStart=/usr/bin/python3 -m scripts.crash_buyer run --file /var/lib/crash-buyer/account.sqlite3
StateDirectory=crash-buyer
DynamicUser=yes
Restart=always

[Install]
WantedBy=multi-user.target
```

See how it is doing:

```bash
python -m scripts.crash_buyer status
```

The account file sits beside the bot's database (`bot.db` gives `bot.crash_buyer.sqlite3`) unless
`--file` says otherwise, so use the same `--file` for both commands. The off-host capture and VPS
rollout backups include it. A new file starts a new account.

| Variable | Default | |
|---|---|---|
| `CRASH_BUYER_ENABLED` | `true` | Run it inside the main bot |
| `CRASH_BUYER_BALANCE` | `2000` | Starting balance of a new account; at least 1200, so half-size buys still reach the $10 minimum after losses |

## Before using real money

Wait for at least three crash days, then look at `status`:

1. **Order books cost** should be under 0.65% per side. The tests still made money at that cost.
2. Trades should appear on days when the whole market fell, and at no other time.

A handful of trades cannot prove or disprove the edge itself; that evidence is the history above.

## Check the rule again

With the coins you download (include ones that no longer trade, or the result looks too good):

```bash
python -m scripts.strategy_check download --coins BTC,ETH,SOL,XRP,DOGE,BNB,ADA,LINK,AVAX,LTC,BCH,DOT,TRX,ATOM --from 2020-10 --to 2026-11
```

```bash
python -m scripts.strategy_check run --strategies crash_buyer --holdout 2023-01-01
```
