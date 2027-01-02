# Coin dip buyer

Buys a coin after a deep fall and sells it a day later. In January 2027 all kinds of decisions of the main bot were
measured on real prices since 2020. Only one kind of moment paid, and this account trades just that. The
[main account](#the-main-account-uses-the-same-table) goes by the same table now.

**It did not pass the [strategy check](strategy-check.md), so it trades on paper only:** prices, order books, fees and
funding are real, but there is no key and no code that could send an order.

## The rule

At every full hour it looks at the 50 most traded coins on Hyperliquid and asks two questions: how far is the price from
its average of the last 20 hours, and how much has it changed within a week? A table says what a buy at such a moment
brought within the next 24 hours, on average since 2020 and after costs. It buys when that is at least 1.5%. Today that
means:

| The price is below its 20-hour average by | and within a week it |
|---|---|
| at least 7% | fell by 30% or more, or rose by 30% to 60% |
| at least 10% | did one of these, or rose by 15% to 30% |

| | |
|---|---|
| Size | 2.5% of the account for each coin and at most 20 coins, so never more than half of the account. The best moments first |
| Sell | After 24 hours. If that is a good moment as well, it keeps the coin for another day and saves the costs |
| Loss limits | Down 15% from the start: half-size buys. Down 30%: sell everything and stop for good |

The idea is that of the [crash buyer](crash-buyer.md): when many have to sell at once, the price falls too low for some
hours. There is no stop-loss, because it would sell into the same fall.

## Evidence (2 January 2027)

473 coins that were ever among the 50 most traded on Binance, every hour from January 2020 to November 2026, 2,841,901 in
all. Coins that no longer trade are included. Buying and selling costs 0.19%, and funding is the real one. For each year
the table was made from the years before it, as if it had been used at the time:

| The table said | Share of the hours | What a buy brought within a day | Won |
|---|---:|---:|---:|
| less than 0% | 77.0% | -0.24% | 45% |
| 0% to 1% | 20.3% | -0.04% | 47% |
| 1% to 1.5% | 1.0% | +0.95% | 53% |
| **1.5% or more: it buys** | 1.7% | **+2.43%** | 57% |

As an account with the size and the limits above:

| Strategy check | Coins that Hyperliquid had | All coins |
|---|---|---|
| First period | May 2023 to 2024: +70%, largest fall 10% | 2021 to 2023: +192%, largest fall 28% |
| **Second period** | 2025 to November 2026: **+26%**, largest fall 16% | 2024 to November 2026: **+92%**, largest fall 22% |
| Trades there, and share won | 862, 57% | 2,622, 51% |
| Average trade after costs | +1.09% | +0.93% |
| The same at double costs | +21% | +69% |
| Random directions that did as well | 2 of 213 | 2 of 172 |
| Random dates that did as well | 2 of 100 | 8 of 100 |
| Result | **FAIL** | **FAIL** |

**Why it fails:** 20 versions of the rule were tried, and the best of 20 can look good by luck. So only 1 of 400 random
copies may do as well, and it was about 1 of 100. For a rule that was tried just once, 1 of 20 would be allowed.

By calendar year, with the coins that Hyperliquid had: 2023 from May +12%, 2024 +52%, 2025 +16%, 2026 until November +9%.
With all coins: 2021 +156%, 2022 -6%, 2023 +22%, 2024 +43%, 2025 +12%, 2026 +20%.

More tests:

| Test | Result |
|---|---|
| **Hyperliquid's own hourly prices, 14 June 2026 to 2 January 2027** | **+0.1% with 154 trades**, largest fall 7%. Until November +1.8%. December, the only month that none of the choices above had seen, lost 1.7% |
| Hyperliquid's own prices every four hours, September 2024 to 1 January 2027 | +53%, largest fall 13%, 927 trades |
| Bought an hour late, or three | +28% and +24% in the second period instead of +26% |
| With 0.3% slippage for each order instead of 0.05% | +13% |
| With a stop-loss 5%, 10% or 25% away | +0.5%, +1.0% and +1.8% for each buy instead of +2.4% |
| The same coin bought again within a week | No worse than the first time |
| The bot's own code, led through four stretches of 2021 to 2026 | The same trades and the same result, to the cent, as a second program written for this test |

This repeats the check. It downloads 600 MB once, and then takes about a quarter of an hour. Run it on another computer
than the bot, because both would share one limit for requests to Hyperliquid.

```bash
python -m scripts.coin_dip_buyer check
```

## What could go wrong

- **It may not work any more.** In the test a trade brought 2.75% on average until 2024 and 1.09% since then. On
  Hyperliquid's own prices of the last half year it was about nothing.
- **It may have been luck.** See above: it fails the strict check.
- **It buys what others run from.** LUNA lost 94% in a day in May 2022. With 2.5% in each coin that cost 2.4% of the account.
  Many coins falling on together is worse: the 20 buys of 10 October 2025 cost 8%, those of 10 May 2022 14%.
- **It holds the same coins as the crash buyer** when a crash comes: after four of five buys of the crash buyer, this one
  bought within a day too. Whoever gives both real money one day has to count them together.

## The main account uses the same table

The main account gets its ideas from strategies and trades of other wallets and from options traders. What its rules
allowed and refused until December 2026, measured in every hour since 2020:

| | Brought within a day, after costs |
|---|---:|
| Buys that were allowed | -0.10% |
| Buys that were refused, against the coin's trend | -0.32% |
| Short trades that were allowed | -0.15% |
| Short trades that were refused, against the coin's trend | -0.32% |
| Short trades that were refused, after a steep fall | -0.97% |
| Buys after a steep fall, which were allowed | +0.60% |
| The same buys with the stop and the target that the bot used | -0.28% |

**Refusing was right, but what it let through lost money too.** The one kind of trade that paid was lost to a stop that was
too close: at most 2.5% away, and after a steep fall about four of five coins get there within the day.

So two things changed in January 2027:

1. **Only good moments.** An idea passes when such a trade brought at least 1.5% within a day, on average since 2020. For
   buys that holds in 0.8% of all hours, for short trades never: their best moment brought 0.9%. **The main account trades
   rarely now, and that is meant to be.**
2. **Held for a day.** What passes is bought without borrowed money and sold after 24 hours. Its stop is 25% away, as a last
   resort.

At a good moment the paper account no longer asks how often the source was right or how sure it is. Those numbers come from
trades with close stops and say nothing about this kind. With real money both would have to agree. A copied trade still ends
when its wallet ends it, and copying still pauses after losses.

The refused ideas are played to their end on real prices as before. The dashboard page **Refusals** shows whether the rule
"No good moment" was right.

## Follow it

The main bot runs it in the background with $2,000 of paper money. There is nothing to install. After the first start it
loads prices for about an hour. The dashboard page **Coin Dips** shows the account, the coins closest to a buy, every trade
and the whole table. The same on the server:

```bash
sudo docker exec hyperliquid-bot python -m scripts.coin_dip_buyer status
```

**Most of the time it waits.** With today's table it would have bought on 98 days of 2024, on 137 days of 2025 and on 48 days
of 2026 until November. Once nothing happened for 83 days, and on other days it bought 20 coins. If the exchange does not
answer, it asks again every minute. The [email alarm](email-alarm.md) tells you when it cannot do its job.

Whether it earns money takes years to see: 150 days with a buy if it goes on as since 2023, and 500 if it goes on as since
2025.

| Variable | Default | |
|---|---|---|
| `COIN_DIP_BUYER_ENABLED` | `true` | Run it inside the main bot |
| `COIN_DIP_BUYER_BALANCE` | `2000` | Starting balance of a new account, at least 500 |
| `FIREWALL_MOMENT_RULE_ENABLED` | `true` | Let the main account trade at good moments only. `false` brings back the rules of December 2026 |

Its account is a file beside the bot's database (`bot.db` gives `bot.coin_dip_buyer.sqlite3`), and the backups of the bot
include it. Sell everything and stop for good:

```bash
sudo docker exec hyperliquid-bot python -m scripts.coin_dip_buyer close
```

## Real money

Not possible: there is no code for it, and the evidence is not good enough. The crash buyer trades the strongest part of
the same effect, passed the strict check, and is the one that [may use real money one day](crash-buyer.md#real-money).
