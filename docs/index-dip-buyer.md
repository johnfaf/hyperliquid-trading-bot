# Index dip buyer

Buys falls of the S&P 500 and the Nasdaq-100 when the US stock market closes, and sells a day or a few days later.
On Hyperliquid both are markets that never close, run by the company trade.xyz. After the
[crash buyer](crash-buyer.md) it is the second strategy in this repository that passes the
[strategy check](strategy-check.md). **It trades on paper only:** prices, order books, fees and funding are real, but
there is no key and no code that could send an order. The [joint account](joint-account.md) shows what both earn together.

## The rules

Every trading day at the close, 16:00 in New York, it looks at the prices of that day.

| Rule | Buys when | Sells | Published by |
|---|---|---|---|
| Weak close | The day ends in the lowest tenth of its range | At the next close | [Pagonidis, 2013](https://www.naaim.org/wp-content/uploads/2014/04/00V_Alexander_Pagonidis_The-IBS-Effect-Mean-Reversion-in-Equity-ETFs-1.pdf) |
| Dip in a rise | The 2-day RSI is below 10 while the price is above its 200-day average | At the first close above the 5-day average | [Connors, 2008](https://chartschool.stockcharts.com/table-of-contents/trading-strategies-and-models/trading-strategies/rsi-2) |
| Falling Monday | The first trading day of a week ends lower than the day before | At the next close | [Hanna, 2012](https://www.moneyshow.com/articles/daytraders-29311/) |

| | |
|---|---|
| Size | A third of the account for every rule that buys. Several at once share what is free, so it never holds more than the account and never borrows |
| Hand-over | If one rule ends while another begins in the same market, the position stays and passes to the new rule. That saves the costs of selling and buying |
| Fee | An order costs 0.009% today. It looks every hour and before every buy, and buys nothing above 0.03% |
| Loss limits | Down 15% from the start: half-size buys. Down 30%: sell everything and stop for good |

The idea is that after a fall many sell in a hurry, and that part of it comes back within days. That holds for large
stock indices. It did not hold for coins, bonds and oil.

## Evidence (1 January 2027)

Hyperliquid has had these two markets only since October 2025 and March 2026. So the rules were tried on the funds SPY
and QQQ, which follow the same indices. They were taken as published. The prices of the latest of the three studies end
on 12 May 2013, so only what came after that counts as unseen. Costs are 0.009% fee and 0.01% slippage for every order,
and 5.5% a year of funding for what is held. The check was told that 30 strategies had been looked at, which raises its bar.

| Strategy check, daily prices | 2003 to May 2013 | May 2013 to 2026 |
|---|---|---|
| Return | +103%, or 7.1% a year | +140%, or 6.6% a year |
| Largest fall | 10% | 12% |
| Trades, and share won | 1,017, 60% | 1,290, 61% |
| Average trade after costs | +0.23% | +0.23% |
| Return at double costs | | +107%, or 5.5% a year |
| Random copies that did as well, of 2,400 | | 0 |

By calendar year: 2003 +12%, 2004 +9%, 2005 -3%, 2006 -1%, 2007 +2%, 2008 +26%, 2009 +18%, 2010 +7%, 2011 -1%, 2012 +5%,
2013 +5%, 2014 +4%, 2015 0%, 2016 +4%, 2017 +9%, 2018 +2%, 2019 +5%, 2020 +36%, 2021 +7%, 2022 -1%, 2023 +5%, 2024 +14%,
2025 +5%, 2026 +4%. This repeats it with fresh prices, in about a minute:

```bash
python -m scripts.index_dip_buyer check
```

More tests:

| Test | Result |
|---|---|
| Closing prices from another source, until September 2026 | 6.3% a year since May 2013. Of all 3,349 ways to move the trades to other dates 2 did as well, which is 0.06%, and 0.17% are allowed. The check tries dates at random and stops at the second that does as well. It met both early and said FAIL |
| The bot's own code, led through every close since 2004 | The same trades as in the check, and gains within 0.3% a year of it |
| **The bot's own code on Hyperliquid's prices and funding, 20 September 2026 to 1 January 2027** | **-3.8% with 29 trades.** Since 2013 one in 18 stretches of that length was as bad |
| Hyperliquid's prices next to the funds | They move together day by day (correlation 0.998) and are usually 0.03% apart at the close |
| Ten country funds that nobody had looked at before | All ten made money, 2.5% a year on average |
| The 15 most traded US stocks of each year since 2013 | 4.6% a year |
| Bought shortly before the close, at the next opening, or an hour after it | About as good |

## What could go wrong

- **The gain is small, and it comes in bursts.** From 2013 to 2019 it was 3.6% a year. Without 2020 the whole time since
  May 2013 made 4.6% a year. 29% of all months lost money, the worst twelve months lost 5.4%, and the longest wait for a
  new best value was 17 months.
- **It pays only while the fee is low.** Both markets are in "growth mode", which takes 90% off the fee and can end. At
  the full fee of 0.09% only 1.8% a year is left, and a loss at double costs.
- **There is no stop-loss.** A day like 19 October 1987, when the S&P 500 lost 20%, could cost a fifth of the account. The
  worst day in the tests was -4.3%, on 20 November 2026.
- **It could still be luck.** It is the one that passed of 30 ideas tried on the same day. Its rules were fixed before
  anybody looked at their results, and all seven published rules of this kind together did about as well. Still, only
  what comes after 1 January 2027 is completely unseen.
- **Another company runs the markets.** trade.xyz chooses where their prices come from, and could halt or end them.

Since 2013 it held something on 31% of all days, and then on average 59% of the account.

## Follow it

The main bot runs it in the background with $2,000 of paper money. There is nothing to install: it starts with the first
version that has it. The dashboard shows the account, what each rule sees and every trade on the page **Index Dips**.
The same on the server:

```bash
sudo docker exec hyperliquid-bot python -m scripts.index_dip_buyer status
```

It decides once a day and buys on about 50 days a year, so most of the time it waits. If the bot was off at a close, it
sells late, and buys only until the next trading day opens. If the exchange does not answer, it asks again every minute,
and after five minutes the dashboard says so. The [email alarm](email-alarm.md) of the main bot tells you when it cannot
do its job.

- **After two or three months** you can see whether orders cost what the tests assume.
- **Whether the rules still earn money takes far longer.** It needs about 150 days with a buy, which is three years.

| Variable | Default | |
|---|---|---|
| `INDEX_DIP_BUYER_ENABLED` | `true` | Run it inside the main bot |
| `INDEX_DIP_BUYER_BALANCE` | `2000` | Starting balance of a new account, at least 500 |

Its account is a file beside the bot's database (`bot.db` gives `bot.index_dip_buyer.sqlite3`), and the backups of the bot
include it. Sell everything and stop for good:

```bash
sudo docker exec hyperliquid-bot python -m scripts.index_dip_buyer close
```

## Real money

Not possible: there is no code for it. Hyperliquid's test network does not have these two markets either, so it could not
even practise orders there. Before anybody builds it, the paper account has to show that costs are as low as in the tests,
and you have to read the [terms of trade.xyz](https://trade.xyz/terms). In January 2027 they exclude everybody in the USA,
Canada and the United Kingdom, in countries under sanctions, and wherever the law forbids such a market or asks for a
licence. A VPN is forbidden too.
