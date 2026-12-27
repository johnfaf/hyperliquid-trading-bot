# Entry rules

Every idea of the bot passes a list of checks before a trade opens. Many of them look at the price alone: "no
short in a rising market" and the like. This page says which of those rules the bot uses, whether they earned
their place on real prices, and what was changed because of it on 26 December 2026.

## The rules

1. **Each coin is judged by its own market phase, never by the market as a whole.** A coin without a trend of
   its own did not follow the others.
2. **Not against the coin's own trend**, once the detector is 60% sure of it. A clear lean of options traders
   (conviction from 70%) may go against it.
3. **After a steep fall no short, but a long is allowed**, even against the trend. Steep is more than 3.5% below
   the average of the last 20 hours.
4. **Trend followers rest while the coin has no trend, and buyers of a dip rest while it has one**, once the
   detector is 55% sure. The steep fall is the exception here too.
5. A market score above 0.3 makes a long surer and a short less sure.

Only the size of a trade still depends on the market as a whole.

Before, these rules refused a long in 44% of all hours and a short in 44%. In 83% of all hours one of the two was
forbidden, whatever the idea. Today it is 14%, 19% and 33%.

## What the prices say

14 coins, 5 January 2020 to 30 November 2026, 820,750 finished hours. For each one the check works out what the bot
would have seen, and what a trade opened there had made 6 and 24 hours later. Results are averages in basis points
(100 = 1%) after 15 for costs. "Others" are the entries on the same side that the rule does not touch.

| Today | Entries | Share of hours | After 6 h | Others | After 24 h | Others | t | Worse in |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| refused | Short against the coin's own uptrend | 14.1% | -28 | -18 | -52 | -29 | -2.1 | 2 of 3 |
| refused | Long against the coin's own downtrend, no steep fall | 13.6% | -19 | -9 | -17 | +6 | -2.3 | 3 of 3 |
| allowed | Long against the coin's own downtrend after a steep fall | 4.4% | +5 | -11 | +96 | -2 | +4.1 | 0 of 3 |
| refused | Short after a steep fall | 5.1% | -34 | -18 | -136 | -27 | -4.8 | 3 of 3 |
| refused | Long trend follower while the coin ranges | 40.2% | -11 | -4 | -14 | +13 | -3.1 | 3 of 3 |
| refused | Long breakout while the coin ranges | 23.9% | -14 | -2 | -29 | +26 | -4.3 | 3 of 3 |
| refused | Long reversal while the coin trends, no steep fall | 41.8% | -17 | +0 | -17 | +45 | -5.1 | 3 of 3 |
| refused | Short reversal while the coin trends | 62.2% | -29 | -18 | -60 | -14 | -3.5 | 3 of 3 |
| refused | Short trend follower while the coin ranges | 28.7% | -16 | -18 | -32 | -39 | +0.7 | 2 of 3 |
| refused | Short breakout while the coin ranges | 16.0% | -13 | -25 | -33 | -52 | +1.6 | 0 of 3 |
| less sure | Short with a market score above 0.3 | 1.3% | -71 | -19 | -110 | -32 | -1.8 | 2 of 3 |
| surer | Long with a market score above 0.3 | 1.3% | +41 | -11 | +80 | +2 | +1.8 | 1 of 3 |
| dropped | Long with a market score below -0.3 | 1.8% | +17 | -11 | +185 | -1 | +5.3 | 0 of 3 |
| dropped | Short while the big coins trend up | 12.3% | -25 | -18 | -38 | -32 | -0.5 | 2 of 3 |
| dropped | Long while the big coins trend down | 13.6% | -9 | -11 | +20 | -0 | +1.6 | 1 of 3 |
| dropped | Short while most coins trend up | 14.3% | -21 | -19 | -34 | -32 | -0.1 | 1 of 3 |
| dropped | Long while most coins trend down | 19.2% | -11 | -11 | +12 | +0 | +0.8 | 0 of 3 |
| dropped | Long breakout while most coins range | 34.0% | -8 | -3 | +1 | +19 | -1.2 | 3 of 3 |
| dropped | Short after a small rise without a trend | 19.7% | -17 | -20 | -21 | -35 | +2.7 | 0 of 3 |
| dropped | Long after a small fall without a trend | 16.7% | -12 | -10 | +2 | +3 | -0.1 | 1 of 3 |
| dropped | Short after a small rise of the big coins | 10.2% | -13 | -20 | -13 | -35 | +2.3 | 0 of 3 |
| dropped | Long after a small fall of the big coins | 8.9% | -15 | -10 | +8 | +2 | +0.6 | 1 of 3 |
| dropped | Short with an RSI below 22 outside a downtrend | 0.5% | -3 | -19 | -12 | -33 | +1.3 | 2 of 3 |
| dropped | Long with an RSI above 78 outside an uptrend | 0.9% | -14 | -11 | +0 | +3 | -0.2 | 2 of 3 |
| dropped | Short near the lower band, no steep fall | 6.6% | -14 | -19 | -18 | -28 | +1.5 | 1 of 3 |
| dropped | Long near the upper band | 8.8% | -5 | -11 | +12 | +2 | +1.2 | 1 of 3 |
| dropped | Short while other exchanges lean long | 16.5% | -22 | -19 | -40 | -31 | -0.7 | 2 of 3 |
| dropped | Long while other exchanges lean short | 19.8% | -3 | -13 | +24 | -3 | +2.3 | 0 of 3 |
| dropped | Long while longs pay a high funding rate | 5.5% | +2 | -11 | +76 | -2 | +2.5 | 1 of 3 |
| dropped | Short while a rise above the 24-hour average is fresh | 43.4% | -22 | -17 | -31 | -34 | +0.6 | 0 of 3 |
| not built | Long more than 3.5% above the 20-hour average | 5.4% | +16 | -12 | +56 | -0 | +2.6 | 1 of 3 |

- **A rule against an entry is right when its entries did worse than the others.** `t` says how clear that is:
  below -2 is more than chance explains, above +2 means the rule was the wrong way round. All coins move together,
  so a whole week counts as one observation.
- "Worse in" splits the years into 2020-2021, 2022-2023 and 2024-2026. A rule that holds in all three is worth more
  than one that lives from a single crash.
- "Share of hours" is how often the rule applies. For breakouts, reversals and trend followers it is the share of
  the hours in which such an idea comes up.
- `refused`, `less sure`, `surer` and `allowed` are what the bot does today. `dropped` was a rule until December 2026.
  `not built` was only looked at.

## What changed

- **"Long against the trend" mixed two opposite effects.** Slightly below the average such longs did clearly worse,
  after a steep fall clearly better. Now only the first is refused.
- **The whole market no longer refuses anything.** Two of three big coins moving one way, or most coins, stopped the
  other side for every coin. The refused entries did as well as the rest.
- **A small move is not a trend.** 0.3% in some hours, in a market the detector itself called "ranging", stopped one
  side for a third of the time. The refused shorts did better than the others.
- **RSI, Bollinger band, the lean of other exchanges and a high funding rate** refused or shrank entries that were no
  worse. A low market score made longs less sure, although they did far better just then: it follows sharp falls.
- **"The price just rose above its 24-hour average"** is true in 43% of all hours. The [price watch](paper-watch.md)
  refused every short then, which did as well as the others a day later.
- **For shorts it makes no clear difference whether trend followers rest.** They rest because their longs should.
- **The arena's vote** was no price rule, but went the same way: it never looked at the coin, took 11% to 31% off the
  confidence of every approved trade and refused every long at a market score of -0.4.

## Repeat it

The download takes some minutes, the check a few seconds.

```bash
python -m scripts.strategy_check download --coins BTC,ETH,SOL,DOGE,XRP,ADA,AVAX,LINK,LTC,BNB,DOT,BCH,ATOM,TRX --from 2020-01 --to 2026-11
```

```bash
python -m scripts.check_entry_rules
```

With `--json src/ui/v2/entry_rules.json` it also renews the numbers on the dashboard. A test keeps them and this
page the same.

## Limits

- **This is no proof of a profit.** Rules like these sort out entries that are worse than average, and the average
  entry earns nothing after costs: a long made +3 after 24 hours, a short -33. An idea still has to be good by itself.
  The one strategy that passed the [strategy check](strategy-check.md) is the [crash buyer](crash-buyer.md).
- The rules were chosen on the same prices that are shown here. Only prices from December 2026 on can say whether they
  still hold. The dashboard page Refusals checks that for the bot's own ideas, some hours after each refusal.
- All 14 coins still trade today, so coins that went to nothing are missing. That makes longs look better than they were.
- Prices and funding are from Binance futures, as in the strategy check.
