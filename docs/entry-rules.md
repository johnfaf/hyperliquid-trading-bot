# Entry rules

Every idea of the bot passes a list of checks before a trade opens. Many of them look at the price alone: "no
short in a rising market" and the like. Others look at [what past trades earned](#past-results) and at
[what a trade costs](#costs). This page says which of those rules the bot uses, whether they earned their place on
real prices, and what was changed because of it in December 2026.

**Since January 2027 an idea also has to come at a [good moment](coin-dip-buyer.md#the-main-account-uses-the-same-table).**
The rules on this page sort out the worst entries, but what they let through still lost about the costs. A good moment is
always a steep fall, and only 0.8% of all hours are one.

## The price rules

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

## Past results

The bot judges a source (a kind of strategy, a copied wallet, options traders) by the money its last
200 finished trades made, after costs, and only when there are enough of them:

| Finished trades | What the source may do |
|---|---|
| fewer than 30 | Trades of three quarters of the size, at most 4 a day |
| 30 or more | Full size, at most 8 a day |
| 30 or more, and they clearly lost money: the average is more than two standard errors below zero | Only one paper trade of half the size a day, so that it can prove itself again. With real money nothing |

All copied wallets together are judged the same way.

Before, about a dozen rules asked whether the last trades of a side, a source, a coin or a wallet had **won** 30% to 50%
of the time. The bot's target is further away than its stop, so only 34% to 40% of trades win, whatever the idea. After a
few dozen finished trades nearly every source and every side was "underperforming".

The test: 23 rebuilt strategies on the same 14 coins and years, in random groups of six, eight trades a day, at most
eight open at once. Each entry was marked with what a rule would have said just then. That made 1.2 million entries for the
first five rows and 0.8 million for the others; 38% of them won, and the average result was -14 after costs.

| Today | A trade is marked when | Share | Marked | Others | Difference | 90% range |
|---|---|---:|---:|---:|---:|---:|
| dropped | The last longs won less than 40% and lost money (longs only) | 48% | -15 | -15 | -0.2 | -6.7 to +6.6 |
| dropped | The last shorts won less than 30% and lost money (shorts only) | 19% | -14 | -12 | -2.0 | -11.9 to +7.6 |
| dropped | The source's last shorts did so (shorts only) | 29% | -10 | -13 | +2.8 | -2.4 to +7.8 |
| dropped | The coin's last shorts did so (shorts only) | 25% | -14 | -12 | -2.0 | -5.3 to +1.4 |
| dropped | The source has a low score, or its last ten trades lost money | 79% | -13 | -16 | +2.4 | -0.1 to +4.7 |
| dropped | Four of five of the last trades were on this side | 10% | -16 | -14 | -1.4 | -4.1 to +1.2 |
| dropped | The source was 15 points surer than its results | 44% | -14 | -15 | +0.9 | -0.4 to +2.1 |
| dropped | Similar trades lost money, but too few to be sure | 26% | -15 | -14 | -0.7 | -2.3 to +0.9 |
| kept | Ten or more similar trades lost money and won less than 35% | 25% | -18 | -13 | -4.8 | -6.8 to -2.7 |
| kept | A short in this coin lost money in the last six hours (shorts only) | 9% | -23 | -13 | -10.4 | -16.1 to -4.8 |

Only the last two found worse trades. A side, a source or a coin that just lost did as well as the others the next time.
And what the rules did together, in 60 such groups:

| Rules for past results | Ideas that became trades | Trades a day | Result of a trade |
|---|---:|---:|---:|
| none | 100% | 8.0 | -14.6 |
| until December 2026 | 27% | 2.4 | -13.6 |
| today | 75% | 6.2 | -13.9 |

The old rules refused three of four ideas, and what was left was not proven better (+1.1, -0.7 to +2.8). Today's rule
lets 2.6 times as many through at the same quality. It is a brake, not a guide: a source that keeps losing money has to
stop, but its loss does not say which trade comes next.

Since January 2027 paper trades go by the moment instead. These results come from trades with close stops and say nothing
about one that is held for a day, so they no longer stop or shrink it. With real money both would have to agree.

## Costs

An idea that knows nothing reaches a target twice as far away as its stop in one of three cases, and so loses just the
costs. The bot adds up the fees, the coin's own spread and the funding until the trade must close. When that is more than
a tenth of the way from the stop to the target, the idea is refused (`EV_GATE_MAX_COST_SHARE`): to earn anything it would
have to be right ten points more often than chance.

- **Large coins hardly ever fail.** Of 873,829 entries since 2020 the check would have refused 0.13%. Those made -18, the
  others -15 (difference -3.2, -6.4 to +0.5).
- **Thin coins do.** On 27 December 2026 it kept 34 of 176 coins out completely, among them INIT, whose spread alone costs
  2.8% there and back. Of the 40 most traded coins it refused 6% of the cases tried.

Before, this check asked for an expected gain, with the share of trades a source had won so far as its chance to win. That
fits no source with these stops and targets:

| Chance to win | Ideas refused | while the market ranges | Refused against the others | 90% range |
|---|---:|---:|---:|---:|
| 50%, assumed until 30 trades had finished | 1% | 2% | +5.2 | +1.3 to +9.1 |
| 45% | 38% | 74% | +0.7 | -1.7 to +3.1 |
| 40% | 48% | 92% | +0.8 | -1.7 to +3.3 |
| 35% | 54% | 95% | +0.8 | -1.8 to +3.3 |

So after 30 finished trades of a kind it would have refused half of all ideas, and nearly all of them in a calm market,
although they did as well as the rest.

**Paper trades pay the real spread now.** The paper account made the price 0.01% to 0.05% worse in every coin, although
that is not enough in four of five, and trades of copied wallets, options and the Arena were booked at the middle price.
Their earlier results look better than they were.

## Limits

- **This is no proof of a profit.** Rules like these sort out entries that are worse than average, and the average
  entry earns nothing after costs: a long made +3 after 24 hours, a short -33. An idea still has to be good by itself.
  Only the [crash buyer](crash-buyer.md) and the [index dip buyer](index-dip-buyer.md) passed the
  [strategy check](strategy-check.md).
- The rules were chosen on the same prices that are shown here. Only prices from December 2026 on can say whether they
  still hold. The dashboard page Refusals checks that for the bot's own ideas, some hours after each refusal.
- All 14 coins still trade today, so coins that went to nothing are missing. That makes longs look better than they were.
- Prices and funding are from Binance futures, as in the strategy check.
- Past results and costs were tested with rebuilt strategies, because ideas of copied wallets and options traders are only
  recorded [since December 2026](signal-recorder.md).
