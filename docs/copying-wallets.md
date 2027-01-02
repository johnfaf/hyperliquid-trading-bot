# Copying wallets: how it works and whether it pays

**Short answer: it does not pay.** On average a copy lost 0.34% after costs, about what the costs are. Choosing the
wallets by their earlier copies made the loss smaller, not a profit. So copying stays on paper, where it costs nothing
and collects results. `COPY_TRADER_ENABLED=false` switches it off.

## How the bot chooses

1. **Once a day** it reads the exchange's leaderboard, about 50,000 wallets. It keeps those that trade as much as a
   person can (between half and 40 times their account a month), hold $10,000 or more, and have made money over their
   whole life. In December 2026 those were about 2,200.
2. It looks at the 500 (`MAX_TRACKED_TRADERS`) that earned most for each dollar traded: what they hold, and every trade
   of the last 60 days. Wallets that trade like a machine are sorted out.
3. For the rest it works out what copying them would have paid: the same amount of money in every position that the
   wallet opened and finished, with our fees and worse prices, 0.15% on each side.
4. It copies the best of those with at least 10 (`TRADER_MIN_CLOSED_TRADES`) finished positions and a profit in that
   test. The minute scan watches the first 10 (`COPY_TRADER_SCAN_TOP_N`), a live feed the next 10.

A copy opens when the wallet goes into a coin. Since January 2027 that also has to happen at a
[good moment](coin-dip-buyer.md#the-main-account-uses-the-same-table), and the copy is held for up to a day. When the bot
looks at a wallet for the first time (after a start, or when the daily search has found it), it treats what the wallet
already holds the same way. Each scan opens only the best new copy (`COPY_TRADER_MAX_NEW_TRADES_PER_CYCLE`); the others
are not offered again. A copy closes at the bot's own stop, target or time limit, or when the wallet closes or halves its
position. The Traders page shows the test of every wallet, and you can leave one out by hand.

## What the test showed

900 wallets, drawn at random from the 2,200, with their public trades of the 60 days to 27 December 2026. 613 of them
opened something that could be copied. Every copy went in at the next full hour. The range in brackets holds the true
average nine times out of ten.

| Copies | Wallets | Copies | With the bot's exits | With the wallet's own exits |
|---|---|---|---|---|
| All | 613 | 9,983 | −0.34% (−0.41 to −0.26) | −0.45% (−0.68 to −0.21) |
| The wallet's earlier copies had paid | 118 | 1,747 | −0.18% (−0.36 to −0.02) | −0.46% (−0.91 to −0.03) |
| They had lost | 183 | 4,547 | −0.32% (−0.42 to −0.21) | −0.07% (−0.43 to +0.33) |
| Fewer than 10 earlier copies | 611 | 3,689 | −0.39% (−0.50 to −0.28) | −0.66% (−1.05 to −0.26) |

- The costs of a copy are 0.30%. So before costs the trades of other people are worth about nothing.
- Wallets whose earlier copies had paid did 0.18% better than the others (−0.01 to +0.36). That is not certain: one half
  of the sample showed it clearly, the other half not at all.
- The bot's exits did no worse than the wallet's own, and no worse than wider stops or more time.
- The wallets were chosen on the last day, among those that had made money by then. So these numbers are too good rather
  than too bad.
- Going in late is no worse than going in with the wallet. Copies of what the wallets already held at noon of each day
  lost 0.22% (−0.26 to −0.17), although half of those positions were more than 140 hours old.

`python -m scripts.check_wallet_copies` draws new wallets and makes this table again. It takes about 45 minutes.

## What was tried and taken out

- **Copying a position again for as long as the wallet holds it.** The bot used to offer every open position of its
  best wallets in every trading cycle, so after each stop it went back in. That made five times as many copies and lost
  0.36% with each. With the wallets that had paid it was worse still: 0.44%, against 0.18% for going in once.
- **Choosing by last week's profit, by how often a wallet wins, or by its profit since it started.** None of them had
  anything to do with what later copies earned. Last week's profit pointed the wrong way in one half of the sample.
- **Counting positions that are still open** at the price of the day. Then the test says nothing about later copies.
- **The 2,000 busiest wallets.** They are market makers and machines that turn their account over hundreds of times a
  month. For people the past helps little too: over two years of weekly results, no number about 120 such wallets said
  which of them would do better in the next week.

What stayed: wallets with more than 80 trades a day are not copied. Their copies lost 2% each.
