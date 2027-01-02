# Guides and studies

## In use now

- [Crash buyer](crash-buyer.md): buys market-wide crashes, and passes the check. How it works, test orders, the email alarm, real money.
- [Index dip buyer](index-dip-buyer.md): buys falls of the S&P 500 and the Nasdaq-100 on paper, and passes the check.
- [Joint account](joint-account.md): these two in one paper account, with half of the money in Hyperliquid's own pool. How to put money there yourself.
- [Coin dip buyer](coin-dip-buyer.md): buys coins after a deep fall on paper, and why the main account trades at such moments only. Not proven yet.
- [Entry rules](entry-rules.md): why an idea is refused (price, past results, costs), and how these rules did on real prices since 2020.
- [Copying wallets](copying-wallets.md): whom the bot copies, and why that stays on paper.
- [Reward offers on Polymarket](polymarket-rewards.md): earns Polymarket's daily rewards with practice money.
- [Strategy check](strategy-check.md): one command says whether a strategy has an edge after costs.
- [Signal recorder](signal-recorder.md): keeps what copy trading, the options scanner and the LLM filter said, to test it later.
- [Price watch](paper-watch.md): looks at open paper trades every five seconds.
- [Decision evidence](decision-evidence.md): what the numbers on the decision and trade pages mean.
- [Trade quality](trade-quality-lab.md): the page about costs, exits and short trades in Bitcoin.

## On the server

- [Update a server](update-server.md): one command for the crash buyers and the paper bot.
- [Email alarm](email-alarm.md): get an email when the bot stops or hangs, and what to do then.
- [Private dashboard connection](private-dashboard-access.md): the SSH tunnel to the dashboard.
- [Release checklist](INVESTMENT_AUDIT_REMEDIATION.md#hardened-paper-release-checklist): how the paper bot is set up and updated step by step, and what an audit asked for.
- [Settings of the paper bot](audit-paper-1000.env.example): an example file.
- [Disk space](paper-vps-storage.md): what grows, what is deleted, how to shrink the database.
- [Crypto and US stocks](LIVE_AND_STOCK_ROLLOUT.md): where the borders between paper and real orders are.
- [Automatic paper trades](automatic-paper-execution.md): what the stock worker does by itself.
- [Funding and the forward studies](funding-forward-reconciliation.md): how funding payments are recorded and checked.
- [Paper fills and copy trades](paper-execution-and-copy-forward.md): how both are checked every day.
- [Telegram pilot](telegram-pilot.md): a rehearsal of weekly trades that a person approves. It cannot send real orders.
- [Practice account drill](isolated-paper-drill.md) and [stock exit drill](stock-exit-order-drill.md): order handling with practice money.
- [Recover the frozen paper study](PAPER_STUDY_RECOVERY.md): its encrypted backups.

## Studies

Rules that were written down first and then tried on past prices, or that are watched as they go. **None of them has
found an entry good enough for real money.** Their code and files are tied to the results by checksums, so do not
change them.

Bitcoin and Ether, single trades:

- [Entry timing](btc-entry-timing-lab.md): waiting for a better entry lost less, but still lost.
- [Entry check, protocol 1](btc-entry-validation.md): nothing beat keeping cash.
- [Reclaim or continuation after a fast move](btc-reclaim-study.md), [the same with waiting orders](btc-pressure-forward.md): watched, no orders.
- [Shorts: is it the choice or the cost?](btc-momentum-costs.md), [Bitcoin shorts the bot may skip](btc-short-learning.md)
- [Size and exits](btc-risk-exits.md), [protecting a profit](exit-protection.md), [stops and order types](stop-routes.md)
- [Exits of the $1,000 pilot](PAPER_EXIT_EXPERIMENT.md), [its plan until January 2027](PAPER_EXIT_EVALUATION_PLAN.md), [the pilot itself](PAPER_PILOT.md)
- [Slow trend](slow-trend-research.md): rejected. [Watched on Hyperliquid](slow-trend-forward.md). [Waiting for a pullback](trend-pullback-research.md): no better.
- [Order flow](order-flow-absorption.md): watched, no orders. [Ten coins, 42 days](market-candle-replay.md)

Bitcoin, Ether and Solana in one account:

- [First portfolio](portfolio-walk.md), [more rules](portfolio-breadth.md), [limits for losses](portfolio-intraday.md), [recovery rules](portfolio-recovery.md), [exposure and exits](portfolio-regime.md), [ready to invest?](portfolio-investment.md): no rule reached 10% a year with less than a 10% fall.
- [Weekly direction](direction-pair-study.md), [fewer trades](lower-turnover-study.md), [one shared account](shared-portfolio.md)
- [Choosing the market every hour](market-selector.md), [the size](dynamic-allocation.md), [the order type](execution-selector.md), [larger sizes](maker-allocation.md)

US stocks:

- [Opening range](stock-opening-range-paper.md): did not qualify. [Range reversal](stock-range-holdout.md): not enough. [Pullback](stock-pullback-holdout.md) and [the same for Tesla](tsla-pullback-research.md): lost, or did not qualify.
- [Second try to exit](stock-exit-retry-holdout.md), [one day in November](stock-entry-lab-2026-11-27.md), [watched since then](stock-forward-shadow.md)

How the studies are run:

- [Roadmap](research-roadmap.md), [scorecard](investment-scorecard-v1.md), [Bitcoin and stock rules side by side](capital-challenger-research.md)

## Older logs

What was found and changed at the time. The code has moved on since.

- 22 November 2026: [audit](runtime-audit-2026-11-22.md), [what followed](runtime-followthrough-2026-11-22.md), [paper trades](paper-review-fixes-2026-11-22.md), [evidence](strategy-evidence-2026-11-22.md), [server](vps-safety-rollout-2026-11-22.md)
- 30 November 2026: [the first 17 short trades](scalping-paper-review-2026-11-30.md)
