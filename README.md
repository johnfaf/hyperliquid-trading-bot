# Hyperliquid Auto-Research Trading Bot

A research bot for Hyperliquid. It looks for profitable traders, works out how they trade, scores what it finds and trades the best of it **on paper**, next to ideas from large option trades. A private dashboard shows what it does and why.

**It has not shown a profit yet.** Of everything in here only the [crash buyer](docs/crash-buyer.md) and the [index dip buyer](docs/index-dip-buyer.md) pass the [check on past prices](docs/strategy-check.md). Everything runs on paper by default, and new real trades of the main bot are held back whatever the settings say.

## Quick Start

```bash
git clone https://github.com/johnfaf/hyperliquid-trading-bot && cd hyperliquid-trading-bot
pip install -r requirements.txt

# Try the backtester on made-up data (no keys, no network)
python scripts/seed_and_replay.py

# Run the bot, on paper. Set DASHBOARD_AUTH_TOKEN first to open its dashboard
python main.py
```

`seed_and_replay.py` writes 3 wallets, 5 strategies and about 600 fills into `data/example.db`, away from the bot's own database, and runs the backtester on them. It uses `seed=42`, so the result is the same on every machine.

All guides, with one line about each: [docs/README.md](docs/README.md).

## How It Works

The bot runs on three clocks:

- **Every minute:** checks open trades against their stop and target, looks for new trades of the best wallets.
- **Every 15 minutes:** reads the market phase of each coin, scores strategies, and sends every idea through the [signal pipeline](#signal-pipeline).
- **Once a day:** goes through the exchange's leaderboard, looks at the 500 best wallets that trade as much as a person can, tests what copying each would have paid, and works out how they trade. Copies have [not made a profit](docs/copying-wallets.md) so far.

Nearly all ideas are refused, on purpose: trades at most moments [lost money on real prices since 2020](docs/coin-dip-buyer.md#the-main-account-uses-the-same-table). An idea passes at a good moment only, which means after a deep fall, and then it is held for a day. Before that it has to pass checks on its data, its size, the limits for losses and open trades, waiting times, funding, and [the coin's own trend](docs/entry-rules.md). Every refusal has a name: the dashboard page **Refusals** counts them and shows a day later whether each kind was right.

## Dashboard

It starts with the bot at `http://127.0.0.1:8080`. `DASHBOARD_AUTH_TOKEN` is what you type to sign in; without one nobody gets in. On a server keep it on the loopback address and open it [through an SSH tunnel](docs/private-dashboard-access.md).

| Page | Shows |
|------|-------|
| Overview | The paper account, open trades, and what needs attention |
| Status | Every part of the bot: whether it works right now, and what it waits for |
| Refusals | Why ideas did not become trades, and whether refusing them was right |
| Positions, Trades | Open and closed trades, with the reasons to open and close each |
| Joint Account | The two strategies that pass the check in one account, with half of the money in Hyperliquid's own pool |
| Crash Buyer, Index Dips, Coin Dips, Rewards, Stock Pilot | The accounts that trade by rules of their own |
| Sources, Traders | Where ideas come from, how each source did, and which wallets are followed |
| Audit | Every single decision, step by step |
| Settings | What is switched on |

## Email Alarm

The bot cannot tell you that its own server is down. A free account at [Healthchecks.io](https://healthchecks.io) can: you get an email when nothing was heard from the bot for an hour, and when it hangs or an account inside it cannot do its job.

- [How to set it up, and **what to do when you get one**](docs/email-alarm.md)

## Crash Buyer

It passes the [strategy check](docs/strategy-check.md): it buys market-wide crashes and sells a day later. It trades on paper, or with play money on Hyperliquid's test network, and runs alone in a small container. [Real money](docs/crash-buyer.md#real-money) is locked until those two have shown enough.

- [How it works, how it was tested, and how to run it](docs/crash-buyer.md)
- [Its email alarm](docs/crash-buyer.md#email-alarm): how to set it up, and **what to do when you get one**

## Index Dip Buyer

The second strategy that passes the [strategy check](docs/strategy-check.md): it buys falls of the S&P 500 and the Nasdaq-100 on Hyperliquid at the close of the US stock market, and sells a day or a few days later. The main bot runs it, on paper only.

- [Its rules, how it was tested, and how to follow it](docs/index-dip-buyer.md)

## Joint Account

It puts these two together in one account of $2,000, with half of the money in Hyperliquid's own pool. In the crash buyer's worst two weeks since 2023 that pool gained 8.8%. On prices since June 2024 a year ended at +10% in the middle after paying $20 a month for the server, and at -4% at worst. It trades on paper only, and the main bot runs it.

- [How it works, how it was tested, and how to put money into the pool yourself](docs/joint-account.md)

## Coin Dip Buyer

It buys a coin after a deep fall and sells it a day later. That is the one kind of trade that paid when all decisions of the main bot were measured on real prices. On past prices it made money in most years since 2021, but nothing in the last half year, and it fails the strict check. So it trades on paper only. The main bot runs it.

- [Its rule, how it was tested, and how to follow it](docs/coin-dip-buyer.md)

## Reward Offers on Polymarket

Polymarket pays every day for offers that just stand there. The main bot earns such rewards with practice money, from real order books, trades and reward pools. No account or key is needed, and there is no code that could send an order.

- [How it works, what is known about it, and how to follow it](docs/polymarket-rewards.md)

## Project Structure

```
.
├── main.py                          # Starts everything
├── config.py                        # All settings, most of them from environment variables
├── cli.py                           # The command line
├── requirements.txt                 # What to install; requirements.lock pins it for the image
├── Dockerfile
├── docs/                            # Guides and studies, listed in docs/README.md
├── deploy/                          # How it runs on a server
├── migrations/                      # Tables of the optional Postgres copy
├── scripts/                         # Command-line tools and studies
├── tradingview/                     # Draws the bot's trades on a TradingView chart
├── src/
│   ├── core/
│   │   ├── boot.py                  # Log, package check, database
│   │   ├── subsystem_registry.py    # Builds the parts and connects them
│   │   ├── health_registry.py       # Which parts work
│   │   ├── api_manager.py           # Shares the exchange's request limit between all parts
│   │   ├── build_info.py            # Which version is running
│   │   ├── task_runner.py           # Background threads
│   │   └── cycles/                  # Every minute, every 15 minutes, once a day
│   ├── data/
│   │   ├── database.py              # The SQLite database
│   │   ├── housekeeping.py          # Deletes stored rows that nothing reads any more
│   │   ├── hyperliquid_client.py    # Prices, wallets and fills from Hyperliquid
│   │   ├── decision_journal.py      # Why each idea was taken or refused
│   │   ├── refusals.py              # One name and one plain sentence for every reason
│   │   ├── signal_log.py            # Keeps what each source said, for later tests
│   │   ├── event_scanner.py         # Dates of US figures and Fed decisions, outages
│   │   ├── options_flow.py          # Large option trades on Deribit
│   │   └── db/                      # The optional copy in Postgres
│   ├── discovery/
│   │   ├── trader_discovery.py      # Finds wallets of people who make money
│   │   ├── adaptive_bot_detector.py # Sorts out bots
│   │   └── golden_wallet.py         # What copying a wallet for the last 60 days would have paid
│   ├── analysis/
│   │   ├── strategy_identifier.py   # Works out how a wallet trades
│   │   ├── strategy_scorer.py       # Five numbers per strategy
│   │   ├── regime_detector.py       # Market phase of each coin
│   │   ├── refused_signals.py       # Plays refused ideas to their end
│   │   └── features.py              # Numbers from candles
│   ├── signals/
│   │   ├── signal_schema.py         # What an idea looks like
│   │   ├── strategy_side.py         # Which way a strategy trades
│   │   ├── signal_processor.py      # Drops, merges and sorts ideas
│   │   ├── decision_engine.py       # Ranks them
│   │   ├── decision_firewall.py     # Every check before a trade
│   │   ├── ev_gate.py               # Are the costs small against what it can win?
│   │   ├── trade_costs.py           # Fees, the coin's own spread, funding
│   │   ├── agent_scoring.py         # What the trades of each source earned
│   │   ├── calibration.py           # Does 60% sure mean right in 60% of cases?
│   │   ├── kelly_sizing.py          # Size
│   │   ├── alpha_arena.py           # Rules of the former Arena, for tests only
│   │   ├── crash_dips.py            # When to buy a market-wide crash
│   │   ├── index_dips.py            # When to buy a fall of the S&P 500 or the Nasdaq-100
│   │   ├── moments.py               # What a trade at a moment like this one brought since 2020
│   │   └── polymarket_offers.py     # Where to rest offers that earn Polymarket's rewards
│   ├── trading/
│   │   ├── paper_trader.py          # The paper account
│   │   ├── copy_trader.py           # Copies trades of the best wallets
│   │   ├── paper_watch.py           # Looks at open paper trades every five seconds
│   │   ├── paper_gap.py             # What their stops did while the bot was down
│   │   ├── equity_risk.py           # Limits for losses per day and from the best value
│   │   ├── portfolio_rotation.py    # When a better idea may replace an open trade
│   │   ├── crash_buyer.py           # Paper account of the crash buyer
│   │   ├── crash_orders.py          # The same with orders on Hyperliquid
│   │   ├── crash_lock.py            # When it may use real money
│   │   ├── index_dip_buyer.py       # Paper account that buys falls of the two stock indices
│   │   ├── coin_dip_buyer.py        # Paper account that buys coins after a deep fall
│   │   ├── joint_account.py         # The crash buyer, the index dip buyer and Hyperliquid's pool in one paper account
│   │   ├── polymarket_rewards.py    # Practice account that earns Polymarket's rewards
│   │   ├── live_trader.py           # Real orders of the main bot
│   │   └── scaling_tiers.py         # Steps from small to larger real orders
│   ├── exchanges/                   # Hyperliquid, and a comparison with Lighter
│   ├── backtest/
│   │   ├── simulator.py             # One market for all tests: fills, exits, costs, funding
│   │   ├── strategy_check.py        # Pass or fail for a strategy
│   │   ├── index_dip_check.py       # The same for the index dip buyer, on prices since 2003
│   │   ├── moment_study.py          # The same for the coin dip buyer, and the table that it buys by
│   │   ├── history.py               # Checked 5-minute prices and funding since 2020
│   │   ├── backtester.py            # Replays the fills of wallets
│   │   └── replay/                  # Runs the whole bot on stored prices
│   ├── learning/                    # What the bot learns from its own trades
│   ├── notifications/               # Telegram, and following wallets over a WebSocket
│   └── ui/v2/                       # The dashboard
├── tests/
├── data/, logs/, reports/          # Written by the bot, not in the repository
```

## CLI Reference

```bash
python main.py                    # Run the bot
python main.py --once             # Single discovery + trading cycle, then exit
python main.py --core-only        # Minimal profile (no optional scanners)
python main.py --report           # Generate a report and exit
python main.py --status           # Print current status
python main.py --reset-paper      # Delete the paper trades and start again with $10,000, or with --reset-balance 2000
python -m scripts.email_alarm     # Get an email when the bot stops. See docs/email-alarm.md

# Backtester
python -m src.backtest.backtester --all-golden                  # Backtest the wallets whose copies would have paid
python -m src.backtest.backtester --wallet 0xabc123...          # Backtest a specific wallet
python -m src.backtest.backtester --all-golden --sweep           # Parameter sweep
python -m src.backtest.backtester --all-golden --stop-loss 0.03 # Custom SL
python -m src.backtest.backtester --list-experiments             # List past experiments
python -m src.backtest.backtester --show-experiment <id>         # View past run

# Does a strategy have an edge? See docs/strategy-check.md
python -m scripts.strategy_check download --from 2024-01 --to 2026-11
python -m scripts.strategy_check run --strategies all,agents --holdout 2025-12-24
python -m scripts.strategy_check recorded    # What copy, options and LLM signals have been kept. See docs/signal-recorder.md

# Buys market-wide crashes, on paper. Runs inside the bot, or alone on a small server. See docs/crash-buyer.md
python -m scripts.crash_buyer status
python -m scripts.crash_buyer run
python -m scripts.crash_buyer alarm                # Get an email when it stops
python -m scripts.crash_buyer run --test-orders    # Real orders with play money, after test-setup and test-drill
python -m scripts.crash_buyer real-check           # What real money is still waiting for

# Buys falls of the S&P 500 and the Nasdaq-100, on paper. Runs inside the bot. See docs/index-dip-buyer.md
python -m scripts.index_dip_buyer status
python -m scripts.index_dip_buyer check            # Put its rules through the strategy check, on prices since 2003
python -m scripts.index_dip_buyer close            # Sell everything and stop for good

# The crash buyer, the index dip buyer and Hyperliquid's own pool in one account, on paper. Runs inside the bot. See docs/joint-account.md
python -m scripts.joint_account status
python -m scripts.joint_account close              # Take everything out and stop for good

# Buys coins after a deep fall, on paper. Runs inside the bot. See docs/coin-dip-buyer.md
python -m scripts.coin_dip_buyer status
python -m scripts.coin_dip_buyer check             # Put its rule through the strategy check, on prices since 2020
python -m scripts.coin_dip_buyer close             # Sell everything and stop for good

# Polymarket's rewards for resting offers, with practice money. Runs inside the bot. See docs/polymarket-rewards.md
python -m scripts.polymarket_rewards status
python -m scripts.polymarket_rewards close         # Pull all offers, sell everything and stop for good

# Diagnostic tools
python scripts/seed_and_replay.py              # Seed sample data + backtest
python scripts/seed_and_replay.py --seed-only  # Just populate DB
python scripts/seed_and_replay.py --sweep      # Seed + parameter sweep
python scripts/replay_decision_cycle.py        # Replay recent approve/reject outcomes
python -m scripts.investor_report --window 90d # Paper results next to Bitcoin, copies of random wallets and doing nothing
python scripts/run_crash_monte_carlo.py        # Crash stress test
```

## Live Safety And Scaling

Real orders of the main bot need both switches below, and every safety net under them has to work. **On top of that, new real trades are held**: `/api/execution-mode` shows the reason as `live_entry_hold`, and no setting lifts it. The [crash buyer](docs/crash-buyer.md#real-money) has a lock of its own.

### Critical Live Guardrails

- **Dual-control live enablement:** live orders require both `LIVE_TRADING_ENABLED=true` and `LIVE_TRADING_DUAL_CONTROL_CONFIRM=true`. Setting only one keeps live execution in dry-run/degraded mode.
- **Sticky kill switch:** kill-switch activation persists to `LIVE_KILL_SWITCH_STATE_FILE` (default `/data/live_kill_switch_state.json`) so a restart cannot silently clear it.
- **Emergency file stop:** creating `/data/KILL_SWITCH`, or the path in `LIVE_EXTERNAL_KILL_SWITCH_FILE`, requests shutdown, activates the kill switch, and cancels live entry orders. The cancel is repeated until the exchange confirms it. At shutdown the bot keeps trying for up to `SHUTDOWN_CANCEL_RETRY_S` seconds (default 60), then sends a Telegram alert. Stop-loss and take-profit orders are left in place.
- **Trading-cycle precheck:** the kill-switch file is checked before the trading cycle begins, not only in fast-cycle management.
- **Bounded shutdown:** SIGINT/SIGTERM order cancellation and DB backup are time-bounded so shutdown cannot hang forever.
- **Protected entries:** fill verification compares the post-order position delta against the pre-entry baseline; existing positions cannot falsely verify a rejected entry.
- **Naked-position defense:** SL/TP placement retries are bounded; if protective orders still fail, the bot retries an emergency close.
- **Daily-loss fail-closed:** if live fill/PnL refresh fails, the kill switch activates instead of leaving the loss brake frozen.
- **Rolling drawdown required:** deployable live mode refuses to arm unless `LIVE_MAX_DRAWDOWN_USD` is set above zero.
- **Free-margin sizing:** live mirroring scales against available/free margin and uses `accountValue - totalMarginUsed` before falling back to `withdrawable`.
- **Dashboard hardening:** sensitive POST endpoints require `DASHBOARD_AUTH_TOKEN`, request bodies are size-capped, and auth cookies use signed sessions instead of the raw master token.
- **Dual-write atomicity:** Postgres mirror writes no longer commit per statement; they commit through the owning DB transaction.

### Steps From Small to Larger Orders

`LIVE_TIER` limits real orders one step at a time. A step can only tighten what you set yourself, never widen it: with `LIVE_MAX_ORDER_USD=500` and `T2` an order has at most $100, with `LIVE_MAX_ORDER_USD=15` and `T3` at most $15.

| Tier | Label | Max order | Max daily loss | Max position | Signals/day | Kelly dampen | Min days |
|------|-------|-----------|----------------|--------------|-------------|--------------|----------|
| `T0` | canary | `$25` | `$50` | `$50` | `25` | `0.50` | `2` |
| `T1` | seed | `$50` | `$100` | `$150` | `40` | `0.65` | `3` |
| `T2` | growth | `$100` | `$250` | `$500` | `60` | `0.80` | `5` |
| `T3` | scale | `$250` | `$600` | `$1,500` | `100` | `0.90` | `7` |
| `T4` | full | env | env | env | env | `1.00` | manual |

- Go up one step only after its days are over, without a loss for the whole time, without a day that lost more than 60% of its daily limit, and without the kill switch firing. If it fired, start counting again.
- The bot never goes up by itself. Change `LIVE_TIER`, restart, and read the line `LIVE_TIER=... active` in the log: it names the limits in force.
- If anything looks wrong, go down first and look for the reason afterwards.

### Built To Fail Safely

- **Settings** that make no sense fall back to a safe value and say so in the log.
- **Backups** and model files are written next to the old file and then swapped, so a crash cannot leave half a file.
- **Replays:** `scripts/replay_decision_cycle.py` sums up why past ideas were taken or refused; `scripts/run_replay.py` runs the whole bot on stored prices.

## What Is It Doing, and Why Not Trading?

- **Dashboard:** *Status* says what each part waits for, *Refusals* why ideas did not become trades.
- **Log:** every trading round writes `Decision summary (6h): N candidates -> X executed, Y rejected | top blocks: ...`.
- **Which version runs:** `GET /api/health` returns the commit, and the log starts with `BUILD commit=...`.
- **For scripts, after signing in:** `GET /api/audit/summary?hours=6` for the same summary, `GET /api/audit/source-pnl?days=7` for the result of each source, `GET /api/sources` and `GET /api/calibration` for the pages of that name.

## Switched-Off Parts

Each of them has tests, but nobody has shown yet that it makes the results better. Turn on one at a time, on paper, and compare.

| Setting | What it would do |
|---------|------------------|
| `COPY_SUBBOOK_EDGE_ENABLED` | Copies a wallet only in coins and directions in which copying it paid |
| `DECISION_EV_FIRST_ENABLED` | Ranks ideas by what they should earn after costs instead of by the mixed score |
| `MICROSTRUCTURE_IC_WEIGHT_ENABLED` | Trusts a source more when its confidence predicted results. Needs the one above |
| `META_LABEL_ENABLED` | Larger trades when the chance to win is better, smaller ones when it is worse |
| `LEVERAGE_EDGE_PROPORTIONAL_ENABLED` | Leverage follows the confidence instead of the copied trader's habit |
| `PORTFOLIO_NET_EXPOSURE_CAP_ENABLED` | At most three trades in the same direction |
| `ATR_STOP_FLOOR_ENABLED` | Keeps every stop at least a normal move away (`scripts/a1_stop_floor_retro_sweep.py` replays past trades with it) |
| `LIGHTER_STRATEGY_INJECTION_ENABLED` | Also takes over strategies of traders on the exchange Lighter |
| `BREAK_EVEN_STOP_ENABLED`, `TRAILING_STOP_ENABLED`, `TIME_DECAY_SL_ENABLED`, `REGIME_FLIP_EXIT_ENABLED` | More ways to close real positions. They cancel the old stop before the new one stands, so for a moment there is none |

Tested on past prices and taken out in December 2026: a strategy that traded against forced selling (-73% to -76% from 2020 to 2026), a brake for high funding (the trades it stopped did better than the others), buying the three strongest coins while shorting the three weakest (-0.08% per day after costs, a loss in every year since 2022), [a forecast that learned from past prices](docs/strategy-check.md#a-forecast-that-learned-from-past-prices-27-december-2026) (-0.23% per trade), [a forecast of the next hour](docs/strategy-check.md#the-market-forecast-28-december-2026) that cut every eighth trade to a fifth of its size (right in 37% of all hours, where always expecting no move would have been right in 73%), [ideas from Polymarket's odds and from single large trades](docs/strategy-check.md#polymarkets-odds-and-large-trades-28-december-2026) (the price did not follow either of them), and [the Arena](docs/strategy-check.md#the-arena-and-the-learned-trade-size-27-december-2026) with its neural network and the learned trade size (-0.20% per trade; every one of its ten strategies lost money in every year since 2020).

## Signal Pipeline

Signals flow through 5 layers before execution. Each layer can reject:

```
Strategy Scorer
  │  5-dimension scoring: PnL (30%), win rate (25%), Sharpe (20%),
  │  consistency (15%), risk-adjusted return (10%)
  │  + sample-size penalty + time decay; the best 25 stay active
  ▼
Signal Processor
  │  Step 1: Cull below min_score_threshold (0.30)
  │  Step 2: Dedup by (coin, direction) — merge agreeing strategies
  │  Step 3: Resolve conflicts — the side of the coin's own trend wins
  │  Step 4: Compress to top 8 candidates
  ▼
Decision Engine
  │  Composite ranking: score (35%) + fit to the coin's market phase (25%)
  │                     + freshness (10%) + consensus (10%) + diversity (5%)
  │  Min composite threshold: 0.20
  │  Max 3 trades per cycle
  ▼
Decision Firewall (multi-gate validation)
  │  Core: schema · confidence floor · leverage clamp · position/
  │        per-coin limits · cooldown · conflict detection
  │  Risk: aggregate leveraged-notional exposure cap + absolute
  │        $ floor (FIREWALL_AGGREGATE_EXPOSURE_FLOOR_USD) · margin
  │        cap · funding-rate risk · daily drawdown · costs against
  │        what the trade can win
  │  Direction: not against the coin's own trend · no short after a
  │        steep fall · strategies rest in a phase that does not suit
  │        them
  │  Moment: only after a fall deep enough that such a trade brought
  │        1.5% within a day. Then it is held for that day, and
  │        nobody asks for the source's results or confidence
  │  Sources: trades per day · smaller size until 30 trades have
  │        finished · a pause when they clearly lost money, with one
  │        small try a day
  │  Live-only: the size follows the real wallet, never the paper
  │        balance (require_live_balance) · cold-start clamps
  ▼
Paper Trader / Live Execution
   Feature enrichment, Kelly sizing, trade memory.
   Live mirroring re-sizes against the real wallet.
```

## Configuration

All settings live in `config.py` and most are overridable via environment variables.

### Key Settings

```python
# Wallet search
MAX_TRACKED_TRADERS = 500            # How many wallets it looks at once a day
MIN_TRADES_FOR_STRATEGY = 10

# Scoring
MAX_STRATEGIES_PER_CYCLE = 15

# Paper trading
PAPER_TRADING_INITIAL_BALANCE = 10_000
PAPER_TRADING_MAX_LEVERAGE = 5
PAPER_TRADING_STOP_LOSS_PCT = 0.15  # of the margin, leverage included
PAPER_TRADING_TAKE_PROFIT_PCT = 0.375

# 3-tier scheduling
FAST_CYCLE_INTERVAL = 60             # 1 min
TRADING_CYCLE_INTERVAL = 900         # 15 min (env: TRADING_CYCLE_INTERVAL)
DISCOVERY_CYCLE_INTERVAL = 86400     # 24h  (env: DISCOVERY_CYCLE_INTERVAL)
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `HL_BOT_DB` | `./data/bot.db` | Where the database is. On a server `/data/bot.db`, on a disk that outlives the container |
| `TRADING_CYCLE_INTERVAL` | `900` | Trading cycle interval (seconds) |
| `DISCOVERY_CYCLE_INTERVAL` | `86400` | Discovery cycle interval (seconds) |
| `MAX_ACTIVE_STRATEGIES` | `25` | Max strategies in DB |
| `MAX_STRATEGIES_PER_CYCLE` | `15` | Max strategies per trading cycle |
| `BOT_HARD_CUTOFF_TRADES` | `80` | A wallet with more trades a day is taken for a bot |
| `BOT_THRESHOLD` | `3` | A stored score from here on means bot. Strategies found in such a wallet are not used |
| `KELLY_MULTIPLIER` | `0.25` | Fraction of full Kelly (0.25 = quarter) |
| `FUNDING_RISK_ENABLED` | `true` | Block trades against expensive funding |
| `OPTIONS_FLOW_ENABLED` | `true` | Follow large option trades on Deribit, on paper. [Two years of them made no profit](docs/strategy-check.md#options-traders-28-december-2026) |
| `LIGHTER_ENABLED` | `true` | Enable Lighter exchange adapter |
| `LIVE_TRADING_ENABLED` | `false` | First live-control switch; must be paired with `LIVE_TRADING_DUAL_CONTROL_CONFIRM=true` before real orders are allowed |
| `LIVE_TRADING_DUAL_CONTROL_CONFIRM` | `false` | Second live-control switch; prevents a single env var from enabling real-money trading |
| `LIVE_TIER` | _(none)_ | `T0` to `T4`, see [Steps from small to larger orders](#steps-from-small-to-larger-orders) |
| `LIVE_MAX_ORDER_USD` | `150` | Operator per-order notional ceiling; tiers can only tighten this downward |
| `LIVE_MAX_POSITION_SIZE_USD` | `LIVE_MAX_ORDER_USD` | Operator per-coin notional ceiling; also accepts legacy `HL_MAX_POSITION_SIZE` |
| `LIVE_MAX_DAILY_LOSS_USD` | `100` | Config default for live daily loss limit |
| `HL_MAX_DAILY_LOSS` | `LIVE_MAX_DAILY_LOSS_USD` | LiveTrader override for the daily loss kill-switch threshold |
| `LIVE_MAX_DRAWDOWN_USD` | `0` | Rolling drawdown kill-switch cap; must be `>0` when live dual-control is enabled |
| `LIVE_CANARY_MODE` | `false` | Legacy live canary guardrail; ignored when `LIVE_TIER` is set |
| `LIVE_CANARY_MAX_ORDER_USD` | `25` | Max order notional when legacy canary mode is enabled |
| `LIVE_CANARY_MAX_SIGNALS_PER_DAY` | `25` | Daily live entry cap when legacy canary mode or tier caps are active |
| `LIVE_MAX_ORDERS_PER_SOURCE_PER_DAY` | `0` | Per-source daily live entry cap (`0` disables cap) |
| `LIVE_EXTERNAL_KILL_SWITCH_FILE` | _(none)_ | Optional file path for external kill switch; fast cycle also defaults to `/data/KILL_SWITCH` |
| `LIVE_KILL_SWITCH_STATE_FILE` | `/data/live_kill_switch_state.json` | Sticky kill-switch state restored on restart |
| `SIGNAL_LOG_ENABLED` | `true` | Record copy, options and LLM signals for later testing |
| `SIGNAL_LOG_MIN_FREE_MB` | `1024` | Stop recording signals below this much free disk |
| `CRASH_BUYER_ENABLED` | `true` | Buy market-wide crashes in a paper account of its own. See [docs/crash-buyer.md](docs/crash-buyer.md) |
| `CRASH_BUYER_BALANCE` | `2000` | Starting balance of that account |
| `INDEX_DIP_BUYER_ENABLED` | `true` | Buy falls of the S&P 500 and the Nasdaq-100 in a paper account of its own. See [docs/index-dip-buyer.md](docs/index-dip-buyer.md) |
| `INDEX_DIP_BUYER_BALANCE` | `2000` | Starting balance of that account |
| `COIN_DIP_BUYER_ENABLED` | `true` | Buy coins after a deep fall in a paper account of its own. See [docs/coin-dip-buyer.md](docs/coin-dip-buyer.md) |
| `COIN_DIP_BUYER_BALANCE` | `2000` | Starting balance of that account |
| `JOINT_ACCOUNT_ENABLED` | `true` | Put the crash buyer, the index dip buyer and Hyperliquid's own pool together in one paper account. See [docs/joint-account.md](docs/joint-account.md) |
| `JOINT_ACCOUNT_BALANCE` | `2000` | Starting balance of that account |
| `JOINT_ACCOUNT_SERVER_COST` | `20` | What your server costs a month, in dollars. Its page shows the result with and without it |
| `POLYMARKET_REWARDS_ENABLED` | `true` | Earn Polymarket's rewards for resting offers with practice money. See [docs/polymarket-rewards.md](docs/polymarket-rewards.md) |
| `POLYMARKET_REWARDS_BALANCE` | `2000` | Practice money of that account |
| `DASHBOARD_AUTH_TOKEN` | _(none)_ | What you type to sign in to the dashboard. Without one nobody gets in |
| `DASHBOARD_HOST`, `PORT` | `127.0.0.1`, `8080` | Where the dashboard listens |
| `DASHBOARD_SESSION_TTL_S` | `86400` | Seconds until you have to sign in again |
| `DASHBOARD_TRUSTED_ORIGIN` | _(none)_ | The exact address of the dashboard when a proxy in front of it adds HTTPS |
| `DASHBOARD_PROXY_TRUSTED_PEERS`, `DASHBOARD_TUNNEL_TRUSTED_PEERS` | _(none)_ | Addresses of that proxy, or of the end of an SSH tunnel. Others may sign in only over HTTPS or from the same machine |
| `PAPER_PORTFOLIO_GUARD_ENABLED` | `false` | Stop opening paper trades after a bad day or too large a fall from the best value. On in the server's settings |
| `PAPER_WATCH_ENABLED` | `false` | Look at open paper trades every five seconds. On in the server's settings. See [docs/paper-watch.md](docs/paper-watch.md) |
| `HL_WALLET_MODE` | `agent_only` | Wallet mode; only agent-wallet signing is permitted |
| `HL_PUBLIC_ADDRESS` | _(none)_ | Trading account address (master/vault) |
| `HL_AGENT_PRIVATE_KEY` | _(none)_ | Agent wallet private key (only for `SECRET_MANAGER_PROVIDER=none`) |
| `HL_AGENT_WALLET_ADDRESS` | _(none)_ | Optional explicit agent wallet address (must match signer) |
| `SECRET_MANAGER_PROVIDER` | `none` | `none`, `aws_kms`, or `hashicorp` |
| `AWS_KMS_REGION` | _(none)_ | AWS region for KMS decrypt (when provider is `aws_kms`) |
| `AWS_KMS_CIPHERTEXT_B64` | _(none)_ | Base64-encrypted private key payload for KMS decrypt |
| `VAULT_ADDR` | _(none)_ | Vault address (when provider is `hashicorp`) |
| `VAULT_TOKEN` | _(none)_ | Vault token (when provider is `hashicorp`) |
| `VAULT_SECRET_PATH` | _(none)_ | Vault secret path (when provider is `hashicorp`) |
| `ROTATION_ENGINE_ENABLED` | `true` | Enable rotation decision engine |
| `ROTATION_DRY_RUN_TELEMETRY` | `false` | Only write to the log which trades would be swapped for better ideas |
| `FIREWALL_MAX_SIGNALS_PER_SOURCE_PER_DAY` | `0` | Per-source daily firewall pass cap (`0` disables cap) |
| `FIREWALL_CANARY_MODE` | `false` | Enable firewall canary constraints |
| `FIREWALL_CANARY_MAX_POSITIONS` | `2` | Max open positions enforced when firewall canary mode is on |
| `FIREWALL_AGGREGATE_EXPOSURE_FLOOR_USD` | `5000` | Absolute $ floor for the leveraged-notional exposure cap so a tiny live wallet isn't structurally deadlocked (margin cap stays the real capital-at-risk control) |
| `FIREWALL_MOMENT_RULE_ENABLED` | `true` | Let the main account trade only at moments after which such a trade brought at least 1.5% within a day. See [why](docs/coin-dip-buyer.md#the-main-account-uses-the-same-table) |
| `FIREWALL_MARKET_READ_USES_OPTIONS_FLOW` | `true` | Let an idea that comes from what options traders pay, and that is sure enough, go against the coin's own trend |
| `SOURCE_POLICY_JUDGE_AFTER_TRADES` | `30` | So many finished trades it takes before the results of a source decide whether it may go on. See [past results](docs/entry-rules.md#past-results) |
| `FIREWALL_RECENT_SIDE_BLOCK_MAX_HOURS` | `24` | What is paused for past losses (a source, copying, trades like earlier ones) may try one paper trade of half the size after this many hours without such a trade; 0 = never, and never with real money |
| `EV_GATE_MAX_COST_SHARE` | `0.10` | Refuse an idea when its costs are more than this share of the way from its stop to its target. See [costs](docs/entry-rules.md#costs) |
| `ATR_STOP_FLOOR_ENABLED` | `false` | Keep every stop at least a normal move away. See [Switched-off parts](#switched-off-parts) |
| `DECISION_JOURNAL_ENABLED` | `true` | Record decision snapshots/outcomes that power the why-not-trading and source-PnL rollups |
| `LOG_FORMAT` | `json` | Log format: `json` (production) or `text` (local) |

### Live Mode Notes

- Real orders require both `LIVE_TRADING_ENABLED=true` and `LIVE_TRADING_DUAL_CONTROL_CONFIRM=true`.
- Start with `LIVE_TIER=T0` or legacy canary mode, then go up [one step at a time](#steps-from-small-to-larger-orders).
- `LIVE_TIER` caps are downward-only: raising `LIVE_TIER` alone cannot increase exposure if the operator env caps are lower.
- `LIVE_MAX_DRAWDOWN_USD` must be set above zero before live dual-control can become deployable.
- Creating `/data/KILL_SWITCH` is the quickest file-based emergency stop; remove it only after investigating and intentionally clearing the persisted kill-switch state.
- Set `DASHBOARD_AUTH_TOKEN` before exposing the dashboard or using dashboard write actions.
- When live trading is deployable, exchange positions become the source of truth for exposure, decisioning, and health reporting.
- The paper ledger remains as a shadow book for reporting and is reconciled back to exchange truth instead of driving live risk.

## Strategy Types

| Type | Description |
|------|-------------|
| `momentum_long` | Rides upward trends with leveraged longs |
| `momentum_short` | Rides downward trends with leveraged shorts |
| `mean_reversion` | Fades extended moves, expecting reversion |
| `scalping` | High-frequency small profits with tight stops |
| `swing_trading` | Multi-day directional bets |
| `trend_following` | Follows trends across timeframes |
| `breakout` | Enters on breakouts from consolidation |
| `concentrated_bet` | Large single-asset high-conviction positions |

## Database Schema

Everything is in one SQLite file. The tables that matter most:

**traders** — The wallets that the daily search looked at (address, PnL, win rate, bot status).
**strategies** — Detected strategies with 5-dimension scores.
**paper_trades** — Simulated trades with full SL/TP/trailing stop tracking.
**paper_account** — Single-row account state (balance, total PnL, trade count).
**golden_wallets** — What copying each wallet for the last 60 days would have paid, with our costs.
**wallet_fills** — The trades of those wallets, as they were and at the worse price that we would have got.
**audit_trail** — Immutable INSERT-only trade journal.
**decision_snapshots / decision_stage_events / decision_outcomes** — Per-decision journal (why-entered/rejected, stage breadcrumbs, realised outcome) powering the why-not-trading and per-source-PnL rollups.
**experiments** — Backtest results with full config and metrics.

Stored data that nothing reads any more is deleted while the bot runs (`src/data/housekeeping.py`). Trades and decisions stay for ever. The most important tables are also written to a JSON file, after each round and when the bot stops.

`DB_BACKEND=dualwrite` with `POSTGRES_DSN` keeps a copy in Postgres; SQLite stays the one that counts. `scripts/check_dualwrite_parity.py` compares the two, `scripts/backfill_postgres.py` fills the copy again.

## Deployment

```bash
docker build -t hl-bot .
docker run -p 127.0.0.1:8080:8080 -v "$(pwd)/data:/data" -e HL_BOT_DB=/data/bot.db \
  -e DASHBOARD_HOST=0.0.0.0 -e DASHBOARD_TUNNEL_TRUSTED_PEERS=172.17.0.1 -e DASHBOARD_AUTH_TOKEN=... hl-bot
```

`172.17.0.1` is Docker's own address on Linux, from which the sign-in seems to come.

- **Update a server:** one command for the crash buyers and the paper bot, see [docs/update-server.md](docs/update-server.md).
- **The crash buyer alone:** one command, see [docs/crash-buyer.md](docs/crash-buyer.md).
- **Disk space:** see [docs/paper-vps-storage.md](docs/paper-vps-storage.md).

## Troubleshooting

**"Passed: 0 | Rejected: N signals"** — Open **Refusals** in the dashboard: it names every reason in plain words, how often it was given, and whether refusing turned out to be right.

**"No fills found"** — No wallet search has finished yet. The bot starts one by itself, it takes about an hour. To try the backtester before, on made-up data, run `python scripts/seed_and_replay.py`.

**"Packages are missing"** — The bot names them and does not start. `python -m pip install --require-hashes -r requirements.lock` installs everything it needs, in the tested versions.

**The dashboard does not open** — On a server the SSH tunnel is probably down, see [docs/private-dashboard-access.md](docs/private-dashboard-access.md). If the sign-in page shows but takes no token, `DASHBOARD_AUTH_TOKEN` is not set.

**The exchange Lighter for real orders** — Its package is not part of `requirements.txt`: `pip install lighter-sdk`. Comparing prices with Lighter works without it.

## Notes

- No API key is needed for research/monitoring (uses Hyperliquid's public info endpoint)
- Paper trades pay fees, funding and each coin's own spread; nothing is sent to an exchange
- All logs are structured JSON with automatic secret scrubbing
- CI gates every merge on **lint (ruff E,F,W) + the full test suite + a dependency safety check**; `.gitattributes` normalizes line endings to LF in-repo
