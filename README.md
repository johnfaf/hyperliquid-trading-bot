# Hyperliquid Auto-Research Trading Bot

A research bot for Hyperliquid. It looks for profitable traders, works out how they trade, scores what it finds and trades the best of it **on paper**, next to built-in strategies, options flow and other sources. A private dashboard shows what it does and why.

**It has not shown a profit yet.** Of everything in here only the [crash buyer](docs/crash-buyer.md) passes the [check on past prices](docs/strategy-check.md). Everything runs on paper by default, and new real trades of the main bot are held back whatever the settings say.

## Quick Start

```bash
git clone https://github.com/johnfaf/hyperliquid-trading-bot && cd hyperliquid-trading-bot
pip install -r requirements.txt

# Fill a database with made-up data and run a backtest (no keys, no network)
python scripts/seed_and_replay.py

# Run the bot, on paper. Set DASHBOARD_AUTH_TOKEN first to open its dashboard
python main.py
```

`seed_and_replay.py` writes 3 wallets, 5 strategies and about 600 fills and runs the backtester on them. It uses `seed=42`, so the result is the same on every machine.

All guides, with one line about each: [docs/README.md](docs/README.md).

## How It Works

The bot runs on three clocks:

- **Every minute:** checks open trades against their stop and target, looks for new trades of the best wallets.
- **Every 15 minutes:** reads the market phase of each coin, scores strategies, and sends every idea through the [signal pipeline](#signal-pipeline).
- **Once a day:** goes through the 2,000 best traders of the leaderboard, sorts out bots, and works out how the others trade.

Most ideas are refused, on purpose. Each one has to pass checks on its data, its size, the limits for losses and open trades, waiting times, funding, and the coin's own trend. [Which price rules are used, and how they did on real prices since 2020](docs/entry-rules.md). Every refusal has a name: the dashboard page **Refusals** counts them and shows an hour later whether each kind was right.

## Dashboard

It starts with the bot at `http://127.0.0.1:8080`. `DASHBOARD_AUTH_TOKEN` is what you type to sign in; without one nobody gets in. On a server keep it on the loopback address and open it [through an SSH tunnel](docs/private-dashboard-access.md).

| Page | Shows |
|------|-------|
| Overview | The paper account, open trades, and what needs attention |
| Status | Every part of the bot: whether it works right now, and what it waits for |
| Refusals | Why ideas did not become trades, and whether refusing them was right |
| Positions, Trades | Open and closed trades, with the reasons to open and close each |
| Crash Buyer, Rewards, Stock Pilot | The three accounts that trade by rules of their own |
| Sources, Traders | Where ideas come from, how each source did, and which wallets are followed |
| Audit | Every single decision, step by step |
| Settings | What is switched on |

## Crash Buyer

The one strategy here that passes the [strategy check](docs/strategy-check.md): it buys market-wide crashes and sells a day later. It trades on paper, or with play money on Hyperliquid's test network, and runs alone in a small container. [Real money](docs/crash-buyer.md#real-money) is locked until those two have shown enough.

- [How it works, how it was tested, and how to run it](docs/crash-buyer.md)
- [Its email alarm](docs/crash-buyer.md#email-alarm): how to set it up, and **what to do when you get one**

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
│   │   ├── account_basis.py         # Which balance a trade is sized with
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
│   │   ├── polymarket_scanner.py    # Fast moves in Polymarket's crypto questions
│   │   └── db/                      # The optional copy in Postgres
│   ├── discovery/
│   │   ├── trader_discovery.py      # Goes through the leaderboard
│   │   ├── adaptive_bot_detector.py # Sorts out bots
│   │   └── golden_wallet.py         # Tests wallets on 90 days of their fills, with costs
│   ├── analysis/
│   │   ├── strategy_identifier.py   # Works out how a wallet trades
│   │   ├── strategy_scorer.py       # Five numbers per strategy, fading with time
│   │   ├── regime_detector.py       # Market phase of each coin
│   │   ├── refused_signals.py       # Plays refused ideas to their end
│   │   └── features.py              # Numbers from candles
│   ├── signals/
│   │   ├── signal_schema.py         # What an idea looks like
│   │   ├── strategy_side.py         # Which way a strategy trades
│   │   ├── signal_processor.py      # Drops, merges and sorts ideas
│   │   ├── decision_engine.py       # Ranks them
│   │   ├── decision_firewall.py     # Every check before a trade
│   │   ├── ev_gate.py               # Does the idea earn more than it costs?
│   │   ├── agent_scoring.py         # How reliable each source is
│   │   ├── calibration.py           # Does 60% sure mean right in 60% of cases?
│   │   ├── kelly_sizing.py          # Size
│   │   ├── alpha_arena.py           # Ten built-in strategies compete
│   │   ├── crash_dips.py            # When to buy a market-wide crash
│   │   └── polymarket_offers.py     # Where to rest offers that earn Polymarket's rewards
│   ├── trading/
│   │   ├── paper_trader.py          # The paper account
│   │   ├── copy_trader.py           # Copies trades of the best wallets
│   │   ├── paper_watch.py           # Looks at open paper trades every five seconds
│   │   ├── equity_risk.py           # Limits for losses per day and from the best value
│   │   ├── portfolio_rotation.py    # When a better idea may replace an open trade
│   │   ├── crash_buyer.py           # Paper account of the crash buyer
│   │   ├── crash_orders.py          # The same with orders on Hyperliquid
│   │   ├── crash_lock.py            # When it may use real money
│   │   ├── polymarket_rewards.py    # Practice account that earns Polymarket's rewards
│   │   ├── live_trader.py           # Real orders of the main bot
│   │   └── scaling_tiers.py         # Steps from small to larger real orders
│   ├── exchanges/                   # Hyperliquid, and a comparison with Lighter
│   ├── backtest/
│   │   ├── simulator.py             # One market for all tests: fills, exits, costs, funding
│   │   ├── strategy_check.py        # Pass or fail for strategies and arena agents
│   │   ├── history.py               # Checked 5-minute prices and funding since 2020
│   │   ├── backtester.py            # Replays the fills of wallets
│   │   └── replay/                  # Runs the whole bot on stored prices
│   ├── learning/                    # What the bot learns from its own trades
│   ├── notifications/               # Telegram, and following wallets over a WebSocket
│   └── ui/v2/                       # The dashboard
├── tests/
├── data/, logs/, reports/, models/  # Written by the bot, not in the repository
```

## CLI Reference

```bash
python main.py                    # Run the bot
python main.py --once             # Single discovery + trading cycle, then exit
python main.py --core-only        # Minimal profile (no optional scanners)
python main.py --report           # Generate a report and exit
python main.py --status           # Print current status
python main.py --bootstrap        # Cold-start DB seeding from Hyperliquid API
python main.py --reset-paper      # Wipe paper trades, reset to $10k balance

# Backtester
python -m src.backtest.backtester --all-golden                  # Backtest all golden wallets
python -m src.backtest.backtester --wallet 0xabc123...          # Backtest a specific wallet
python -m src.backtest.backtester --all-golden --sweep           # Parameter sweep
python -m src.backtest.backtester --all-golden --stop-loss 0.03 # Custom SL
python -m src.backtest.backtester --list-experiments             # List past experiments
python -m src.backtest.backtester --show-experiment <id>         # View past run

# Does a strategy or arena agent have an edge? See docs/strategy-check.md
python -m scripts.strategy_check download --from 2024-01 --to 2026-11
python -m scripts.strategy_check run --strategies all,agents --holdout 2025-12-24
python -m scripts.strategy_check recorded    # What copy, options and Polymarket signals have been kept. See docs/signal-recorder.md

# The one strategy that passes the check, on paper. Runs inside the bot, or alone on a small server. See docs/crash-buyer.md
python -m scripts.crash_buyer status
python -m scripts.crash_buyer run
python -m scripts.crash_buyer alarm                # Get an email when it stops
python -m scripts.crash_buyer run --test-orders    # Real orders with play money, after test-setup and test-drill
python -m scripts.crash_buyer real-check           # What real money is still waiting for

# Polymarket's rewards for resting offers, with practice money. Runs inside the bot. See docs/polymarket-rewards.md
python -m scripts.polymarket_rewards status
python -m scripts.polymarket_rewards close         # Pull all offers, sell everything and stop for good

# Diagnostic tools
python scripts/seed_and_replay.py              # Seed sample data + backtest
python scripts/seed_and_replay.py --seed-only  # Just populate DB
python scripts/seed_and_replay.py --sweep      # Seed + parameter sweep
python scripts/prune_low_evidence_traders.py             # Dry-run: list 0-evidence/0-ROI trader rows
python scripts/prune_low_evidence_traders.py --apply --i-understand-the-risks  # Apply (backs up, reversible)
python scripts/replay_decision_cycle.py        # Replay recent approve/reject outcomes
python scripts/run_crash_monte_carlo.py        # Crash stress test
python scripts/run_rotation_shadow_mode.py     # 7-day rotation shadow mode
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
- **Regime reversal supervision:** confirmed opposite-regime readings can tighten live stops immediately. Actual close/reverse actions are separately gated by `REGIME_REVERSAL_CLOSE_ENABLED` and `REGIME_REVERSAL_REVERSE_ENABLED`.
- **Daily-loss fail-closed:** if live fill/PnL refresh fails, the kill switch activates instead of leaving the loss brake frozen.
- **Rolling drawdown required:** deployable live mode refuses to arm unless `LIVE_MAX_DRAWDOWN_USD` is set above zero.
- **Free-margin sizing:** live mirroring scales against available/free margin and uses `accountValue - totalMarginUsed` before falling back to `withdrawable`.
- **Dashboard hardening:** sensitive POST endpoints require `DASHBOARD_AUTH_TOKEN`, request bodies are size-capped, and auth cookies use signed sessions instead of the raw master token.
- **Signed ML artifacts:** alpha model pickle artifacts require a valid HMAC sidecar before they are unpickled.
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
| `COPY_TRADER_EDGE_RANK_ENABLED` | Picks the wallets to copy by how often they win, careful with short records, instead of by profit |
| `COPY_FORWARD_EDGE_ENABLED` | The same, but recent trades count more. Needs the one above |
| `COPY_SUBBOOK_EDGE_ENABLED` | Copies a wallet only in coins and directions in which copying it paid |
| `DECISION_EV_FIRST_ENABLED` | Ranks ideas by what they should earn after costs instead of by the mixed score |
| `MICROSTRUCTURE_IC_WEIGHT_ENABLED` | Trusts a source more when its confidence predicted results. Needs the one above |
| `CALIBRATION_HIERARCHICAL_ENABLED` | Lets a source with few trades borrow from similar ones when its confidence is corrected |
| `AGENT_BANDIT_ALLOCATOR_ENABLED` | Rates sources by their wins and losses instead of by fixed rules (`scripts/a2_thompson_divergence_report.py` compares the two) |
| `META_LABEL_ENABLED` | Larger trades when the chance to win is better, smaller ones when it is worse |
| `LEVERAGE_EDGE_PROPORTIONAL_ENABLED` | Leverage follows the confidence instead of the copied trader's habit |
| `RL_SIZER_APPLY_TO_ORDERS` | Lets the learned position sizer change the size. Without it, it only says what it would do |
| `PORTFOLIO_NET_EXPOSURE_CAP_ENABLED` | At most three trades in the same direction |
| `ATR_STOP_FLOOR_ENABLED` | Keeps every stop at least a normal move away (`scripts/a1_stop_floor_retro_sweep.py` replays past trades with it) |
| `LIGHTER_STRATEGY_INJECTION_ENABLED` | Also takes over strategies of traders on the exchange Lighter |
| `BREAK_EVEN_STOP_ENABLED`, `TRAILING_STOP_ENABLED`, `TIME_DECAY_SL_ENABLED`, `REGIME_FLIP_EXIT_ENABLED` | More ways to close real positions. They cancel the old stop before the new one stands, so for a moment there is none |

Tested on past prices and taken out in December 2026: a strategy that traded against forced selling (-73% to -76% from 2020 to 2026), a brake for high funding (the trades it stopped did better than the others), and buying the three strongest coins while shorting the three weakest (-0.08% per day after costs, a loss in every year since 2022).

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
  │        cap · funding-rate risk · daily drawdown · EV gate
  │  Direction: not against the coin's own trend · no short after a
  │        steep fall · strategies rest in a phase that does not suit
  │        them · long/short hardening, with one small try a day
  │  Sources: per-source/day cap · calibration quarantine · source
  │        confidence floor · low-evidence trader gate
  │  Live-only: account-basis is the real live wallet, never the
  │        paper balance (require_live_balance) · cold-start clamps
  ▼
Paper Trader / Live Execution
   Feature enrichment, Kelly sizing, trade memory.
   Live mirroring re-sizes against the real wallet (account_basis).
```

## Configuration

All settings live in `config.py` and most are overridable via environment variables.

### Key Settings

```python
# Trader discovery
MAX_TRACKED_TRADERS = 2000
MIN_TRADES_FOR_STRATEGY = 10

# Scoring
SCORE_DECAY_RATE = 0.95              # per day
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
| `BOT_HARD_CUTOFF_TRADES` | `80` | Trades/day for instant bot rejection |
| `BOT_THRESHOLD` | `3` | Signal score for bot classification |
| `KELLY_MULTIPLIER` | `0.25` | Fraction of full Kelly (0.25 = quarter) |
| `FUNDING_RISK_ENABLED` | `true` | Block trades against expensive funding |
| `POLYMARKET_ENABLED` | `true` | Enable Polymarket sentiment scanner |
| `OPTIONS_FLOW_ENABLED` | `true` | Enable options flow scanner |
| `LIGHTER_ENABLED` | `true` | Enable Lighter exchange adapter |
| `ENABLE_PREDICTIVE_FORECASTER` | `true` | Enable regime forecaster |
| `ENABLE_XGBOOST_FORECASTER` | `true` | Enable ML regime model |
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
| `REGIME_REVERSAL_ENABLED` | `true` | Evaluate open live positions against the predictive regime forecaster |
| `REGIME_REVERSAL_TIGHTEN_ENABLED` | `true` | Tighten SL/TP protection when a confirmed opposite regime appears |
| `REGIME_REVERSAL_CLOSE_ENABLED` | `false` | Allow confirmed opposite regimes to close live positions before SL hit |
| `REGIME_REVERSAL_REVERSE_ENABLED` | `false` | After a confirmed close, submit an opposite-side signal through live execution/firewall |
| `REGIME_REVERSAL_CONFIRM_CYCLES` | `3` | Consecutive fast-cycle confirmations required before acting |
| `REGIME_REVERSAL_MIN_CONFIDENCE` | `0.70` | Minimum forecaster confidence for tighten/close decisions |
| `REGIME_REVERSAL_REVERSE_CONFIDENCE` | `0.82` | Higher confidence gate required for reverse entries |
| `LIVE_EXTERNAL_KILL_SWITCH_FILE` | _(none)_ | Optional file path for external kill switch; fast cycle also defaults to `/data/KILL_SWITCH` |
| `LIVE_KILL_SWITCH_STATE_FILE` | `/data/live_kill_switch_state.json` | Sticky kill-switch state restored on restart |
| `SIGNAL_LOG_ENABLED` | `true` | Record copy, options, Polymarket, whale and LLM signals for later testing |
| `SIGNAL_LOG_MIN_FREE_MB` | `1024` | Stop recording signals below this much free disk |
| `CRASH_BUYER_ENABLED` | `true` | Buy market-wide crashes in a paper account of its own. See [docs/crash-buyer.md](docs/crash-buyer.md) |
| `CRASH_BUYER_BALANCE` | `2000` | Starting balance of that account |
| `POLYMARKET_REWARDS_ENABLED` | `true` | Earn Polymarket's rewards for resting offers with practice money. See [docs/polymarket-rewards.md](docs/polymarket-rewards.md) |
| `POLYMARKET_REWARDS_BALANCE` | `2000` | Practice money of that account |
| `DASHBOARD_AUTH_TOKEN` | _(none)_ | What you type to sign in to the dashboard. Without one nobody gets in |
| `DASHBOARD_HOST`, `PORT` | `127.0.0.1`, `8080` | Where the dashboard listens |
| `DASHBOARD_SESSION_TTL_S` | `86400` | Seconds until you have to sign in again |
| `DASHBOARD_TRUSTED_ORIGIN` | _(none)_ | The exact address of the dashboard when a proxy in front of it adds HTTPS |
| `DASHBOARD_PROXY_TRUSTED_PEERS`, `DASHBOARD_TUNNEL_TRUSTED_PEERS` | _(none)_ | Addresses of that proxy, or of the end of an SSH tunnel. Others may sign in only over HTTPS or from the same machine |
| `PAPER_PORTFOLIO_GUARD_ENABLED` | `false` | Stop opening paper trades after a bad day or too large a fall from the best value. On in the server's settings |
| `PAPER_WATCH_ENABLED` | `false` | Look at open paper trades every five seconds. On in the server's settings. See [docs/paper-watch.md](docs/paper-watch.md) |
| `ALPHA_MODEL_ARTIFACT_HMAC_KEY` | _(none)_ | HMAC key for signed alpha model artifacts; required when signed-artifact enforcement is enabled |
| `ALPHA_MODEL_REQUIRE_SIGNED_ARTIFACTS` | `true` | Skip alpha model pickle artifacts unless their sidecar signature verifies |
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
| `ROTATION_DRY_RUN_TELEMETRY` | `false` | Shadow mode: simulate replacements and log telemetry only |
| `ROTATION_SHADOW_MODE_DAYS` | `0` | Planned shadow window length for operations logging |
| `FIREWALL_MAX_SIGNALS_PER_SOURCE_PER_DAY` | `0` | Per-source daily firewall pass cap (`0` disables cap) |
| `FIREWALL_CANARY_MODE` | `false` | Enable firewall canary constraints |
| `FIREWALL_CANARY_MAX_POSITIONS` | `2` | Max open positions enforced when firewall canary mode is on |
| `FIREWALL_AGGREGATE_EXPOSURE_FLOOR_USD` | `5000` | Absolute $ floor for the leveraged-notional exposure cap so a tiny live wallet isn't structurally deadlocked (margin cap stays the real capital-at-risk control) |
| `FIREWALL_MARKET_READ_USES_OPTIONS_FLOW` | `true` | Let an idea that comes from what options traders pay, and that is sure enough, go against the coin's own trend |
| `FIREWALL_RECENT_SIDE_BLOCK_MAX_HOURS` | `24` | What is blocked for past losses (a side, source, coin or copied wallet) may try one reduced paper trade after this many hours without such a trade; 0 = never, and never with real money |
| `FEATURE_COPY_CANDIDATE_COINS_MAX` | `60` | Fold this many recent copy-candidate coins into the feature-precompute universe so copy signals stop dying on `data_readiness_missing` |
| `ATR_STOP_FLOOR_ENABLED` | `false` | Keep every stop at least a normal move away. See [Switched-off parts](#switched-off-parts) |
| `DECISION_JOURNAL_ENABLED` | `true` | Record decision snapshots/outcomes that power the why-not-trading and source-PnL rollups |
| `POLYMARKET_MAX_MARKETS_PER_SCAN` | `100` | Hard cap of ranked markets processed each scan |
| `POLYMARKET_HISTORY_RETENTION_DAYS` | `1` | Days to keep the prices of Polymarket questions; 0 keeps everything, which adds a gigabyte every few days |
| `ARKHAM_API_KEY` | _(none)_ | Optional: Arkham Intelligence API key |
| `LOG_FORMAT` | `json` | Log format: `json` (production) or `text` (local) |

### Live Mode Notes

- Real orders require both `LIVE_TRADING_ENABLED=true` and `LIVE_TRADING_DUAL_CONTROL_CONFIRM=true`.
- Start with `LIVE_TIER=T0` or legacy canary mode, then go up [one step at a time](#steps-from-small-to-larger-orders).
- `LIVE_TIER` caps are downward-only: raising `LIVE_TIER` alone cannot increase exposure if the operator env caps are lower.
- `LIVE_MAX_DRAWDOWN_USD` must be set above zero before live dual-control can become deployable.
- Creating `/data/KILL_SWITCH` is the quickest file-based emergency stop; remove it only after investigating and intentionally clearing the persisted kill-switch state.
- Set `DASHBOARD_AUTH_TOKEN` before exposing the dashboard or using dashboard write actions.
- Set `ALPHA_MODEL_ARTIFACT_HMAC_KEY` if the ML alpha pipeline should reuse saved model artifacts across restarts.
- When live trading is deployable, exchange positions become the source of truth for exposure, decisioning, and health reporting.
- The paper ledger remains as a shadow book for reporting and is reconciled back to exchange truth instead of driving live risk.
- Paper-only paths such as standalone options flow and the arena champion are skipped while live trading is active so capital does not drift from the tracked book.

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

**traders** — Top 2000 tracked traders (address, PnL, win rate, bot status).
**strategies** — Detected strategies with 5-dimension scores.
**paper_trades** — Simulated trades with full SL/TP/trailing stop tracking.
**paper_account** — Single-row account state (balance, total PnL, trade count).
**golden_wallets** — Evaluated wallets with penalised equity curves.
**wallet_fills** — Historical fills for golden wallets (penalised prices, fees).
**audit_trail** — Immutable INSERT-only trade journal.
**decision_snapshots / decision_stage_events / decision_outcomes** — Per-decision journal (why-entered/rejected, stage breadcrumbs, realised outcome) powering the why-not-trading and per-source-PnL rollups.
**experiments** — Backtest results with full config and metrics.

Stored data that nothing reads any more is deleted while the bot runs (`src/data/housekeeping.py`). Trades and decisions stay for ever. The most important tables are also written to a JSON file, after each round and when the bot stops.

`DB_BACKEND=dualwrite` with `POSTGRES_DSN` keeps a copy in Postgres; SQLite stays the one that counts. `scripts/check_dualwrite_parity.py` compares the two.

## Deployment

```bash
docker build -t hl-bot .
docker run -p 127.0.0.1:8080:8080 -v "$(pwd)/data:/data" -e HL_BOT_DB=/data/bot.db \
  -e DASHBOARD_HOST=0.0.0.0 -e DASHBOARD_TUNNEL_TRUSTED_PEERS=172.17.0.1 -e DASHBOARD_AUTH_TOKEN=... hl-bot
```

`172.17.0.1` is Docker's own address on Linux, from which the sign-in seems to come.

- **On a server, on paper:** `deploy/rollout-vps-paper.sh` updates the bot and goes back to the previous version if it does not come up healthy. Follow the [checklist](docs/INVESTMENT_AUDIT_REMEDIATION.md#hardened-paper-release-checklist).
- **The crash buyer alone:** one command, see [docs/crash-buyer.md](docs/crash-buyer.md).
- **Disk space:** see [docs/paper-vps-storage.md](docs/paper-vps-storage.md).

## Troubleshooting

**"Passed: 0 | Rejected: N signals"** — Open **Refusals** in the dashboard: it names every reason in plain words, how often it was given, and whether refusing turned out to be right.

**"No fills found"** — The golden wallet pipeline hasn't run yet. Run `python main.py --bootstrap` or seed with `python scripts/seed_and_replay.py`.

**"MISSING websocket, eth_account"** — Install production deps: `pip install websocket-client eth-account`. These are only needed for the live bot loop, not for backtesting.

**The dashboard does not open** — On a server the SSH tunnel is probably down, see [docs/private-dashboard-access.md](docs/private-dashboard-access.md). If the sign-in page shows but takes no token, `DASHBOARD_AUTH_TOKEN` is not set.

**The exchange Lighter for real orders** — Its package is not part of `requirements.txt`: `pip install lighter-sdk`. Comparing prices with Lighter works without it.

## Notes

- No API key is needed for research/monitoring (uses Hyperliquid's public info endpoint)
- Paper trading is fully simulated with realistic slippage, fees, and partial fills
- All logs are structured JSON with automatic secret scrubbing
- CI gates every merge on **lint (ruff E,F,W) + the full test suite + a dependency safety check**; `.gitattributes` normalizes line endings to LF in-repo
