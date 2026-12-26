# Hyperliquid Auto-Research Trading Bot

An autonomous research bot that discovers profitable traders on Hyperliquid, classifies their strategies, scores them over time, and paper-trades the best ones. Ships with a reproducible sample dataset so you can run a full backtest from a fresh checkout.

## Quick Start

```bash
# Clone and install
git clone <repo-url> && cd "hyperliquid trading bot"
pip install -r requirements.txt

# Seed sample data and run a backtest (no API keys needed)
python scripts/seed_and_replay.py

# Run the live bot loop (requires websocket-client, eth_account)
python main.py
```

The seed-and-replay script populates the database with 3 golden wallets, 5 strategies, and ~600 deterministic fills, then runs the backtester against them. Everything is seeded with `seed=42` so results are identical across machines.

## How It Works

The bot runs a 3-tier scheduling loop:

**Tier 1 — Fast (60s):** Position management, stop-loss/take-profit checks, copy-trade scanning.

**Tier 2 — Trading (5 min):** Market regime detection, strategy scoring, signal processing through a 6-layer pipeline (scorer, regime filter, signal processor, decision engine, firewall, paper trader).

**Tier 3 — Discovery (24h):** Leaderboard scanning of top 2000 traders, bot detection, strategy identification, golden wallet evaluation.

The signal pipeline is deliberately aggressive: of the ~900 strategies generated per cycle, only 1-3 make it through to execution. Each signal passes through schema validation, confidence checks, exposure limits, regime alignment, conflict detection, cooldown enforcement, funding rate risk, and predictive de-risking before it can trade.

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
├── main.py                          # Orchestrator & CLI entry point
├── config.py                        # All configuration (env-overridable)
├── cli.py                           # CLI command definitions
├── requirements.txt                 # Production dependencies
├── Dockerfile                       # Container image (Railway/Docker)
├── Procfile                         # Process definition
├── docs/
│   └── SCALING_RUNBOOK.md           # Live capital ramp checklist and tier ladder
├── fixtures/
│   └── sample_data.json             # Reproducible sample dataset
├── .gitattributes                   # Enforces LF in-repo (kills CRLF diff churn)
├── scripts/
│   ├── seed_and_replay.py           # Seed DB + run backtest (one command)
│   ├── diagnose_rejections.py       # Debug why signals are rejected
│   ├── prune_low_evidence_traders.py # Dry-run-first prune of 0-evidence/0-ROI trader rows
│   └── run_crash_monte_carlo.py     # Stress testing
├── src/
│   ├── core/
│   │   ├── boot.py                  # Logging, DB init, dependency check
│   │   ├── api_manager.py           # Rate limiter (token bucket + circuit breaker)
│   │   ├── subsystem_registry.py    # Build and wire subsystems
│   │   ├── health_registry.py       # Per-subsystem health tracking
│   │   ├── health_reporter.py       # Health endpoint
│   │   ├── dependency_validator.py  # Boot-time package check
│   │   ├── env_utils.py             # Safe env-var parsing helpers
│   │   ├── account_basis.py         # Canonical live-vs-paper account-basis resolver + invariant
│   │   ├── build_info.py            # Deployed commit/build identity (/api/health, startup banner)
│   │   ├── task_runner.py           # Background thread manager
│   │   └── cycles/
│   │       ├── fast_cycle.py        # Tier 1: SL/TP, copy scanning
│   │       ├── trading_cycle.py     # Tier 2: regime, scoring, trading
│   │       ├── research_cycle.py    # Tier 3: leaderboard, bot detection
│   │       └── reporting_cycle.py   # Daily report generation
│   ├── data/
│   │   ├── database.py              # SQLite schema, persistence, backup/restore
│   │   ├── hyperliquid_client.py    # Hyperliquid API wrapper (V3)
│   │   ├── cryptocom_client.py      # Crypto.com adapter
│   │   ├── options_flow.py          # Deribit/Binance options flow
│   │   ├── polymarket_public.py     # Polymarket's order books, trades and reward pools, no key needed
│   │   ├── polymarket_scanner.py    # Polymarket prediction markets
│   │   └── exchange_aggregator.py   # Multi-exchange data
│   ├── discovery/
│   │   ├── trader_discovery.py      # Leaderboard scan, top trader tracking
│   │   ├── adaptive_bot_detector.py # Signal-based bot detection
│   │   ├── golden_wallet.py         # 90d fill download + penalised equity
│   │   └── golden_bridge.py         # Golden wallets → live copy trading
│   ├── analysis/
│   │   ├── strategy_identifier.py   # Classify trader strategies
│   │   ├── strategy_scorer.py       # 5-dimension scoring + time decay
│   │   ├── regime_detector.py       # Market regime (trending/ranging/volatile)
│   │   ├── regime_stability.py      # Regime hysteresis/debounce (opt-in)
│   │   ├── regime_strategy_filter.py # Filter strategies by regime
│   │   ├── features.py              # Feature engineering
│   │   ├── sharpe_calculator.py     # Sharpe ratio computation
│   │   └── shadow_tracker.py        # Top trader shadowing
│   ├── signals/
│   │   ├── signal_schema.py         # TradeSignal dataclass (universal contract)
│   │   ├── signal_processor.py      # Cull → dedup → conflict → compress
│   │   ├── decision_engine.py       # Composite ranking + execution priority
│   │   ├── decision_firewall.py     # 11-point validation gate
│   │   ├── kelly_sizing.py          # Kelly criterion position sizing
│   │   ├── agent_scoring.py         # Source reliability tracking
│   │   ├── calibration.py           # Prediction calibration
│   │   ├── predictive_regime_forecaster.py  # 5-input composite forecaster
│   │   ├── xgboost_regime_forecaster.py     # ML regime prediction
│   │   ├── llm_filter.py            # LLM-based signal filtering
│   │   ├── bandit_allocator.py      # A2: Thompson-sampling source allocator (module-only)
│   │   ├── crash_dips.py            # When to buy a market-wide crash
│   │   ├── polymarket_offers.py     # Where to rest offers that earn Polymarket's rewards
│   │   ├── funding_carry.py         # A4: HL ↔ CEX funding-carry math (module-only)
│   │   ├── multiplier_trace.py      # A3: runtime size/confidence multiplier trace
│   │   └── alpha_arena.py           # Strategy tournament
│   ├── trading/
│   │   ├── paper_trader.py          # Paper trading (firewall + slippage)
│   │   ├── copy_trader.py           # Copy trading engine
│   │   ├── crash_buyer.py           # Paper account that buys market-wide crashes
│   │   ├── crash_orders.py          # The same with orders on Hyperliquid
│   │   ├── hyperliquid_account.py   # The account those orders go to: testnet.py (play money) or real_money.py
│   │   ├── crash_lock.py            # When it may use real money
│   │   ├── crash_alarm.py           # Sends an email, through Healthchecks.io, when the crash buyer stops
│   │   ├── crash_report.py          # What the crash buyer tells the dashboard
│   │   ├── polymarket_rewards.py    # Practice account that earns Polymarket's rewards
│   │   ├── live_trader.py           # Live execution (agent-wallet signing)
│   │   ├── maker_first_executor.py  # A6: maker-first execution policy (module-only)
│   │   ├── scaling_tiers.py         # T0-T4 live scaling ladder
│   │   ├── cross_venue_hedger.py    # Multi-exchange hedging
│   │   └── trade_memory.py          # Trade outcome memory
│   ├── exchanges/
│   │   ├── base_adapter.py          # Exchange interface
│   │   ├── hyperliquid_adapter.py   # Hyperliquid adapter
│   │   ├── lighter_adapter.py       # Lighter exchange adapter
│   │   ├── scanner.py               # Multi-exchange scanner
│   │   ├── whale_scanner.py         # Whale activity detection
│   │   └── cross_venue.py           # Cross-venue arbitrage
│   ├── backtest/
│   │   ├── backtester.py            # Event-driven backtester
│   │   ├── backtest_engine.py       # Core backtest engine
│   │   ├── simulator.py             # The shared market simulator: fills, exits, costs, funding
│   │   ├── strategy_check.py        # Pass/fail verdict for strategies and arena agents
│   │   ├── history.py               # Verified 5m price and funding history
│   │   ├── candle_backtester.py     # Candle strategies, run through the simulator
│   │   ├── data_fetcher.py          # Historical data fetcher
│   │   ├── replay/                  # Deterministic full-pipeline replay harness
│   │   └── monte_carlo.py           # Monte Carlo stress testing
│   ├── learning/
│   │   ├── promotion_gate.py        # Paper→live walk-forward promotion gate
│   │   └── promotion_stats.py       # A5: deflated Sharpe + paired SPRT (module-only)
│   ├── notifications/
│   │   ├── telegram_alerts.py       # Telegram alerts
│   │   ├── telegram_bot.py          # Telegram command handler
│   │   ├── metrics.py               # A7: Prometheus telemetry (/metrics, no-op fallback)
│   │   └── ws_position_monitor.py   # WebSocket position monitor
│   └── ui/
│       ├── dashboard.py             # Web dashboard
│       ├── backtest_dashboard.py    # Backtest results UI
│       ├── options_dashboard.py     # Options flow UI
│       ├── reporter.py              # Report generation
│       └── report_exporter.py       # Report export
├── tests/                           # pytest test suite
├── data/                            # SQLite database (gitignored)
├── logs/                            # Daily logs (gitignored)
├── reports/                         # Generated reports (gitignored)
└── models/                          # ML models (XGBoost regime)
```

## CLI Reference

```bash
python main.py                    # Run the full 3-tier bot loop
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
python scripts/diagnose_rejections.py          # Debug signal rejections
python scripts/prune_low_evidence_traders.py             # Dry-run: list 0-evidence/0-ROI trader rows
python scripts/prune_low_evidence_traders.py --apply --i-understand-the-risks  # Apply (backs up, reversible)
python scripts/replay_decision_cycle.py        # Replay recent approve/reject outcomes
python scripts/run_crash_monte_carlo.py        # Crash stress test
python scripts/run_rotation_shadow_mode.py     # 7-day rotation shadow mode
python scripts/run_auto_backtest_loop.py --once # One offline auto-learning/backtest cycle
```

## Automated Backtest Improvement Loop

The bot can run an opt-in offline loop that repeatedly:

- builds a labelled decision dataset from `decision_snapshots` / `decision_outcomes`
- runs the continuous-learning improvement pipeline
- creates promotion/shadow packages for operator review
- runs replay validation against production audit rows when a readable SQLite live DB is available
- runs cross-coin candle research over cached historical candles
- writes JSON reports under `reports/auto_backtest`

It does **not** mutate live trading config, SL/TP, leverage, sizing, or kill-switch state.

Run once:

```bash
python scripts/run_auto_backtest_loop.py --once
```

Run continuously as a standalone process:

```bash
python scripts/run_auto_backtest_loop.py --interval-seconds 21600
```

Run inside `main.py` as a supervised background task:

```bash
AUTO_BACKTEST_LOOP_ENABLED=true
AUTO_BACKTEST_INTERVAL_SECONDS=21600
AUTO_BACKTEST_STARTUP_DELAY_SECONDS=300
```

Useful optional env vars:

- `AUTO_BACKTEST_DATASET_LIMIT=5000`
- `AUTO_BACKTEST_COINS=BTC,ETH,SOL,HYPE,XRP,DOGE,BNB,ADA,AVAX,LINK`
- `AUTO_BACKTEST_CANDLE_FETCH_MISSING=false`
- `AUTO_BACKTEST_RUN_REPLAY_VALIDATION=true`
- `AUTO_BACKTEST_LIVE_DB=data/bot.db`
- `AUTO_BACKTEST_REPORTS_DIR=reports/auto_backtest`

The v2 Backtest dashboard shows whether the loop is enabled, the active phase, and the latest cycle report.


## Live Safety And Scaling

The live path is intentionally conservative. Real order submission requires explicit operator controls, sticky emergency stops, exchange-state reconciliation, and a graduated capital ramp. The detailed operator checklist lives in [docs/SCALING_RUNBOOK.md](docs/SCALING_RUNBOOK.md).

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
- **Options dashboard lockdown:** the standalone options dashboard binds to localhost by default and refuses unauthenticated public bind unless explicitly overridden.
- **Signed ML artifacts:** alpha model pickle artifacts require a valid HMAC sidecar before they are unpickled.
- **Dual-write atomicity:** Postgres mirror writes no longer commit per statement; they commit through the owning DB transaction.

### Scaling Tiers

Set `LIVE_TIER` to climb capital exposure one rung at a time. Tiers are downward-only: they can tighten env-var limits, but they never expand beyond what the operator configured.

| Tier | Label | Max order | Max daily loss | Max position | Signals/day | Kelly dampen | Min days |
|------|-------|-----------|----------------|--------------|-------------|--------------|----------|
| `T0` | canary | `$25` | `$50` | `$50` | `25` | `0.50` | `2` |
| `T1` | seed | `$50` | `$100` | `$150` | `40` | `0.65` | `3` |
| `T2` | growth | `$100` | `$250` | `$500` | `60` | `0.80` | `5` |
| `T3` | scale | `$250` | `$600` | `$1,500` | `100` | `0.90` | `7` |
| `T4` | full | env | env | env | env | `1.00` | manual |

Use `/healthz` to confirm the resolved `active_tier`, `kelly_dampen`, `max_order_usd`, `max_position_size`, `daily_pnl_limit`, `kill_switch_active`, and `entry_metrics` after every deploy.

### Operational Hardening

- **Safe env parsing:** shared `safe_env_float`, `safe_env_int`, and `safe_env_bool` helpers clamp malformed or unsafe runtime settings instead of crashing or silently accepting bad values.
- **Atomic backups:** DB JSON backups and feature-store pickle writes use temp-file + fsync + replace semantics to avoid corrupt restart files.
- **Thread-safe metrics:** entry metrics and daily live state are guarded so the trading thread and dashboard thread cannot race.
- **Runtime health snapshot:** dashboard/API exposes subsystem health, stale heartbeats, firewall rejection summary, live kill-switch state, active tier, and free-margin state.
- **Rotation telemetry depth:** replacement decisions capture candidate/incumbent scores, reasons, and post-close outcomes.
- **Decision replay harness:** `scripts/replay_decision_cycle.py` summarizes approval/rejection reasons and execution attribution by source/regime.

## Observability & Telemetry

The bot answers "what is it doing and why isn't it trading?" without log archaeology:

- **Deployed-build identity:** `GET /api/health` returns a `version` block (`commit`, `short`, `branch`, `deployment_id`, `environment`, `process_started_at`) and `main.py` logs a one-line `BUILD commit=… branch=… deploy=…` banner at startup, sourced from Railway's `RAILWAY_GIT_*` env (local `git` fallback). Confirms the running bot is on the merged commit.
- **Why-not-trading rollup:** every trading cycle logs `Decision summary (6h): N candidates -> X executed, Y rejected | top blocks: …` and `GET /api/audit/summary?hours=6` returns the same rollup as JSON (counts by `final_status`, top rejection reasons, by source/coin). Best-effort — a journal hiccup never affects trading.
- **Per-source realized PnL:** `GET /api/audit/source-pnl?days=7` rolls up `decision_outcomes` by source (trades / acted / wins / losses / realized PnL / win-rate) so "which source actually makes money?" is provable, not inferred.
- **Prometheus (A7):** `GET /metrics` exposes decision/rejection counters and SLOs. Graceful no-op if `prometheus_client` is absent; disable with `METRICS_ENABLED=false`.
- **Multiplier-cascade trace (A3):** a zero-cost runtime trace records every size/confidence multiplier applied to a signal; a CI linter flags un-traced cascades.

### Alpha & Robustness Lanes (A1–A7)

Shipped as isolated, tested modules so each can be backtested/shadow-tested before it touches live execution:

| Lane | Capability | Status |
|------|-----------|--------|
| A1 | ATR-aware stop-loss floor | Flag-gated (`ATR_STOP_FLOOR_ENABLED=false`) |
| A3 | Multiplier-cascade linter + runtime trace | **Runtime-active** (zero-cost trace; linter in CI) |
| A7 | Prometheus telemetry + decision SLOs | **Runtime-active** (`/metrics`) |
| A2 | Thompson-sampling source allocator (`bandit_allocator`) | Module-only (shadow before wiring) |
| A5 | Deflated Sharpe + paired SPRT (`promotion_stats`) | Module-only (wire behind promotion gate) |
| A4 | HL ↔ CEX funding-carry math (`funding_carry`) | Module-only (shadow vs live funding) |
| A6 | Maker-first execution policy (`maker_first_executor`) | Module-only (backtest vs orderbook) |

A deterministic replay harness (`src/backtest/replay/`) reconstructs the full decision pipeline against recorded production state so gate-interaction regressions are caught before prod.

## Signal Pipeline

Signals flow through 6 layers before execution. Each layer can reject:

```
Strategy Scorer (914 strategies/cycle)
  │  5-dimension scoring: PnL (30%), win rate (25%), Sharpe (20%),
  │  consistency (15%), risk-adjusted return (10%)
  │  + sample-size penalty + time decay
  ▼
Regime Strategy Filter
  │  5 regimes: trending_up, trending_down, ranging, volatile, low_liquidity
  │  Compatibility matrix adjusts scores ±50% based on regime fit
  ▼
Signal Processor
  │  Step 1: Cull below min_score_threshold (0.30)
  │  Step 2: Dedup by (coin, direction) — merge agreeing strategies
  │  Step 3: Resolve conflicts — regime-aligned side wins
  │  Step 4: Compress to top 8 candidates
  ▼
Decision Engine
  │  Composite ranking: score (35%) + regime (25%) + diversity (20%)
  │                     + freshness (10%) + consensus (10%)
  │  Min composite threshold: 0.20
  │  Max 3 trades per cycle
  ▼
Decision Firewall (multi-gate validation)
  │  Core: schema · confidence floor · leverage clamp · position/
  │        per-coin limits · cooldown · conflict detection
  │  Risk: aggregate leveraged-notional exposure cap + absolute
  │        $ floor (FIREWALL_AGGREGATE_EXPOSURE_FLOOR_USD) · margin
  │        cap · funding-rate risk · daily drawdown · EV gate
  │  Direction: market-side guard (regime + options-flow + forecaster
  │        read) · regime hysteresis (opt-in) · long/short hardening
  │        with a recent-side-block deadlock escape
  │  Sources: per-source/day cap · calibration quarantine · source
  │        confidence floor (synthetic-cap exemption for copy) ·
  │        low-evidence trader gate
  │  Live-only: account-basis is the real live wallet, never the
  │        paper balance (require_live_balance) · cold-start clamps
  ▼
Paper Trader / Live Execution
   Feature enrichment, arena consensus, Kelly sizing, trade memory.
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
| `HL_BOT_DB` | `./data/bot.db` | Database path (Railway: `/data/bot.db`) |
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
| `LIVE_TIER` | _(none)_ | Optional scaling rung: `T0`, `T1`, `T2`, `T3`, or `T4`; see [docs/SCALING_RUNBOOK.md](docs/SCALING_RUNBOOK.md) |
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
| `SIGNAL_LOG_ENABLED` | `true` | Record copy, options, Polymarket, whale, liquidation and LLM signals for later testing |
| `SIGNAL_LOG_MIN_FREE_MB` | `1024` | Stop recording signals below this much free disk |
| `CRASH_BUYER_ENABLED` | `true` | Buy market-wide crashes in a paper account of its own. See [docs/crash-buyer.md](docs/crash-buyer.md) |
| `CRASH_BUYER_BALANCE` | `2000` | Starting balance of that account |
| `POLYMARKET_REWARDS_ENABLED` | `true` | Earn Polymarket's rewards for resting offers with practice money. See [docs/polymarket-rewards.md](docs/polymarket-rewards.md) |
| `POLYMARKET_REWARDS_BALANCE` | `2000` | Practice money of that account |
| `DASHBOARD_AUTH_TOKEN` | _(none)_ | Required for dashboard write actions and public dashboard deployments |
| `DASHBOARD_MAX_REQUEST_BODY_BYTES` | `65536` | Max dashboard POST body size before `413 Payload Too Large` |
| `DASHBOARD_ALLOWED_ORIGINS` | localhost | Optional comma-separated CORS allowlist; wildcard origins are ignored |
| `OPTIONS_DASHBOARD_HOST` | `127.0.0.1` | Standalone options dashboard bind host; public bind requires auth or an explicit unsafe override |
| `OPTIONS_DASHBOARD_ENABLE_ORDER_ENDPOINT` | `false` | Keeps standalone `/api/order` disabled until live Deribit execution is implemented and reviewed |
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
| `FIREWALL_MARKET_READ_USES_OPTIONS_FLOW` | `true` | Let strong options-flow + forecaster feed the market-side guard's "current read" so a lone regime label can't veto high-conviction entries |
| `FIREWALL_RECENT_SIDE_BLOCK_MAX_HOURS` | `24` | What is blocked for past losses (a side, source, coin or copied wallet) may try one reduced paper trade after this many hours without such a trade; 0 = never, and never with real money |
| `REGIME_HYSTERESIS_ENABLED` | `false` | Debounce a changed overall-regime label N cycles before the ~12 gates act on it (high-strength change still flips instantly) |
| `COPY_SOURCE_FLOOR_SYNTHETIC_EXEMPT_ENABLED` | `true` | Exempt synthetic-regime-capped copy signals from the source-confidence floor (the cap erases per-signal merit, pinning every copy to a constant below the floor) |
| `COPY_SOURCE_FLOOR_SYNTHETIC_RELAX_ENABLED` | `true` | Softer fallback to the exemption: relax (not skip) the copy source floor for synthetic-capped signals |
| `FEATURE_COPY_CANDIDATE_COINS_MAX` | `60` | Fold this many recent copy-candidate coins into the feature-precompute universe so copy signals stop dying on `data_readiness_missing` |
| `ATR_STOP_FLOOR_ENABLED` | `false` | A1: enforce an ATR-aware minimum stop-loss distance (flag-gated pending backtest) |
| `METRICS_ENABLED` | `true` | Expose Prometheus `/metrics` (graceful no-op if `prometheus_client` absent) |
| `DECISION_JOURNAL_ENABLED` | `true` | Record decision snapshots/outcomes that power the why-not-trading and source-PnL rollups |
| `POLYMARKET_MAX_MARKETS_PER_SCAN` | `100` | Hard cap of ranked markets processed each scan |
| `ARKHAM_API_KEY` | _(none)_ | Optional: Arkham Intelligence API key |
| `LOG_FORMAT` | `json` | Log format: `json` (production) or `text` (local) |

### Live Mode Notes

- Real orders require both `LIVE_TRADING_ENABLED=true` and `LIVE_TRADING_DUAL_CONTROL_CONFIRM=true`.
- Start with `LIVE_TIER=T0` or legacy canary mode, then advance one rung at a time only after the checklist in [docs/SCALING_RUNBOOK.md](docs/SCALING_RUNBOOK.md) passes.
- `LIVE_TIER` caps are downward-only: raising `LIVE_TIER` alone cannot increase exposure if the operator env caps are lower.
- `LIVE_MAX_DRAWDOWN_USD` must be set above zero before live dual-control can become deployable.
- Creating `/data/KILL_SWITCH` is the quickest file-based emergency stop; remove it only after investigating and intentionally clearing the persisted kill-switch state.
- Set `DASHBOARD_AUTH_TOKEN` before exposing the dashboard or using dashboard write actions.
- Set `ALPHA_MODEL_ARTIFACT_HMAC_KEY` if the ML alpha pipeline should reuse saved model artifacts across restarts.
- When live trading is deployable, exchange positions become the source of truth for exposure, decisioning, and health reporting.
- The paper ledger remains as a shadow book for reporting and is reconciled back to exchange truth instead of driving live risk.
- Paper-only paths such as standalone options-flow, liquidation-reversal, and arena champion execution are skipped while live trading is active so capital does not drift from the tracked book.

## Strategy Types

| Type | Description |
|------|-------------|
| `momentum_long` | Rides upward trends with leveraged longs |
| `momentum_short` | Rides downward trends with leveraged shorts |
| `mean_reversion` | Fades extended moves, expecting reversion |
| `scalping` | High-frequency small profits with tight stops |
| `swing_trading` | Multi-day directional bets |
| `funding_arb` | Captures funding rate differentials |
| `delta_neutral` | Hedged positions capturing yield |
| `trend_following` | Follows trends across timeframes |
| `breakout` | Enters on breakouts from consolidation |
| `concentrated_bet` | Large single-asset high-conviction positions |

## Database Schema

The bot uses SQLite with 13 tables. Key tables:

**traders** — Top 2000 tracked traders (address, PnL, win rate, bot status).
**strategies** — Detected strategies with 5-dimension scores.
**paper_trades** — Simulated trades with full SL/TP/trailing stop tracking.
**paper_account** — Single-row account state (balance, total PnL, trade count).
**golden_wallets** — Evaluated wallets with penalised equity curves.
**wallet_fills** — Historical fills for golden wallets (penalised prices, fees).
**audit_trail** — Immutable INSERT-only trade journal.
**decision_snapshots / decision_stage_events / decision_outcomes** — Per-decision journal (why-entered/rejected, stage breadcrumbs, realised outcome) powering the why-not-trading and per-source-PnL rollups.
**experiments** — Backtest results with full config and metrics.

The database auto-backs up to JSON on each cycle and on SIGTERM for Railway persistence.

## Deployment

See [RAILWAY_DEPLOYMENT.md](RAILWAY_DEPLOYMENT.md) for full Railway setup with persistent volumes.

```bash
# Local Docker
docker build -t hl-bot .
docker run -p 8080:8080 -v $(pwd)/data:/data hl-bot

# Railway auto-detects the Dockerfile. Set env vars in the dashboard.
```

## Troubleshooting

**"Passed: 0 | Rejected: N signals"** — Signal confidence is below the firewall threshold. Run `python scripts/diagnose_rejections.py` to see which check is blocking. During bootstrap, this is expected until the strategy DB accumulates enough history.

**"No fills found"** — The golden wallet pipeline hasn't run yet. Run `python main.py --bootstrap` or seed with `python scripts/seed_and_replay.py`.

**"MISSING websocket, eth_account"** — Install production deps: `pip install websocket-client eth-account`. These are only needed for the live bot loop, not for backtesting.

## Notes

- No API key is needed for research/monitoring (uses Hyperliquid's public info endpoint)
- Paper trading is fully simulated with realistic slippage, fees, and partial fills
- The bot is designed to run 24/7 and improve strategy selection over time
- All logs are structured JSON with automatic secret scrubbing
- Database backs up to JSON on each cycle for recovery after redeploys
- CI gates every merge on **lint (ruff E,F,W) + the full test suite + a dependency safety check**; `.gitattributes` normalizes line endings to LF in-repo
