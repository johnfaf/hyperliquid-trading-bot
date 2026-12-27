"""What every part of the bot does, whether it works right now, and what it waits for.

Most parts are quiet most of the time.  This tells one that has nothing to do from one that is off or broken.
"""
from contextlib import closing
from datetime import datetime, timezone
import logging
from pathlib import Path
import sqlite3
import time

import config
from src.core.api_manager import get_manager
from src.data import decision_journal, refusals, signal_log
from src.trading.crash_buyer import path_for as crash_buyer_file
from src.trading.equity_risk import paper_status
from src.trading.paper_watch import WATCH
from src.ui.v2.desk import host_status, read_sqlite
from src.ui.v2.state import get_components
from src.ui.v2.trade_review import STOPS

log = logging.getLogger(__name__)

ON, WAITING, OFF = ("Works", "good"), ("Waiting", "neutral"), ("Off", "neutral")
LIMITED, BROKEN = ("Limited", "warn"), ("Broken", "bad")
JOBS = {
    "pilot_report": "Daily report of the paper trades",
    "paper_funding": "Funding payments of the paper trades",
    "copy_forward": "Copy trading study, without orders",
    "forward_shadow": "Bitcoin trend study, without orders",
    "exit_scorecard": "Study of exit prices",
    "absorption_report": "Study of large orders",
    "study_backup": "Encrypted backup of the studies",
    "stock": "US stocks on paper money, at Alpaca",
    "stock_report": "Report of the stock trades",
    "stock_reconciliation": "Compares the stock trades with the broker",
    "stock_forward": "Stock study, without orders",
}


def ago(seconds):
    if seconds is None:
        return "never"
    for size, word in ((86_400, "day"), (3_600, "hour"), (60, "minute")):
        if seconds >= size:
            return f"{many(int(seconds // size), word)} ago"
    return "just now"


def many(count, word, words=None):
    return f"{count:,} {word if count == 1 else words or word + 's'}"


# ── Where ideas come from ────────────────────────────────────────

def cost_tests():
    """What the wallets' last trades would have earned us, with our costs and delay."""
    try:
        with closing(read_sqlite(Path(config.DB_PATH))) as conn:
            rows = conn.execute("SELECT * FROM golden_wallets").fetchall()
    except sqlite3.Error:   # The table comes with the first test.
        return {}
    return {row["address"].lower(): dict(row) for row in rows}


def copied_wallets(tested):
    """The wallets whose trades the bot copies now, with the last look at each."""
    bot, now, found = get_components(), time.time(), {}
    for part in (bot.copy_trader, bot.position_monitor):
        try:
            looks = part.looks() if part else {}
        except Exception:
            log.warning("The copied wallets cannot be read", exc_info=True)
            continue
        for address, look in looks.items():
            if now - look["at"] < 900 and not look.get("exits_only"):   # The scan keeps a wallet it dropped for an hour.
                found[address] = look
    if bot.copy_trader:
        for address, test in tested.items():
            if test["is_golden"] and test["connected_to_live"]:
                found.setdefault(address, {"at": None, "positions": None})
    return found


def _strategies(bot, facts):
    looked = f"It searches once a day, last {ago(facts['searched'])}."
    if not facts["strategies"]:
        return WAITING, "No strategy found yet. A search takes about an hour. " + looked
    return ON, f"{many(facts['strategies'], 'strategy', 'strategies')} from {many(facts['traders'], 'wallet')}. {looked}"


def _copies(bot, facts):
    copy = bot.copy_trader
    if not copy.enabled:
        return OFF, "COPY_TRADER_ENABLED is false."
    wallets = len(copied_wallets(cost_tests()))
    if not wallets:
        return WAITING, f"No wallet to copy yet. It copies the {config.COPY_TRADER_SCAN_TOP_N} with the most profit."
    guard = copy.get_stats()["guardrail"]
    text = f"Copies {many(wallets, 'wallet')}."
    if guard["status"] in ("blocked", "paused", "trial"):
        return LIMITED, f"{text} {guard['reason']}"
    return ON, text


def _options(bot, facts):
    seen = facts["feeds"].get("options_flow", {})
    if seen.get("state") == "DOWN":
        return BROKEN, seen["reason"]
    if seen.get("state") not in ("UP", "DEGRADED"):
        return WAITING, "No look at the options market yet."
    data = seen["metadata"]
    return ON, f"Saw {many(data.get('total_trades_seen', 0), 'trade')} at the last look, {data.get('unusual_prints', 0)} of them unusual."


def _arena(bot, facts):
    stats = bot.arena.get_stats()
    if stats["qualified_signal_agents"]:
        return ON, f"{stats['qualified_signal_agents']} of {stats['total_agents']} may trade."
    return WAITING, f"None of the {stats['total_agents']} has earned enough on past prices to trade."


def _learned(bot, facts):
    stats = bot.alpha_pipeline.get_stats()
    if not stats["enabled"]:
        return OFF, "It learns from the Postgres database, which this bot does not use."
    passed = [horizon for horizon, model in stats["recent_models"].items() if model["eligible"]]
    if not passed:
        return WAITING, "No forecast has passed its own test yet."
    return ON, f"Forecasts that passed their test: {', '.join(map(str, passed))}."


def _polymarket(bot, facts):
    seen = facts["feeds"].get("polymarket", {})
    if seen.get("state") == "DOWN":
        return BROKEN, seen["reason"]
    stats = bot.polymarket.get_stats()
    if not stats["scan_count"]:
        return WAITING, "No look at the questions yet."
    return ON, f"Watches {many(stats['markets_tracked'], 'question')}. Hints since the start: {stats['signals_generated']}."


def _large_trades(bot, facts):
    stats = bot.whale_scanner.get_stats()
    if not stats["scan_count"]:
        return WAITING, "It has not looked yet."
    return ON, f"Found {many(stats['whales_found'], 'large trade')} in {many(stats['scan_count'], 'look')} since the start."


# Source, name, what it does, health record, how it is doing
IDEAS = (
    ("strategy", "Strategies of other wallets", "Finds out how profitable wallets trade, and does the same.",
     "strategy_identifier", _strategies),
    ("copy_trade", "Copy trading", "Opens the same trade when one of the best wallets opens one.", "copy_trader", _copies),
    ("options_flow", "Options traders", "Follows large Bitcoin and Ether option trades on Deribit.", "options_flow", _options),
    ("arena_champion", "Arena", "Built-in strategies compete on past prices. The best may trade.", "alpha_arena", _arena),
    ("whale_trade", "Large trades", "Follows trades above $100,000 on Crypto.com.", "whale_scanner", _large_trades),
    ("polymarket", "Polymarket odds", "Takes fast moves in crypto questions as a hint. It only reads them.",
     "polymarket", _polymarket),
    ("ml_alpha", "Learned forecast", "Learns from past prices where a coin goes next.", "alpha_pipeline", _learned),
)


# ── Checks and helpers ───────────────────────────────────────────

def _prices(bot, facts):
    feed = get_manager().get_stats()["websocket"]
    if feed["connected"] and feed["mids_tracked"] and feed["age_seconds"] < 60:
        return ON, f"Live prices of {many(feed['mids_tracked'], 'market')}."
    return LIMITED, "The live feed is silent, so prices are asked for one at a time."


def _requests(bot, facts):
    seen = get_manager().get_stats()["bucket"]
    text = f"Used {seen['used_last_minute']:,} of 1,200 points in the last minute. Refused {many(seen['refused'], 'time')} since the start."
    return LIMITED if seen["consecutive_429s"] else ON, text


def _other_exchanges(bot, facts):
    seen = facts["feeds"].get("exchange_aggregator", {})
    state = {"UP": ON, "DEGRADED": LIMITED, "DOWN": BROKEN}.get(seen.get("state"), WAITING)
    return state, {ON: "All exchanges answer.", WAITING: "Not asked yet."}.get(
        state, "Some exchanges do not answer this server. The others are enough.")


def _rules(bot, facts):
    stats = bot.firewall.get_stats()
    if not stats["total_signals"]:
        return WAITING, "No idea to judge since the start."
    return ON, f"Let {stats['passed']} of {many(stats['total_signals'], 'idea')} through since the start."


def _second_look(bot, facts):
    stats = bot.llm_filter.get_stats()
    if stats["llm_enabled"]:
        return ON, f"Asks a language model. Stopped {stats['total_filtered'] - stats['passed']} of {many(stats['total_filtered'], 'idea')}."
    return ON, "Uses fixed rules. With ANTHROPIC_API_KEY it would ask a language model, which costs money."


def _track_record(bot, facts):
    rows = bot.agent_scorer.get_scorecard()
    paused = sum(row["status"] == "paused" for row in rows)
    if not any(row["completed_trades"] for row in rows):
        return WAITING, "No finished paper trade to learn from yet."
    return ON, f"Knows {many(len(rows), 'source')}, {paused} of them paused for their losses."


def _calibration(bot, facts):
    if not facts["outcomes"]:
        return WAITING, "No finished paper trade to learn from yet."
    return ON, f"Learned from {many(facts['outcomes'], 'finished trade')}. A source needs 30 before its confidence counts in full."


def _memory(bot, facts):
    trades = bot.trade_memory.get_stats()["total_trades"]
    return (ON, f"Remembers {many(trades, 'trade')}.") if trades else (WAITING, "No finished paper trade to remember yet.")


def _forecast(bot, facts):
    stats = bot.predictive_forecaster.get_stats()
    if stats.get("synthetic_warm_start"):
        return LIMITED, "Has not seen enough real outcomes yet, so its forecasts count little."
    return ON, "Trained on real outcomes."


def _news(bot, facts):
    stats = bot.event_scanner.get_stats()
    if not stats["sources"]:
        return WAITING, "No look at the dates yet."
    failed = [name for name, source in stats["sources"].items() if not source["ok"]]
    text = f"Next: {stats['next']['what']}, {stats['next']['at'][:16].replace('T', ' ')} UTC." if stats["next"] else "No date published yet."
    text = " ".join([text, *(f"Outage: {what}." for what in stats["outages"])])
    return (LIMITED, f"{text} Cannot read: {', '.join(failed)}.") if failed else (ON, text)


def _wallet_feed(bot, facts):
    stats = bot.position_monitor.get_stats()
    if not stats["followed_wallets"] and not stats["exits_only_wallets"]:
        return WAITING, "No wallet to follow yet."
    text = f"Follows {many(stats['followed_wallets'], 'wallet')}, {many(stats['feed_fills'], 'trade')} since the start."
    return (ON if stats["connected"] else LIMITED), text if stats["connected"] else text + " Not connected."


def _recorder(bot, facts):
    path = signal_log.path_for()
    if not config.SIGNAL_LOG_ENABLED:
        return OFF, "SIGNAL_LOG_ENABLED is false."
    if not path.exists():
        return WAITING, "Nothing recorded yet."
    seen = signal_log.summary(path)
    entries = sum(row["entries"] or 0 for row in seen["sources"])
    return ON, f"{many(entries, 'idea')} of {many(len(seen['sources']), 'source')} in {many(seen['days'], 'day')}."


def _network(name, needs):
    def look(bot, facts):
        stats = getattr(bot, name).get_stats()
        return (ON, "Trained.") if stats["model_available"] else (WAITING, needs)
    return look


def _hedge(bot, facts):
    stats = bot.cross_venue_hedger.get_stats()
    return ON, f"Only writes down what it would do. So far {many(stats['total_hedges_placed'], 'hedge')}."


def _price_watch(bot, facts):
    if not config.PAPER_WATCH_ENABLED:
        return OFF, "PAPER_WATCH_ENABLED is false."
    if not WATCH.checks + WATCH.failures:
        return WAITING, "No look yet."
    text = f"{many(WATCH.checks, 'look')} since the start, {WATCH.failures} incomplete."
    return (ON, text) if WATCH.fresh() else (LIMITED, f"{text} No new trades until one is complete.")


def _loss_limits(bot, facts):
    if not config.PAPER_PORTFOLIO_GUARD_ENABLED:
        return OFF, "PAPER_PORTFOLIO_GUARD_ENABLED is false."
    seen = paper_status(now=datetime.now(timezone.utc))
    if seen["blocked"]:
        return LIMITED, f"No new trades: {STOPS.get(seen['reason'], seen['reason'].replace('_', ' '))}."
    return ON, (f"Lost ${seen['daily_loss']:,.0f} today, at most ${seen['daily_budget']:,.0f}. "
                f"${seen['drawdown']:,.0f} below the best value, at most ${seen['drawdown_budget']:,.0f}.")


def _database(bot, facts):
    with closing(read_sqlite(Path(config.DB_PATH))) as conn:
        page, pages, empty = (conn.execute(f"PRAGMA {name}").fetchone()[0] for name in ("page_size", "page_count", "freelist_count"))
    size, spare = page * pages / 1e9, page * empty / 1e9
    text = f"The file has {size:,.1f} GB."
    if spare > 1 and spare > size / 2:
        return LIMITED, f"{text} {spare:,.1f} GB of it are empty: python -m scripts.vacuum_runtime_db gives them back."
    return ON, text


HELPERS = (
    ("Prices", "Live prices of Hyperliquid, for every decision.", None, _prices),
    ("Requests to Hyperliquid", "The exchange refuses who asks for too much in a minute.", None, _requests),
    ("Prices of other exchanges", "Confirm a move, and fill in for missing prices.", None, _other_exchanges),
    ("Safety rules", "Judge every idea before it may trade.", "decision_firewall", _rules),
    ("Second look", "Compares an idea with the open trades and the past.", "llm_filter", _second_look),
    ("Track record", "Trusts each source as far as its results go.", "agent_scorer", _track_record),
    ("Confidence check", "Compares how sure an idea was with how often it won.", "calibration", _calibration),
    ("Trade memory", "Compares an idea with similar trades of the past.", "trade_memory", _memory),
    ("Market forecast", "Guesses which phase the market enters next.", "predictive_forecaster", _forecast),
    ("News calendar", "No new trades around US jobs and inflation figures and Fed decisions.", "event_scanner", _news),
    ("Wallet feed", "Reports trades of the followed wallets within seconds.", "position_monitor", _wallet_feed),
    ("Price watch", "Checks the open paper trades every few seconds.", None, _price_watch),
    ("Loss limits", "Stop new paper trades after a bad day or a long fall.", None, _loss_limits),
    ("Idea recorder", "Writes down every idea, to test it on real prices later.", None, _recorder),
    ("Neural network", "One of the arena's strategies.", "lstm_agent",
     _network("lstm_agent", "Not trained yet, or PyTorch is not installed.")),
    ("Learned trade size", "Learns from finished trades how big the next should be.", "rl_sizer",
     _network("rl_sizer", "Needs 50 finished trades, and PyTorch.")),
    ("Hedge", "Would bet against the market before a crash.", "cross_venue_hedger", _hedge),
    ("Database", "Holds everything the bot knows. Old prices are deleted.", "bg-housekeeping", _database),
)


# ── Putting it together ──────────────────────────────────────────

def _facts(path, feeds, now):
    """A few counts from the database; None where a table does not exist yet."""
    questions = {
        "traders": "SELECT COUNT(*) FROM traders WHERE active = 1",
        "strategies": "SELECT COUNT(*) FROM strategies WHERE active = 1",
        "outcomes": "SELECT COUNT(*) FROM calibration_records",
        "searched": "SELECT CAST(value AS REAL) FROM bot_state WHERE key = 'last_discovery_ts'",
    }
    facts = {"feeds": feeds, **dict.fromkeys(questions)}
    try:
        with closing(read_sqlite(path)) as db:
            for name, question in questions.items():
                try:
                    row = db.execute(question).fetchone()
                    facts[name] = row and row[0]
                except sqlite3.Error:
                    log.debug("No answer for %s", name, exc_info=True)
    except sqlite3.Error:
        log.warning("The status page cannot read the database", exc_info=True)
    if facts["searched"]:
        facts["searched"] = max(0.0, now - facts["searched"])
    return facts


def _look(bot, health, facts, record, how):
    """A part's own words, unless the bot already knows that it failed."""
    known = health.get(record)
    if record and known is None:
        return OFF, "It is not started in this mode."
    if known and known.state.value in ("FAILED", "DISABLED"):
        return (BROKEN if known.state.value == "FAILED" else OFF), known.reason
    try:
        state, text = how(bot, facts)
    except Exception:
        log.warning("No status from %s", record or how.__name__, exc_info=True)
        return LIMITED, "Its status cannot be read."
    if known and known.state.value == "DEGRADED" and state is ON:
        return LIMITED, f"{text} {known.reason}".strip()
    return state, text


def _job(job):
    if not job:
        return OFF, "Not installed."
    if job.get("result") not in (None, "success"):
        return BROKEN, f"The last run failed, {ago(job.get('age_seconds'))}."
    if not job.get("timer_active"):
        return OFF, "Its timer is stopped."
    return (WAITING, "Waits for its first run.") if job.get("age_seconds") is None else (ON, f"Last run {ago(job['age_seconds'])}.")


def snapshot() -> dict:
    now, path, bot = datetime.now(timezone.utc), Path(config.DB_PATH), get_components()
    health = bot.health_registry.get_all() if bot.health_registry else {}
    facts = _facts(path, bot.data_source_registry.snapshot() if bot.data_source_registry else {}, time.time())
    decided = decision_journal.summarize_recent_decisions(hours=24)
    sources = {row["source"]: row for row in decided.get("by_source", ())}
    def row(name, what, record, how):
        state, text = _look(bot, health, facts, record, how)
        return {"name": name, "what": what, "state": state, "now": text}

    ideas = []
    for source, *part in IDEAS:
        seen = sources.get(source, {"ideas": 0, "executed": 0, "reasons": ()})
        ideas.append({**row(*part), "ideas": seen["ideas"], "trades": seen["executed"],
                      "refused": refusals.explain(seen["reasons"][0][0]).title if seen["reasons"] else None})
    jobs = host_status(path.with_name("dashboard_ops.json"), now).get("jobs")
    return {
        "updated": now, "started": min((part.registered_at for part in health.values()), default=None),
        "ideas": ideas, "helpers": [row(*part) for part in HELPERS],
        "jobs": [dict(zip(("name", "state", "now"), (name, *_job(jobs.get(key))))) for key, name in JOBS.items()] if jobs else None,
        "crash_buyer": config.CRASH_BUYER_ENABLED and crash_buyer_file().exists(),
        "real_money": bool(config.LIVE_TRADING_ENABLED or getattr(bot.live_trader, "live_requested", False)),
    }
