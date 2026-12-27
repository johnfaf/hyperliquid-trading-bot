"""
Track record of every source of ideas
=====================================
Keeps what the finished trades of each source earned (a kind of strategy, a copied wallet, the options flow, ...) and
says how much that source may trade.

One rule decides.  It looks at money, not at how often a source won (docs/entry-rules.md has the test):

  new     fewer than SOURCE_POLICY_JUDGE_AFTER_TRADES finished trades: somewhat smaller and fewer trades
  active  the usual size
  paused  its finished trades clearly lost money.  The firewall still lets it try one small paper trade a day
"""
import json
import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional

from src.analysis.trade_analytics import ONE_TRY_SIZE, money_verdict, return_stats
from src.core.clock_provider import unix_now, utc_now
from src.data import database as db

logger = logging.getLogger(__name__)

NO_OPINION = 0.5    # the trust in a source that has not finished enough trades
TRUST_SPAN = 0.125  # results move the trust this far at most: they say little about the next trade
OWN_SHARE = 0.6     # of an idea's confidence stays its own, the rest comes from the trust in its source
KEPT = 200          # the latest signals of a source, which are stored and judged


@dataclass
class SourceScore:
    """What the finished trades of one source say."""
    source_key: str          # e.g. "strategy:momentum_long", "copy_trade:0xabc...", "options_flow:options_momentum"
    total_signals: int = 0
    correct_signals: int = 0
    total_pnl: float = 0.0
    total_return: float = 0.0
    finished: int = 0        # trades with a known result, of the latest signals
    accuracy: float = 0.0    # share of them that made money; shown, but it decides nothing
    avg_return: float = 0.0  # what they returned on average, after costs, of the amount they moved
    error: float = 0.0       # how far chance may have moved that average (standard error)
    dynamic_weight: float = NO_OPINION  # the trust in this source
    last_updated: str = ""


class AgentScorer:
    """
    Tracks what the trades of every source earned.

    Usage:
    1. When a trade is about to open: signal_id = scorer.record_signal(source_key, signal_data)
    2. When it closes: scorer.record_outcome(source_key, signal_id, pnl, return_pct)
    3. Before the next one: scorer.get_source_policy(source_key)
    """

    def __init__(self, config: Optional[Dict] = None):
        cfg = config or {}
        # In-memory score tracking
        self.scores: Dict[str, SourceScore] = {}
        self._trade_history: Dict[str, List[Dict]] = defaultdict(list)

        self.policy_enabled = bool(cfg.get("policy_enabled", True))
        self.judge_after = max(2, int(cfg.get("policy_judge_after_trades", 30)))
        self.losing_t = max(0.1, float(cfg.get("policy_losing_t", 2.0)))
        self.new_max_per_day = max(0, int(cfg.get("policy_new_max_trades_per_day", 4)))
        self.max_per_day = max(0, int(cfg.get("policy_max_trades_per_day", 8)))
        self.new_size_multiplier = float(cfg.get("policy_new_size_multiplier", 0.75))

        # Load existing scores from DB
        self._load_scores()

        logger.info(f"AgentScorer initialized with {len(self.scores)} tracked sources")

    def _load_scores(self):
        """Load existing scores from database.

        LOW-FIX LOW-7: use db.get_connection() instead of raw sqlite3.connect
        so all writes share the same WAL journal and avoid checkpoint stalls
        when concurrent writes are in flight from the main trading loop.
        """
        try:
            with db.get_connection() as conn:
                # Create table if not exists
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS agent_scores (
                        source_key TEXT PRIMARY KEY,
                        total_signals INTEGER DEFAULT 0,
                        correct_signals INTEGER DEFAULT 0,
                        total_pnl REAL DEFAULT 0,
                        total_return REAL DEFAULT 0,
                        accuracy REAL DEFAULT 0,
                        sharpe REAL DEFAULT 0,
                        dynamic_weight REAL DEFAULT 0.5,
                        trade_history TEXT DEFAULT '[]',
                        last_updated TEXT
                    )
                """)
                # Safe migration: add total_return column if missing
                try:
                    conn.execute("ALTER TABLE agent_scores ADD COLUMN total_return REAL DEFAULT 0")
                except Exception:
                    pass  # Column already exists

                rows = conn.execute("SELECT * FROM agent_scores").fetchall()
                for row in rows:
                    row = dict(row)
                    score = SourceScore(
                        source_key=row["source_key"],
                        total_signals=row["total_signals"],
                        correct_signals=row["correct_signals"],
                        total_pnl=row["total_pnl"],
                        total_return=row.get("total_return", 0) or 0,
                        last_updated=row["last_updated"] or "",
                    )
                    self.scores[row["source_key"]] = score

                    try:
                        self._trade_history[row["source_key"]] = json.loads(row.get("trade_history", "[]"))[-KEPT:]
                    except Exception:
                        continue
                    self._restore(score)
        except Exception as e:
            logger.warning(f"Could not load agent scores: {e}")

    def _restore(self, score: SourceScore):
        """Work out from the stored trades what the table does not hold.

        The totals were counted twice for a while; where the history still has every signal, they are counted again.
        """
        self._recalculate(score.source_key)
        done = self._completed_history(score.source_key)
        if done and len(self._trade_history[score.source_key]) >= score.total_signals:
            score.correct_signals = sum(1 for trade in done if trade.get("correct"))
            score.total_pnl = sum(float(trade.get("pnl") or 0.0) for trade in done)
            score.total_return = sum(float(trade.get("return_pct") or 0.0) for trade in done)

    def _save_score(self, source_key: str):
        """Persist a single source's score to DB."""
        try:
            score = self.scores.get(source_key)
            if not score:
                return

            history_json = json.dumps(self._trade_history.get(source_key, [])[-KEPT:])

            # LOW-FIX LOW-7 (continued): use shared WAL connection pool
            with db.get_connection() as conn:
                conn.execute("""
                    INSERT INTO agent_scores
                    (source_key, total_signals, correct_signals, total_pnl,
                     total_return, accuracy, dynamic_weight, trade_history, last_updated)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (source_key) DO UPDATE SET
                        total_signals = EXCLUDED.total_signals,
                        correct_signals = EXCLUDED.correct_signals,
                        total_pnl = EXCLUDED.total_pnl,
                        total_return = EXCLUDED.total_return,
                        accuracy = EXCLUDED.accuracy,
                        dynamic_weight = EXCLUDED.dynamic_weight,
                        trade_history = EXCLUDED.trade_history,
                        last_updated = EXCLUDED.last_updated
                """, (source_key, score.total_signals, score.correct_signals,
                      score.total_pnl, score.total_return, score.accuracy,
                      score.dynamic_weight, history_json,
                      utc_now().isoformat()))
        except Exception as e:
            logger.warning(f"Could not save agent score for {source_key}: {e}")

    # ─── Recording ────────────────────────────────────────────

    def record_signal(self, source_key: str, signal_data: Dict) -> str:
        """
        Record that a signal was generated. Returns a signal_id for tracking.
        Call this when a signal is about to be executed.

        The row is stored at once, so that the count survives a restart.
        """
        if source_key not in self.scores:
            self.scores[source_key] = SourceScore(source_key=source_key)

        score = self.scores[source_key]
        score.total_signals += 1
        score.last_updated = utc_now().isoformat()

        signal_id = f"{source_key}:{score.total_signals}:{int(unix_now())}"

        self._trade_history[source_key].append({
            "signal_id": signal_id,
            "timestamp": utc_now().isoformat(),
            "coin": signal_data.get("coin", ""),
            "side": signal_data.get("side", ""),
            "confidence": signal_data.get("confidence", 0),
            "pnl": None,  # Filled when outcome is recorded
            "correct": None,
        })

        self._save_score(source_key)

        return signal_id

    def record_outcome(self, source_key: str, signal_id: str, pnl: float, return_pct: float = 0.0):
        """
        Record the outcome of a trade.
        Call this when a paper trade closes.

        ``return_pct`` is the result after costs as a share of the amount the trade moved.
        """
        if source_key not in self.scores:
            self.scores[source_key] = SourceScore(source_key=source_key)

        score = self.scores[source_key]
        correct = pnl > 0
        if signal_id and any(entry["signal_id"] == signal_id and entry.get("pnl") is not None
                             for entry in self._trade_history[source_key]):
            logger.debug("Outcome of %s was already recorded", signal_id)
            return

        # Update running totals
        if correct:
            score.correct_signals += 1
        score.total_pnl += pnl
        score.total_return += return_pct

        # Update trade history
        history = self._trade_history[source_key]
        matched = False
        for entry in reversed(history):
            if signal_id and entry["signal_id"] == signal_id:
                entry["pnl"] = pnl
                entry["correct"] = correct
                entry["return_pct"] = return_pct
                matched = True
                break

        if not matched:
            # This signal never went through record_signal() for this source (live_orphan, mis-tagged copies, ...).
            # Counted without an entry, a source once showed 103 correct signals out of 0.
            history.append({
                "signal_id": signal_id,
                "timestamp": utc_now().isoformat(),
                "coin": "",
                "side": "",
                "confidence": 0.0,
                "pnl": pnl,
                "correct": correct,
                "return_pct": return_pct,
                "synthetic_signal": True,
            })
            logger.debug("Added a history entry for %s: signal_id=%s was not recorded before", source_key, signal_id)

        # total_signals never falls below the correct ones or the stored history
        score.total_signals = max(score.total_signals, score.correct_signals, len(history))
        self._recalculate(source_key)
        self._save_score(source_key)

        logger.info(f"Agent score update [{source_key}]: pnl=${pnl:.2f}, "
                    f"won {score.accuracy:.0%}, average {score.avg_return:+.2%}, trust {score.dynamic_weight:.0%}")

    def rebuild_source_from_trades(
        self,
        source_key: str,
        completed_trades: List[Dict],
        *,
        persist: bool = True,
    ) -> SourceScore:
        """Rebuild a single source's score from an authoritative trade list.

        Used by ``scripts/recompute_agent_scores.py`` to repair the
        decoupling production audit found between the agent_scores DB
        columns and the actual paper_trades outcomes (e.g.
        ``strategy:unknown`` showed total_signals=0 / correct_signals=103,
        and momentum_short showed total_pnl=+468 while paper_trades had
        only one matching completed entry).

        ``completed_trades`` is a list of dicts in CHRONOLOGICAL order,
        each with at least ``pnl`` and optionally ``coin``, ``side``,
        ``confidence``, ``return_pct``, ``timestamp``, ``signal_id``.
        Caller is responsible for excluding tainted / reconciler-close
        rows before passing them in.

        Reuses the canonical ``_recalculate`` so the result matches
        exactly what the live path would produce.  Returns the rebuilt
        SourceScore.
        """
        score = SourceScore(source_key=source_key)
        history: List[Dict] = []
        correct = 0
        total_pnl = 0.0
        total_return = 0.0
        for i, t in enumerate(completed_trades):
            pnl = float(t.get("pnl", 0.0) or 0.0)
            ret = float(t.get("return_pct", 0.0) or 0.0)
            is_win = pnl > 0
            if is_win:
                correct += 1
            total_pnl += pnl
            total_return += ret
            history.append({
                "signal_id": str(t.get("signal_id") or f"{source_key}:{i+1}"),
                "timestamp": str(t.get("timestamp") or ""),
                "coin": str(t.get("coin", "") or ""),
                "side": str(t.get("side", "") or ""),
                "confidence": float(t.get("confidence", 0.0) or 0.0),
                "pnl": pnl,
                "correct": is_win,
                "return_pct": ret,
            })
        score.total_signals = len(history)
        score.correct_signals = correct
        score.total_pnl = round(total_pnl, 4)
        score.total_return = round(total_return, 6)
        if history:
            score.last_updated = history[-1].get("timestamp") or utc_now().isoformat()
        else:
            score.last_updated = utc_now().isoformat()

        self.scores[source_key] = score
        self._trade_history[source_key] = history[-KEPT:]
        self._recalculate(source_key)
        if persist:
            self._save_score(source_key)
        return self.scores[source_key]

    # ─── Scoring ──────────────────────────────────────────────

    def _recalculate(self, source_key: str):
        """Everything the finished trades of a source say."""
        score = self.scores.get(source_key)
        if not score:
            return
        done = self._completed_history(source_key)
        stats = return_stats(trade["return_pct"] for trade in done if trade.get("return_pct") is not None)
        score.accuracy = sum(1 for trade in done if trade.get("correct")) / len(done) if done else 0.0
        score.finished, score.avg_return, score.error = stats["count"], stats["avg_return"], stats["error"]
        score.dynamic_weight = self._trust(score)

    def _trust(self, score: SourceScore) -> float:
        """0.5 until a source can be judged; then up to TRUST_SPAN more or less, the clearer it made or lost money."""
        if score.finished < self.judge_after or not score.avg_return:
            return NO_OPINION
        clearness = score.avg_return / score.error if score.error > 0 else math.copysign(math.inf, score.avg_return)
        return NO_OPINION + TRUST_SPAN * max(-1.0, min(1.0, clearness / self.losing_t))

    def _status(self, score: SourceScore) -> str:
        """"active", "warmup" (too few finished trades to judge) or "paused" (they clearly lost money)."""
        if not self.policy_enabled:
            return "active"
        verdict = money_verdict(count=score.finished, avg_return=score.avg_return, error=score.error,
                                judge_after=self.judge_after, losing_t=self.losing_t)
        return {"insufficient": "warmup", "losing": "paused"}.get(verdict, "active")

    # ─── Query ────────────────────────────────────────────────

    def get_weight(self, source_key: str) -> float:
        """The trust in a source, 0.5 when nothing is known about it."""
        score = self.scores.get(source_key)
        return score.dynamic_weight if score else NO_OPINION

    def get_source_key(self, signal) -> str:
        """Generate a source_key from a TradeSignal."""
        if hasattr(signal, 'source'):
            source = signal.source.value if hasattr(signal.source, 'value') else str(signal.source)
        else:
            source = signal.get("source", "unknown")
        source = str(source or "unknown").strip().lower() or "unknown"

        stype = ""
        if hasattr(signal, 'strategy_type'):
            stype = signal.strategy_type
        elif isinstance(signal, dict):
            stype = signal.get("strategy_type", "")

        trader_address = ""
        if hasattr(signal, "trader_address"):
            trader_address = getattr(signal, "trader_address", "")
        elif isinstance(signal, dict):
            trader_address = signal.get("trader_address", "") or signal.get("source_trader", "")
        trader_address = str(trader_address or "").strip().lower()

        if source == "copy_trade":
            # Route through the canonical builder so a truncated address can
            # never re-fragment agent_scorer state (the historical address[:10]
            # bug).  Full addresses pass through as copy_trade:0x<40hex>;
            # truncated/malformed fall back to the untagged "copy_trade" key.
            # strict=False keeps the scoring hot path from ever raising.
            from src.signals.source_key import copy_trade_source_key
            return str(copy_trade_source_key(trader_address, strict=False))
        stype = str(stype or "").strip().lower()
        if stype and stype != "unknown":
            return f"{source}:{stype}"
        if source == "strategy":
            return "strategy:untagged"
        return source

    def _completed_history(self, source_key: str) -> List[Dict]:
        history = self._trade_history.get(source_key, []) or []
        return [entry for entry in history[-KEPT:] if entry.get("pnl") is not None]

    def _row(self, score: SourceScore) -> Dict:
        done = self._completed_history(score.source_key)
        return {
            "source_key": score.source_key,
            "status": self._status(score),
            "completed_trades": score.finished,
            "win_rate": round(score.accuracy, 3),
            "avg_return": round(score.avg_return, 6),
            "error": round(score.error, 6),
            "dynamic_weight": round(score.dynamic_weight, 3),
            "total_pnl": round(score.total_pnl, 2),
            "recent_pnl": round(sum(float(trade.get("pnl") or 0.0) for trade in done[-10:]), 2),
            "last_trade_at": done[-1].get("timestamp") if done else score.last_updated,
        }

    def get_scorecard(self) -> List[Dict]:
        """One row per source, for the firewall and the dashboard; the most trusted first."""
        rows = [self._row(score) for score in list(self.scores.values())]
        rows.sort(key=lambda row: (("active", "warmup", "paused").index(row["status"]), -row["dynamic_weight"],
                                   row["source_key"]))
        return rows

    def get_source_policy(self, source_key: str) -> Dict:
        """How much a source may trade now."""
        row = self._row(self.scores.get(source_key) or SourceScore(source_key=source_key))
        status = row["status"]
        cap, size = self.max_per_day, 1.0
        if not self.policy_enabled:
            cap = 0
        elif status == "warmup":
            cap, size = self.new_max_per_day, self.new_size_multiplier
        elif status == "paused":
            size = ONE_TRY_SIZE
        return {**row, "blocked": status == "paused", "max_signals_per_day": cap, "size_multiplier": size}

    def apply_weights_to_signals(self, signals: List) -> List:
        """Move each idea's confidence a little towards the trust in its source."""
        for signal in signals:
            trust = self.get_weight(self.get_source_key(signal))
            signal.confidence = signal.confidence * OWN_SHARE + trust * (1 - OWN_SHARE)
            signal.source_accuracy = trust
        return signals
