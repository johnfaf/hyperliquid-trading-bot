"""
Agent / Signal Source Scoring System
=====================================
Tracks prediction accuracy per signal source and dynamically weights them.

Every signal source (strategy types, copy traders, options flow) gets scored
based on its historical accuracy. Better sources get higher weight,
bad sources fade out via time decay.

This is what turns the system from "equal voting" into "meritocratic voting."
"""
import logging
import math
import json
from datetime import datetime, timezone
from typing import Dict, List, Optional
from collections import defaultdict
from dataclasses import dataclass, asdict

# ★ Clock-injection discipline (CI ratchet): use the swappable clock
# provider instead of raw stdlib wall-clock reads so the replay
# harness can slide all time reads to a deterministic window.
from src.core.clock_provider import unix_now, utc_now

from src.data import database as db

logger = logging.getLogger(__name__)

# Time decay: how quickly old performance fades
DECAY_HALF_LIFE_TRADES = 50   # After 50 trades, weight of old data is halved

# Calendar decay on top of trade-count decay. A source that hasn't produced
# a tracked outcome in N days is treated as stale even if its trade-count
# history looks healthy — markets change, and a source that performed in
# the past quarter but hasn't traded recently shouldn't keep its full
# weight. Idle thresholds and multipliers are picked so a source dropping
# off for 2 weeks halves its weight, and a month idle quarters it.
SOURCE_IDLE_DOWNWEIGHT_DAYS = 14
SOURCE_STALE_DOWNWEIGHT_DAYS = 30
SOURCE_IDLE_WEIGHT_MULTIPLIER = 0.50
SOURCE_STALE_WEIGHT_MULTIPLIER = 0.25


@dataclass
class SourceScore:
    """Performance score for a signal source."""
    source_key: str          # e.g. "strategy:momentum_long", "copy:0xabc...", "options_flow"
    total_signals: int = 0
    correct_signals: int = 0
    total_pnl: float = 0.0
    total_return: float = 0.0
    accuracy: float = 0.0    # Correct / total
    sharpe: float = 0.0
    avg_return: float = 0.0
    weighted_accuracy: float = 0.0  # Time-decay weighted
    dynamic_weight: float = 0.5     # Current weight (0-1)
    last_updated: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


class AgentScorer:
    """
    Tracks and scores signal sources based on historical outcomes.

    Usage:
    1. When a signal is generated: scorer.record_signal(source_key, signal_data)
    2. When a trade closes: scorer.record_outcome(signal_id, pnl, return_pct)
    3. Before execution: weight = scorer.get_weight(source_key)
    """

    def __init__(self, config: Optional[Dict] = None):
        cfg = config or {}
        # In-memory score tracking
        self.scores: Dict[str, SourceScore] = {}

        # Trade-level tracking for time decay
        self._trade_history: Dict[str, List[Dict]] = defaultdict(list)

        # A2 Thompson-sampling allocator (default OFF -> get_weight stays
        # byte-identical; allocator is lazy so no object/state unless on).
        try:
            import config as _cfg_mod
            self._bandit_enabled = bool(cfg.get(
                "bandit_allocator_enabled",
                getattr(_cfg_mod, "AGENT_BANDIT_ALLOCATOR_ENABLED", False),
            ))
            self._bandit_blend = float(cfg.get(
                "bandit_blend",
                getattr(_cfg_mod, "AGENT_BANDIT_BLEND", 1.0),
            ))
        except Exception:
            self._bandit_enabled = bool(cfg.get("bandit_allocator_enabled", False))
            self._bandit_blend = float(cfg.get("bandit_blend", 1.0))
        self._bandit = None

        # Source policy thresholds. These gate weak sources before they keep
        # consuming paper/live capacity.
        self.policy_enabled = bool(cfg.get("policy_enabled", True))
        self.policy_min_closed_trades = int(cfg.get("policy_min_closed_trades", 3))
        self.policy_keep_top_n = int(cfg.get("policy_keep_top_n", 5))
        self.policy_pause_weight = float(cfg.get("policy_pause_weight", 0.12))
        self.policy_degrade_weight = float(cfg.get("policy_degrade_weight", 0.32))
        # Warmup/degraded per-day signal caps.  Previously 1/1 each, which
        # meant a single rejected signal burned the whole day's budget for
        # that source (observed in production: `options_flow (1/1)` hit on
        # the first signal of the day, so every subsequent options-flow
        # candidate was rejected with `rejected_source_cap`).  Raised to
        # 3 (warmup) / 2 (degraded) so a source in evaluation can still
        # place a handful of canary-sized trades per day and build the
        # history that eventually promotes it to "active".
        self.policy_warmup_max_signals_per_day = int(
            cfg.get("policy_warmup_max_signals_per_day", 3)
        )
        self.policy_degraded_max_signals_per_day = int(
            cfg.get("policy_degraded_max_signals_per_day", 2)
        )
        self.policy_warmup_size_multiplier = float(
            cfg.get("policy_warmup_size_multiplier", 0.75)
        )
        self.policy_degraded_size_multiplier = float(
            cfg.get("policy_degraded_size_multiplier", 0.60)
        )
        self.policy_warmup_min_confidence = float(
            cfg.get("policy_warmup_min_confidence", 0.45)
        )
        self.policy_degraded_min_confidence = float(
            cfg.get("policy_degraded_min_confidence", 0.55)
        )
        self.policy_dynamic_caps_enabled = bool(
            cfg.get("policy_dynamic_caps_enabled", True)
        )
        self.policy_active_min_signals_per_day = int(
            cfg.get("policy_active_min_signals_per_day", 3)
        )
        self.policy_active_max_signals_per_day = int(
            cfg.get("policy_active_max_signals_per_day", 8)
        )
        if self.policy_active_max_signals_per_day < self.policy_active_min_signals_per_day:
            self.policy_active_max_signals_per_day = self.policy_active_min_signals_per_day
        self.policy_strong_min_closed_trades = int(
            cfg.get("policy_strong_min_closed_trades", 12)
        )
        self.policy_strong_win_rate = float(cfg.get("policy_strong_win_rate", 0.55))
        self.policy_strong_recent_pnl_floor = float(
            cfg.get("policy_strong_recent_pnl_floor", 0.0)
        )
        # Options-flow per-day cap graduation. The warmup/degraded fixed
        # caps default to 1/day in prod, which throttled options-flow
        # directional signals to ~1 trade/day (observed: 23 of 93
        # decisions / 6h rejected on this source cap). Once an
        # options_flow source has produced more than
        # ``options_flow_cap_min_trades`` closed trades it has a real
        # track record -- graduate its per-day cap to
        # ``options_flow_graduated_cap`` instead of leaving it stuck in
        # the warmup/degraded throttle. Never overrides a hard
        # ``paused``/blocked source (that's a safety stop).
        self.options_flow_cap_graduation_enabled = bool(
            cfg.get("options_flow_cap_graduation_enabled", True)
        )
        self.options_flow_cap_min_trades = int(
            cfg.get("options_flow_cap_min_trades", 3)
        )
        self.options_flow_graduated_cap = int(
            cfg.get("options_flow_graduated_cap", 4)
        )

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
                        accuracy=row["accuracy"],
                        sharpe=row["sharpe"],
                        dynamic_weight=row["dynamic_weight"],
                        last_updated=row["last_updated"] or "",
                    )
                    self.scores[row["source_key"]] = score

                    # Load trade history for time decay
                    try:
                        history = json.loads(row.get("trade_history", "[]"))
                        self._trade_history[row["source_key"]] = history[-200:]
                    except Exception:
                        continue
                    self._restore(score)
        except Exception as e:
            logger.warning(f"Could not load agent scores: {e}")

    def _restore(self, score: SourceScore):
        """Bring back what the table does not hold.

        The weighted accuracy was missing after every restart.  It then read 0%, which paused each source whose last
        trades had lost, and a paused source closes no trade that would have corrected it.  The totals were counted
        twice for a while; where the history still has every signal, they are counted again.
        """
        done = self._completed_history(score.source_key)
        if not done:
            return
        self._recalculate(score.source_key)
        if len(self._trade_history[score.source_key]) >= score.total_signals:
            score.correct_signals = sum(1 for trade in done if trade.get("correct"))
            score.total_pnl = sum(float(trade.get("pnl") or 0.0) for trade in done)
            score.total_return = sum(float(trade.get("return_pct") or 0.0) for trade in done)

    def _save_score(self, source_key: str):
        """Persist a single source's score to DB."""
        try:
            score = self.scores.get(source_key)
            if not score:
                return

            history_json = json.dumps(self._trade_history.get(source_key, [])[-200:])

            # LOW-FIX LOW-7 (continued): use shared WAL connection pool
            with db.get_connection() as conn:
                conn.execute("""
                    INSERT INTO agent_scores
                    (source_key, total_signals, correct_signals, total_pnl,
                     total_return, accuracy, sharpe, dynamic_weight, trade_history, last_updated)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (source_key) DO UPDATE SET
                        total_signals = EXCLUDED.total_signals,
                        correct_signals = EXCLUDED.correct_signals,
                        total_pnl = EXCLUDED.total_pnl,
                        total_return = EXCLUDED.total_return,
                        accuracy = EXCLUDED.accuracy,
                        sharpe = EXCLUDED.sharpe,
                        dynamic_weight = EXCLUDED.dynamic_weight,
                        trade_history = EXCLUDED.trade_history,
                        last_updated = EXCLUDED.last_updated
                """, (source_key, score.total_signals, score.correct_signals,
                      score.total_pnl, score.total_return, score.accuracy, score.sharpe,
                      score.dynamic_weight, history_json,
                      utc_now().isoformat()))
        except Exception as e:
            logger.warning(f"Could not save agent score for {source_key}: {e}")

    # ─── Recording ────────────────────────────────────────────

    def record_signal(self, source_key: str, signal_data: Dict) -> str:
        """
        Record that a signal was generated. Returns a signal_id for tracking.
        Call this when a signal is about to be executed.

        Persists the score row to the DB immediately so that downstream
        consumers reading ``agent_scores`` (notably the live-mirror
        promotion gate in ``src/learning/promotion_gate.py``) see a row
        with ``total_signals >= 1`` from the very first call.  Before
        this persistence, the live-mirror check that runs *immediately
        after* the paper trade fires would SELECT NULL and reject with
        ``no_agent_score_row`` even though the in-memory counter had
        already incremented — meaning even brand-new sources could never
        accumulate the row needed for bootstrap-tier promotion.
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

        # Persist immediately so the promotion gate sees this signal in
        # the same trading cycle.  ``_save_score`` is the same writer
        # ``record_outcome`` uses, with INSERT ... ON CONFLICT DO UPDATE,
        # so the cost is one UPSERT per emitted signal (a few ms).
        self._save_score(source_key)

        return signal_id

    def record_outcome(self, source_key: str, signal_id: str,
                        pnl: float, return_pct: float = 0.0,
                        close_metadata: dict = None):
        """
        Record the outcome of a trade.
        Call this when a paper trade closes.

        Parameters
        ----------
        source_key, signal_id, pnl, return_pct
            Standard trade outcome fields.
        close_metadata
            Optional dict with close-context fields used for loss
            attribution. Recognised keys (all optional):
              - close_reason: str
              - entry_price: float
              - exit_price: float
              - atr_pct: float
              - side: "long" | "short"
              - leverage: float

        Loss-attribution gate
        ---------------------
        When BANDIT_SKIP_NOISE_STOPS_ENABLED is True AND close_metadata is
        provided AND the close classifies as NOISE_STOP / RECONCILED, BOTH
        the static scorer counters (correct_signals / total_pnl /
        dynamic_weight) AND the bandit feed are skipped. The source isn't
        penalised either way for the bot's own too-tight stop or a
        book-keeping reconciliation close.

        Default-OFF: when the flag is False or no close_metadata is
        provided, behaviour is byte-identical to the legacy implementation
        (both static and bandit update on every outcome).
        """
        if source_key not in self.scores:
            self.scores[source_key] = SourceScore(source_key=source_key)

        score = self.scores[source_key]
        correct = pnl > 0
        if signal_id and any(entry["signal_id"] == signal_id and entry.get("pnl") is not None
                             for entry in self._trade_history[source_key]):
            logger.debug("Outcome of %s was already recorded", signal_id)
            return

        # ── Loss-attribution gate (flag-gated, default OFF) ──
        skip_outcome: bool = False
        bandit_won = bool(correct)
        try:
            import config as _cfg
            if (
                getattr(_cfg, "BANDIT_SKIP_NOISE_STOPS_ENABLED", False)
                and close_metadata
            ):
                from src.signals.loss_attribution import (
                    ClassifyInputs, classify_close, bandit_outcome,
                )
                ci = ClassifyInputs(
                    pnl=float(pnl),
                    close_reason=str(close_metadata.get("close_reason", "")),
                    entry_price=float(close_metadata.get("entry_price", 0.0)),
                    exit_price=float(close_metadata.get("exit_price", 0.0)),
                    atr_pct=float(close_metadata.get("atr_pct", 0.0)),
                    side=str(close_metadata.get("side", "")),
                    leverage=float(close_metadata.get("leverage", 1.0)),
                )
                cls = classify_close(ci)
                outcome = bandit_outcome(cls, pnl)
                if outcome is None:
                    # NOISE_STOP or RECONCILED: skip BOTH static and bandit.
                    skip_outcome = True
                    logger.info(
                        "Outcome skipped for %s: close class=%s "
                        "(loss attribution gate -- legacy + bandit both ignored)",
                        source_key, cls.value,
                    )
                else:
                    bandit_won = bool(outcome)
        except Exception as _e:
            logger.debug("loss-attribution gate failed for %s: %s",
                         source_key, _e)

        if not skip_outcome:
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
                # ★ PHASE 5 FIX: signal_id never went through
                # record_signal() for this source.  Production audit
                # found this happens for live_orphan, strategy:unknown,
                # mis-tagged copy_trade flows, etc -- yielding the
                # impossible invariant ``correct_signals > total_signals``
                # (43 rows in prod, e.g. strategy:unknown n=0 corr=103).
                # Synthesise a history entry so _recalculate sees the
                # outcome and accuracy stays accurate, then sync
                # total_signals up to history length so the basic
                # n >= correct invariant holds.
                fallback = close_metadata or {}
                history.append({
                    "signal_id": signal_id,
                    "timestamp": utc_now().isoformat(),
                    "coin": str(fallback.get("coin", "") or ""),
                    "side": str(fallback.get("side", "") or ""),
                    "confidence": float(fallback.get("confidence", 0.0) or 0.0),
                    "pnl": pnl,
                    "correct": correct,
                    "return_pct": return_pct,
                    "synthetic_signal": True,
                })
                logger.debug(
                    "Synthesised history entry for %s signal_id=%s "
                    "(no prior record_signal call)",
                    source_key, signal_id,
                )

            # Enforce the invariant total_signals >= correct_signals
            # AND total_signals >= len(completed_history).
            score.total_signals = max(
                score.total_signals,
                score.correct_signals,
                len(history),
            )

            # Recalculate scores with time decay
            self._recalculate(source_key)
            self._save_score(source_key)

            # A2 (default OFF): feed the same win/loss outcome into the
            # Thompson allocator. Best-effort -- never break score recording.
            if getattr(self, "_bandit_enabled", False):
                try:
                    self._bandit_alloc().update(source_key, won=bandit_won)
                except Exception as exc:
                    logger.debug("bandit update failed for %s: %s", source_key, exc)

        logger.info(f"Agent score update [{source_key}]: pnl=${pnl:.2f}, "
                    f"accuracy={score.accuracy:.0%}, weight={score.dynamic_weight:.2f}")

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

        Reuses the canonical ``_recalculate`` so the resulting
        dynamic_weight / accuracy / sharpe match exactly what the live
        path would produce.  Returns the rebuilt SourceScore.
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

        # Install the rebuilt state, then run the canonical recompute so
        # accuracy / weighted_accuracy / sharpe / dynamic_weight are
        # derived with identical math to the live path.
        self.scores[source_key] = score
        self._trade_history[source_key] = history[-200:]
        self._recalculate(source_key)
        if persist:
            self._save_score(source_key)
        return self.scores[source_key]

    # ─── Scoring ──────────────────────────────────────────────

    def _recalculate(self, source_key: str):
        """Recalculate scores with exponential time decay."""
        score = self.scores.get(source_key)
        if not score:
            return

        history = self._trade_history.get(source_key, [])
        completed = [t for t in history if t.get("pnl") is not None]

        if not completed:
            score.accuracy = 0.0
            score.dynamic_weight = 0.5
            return

        # Raw accuracy
        total = len(completed)
        correct = sum(1 for t in completed if t.get("correct"))
        score.accuracy = correct / total if total > 0 else 0

        # Time-decay weighted accuracy
        # More recent trades have exponentially higher weight
        weighted_correct = 0.0
        weighted_total = 0.0
        for i, trade in enumerate(completed):
            # Weight: more recent = higher (exponential decay)
            age = total - i - 1  # 0 = most recent
            weight = math.exp(-0.693 * age / DECAY_HALF_LIFE_TRADES)  # 0.693 = ln(2)
            weighted_total += weight
            if trade.get("correct"):
                weighted_correct += weight

        score.weighted_accuracy = weighted_correct / weighted_total if weighted_total > 0 else 0

        # Sharpe-like score: mean return / std return.
        # ★ H25 FIX: route through canonical helper so this Sharpe is
        # comparable to replay_backtester / alpha_arena / golden_wallet.
        returns = [t.get("return_pct", 0) for t in completed if t.get("return_pct") is not None]
        if len(returns) >= 5:
            from src.analysis.sharpe import sharpe_per_trade
            score.sharpe = sharpe_per_trade(returns)
            score.avg_return = sum(returns) / len(returns)
        else:
            score.sharpe = 0
            score.avg_return = sum(returns) / len(returns) if returns else 0

        # Dynamic weight: blend of accuracy and recency
        # Formula: 0.5 * weighted_accuracy + 0.3 * raw_accuracy + 0.2 * sharpe_normalized
        # ★ L7 FIX: previous divisor 2.0 saturated at Sharpe 2.0 — making
        # Sharpe 2.0 and 4.0 indistinguishable.  4.0 keeps the upper end
        # discriminative (Sharpe 1 -> 0.25, Sharpe 2 -> 0.5, Sharpe 3 -> 0.75,
        # Sharpe 4 -> 1.0) while still giving thin-edge sources a meaningful
        # 0.05–0.25 floor.
        sharpe_norm = min(max(score.sharpe / 4.0, 0), 1)  # Normalize sharpe to 0-1
        score.dynamic_weight = (
            0.5 * score.weighted_accuracy +
            0.3 * score.accuracy +
            0.2 * sharpe_norm
        )
        score.dynamic_weight = max(0.05, min(score.dynamic_weight, 1.0))  # Clamp to 0.05-1.0

    # ─── Query ────────────────────────────────────────────────

    def _bandit_alloc(self):
        """Lazily build the Thompson allocator (only when A2 is enabled)."""
        if self._bandit is None:
            from src.signals.bandit_allocator import ThompsonAllocator
            self._bandit = ThompsonAllocator()
        return self._bandit

    def get_weight(self, source_key: str) -> float:
        """Source weight. Default == the legacy dynamic-weight path
        (byte-identical). With A2 enabled, blend in a Thompson posterior
        sample by ``self._bandit_blend`` (best-effort: any allocator
        error falls back to the legacy weight)."""
        legacy = self._legacy_get_weight(source_key)
        if not getattr(self, "_bandit_enabled", False):
            return legacy
        try:
            s = float(self._bandit_alloc().sample(source_key))
            b = max(0.0, min(1.0, float(self._bandit_blend)))
            return max(0.0, min(1.0, (1.0 - b) * legacy + b * s))
        except Exception as exc:
            logger.debug("bandit get_weight blend failed for %s: %s", source_key, exc)
            return legacy

    def _legacy_get_weight(self, source_key: str) -> float:
        """Get the current dynamic weight for a signal source.

        Applies calendar decay on top of the stored dynamic_weight: idle
        sources (no tracked outcome for N days) get halved, stale sources
        (no outcome for ~1 month) get quartered. Trade-count decay still
        runs at score-update time inside ``_update_score``.
        """
        score = self.scores.get(source_key)
        if not score or score.total_signals < 5:
            return 0.5  # Default weight for new/unknown sources
        weight = float(score.dynamic_weight)
        idle_days = self._source_idle_days(score)
        if idle_days is None:
            return weight
        if idle_days >= SOURCE_STALE_DOWNWEIGHT_DAYS:
            return max(0.05, weight * SOURCE_STALE_WEIGHT_MULTIPLIER)
        if idle_days >= SOURCE_IDLE_DOWNWEIGHT_DAYS:
            return max(0.05, weight * SOURCE_IDLE_WEIGHT_MULTIPLIER)
        return weight

    @staticmethod
    def _source_idle_days(score: SourceScore) -> Optional[float]:
        """Return how many days ago this source last produced an outcome.

        Returns ``None`` when ``last_updated`` is missing or unparseable
        (treat as fresh rather than stale, since a parsing bug shouldn't
        silently quarter every source's weight).
        """
        raw = (score.last_updated or "").strip()
        if not raw:
            return None
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            delta = utc_now() - dt
            return max(0.0, delta.total_seconds() / 86400.0)
        except (TypeError, ValueError):
            return None

    def get_accuracy(self, source_key: str) -> float:
        """Get the time-decay weighted accuracy for a source."""
        score = self.scores.get(source_key)
        if not score:
            return 0.0
        return score.weighted_accuracy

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

    def get_all_scores(self) -> List[Dict]:
        """Get scores for all tracked sources, sorted by weight."""
        result = []
        scorecard_map = {row["source_key"]: row for row in self.get_scorecard()}
        for key, score in self.scores.items():
            source_row = scorecard_map.get(key, {})
            result.append({
                "source_key": key,
                "total_signals": score.total_signals,
                "accuracy": round(score.accuracy, 3),
                "weighted_accuracy": round(score.weighted_accuracy, 3),
                "sharpe": round(score.sharpe, 3),
                "dynamic_weight": round(score.dynamic_weight, 3),
                "total_pnl": round(score.total_pnl, 2),
                "completed_trades": int(source_row.get("completed_trades", 0)),
                "status": source_row.get("status", "unknown"),
                "recent_pnl": round(float(source_row.get("recent_pnl", 0.0) or 0.0), 2),
            })
        result.sort(key=lambda x: x["dynamic_weight"], reverse=True)
        return result

    def _completed_history(self, source_key: str) -> List[Dict]:
        history = self._trade_history.get(source_key, []) or []
        return [entry for entry in history if entry.get("pnl") is not None]

    def _eligible_ranks(self) -> Dict[str, int]:
        eligible = []
        for source_key in set(self.scores) | set(self._trade_history):
            completed = self._completed_history(source_key)
            if len(completed) < self.policy_min_closed_trades:
                continue
            score = self.scores.get(source_key) or SourceScore(source_key=source_key)
            eligible.append((source_key, score.dynamic_weight, score.total_pnl, len(completed)))
        eligible.sort(key=lambda item: (item[1], item[2], item[3]), reverse=True)
        return {source_key: rank + 1 for rank, (source_key, *_rest) in enumerate(eligible)}

    def get_scorecard(self) -> List[Dict]:
        """Return per-source scorecards used by the allocator/dashboard."""
        rank_map = self._eligible_ranks()
        rows = []
        for source_key in set(self.scores) | set(self._trade_history):
            score = self.scores.get(source_key) or SourceScore(source_key=source_key)
            completed = self._completed_history(source_key)
            completed_count = len(completed)
            wins = sum(1 for item in completed if item.get("correct"))
            recent = completed[-10:]
            recent_pnl = sum(float(item.get("pnl", 0.0) or 0.0) for item in recent)
            recent_avg_return = (
                sum(float(item.get("return_pct", 0.0) or 0.0) for item in recent) / len(recent)
                if recent
                else 0.0
            )
            last_trade_at = completed[-1].get("timestamp") if completed else score.last_updated
            win_rate = wins / completed_count if completed_count > 0 else 0.0
            rank = rank_map.get(source_key)

            if not self.policy_enabled:
                status = "active"
            elif completed_count < self.policy_min_closed_trades:
                status = "warmup"
            elif (
                score.dynamic_weight <= self.policy_pause_weight
                or (
                    completed_count >= max(self.policy_min_closed_trades, 5)
                    and recent_pnl < 0
                    and score.weighted_accuracy <= (self.policy_pause_weight + 0.08)
                )
            ):
                status = "paused"
            elif (
                score.dynamic_weight <= self.policy_degrade_weight
                or (rank is not None and rank > self.policy_keep_top_n)
                or (completed_count >= max(self.policy_min_closed_trades, 3) and recent_pnl < 0)
            ):
                status = "degraded"
            else:
                status = "active"

            rows.append(
                {
                    "source_key": source_key,
                    "rank": rank,
                    "status": status,
                    "completed_trades": completed_count,
                    "win_rate": round(win_rate, 3),
                    "accuracy": round(score.accuracy, 3),
                    "weighted_accuracy": round(score.weighted_accuracy, 3),
                    "dynamic_weight": round(score.dynamic_weight, 3),
                    "sharpe": round(score.sharpe, 3),
                    "avg_return": round(score.avg_return, 4),
                    "recent_avg_return": round(recent_avg_return, 4),
                    "total_pnl": round(score.total_pnl, 2),
                    "recent_pnl": round(recent_pnl, 2),
                    "last_trade_at": last_trade_at,
                }
            )
        rows.sort(
            key=lambda row: (
                {"active": 0, "warmup": 1, "degraded": 2, "paused": 3}.get(row["status"], 9),
                row["rank"] if row["rank"] is not None else 999999,
                -row["dynamic_weight"],
            )
        )
        return rows

    def get_source_policy(self, source_key: str) -> Dict:
        """Return the current allocator policy for a source."""
        default_policy = {
            "source_key": source_key,
            "status": "unknown",
            "rank": None,
            "blocked": False,
            "max_signals_per_day": 0,
            "size_multiplier": 1.0,
            "min_confidence": 0.0,
            "dynamic_weight": round(self.get_weight(source_key), 3),
            "weighted_accuracy": round(self.get_accuracy(source_key), 3),
            "completed_trades": len(self._completed_history(source_key)),
            "recent_pnl": 0.0,
            "dynamic_cap_reason": "no_scorecard_row",
        }
        if not self.policy_enabled:
            default_policy["status"] = "active"
            return default_policy

        row = next((item for item in self.get_scorecard() if item["source_key"] == source_key), None)
        if not row:
            return {**default_policy, "status": "warmup",
                    "max_signals_per_day": self.policy_warmup_max_signals_per_day,
                    "size_multiplier": self.policy_warmup_size_multiplier,
                    "min_confidence": self.policy_warmup_min_confidence,
                    "dynamic_cap_reason": "untracked_source_warmup"}

        policy = {
            **default_policy,
            "status": row["status"],
            "rank": row["rank"],
            "dynamic_weight": row["dynamic_weight"],
            "weighted_accuracy": row["weighted_accuracy"],
            "completed_trades": row["completed_trades"],
            "recent_pnl": row["recent_pnl"],
            "win_rate": row.get("win_rate", 0.0),
        }
        if row["status"] == "paused":
            policy.update(
                {
                    "blocked": True,
                    "max_signals_per_day": 0,
                    "size_multiplier": 0.0,
                    "min_confidence": 1.0,
                    "dynamic_cap_reason": "paused",
                }
            )
        elif row["status"] == "warmup":
            policy.update(
                {
                    "max_signals_per_day": self.policy_warmup_max_signals_per_day,
                    "size_multiplier": self.policy_warmup_size_multiplier,
                    "min_confidence": self.policy_warmup_min_confidence,
                    "dynamic_cap_reason": "warmup_fixed_cap",
                }
            )
        elif row["status"] == "degraded":
            policy.update(
                {
                    "max_signals_per_day": self.policy_degraded_max_signals_per_day,
                    "size_multiplier": self.policy_degraded_size_multiplier,
                    "min_confidence": self.policy_degraded_min_confidence,
                    "dynamic_cap_reason": "degraded_fixed_cap",
                }
            )
        else:
            policy["status"] = "active"
            cap, reason = self._active_dynamic_cap(row)
            policy["max_signals_per_day"] = cap
            policy["dynamic_cap_reason"] = reason

        # Options-flow per-day cap graduation. Applied last so it can
        # lift the warmup/degraded fixed cap once the source has earned
        # a track record, but it deliberately does NOT override a
        # paused/blocked source -- a hard safety stop must stay hard.
        if (
            self.options_flow_cap_graduation_enabled
            and not policy.get("blocked")
            and str(policy.get("status", "")).lower() != "paused"
            and str(source_key or "").strip().lower().startswith("options_flow")
        ):
            completed = int(policy.get("completed_trades", 0) or 0)
            if completed > self.options_flow_cap_min_trades:
                current = int(policy.get("max_signals_per_day", 0) or 0)
                graduated = max(current, self.options_flow_graduated_cap)
                if graduated != current:
                    policy["max_signals_per_day"] = graduated
                    policy["dynamic_cap_reason"] = (
                        f"options_flow_graduated:{completed}>"
                        f"{self.options_flow_cap_min_trades}"
                        f"_cap_{current}->{graduated}"
                    )
        return policy

    def _active_dynamic_cap(self, row: Dict) -> tuple[int, str]:
        """Return a per-day cap for active sources based on realized edge."""
        if not self.policy_dynamic_caps_enabled:
            return 0, "dynamic_caps_disabled"

        min_cap = max(0, int(self.policy_active_min_signals_per_day or 0))
        max_cap = max(min_cap, int(self.policy_active_max_signals_per_day or 0))
        if max_cap <= 0:
            return 0, "active_unlimited"

        completed = int(row.get("completed_trades", 0) or 0)
        if completed < max(1, self.policy_strong_min_closed_trades):
            return min_cap, f"active_min_until_{self.policy_strong_min_closed_trades}_closed"

        win_rate = float(row.get("win_rate", 0.0) or 0.0)
        dynamic_weight = float(row.get("dynamic_weight", 0.0) or 0.0)
        recent_pnl = float(row.get("recent_pnl", 0.0) or 0.0)

        if recent_pnl < self.policy_strong_recent_pnl_floor:
            return min_cap, "recent_pnl_below_floor"

        # Blend accuracy and dynamic weight into a smooth cap.  Strong sources
        # earn more daily shots; weak-but-not-degraded sources stay alive but
        # no longer get an unlimited firehose.
        edge_score = (0.55 * dynamic_weight) + (0.45 * win_rate)
        floor = max(0.0, min(self.policy_degrade_weight, 0.95))
        normalized = (edge_score - floor) / max(1.0 - floor, 1e-6)
        normalized = max(0.0, min(1.0, normalized))

        span = max_cap - min_cap
        cap = min_cap + int(round(span * normalized))
        if win_rate >= self.policy_strong_win_rate:
            cap = max(cap, min(max_cap, min_cap + int(math.ceil(span * 0.75))))

        cap = max(min_cap, min(max_cap, cap))
        return cap, (
            f"active_dynamic_edge={edge_score:.2f};win={win_rate:.2f};"
            f"weight={dynamic_weight:.2f};recent_pnl={recent_pnl:.2f}"
        )

    def apply_weights_to_signals(self, signals: List) -> List:
        """
        Adjust signal confidence by source weight.
        Higher-performing sources get boosted, lower ones reduced.
        """
        adjusted = []
        for signal in signals:
            source_key = self.get_source_key(signal)
            weight = self.get_weight(source_key)

            if hasattr(signal, 'confidence'):
                # Blend original confidence with source weight
                original = signal.confidence
                signal.confidence = original * 0.6 + weight * 0.4
                signal.source_accuracy = self.get_accuracy(source_key)
                logger.debug(f"Weight adjust [{source_key}]: {original:.2f} -> {signal.confidence:.2f} "
                            f"(weight={weight:.2f})")
            elif isinstance(signal, dict):
                original = signal.get("confidence", 0.5)
                signal["confidence"] = original * 0.6 + weight * 0.4
                signal["source_accuracy"] = self.get_accuracy(source_key)

            adjusted.append(signal)

        return adjusted
