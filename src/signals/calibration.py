"""How sure ideas were, against how often they won.

Of the ideas that were 70% sure, about 70% should win.  Every finished paper trade is one answer, counted by source,
side and market phase; old answers count less and less.  This is only a measure: it neither changes how sure an idea is
nor refuses one, because sources that were far too sure did no worse than the others afterwards (docs/entry-rules.md).
It acts in two places: a group with few finished trades gets little leverage (``COLDSTART_CALIBRATION_MIN_SAMPLES`` in
the firewall), and no real position is opened while everything together is wrong by ``CALIBRATION_LIVE_PAUSE_ECE``.
"""
from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timezone
from collections import defaultdict

from src.data import database as db

logger = logging.getLogger(__name__)

N_BINS = 10
_PRIOR_RATE, _PRIOR_TRADES = 0.50, 10.0     # proven_evidence: what counts until a group has trades of its own
_DEFAULT_HALF_LIFE_DAYS = 30.0
_DEFAULT_LIVE_PAUSE_ECE = 0.50

_KEY_SEP = "|"
_REGIME_ANY = "any"
_SIDE_ANY = "_"


def bucket_regime(raw_regime: str) -> str:
    """Bucket a regime string into one of trend/range/crash/any.

    Per-regime calibration helps because the same source typically has
    very different reliability across regimes. We bucket coarsely
    (3 + any) so per-source samples don't fragment too aggressively.
    """
    r = (raw_regime or "").strip().lower()
    if not r or r in ("unknown", "none"):
        return "any"
    if "crash" in r or "panic" in r:
        return "crash"
    if "trend" in r or "bullish" in r or "bearish" in r or "momentum" in r:
        return "trend"
    if (
        "range" in r or "rang" in r or "neutral" in r
        or "chop" in r or "consolidation" in r or "sideways" in r
    ):
        return "range"
    return "any"


def compose_calibration_key(source: str, side: Optional[str] = None,
                            regime: Optional[str] = None) -> str:
    """Compose a (source, side, regime) calibration key.

    Side and regime default to wildcards so legacy callers that only have
    a raw source key get a consistent compound representation.
    """
    src = (source or "").strip() or "unknown"
    s = (side or "").strip().lower() or _SIDE_ANY
    if s in {"buy", "long"}:
        s = "long"
    elif s in {"sell", "short"}:
        s = "short"
    elif s != _SIDE_ANY:
        s = _SIDE_ANY
    r = (regime or _REGIME_ANY).strip().lower() or _REGIME_ANY
    return f"{src}{_KEY_SEP}{s}{_KEY_SEP}{r}"


def decompose_calibration_key(key: str) -> Tuple[str, str, str]:
    """Reverse compose_calibration_key. Legacy keys without separators
    are returned as ``(key, _SIDE_ANY, _REGIME_ANY)``.
    """
    if _KEY_SEP not in (key or ""):
        return (key or "unknown", _SIDE_ANY, _REGIME_ANY)
    parts = key.split(_KEY_SEP)
    if len(parts) == 2:
        return (parts[0], parts[1] or _SIDE_ANY, _REGIME_ANY)
    return (parts[0], parts[1] or _SIDE_ANY, parts[2] or _REGIME_ANY)


class CalibrationTracker:
    """Tracks prediction calibration across all signal sources.

    Sources are keyed on (source, side, regime). Records are bucketed
    into 10 confidence bins with exponential time decay applied to
    older outcomes.
    """

    def __init__(self, db_path: Optional[str] = None,
                 half_life_days: Optional[float] = None,
                 live_pause_ece: Optional[float] = None):
        import config
        self.db_path = db_path or config.DB_PATH
        self._use_shared_db = self.db_path == config.DB_PATH
        self.half_life_days = float(
            half_life_days
            if half_life_days is not None
            else getattr(config, "CALIBRATION_HALF_LIFE_DAYS", _DEFAULT_HALF_LIFE_DAYS)
        )
        self.live_pause_ece = float(
            live_pause_ece
            if live_pause_ece is not None
            else getattr(config, "CALIBRATION_LIVE_PAUSE_ECE", _DEFAULT_LIVE_PAUSE_ECE)
        )

        self._init_table()

        # In-memory bins: per source, per bin, weighted counts (floats).
        self._bins: Dict[str, Dict[int, Dict[str, float]]] = defaultdict(
            lambda: {i: {"total": 0.0, "wins": 0.0} for i in range(N_BINS)}
        )
        # Brier accumulators (sum of weighted squared error and weight).
        self._brier: Dict[str, Dict[str, float]] = defaultdict(
            lambda: {"sse": 0.0, "weight": 0.0}
        )
        self._load_from_db()

        total_records = sum(
            b["total"] for bins in self._bins.values() for b in bins.values()
        )
        logger.info(
            "CalibrationTracker initialized with effective records=%.1f "
            "across %d source/side/regime keys (half_life=%.1fd)",
            total_records, len(self._bins), self.half_life_days,
        )

    # ── DB plumbing ────────────────────────────────────────────────
    def _init_table(self):
        try:
            if self._use_shared_db:
                with db.get_connection() as conn:
                    if db.get_backend_name() == "postgres":
                        conn.execute("""
                            CREATE TABLE IF NOT EXISTS calibration_records (
                                id BIGSERIAL PRIMARY KEY,
                                source_key TEXT NOT NULL,
                                predicted_confidence DOUBLE PRECISION NOT NULL,
                                actual_win INTEGER NOT NULL,
                                pnl DOUBLE PRECISION,
                                coin TEXT,
                                side TEXT,
                                timestamp TIMESTAMPTZ
                            )
                        """)
                    else:
                        conn.execute("""
                            CREATE TABLE IF NOT EXISTS calibration_records (
                                id INTEGER PRIMARY KEY AUTOINCREMENT,
                                source_key TEXT NOT NULL,
                                predicted_confidence REAL NOT NULL,
                                actual_win INTEGER NOT NULL,
                                pnl REAL,
                                coin TEXT,
                                side TEXT,
                                timestamp TEXT
                            )
                        """)
                    conn.execute("""
                        CREATE INDEX IF NOT EXISTS idx_calibration_source
                        ON calibration_records(source_key)
                    """)
            else:
                import sqlite3
                conn = sqlite3.connect(self.db_path)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS calibration_records (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        source_key TEXT NOT NULL,
                        predicted_confidence REAL NOT NULL,
                        actual_win INTEGER NOT NULL,
                        pnl REAL,
                        coin TEXT,
                        side TEXT,
                        timestamp TEXT
                    )
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_calibration_source
                    ON calibration_records(source_key)
                """)
                conn.commit()
                conn.close()
        except Exception as e:
            logger.warning(f"Could not init calibration table: {e}")

    def _load_from_db(self):
        try:
            if self._use_shared_db:
                with db.get_connection(for_read=True) as conn:
                    rows = conn.execute(
                        "SELECT source_key, predicted_confidence, actual_win, "
                        "timestamp FROM calibration_records"
                    ).fetchall()
            else:
                import sqlite3
                conn = sqlite3.connect(self.db_path)
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT source_key, predicted_confidence, actual_win, "
                    "timestamp FROM calibration_records"
                ).fetchall()
                conn.close()

            now = datetime.now(timezone.utc)
            for row in rows:
                key = row["source_key"]
                conf = float(row["predicted_confidence"])
                win = int(row["actual_win"])
                weight = self._weight_for_timestamp(row["timestamp"], now)
                self._apply_record(key, conf, win, weight, propagate_global=True)
        except Exception as e:
            logger.debug(f"Could not load calibration data: {e}")

    def _weight_for_timestamp(self, ts, now: datetime) -> float:
        if self.half_life_days <= 0 or ts is None:
            return 1.0
        try:
            if isinstance(ts, datetime):
                t = ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
            else:
                s = str(ts)
                # SQLite stores ISO-8601; tolerate "Z" suffix and naive datetimes.
                if s.endswith("Z"):
                    s = s[:-1] + "+00:00"
                t = datetime.fromisoformat(s)
                if t.tzinfo is None:
                    t = t.replace(tzinfo=timezone.utc)
        except Exception:
            return 1.0
        age_days = max(0.0, (now - t).total_seconds() / 86400.0)
        return math.pow(0.5, age_days / self.half_life_days)

    # ── Recording ──────────────────────────────────────────────────
    def record(self, source_key: str, predicted_confidence: float,
               actual_win: bool, pnl: float = 0, coin: str = "",
               side: str = "", regime: Optional[str] = None):
        """Record a prediction outcome for calibration tracking.

        ``source_key`` may be a raw source name or an already-composed
        ``source|side|regime`` key. If ``side`` or ``regime`` are passed
        and ``source_key`` is not already composed, they are folded in
        so legacy callers automatically get per-side/per-regime keying.
        """
        conf = max(0.0, min(float(predicted_confidence), 1.0))
        win = 1 if actual_win else 0
        composed = self._normalize_key(source_key, side=side, regime=regime)

        # Live records carry no time discount. Prior records are weighted
        # at load time.
        self._apply_record(composed, conf, win, 1.0, propagate_global=True)

        try:
            ts_iso = datetime.now(timezone.utc).isoformat()
            if self._use_shared_db:
                with db.get_connection() as conn:
                    conn.execute(
                        "INSERT INTO calibration_records "
                        "(source_key, predicted_confidence, actual_win, pnl, "
                        "coin, side, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (composed, conf, win, pnl, coin, side, ts_iso),
                    )
            else:
                import sqlite3
                conn = sqlite3.connect(self.db_path)
                conn.execute(
                    "INSERT INTO calibration_records "
                    "(source_key, predicted_confidence, actual_win, pnl, "
                    "coin, side, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (composed, conf, win, pnl, coin, side, ts_iso),
                )
                conn.commit()
                conn.close()
        except Exception as e:
            logger.debug(f"Could not save calibration record: {e}")

    def _normalize_key(self, source_key: str, *, side: Optional[str] = None,
                       regime: Optional[str] = None) -> str:
        if _KEY_SEP in (source_key or ""):
            # Already composed -- trust the caller.
            return source_key
        return compose_calibration_key(source_key, side, regime)

    def _apply_record(self, composed_key: str, conf: float, win: int,
                      weight: float, *, propagate_global: bool) -> None:
        bin_idx = min(int(conf * N_BINS), N_BINS - 1)
        keys = [composed_key]
        if propagate_global and composed_key != "global":
            keys.append("global")
        for key in keys:
            self._bins[key][bin_idx]["total"] += weight
            if win:
                self._bins[key][bin_idx]["wins"] += weight
            err = (conf - float(win))
            self._brier[key]["sse"] += weight * err * err
            self._brier[key]["weight"] += weight

    # ── Lookups ────────────────────────────────────────────────────
    def _source_total(self, key: str) -> float:
        bins = self._bins.get(key, {})
        return float(sum(b.get("total", 0.0) for b in bins.values()))

    def get_calibration_curve(self, source_key: str = "global") -> List[Dict]:
        """For each step of 10% in how sure ideas were: how many trades, and which share of them won."""
        bins = self._bins.get(source_key, {})
        rows = []
        for i in range(N_BINS):
            total, wins = (float(bins.get(i, {}).get(name, 0.0)) for name in ("total", "wins"))
            rows.append({"bin_center": round((i + 0.5) / N_BINS, 2), "actual_win_rate": round(wins / total, 3) if total else 0.0,
                         "count": round(total, 2)})
        return rows

    def get_ece(self, source_key: str = "global") -> Optional[float]:
        bins = self._bins.get(source_key, {})
        total = float(sum(b.get("total", 0.0) for b in bins.values()))
        if total <= 0:
            return None
        ece = 0.0
        for i in range(N_BINS):
            bin_data = bins.get(i, {"total": 0.0, "wins": 0.0})
            n = float(bin_data.get("total", 0.0))
            if n <= 0:
                continue
            predicted = (i + 0.5) / N_BINS
            actual = bin_data.get("wins", 0.0) / n
            ece += (n / total) * abs(predicted - actual)
        return round(ece, 4)

    def get_brier(self, source_key: str = "global") -> Optional[float]:
        """Return the time-weighted Brier score for a source.

        Brier = E[(confidence - outcome)^2]. Lower is better; 0 is
        perfect. Unlike ECE, Brier penalises lack of discrimination
        — a constant 0.5 predictor scores 0.25 here even with perfect
        ECE.
        """
        bucket = self._brier.get(source_key)
        if not bucket or bucket["weight"] <= 0:
            return None
        return round(bucket["sse"] / bucket["weight"], 4)

    def get_sample_size(self, source_key: str = "global") -> float:
        return self._source_total(source_key)

    def proven_evidence(self, source: str, side: Optional[str] = None,
                        regime: Optional[str] = None) -> Tuple[float, float]:
        """Public: ``(calibrated_edge, source+side_sample_size)`` for
        "is this source proven enough to risk live capital" gates (algo #1).

        Uses the empirical-Bayes ladder so the edge borrows strength from the
        source's pooled parents and the sample size reflects pooled
        source+side evidence rather than one thin regime cell."""
        return self._eb_rate(source, side, regime)

    # ── Hierarchical / empirical-Bayes helpers ───────────────────
    def _agg_over(self, *, exact: Optional[str] = None,
                  prefix: Optional[str] = None) -> Tuple[float, float]:
        """Aggregate ``(total, wins)`` over matching stored cells.

        Records are only ever stored at the fine ``source|side|regime`` key
        (plus ``global``) -- intermediate parents are never written -- so a
        parent ladder level is the POOLED aggregate of its children, obtained
        by prefix-summing every non-global key. ``exact`` matches one key;
        ``prefix`` sums every non-global key starting with it."""
        tot = 0.0
        wins = 0.0
        for key, bins in self._bins.items():
            if exact is not None:
                if key != exact:
                    continue
            elif prefix is not None:
                if key == "global" or not key.startswith(prefix):
                    continue
            else:
                continue
            for b in bins.values():
                tot += float(b.get("total", 0.0))
                wins += float(b.get("wins", 0.0))
        return tot, wins

    def _eb_rate(self, source_key: str, side: Optional[str],
                 regime: Optional[str]) -> Tuple[float, float]:
        """Empirical-Bayes win-rate that lets a thin ``source|side|regime``
        cell borrow strength from its (pooled) parents up the ladder::

            global -> source|* -> source|side|* -> source|side|regime

        Each level's pooled rate is shrunk toward its already-shrunk parent
        estimate ``est = (wins + K*parent)/(n + K)``. Returns ``(rate, n_ss)``
        where ``n_ss`` is the source+side pooled sample size -- the
        source-specific evidence backing the estimate (global's huge N must
        not make every source look well-sampled)."""
        if _KEY_SEP in (source_key or ""):
            src, s, r = decompose_calibration_key(source_key)
        else:
            src = source_key or "unknown"
            s = side or _SIDE_ANY
            r = bucket_regime(regime) if regime else _REGIME_ANY
        if s in {"buy", "long"}:
            s = "long"
        elif s in {"sell", "short"}:
            s = "short"
        sep = _KEY_SEP
        k = _PRIOR_TRADES
        est = _PRIOR_RATE

        n_g, w_g = self._agg_over(exact="global")
        if n_g > 0:
            est = (w_g + k * est) / (n_g + k)
        n_src, w_src = self._agg_over(prefix=f"{src}{sep}")
        if n_src > 0:
            est = (w_src + k * est) / (n_src + k)
        n_ss, w_ss = self._agg_over(prefix=f"{src}{sep}{s}{sep}")
        if n_ss > 0:
            est = (w_ss + k * est) / (n_ss + k)
        n_fine, w_fine = self._agg_over(exact=compose_calibration_key(src, s, r))
        if n_fine > 0:
            est = (w_fine + k * est) / (n_fine + k)
        return float(est), float(n_ss)

    def is_live_paused(self) -> bool:
        """Return True if the global calibrator says live trading is unsafe."""
        ece = self.get_ece("global")
        if ece is None:
            return False
        return ece >= self.live_pause_ece

    def get_all_stats(self) -> Dict[str, Dict]:
        stats: Dict[str, Dict] = {}
        for key in self._bins:
            total = self._source_total(key)
            if total <= 0:
                continue
            ece = self.get_ece(key)
            stats[key] = {
                "total_records": round(total, 2),
                "ece": ece,
                "brier": self.get_brier(key),
                "calibration_quality": self._quality_label(ece),
            }
        return stats

    def _quality_label(self, ece) -> str:
        if ece is None:
            return "cold start (no data)"
        if ece < 0.05:
            return "excellent"
        if ece < 0.10:
            return "good"
        if ece < 0.20:
            return "fair"
        return "poor"
