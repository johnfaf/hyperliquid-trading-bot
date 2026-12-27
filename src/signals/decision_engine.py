"""Puts the ideas of a round in order, best first, and logs what was chosen and why.

Its place: SignalProcessor (duplicates and opposites) -> DecisionEngine (order) -> PaperTrader (rules, then the trade).
"""
import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timezone
from collections import deque

from src.analysis.regime_detector import REGIME_STRATEGY_MAP, coin_phase, own_trend
from src.analysis.trade_analytics import trade_metadata
from src.core import clock_provider
from src.core.coin_names import strategy_coins
from src.signals.strategy_side import strategy_parameters, strategy_side, strategy_type

logger = logging.getLogger(__name__)


def trades_of(idea: Dict, trades: List[Dict]) -> List[Dict]:
    """The trades that this strategy opened or, for an idea that no strategy had (Polymarket, large trades), its source."""
    number, source = idea.get("id"), str(idea.get("source") or "strategy").lower()
    if number is not None:
        return [trade for trade in trades if trade.get("strategy_id") == number]
    return [trade for trade in trades if trade.get("strategy_id") is None and trade_metadata(trade).get("source") == source]


class DecisionEngine:
    """
    Takes cleaned strategies from SignalProcessor and produces a ranked
    decision list with clear logging of what the system decided and why.
    """

    def __init__(self, config: Optional[Dict] = None):
        cfg = config or {}
        self._detect_phase = cfg.get("coin_phase")  # asked for the phase of a coin that regime_data lacks

        # Weights for composite ranking score
        self.w_score = cfg.get("w_score", 0.35)          # Strategy score from scorer
        self.w_regime = cfg.get("w_regime", 0.25)         # Regime alignment bonus
        self.w_diversity = cfg.get("w_diversity", 0.05)   # Tie-breaker, not a quality substitute
        self.w_freshness = cfg.get("w_freshness", 0.10)   # Prefer strategies with recent activity
        self.w_consensus = cfg.get("w_consensus", 0.10)   # Dedup consensus boost

        # Minimum composite score to even consider executing
        # Lowered from 0.30 → 0.20: with thin trade history the composite
        # scores are suppressed by sample-size penalties. 0.20 lets
        # promising-but-young strategies through for paper validation.
        self.min_decision_score = cfg.get("min_decision_score", 0.20)

        # EV-first ranking (algo #3). Reads global config with a cfg-dict
        # override so tests/callers can set it directly. Default OFF.
        try:
            import config as _gcfg
        except Exception:
            _gcfg = None
        self.ev_first_enabled = bool(cfg.get(
            "ev_first_enabled", getattr(_gcfg, "DECISION_EV_FIRST_ENABLED", False)))
        self.ev_cost_r = float(cfg.get(
            "ev_cost_r", getattr(_gcfg, "DECISION_EV_COST_R", 0.12)))
        self.min_ev_r = float(cfg.get(
            "min_ev_r", getattr(_gcfg, "DECISION_MIN_EV_R", 0.0)))
        # Portfolio correlation / net-exposure cap (algo #7). Default OFF.
        self.corr_cap_enabled = bool(cfg.get(
            "corr_cap_enabled", getattr(_gcfg, "PORTFOLIO_NET_EXPOSURE_CAP_ENABLED", False)))
        self.max_same_side_positions = int(cfg.get(
            "max_same_side_positions", getattr(_gcfg, "PORTFOLIO_MAX_SAME_SIDE_POSITIONS", 3)))
        # Microstructure IC weighting (signal #6). Default OFF + observe-first:
        # scales a non-copy source's win-prob by its measured Information
        # Coefficient (no-op until the source clears min_n outcomes).
        self._ic_weight_enabled = bool(cfg.get(
            "ic_weight_enabled", getattr(_gcfg, "MICROSTRUCTURE_IC_WEIGHT_ENABLED", False)))
        self._ic_db_path = str(cfg.get(
            "ic_db_path", getattr(_gcfg, "DB_PATH", "data/bot.db")))
        self._ic_min_n = float(cfg.get(
            "ic_min_n", getattr(_gcfg, "MICROSTRUCTURE_IC_MIN_N", 20)))
        self._ic_gain = float(cfg.get(
            "ic_gain", getattr(_gcfg, "MICROSTRUCTURE_IC_GAIN", 2.5)))
        self._ic_min_w = float(cfg.get(
            "ic_min_weight", getattr(_gcfg, "MICROSTRUCTURE_IC_MIN_WEIGHT", 0.25)))
        self._ic_max_w = float(cfg.get(
            "ic_max_weight", getattr(_gcfg, "MICROSTRUCTURE_IC_MAX_WEIGHT", 1.5)))

        # Only this many ideas go on to the rules, which cost requests to the exchange
        self.max_prescreen_candidates = cfg.get("max_prescreen_candidates", 8)
        self.max_positions = cfg.get("max_positions", 8)

        # Track decisions for audit
        self._decision_history: deque = deque(maxlen=100)
        self._cycle_count = 0

        # Stats
        self.stats = {
            "total_decisions": 0,
            "total_executions": 0,
            "total_no_trade": 0,
            "total_candidates": 0,
            "total_missing_asset": 0,
            "total_missing_direction": 0,
        }

    def decide(self, strategies: List[Dict],
               regime_data: Optional[Dict] = None,
               open_positions: Optional[List[Dict]] = None) -> List[Dict]:
        """
        Rank strategies and produce a prioritized execution list.

        Args:
            strategies: Cleaned strategies from SignalProcessor (max ~5)
            regime_data: The market phase of each coin
            open_positions: Currently open paper trades

        Returns:
            The ideas above the threshold, best first, without those that are open already.  They may be more
            than the free places: the rules that follow refuse most, and then the next best has its turn.
        """
        self._cycle_count += 1
        open_positions = open_positions or []
        open_coins = {t["coin"] for t in open_positions}
        available_slots = max(0, self.max_positions - len(open_positions))

        self.stats["total_candidates"] += len(strategies)

        if not strategies:
            self._log_decision([], regime_data, available_slots)
            self.stats["total_no_trade"] += 1
            return []

        # Extract and validate coin field. Strategies without a concrete asset
        # are shadow-only; assigning a random liquid coin makes the bot trade a
        # market the strategy never actually identified.
        valid_strategies = []
        from src.data import decision_coverage

        refs = decision_coverage.expect("strategy", strategies)
        for s, ref in zip(strategies, refs):
            if ref:
                s["_coverage_ticket"] = ref
            params = strategy_parameters(s)
            # Persist parsed version so downstream doesn't re-parse
            s["parameters"] = params

            coins = strategy_coins(params)

            # Fallback 1: extract from trader's current positions in metrics
            if not coins or (coins and coins[0].lower() == "unknown"):
                metrics = s.get("metrics")
                coins = strategy_coins(metrics if isinstance(metrics, dict) else {}) or coins

            if not coins or (coins and coins[0].lower() == "unknown"):
                s["_decision_skip_reason"] = "missing_asset"
                decision_coverage.resolve(ref, "blocked", reason="missing_asset")
                self.stats["total_missing_asset"] += 1
                logger.info(
                    "Skipping non-executable strategy %s (%s): no asset in parameters/metrics",
                    s.get("name", s.get("id", "?")),
                    strategy_type(s),
                )
                continue

            # Always persist resolved coins back into params
            params["coins"] = coins
            s["parameters"] = params

            valid_strategies.append(s)

        strategies = valid_strategies
        if not strategies:
            self._log_decision([], regime_data, available_slots)
            self.stats["total_no_trade"] += 1
            return []

        # ─── Score each strategy ─────────────────────────
        scored = []
        for s in strategies:
            composite = self._compute_composite_score(
                s, regime_data, open_coins
            )
            scored.append({
                **s,
                "_composite_score": composite["total"],
                "_ev_proxy": composite.get("ev_proxy", 0.0),
                "_score_breakdown": composite,
            })

        # ─── Rank: EV-first (algo #3) or heuristic composite ─────────
        if self.ev_first_enabled:
            # Net-of-cost EV is the primary key; the composite only breaks
            # ties. A candidate must clear BOTH the composite floor and the
            # minimum EV, so EV-first is strictly MORE selective than the
            # composite gate alone -- it never loosens, only re-prioritises
            # toward expected profit.
            scored.sort(key=lambda x: (x["_ev_proxy"], x["_composite_score"]), reverse=True)

            def _ev_ok(x):
                return (x["_composite_score"] >= self.min_decision_score
                        and x["_ev_proxy"] >= self.min_ev_r)
            qualified = [s for s in scored if _ev_ok(s)]
            disqualified = [s for s in scored if not _ev_ok(s)]
        else:
            scored.sort(key=lambda x: x["_composite_score"], reverse=True)
            qualified = [s for s in scored if s["_composite_score"] >= self.min_decision_score]
            disqualified = [s for s in scored if s["_composite_score"] < self.min_decision_score]

        # ─── Portfolio correlation / net-exposure cap (algo #7) ─────
        ranked_refs = {s.get("_coverage_ticket") for s in qualified}
        qualified = self._apply_correlation_cap(qualified, open_positions)

        # ─── An idea that is open already would only take the place of another ─
        for s in qualified:
            s["_already_open"] = any((t.get("coin"), t.get("side")) == (s["_decision_coin"], s["_decision_side"])
                                     for t in trades_of(s, open_positions))
        open_refs = {s.get("_coverage_ticket") for s in qualified if s["_already_open"]}
        qualified = [s for s in qualified if not s["_already_open"]]

        max_this_cycle = self.max_prescreen_candidates if available_slots else 0
        executions = qualified[:max_this_cycle]
        overflow = qualified[max_this_cycle:]
        qualified_refs = {s.get("_coverage_ticket") for s in qualified}
        execution_refs = {s.get("_coverage_ticket") for s in executions}
        for s in scored:
            ref = s.get("_coverage_ticket")
            if ref:
                reason = ("ranked" if ref in execution_refs else "execution_capacity" if ref in qualified_refs
                          else "matching_strategy_position_exists" if ref in open_refs
                          else "portfolio_correlation_cap" if ref in ranked_refs
                          else "missing_direction" if s["_decision_side"] not in {"long", "short"}
                          else "below_ranking_threshold")
                decision_coverage.resolve(ref, "ranked" if ref in execution_refs else "blocked", reason=reason)

        # ─── Aggregate directional analysis (ChatGPT's insight) ───
        long_score, short_score = self._aggregate_directional_scores(scored)

        # ─── LOG THE DECISION (this is the key output) ────
        self._log_decision(scored, regime_data, available_slots,
                           executions=executions, disqualified=disqualified,
                           overflow=overflow, long_score=long_score,
                           short_score=short_score)

        # ─── Update stats ────────────────────────────────
        self.stats["total_decisions"] += 1
        if executions:
            self.stats["total_executions"] += len(executions)
        else:
            self.stats["total_no_trade"] += 1

        # ─── Store decision for audit trail ──────────────
        self._decision_history.append({
            "cycle": self._cycle_count,
            "timestamp": clock_provider.utc_now().isoformat(),
            "candidates": len(strategies),
            "qualified": len(qualified),
            "prescreened": len(executions),
            "long_score": long_score,
            "short_score": short_score,
            "market_bias": "long" if long_score > short_score else "short" if short_score > long_score else "neutral",
            "regime": regime_data.get("overall_regime", "unknown") if regime_data else "unknown",
            "decisions": [
                {"coin": e.get("_decision_coin", "?"),
                 "side": e.get("_decision_side", "?"),
                 "composite": e["_composite_score"]}
                for e in executions
            ],
        })

        # deque(maxlen=100) auto-trims old entries

        return executions

    def _compute_composite_score(self, strategy: Dict,
                                  regime_data: Optional[Dict],
                                  open_coins: set) -> Dict:
        """
        Compute a composite ranking score from multiple factors.
        Returns breakdown dict with individual component scores + total.
        """
        kind = strategy_type(strategy)
        raw_score = strategy.get("current_score", 0)

        # 1. Base score (normalized 0-1)
        base = min(raw_score, 1.0)

        params = strategy_parameters(strategy)
        coins = strategy_coins(params)
        target_coin = coins[0] if coins else "unknown"

        # Store for logging
        strategy["_decision_coin"] = target_coin

        # 2. Does this kind of strategy suit the phase the coin is in?
        phase, sure = coin_phase(target_coin, regime_data, self._detect_phase)
        suits = REGIME_STRATEGY_MAP.get(phase, {}) if sure >= 0.55 else {}
        regime_bonus = 1.0 if kind in suits.get("activate", ()) else -0.5 if kind in suits.get("pause", ()) else 0.3

        direction = strategy_side(strategy, lambda coin: own_trend(coin, regime_data, self._detect_phase))
        strategy["_decision_side"] = direction
        if direction not in {"long", "short"}:
            strategy["_decision_skip_reason"] = "missing_direction"
            self.stats["total_missing_direction"] += 1

        # 3. Diversification bonus — prefer coins we DON'T already have
        diversity_bonus = 1.0 if target_coin not in open_coins else 0.0

        # 4. Freshness — prefer recently active strategies
        freshness = 0.5  # Default middle value
        discovered = strategy.get("discovered_at", "")
        if discovered:
            try:
                disc_dt = datetime.fromisoformat(discovered.replace("Z", "+00:00"))
                age_hours = (clock_provider.utc_now() - disc_dt.replace(tzinfo=timezone.utc)).total_seconds() / 3600
                if age_hours < 24:
                    freshness = 1.0
                elif age_hours < 72:
                    freshness = 0.7
                else:
                    freshness = 0.3
            except (ValueError, TypeError):
                pass

        # 5. Consensus boost (from dedup)
        consensus = min(strategy.get("_dedup_count", 1) / 5.0, 1.0)

        # Weighted composite
        total = (
            base * self.w_score +
            regime_bonus * self.w_regime +
            diversity_bonus * self.w_diversity +
            freshness * self.w_freshness +
            consensus * self.w_consensus
        )
        if direction not in {"long", "short"}:
            total = -1.0

        # EV proxy (algo #3): net-of-cost expected value in R units, driven by
        # the signal's (calibrated) confidence. EV_R = p*R_win - (1-p)*R_loss
        # - cost_R. R_win comes from the risk policy's reward_multiple when
        # present, else a conservative default. Used as the primary ranking
        # key only when ev_first_enabled.
        conf_raw = strategy.get("confidence", strategy.get("current_score", base))
        try:
            p_win = max(0.0, min(float(conf_raw), 1.0))
        except (TypeError, ValueError):
            p_win = float(base)
        # Microstructure IC weighting (signal #6, default OFF). Scale a NON-copy
        # source's win-prob by its measured Information Coefficient: lean on
        # sources that demonstrably rank-predict realized returns, fade those
        # that don't. Observe-first -- source_ic_weight returns a neutral 1.0
        # until a source clears min_n outcomes, so this no-ops on cold sources
        # and is a hard no-op when the flag is off. copy (the proven edge) is
        # exempt; the weight only shapes the EV proxy used for ranking.
        if self._ic_weight_enabled:
            try:
                _src = str(strategy.get("source", "") or "").lower()
                if _src and not _src.startswith("copy"):
                    from src.analysis.signal_ic import source_ic_weight
                    _sk = str(strategy.get("source_key") or _src or kind)
                    _w = source_ic_weight(
                        _sk, self._ic_db_path, min_n=self._ic_min_n,
                        gain=self._ic_gain, min_weight=self._ic_min_w,
                        max_weight=self._ic_max_w)
                    p_win = max(0.0, min(p_win * _w, 1.0))
            except Exception:
                pass
        r_win = 1.75
        risk_policy = params.get("risk_policy") if isinstance(params, dict) else None
        if isinstance(risk_policy, dict):
            try:
                r_win = float(risk_policy.get("reward_multiple", r_win) or r_win)
            except (TypeError, ValueError):
                pass
        r_win = max(0.1, min(r_win, 10.0))
        ev_proxy = p_win * r_win - (1.0 - p_win) * 1.0 - self.ev_cost_r
        if direction not in {"long", "short"}:
            ev_proxy = -999.0

        return {
            "total": round(total, 4),
            "ev_proxy": round(ev_proxy, 4),
            "base_score": round(base, 3),
            "regime_alignment": round(regime_bonus, 3),
            "diversity": round(diversity_bonus, 3),
            "freshness": round(freshness, 3),
            "consensus": round(consensus, 3),
        }

    def _apply_correlation_cap(self, qualified: List[Dict],
                               open_positions: Optional[List]) -> List[Dict]:
        """Cap concurrent same-direction positions (algo #7).

        On a highly-correlated crypto book, N same-side positions are ~one big
        beta bet. When enabled, limit existing-open + new same-side positions to
        ``max_same_side_positions``, dropping the lowest-ranked new same-side
        candidates (``qualified`` is already in rank order). OFF => unchanged.
        """
        if not self.corr_cap_enabled:
            return qualified
        counts = {"long": 0, "short": 0}
        for p in (open_positions or []):
            side = p.get("side") if isinstance(p, dict) else getattr(p, "side", None)
            side = str(getattr(side, "value", side) or "").strip().lower()
            if side in counts:
                counts[side] += 1
        kept: List[Dict] = []
        dropped = 0
        for s in qualified:
            side = str(s.get("_decision_side", "")).strip().lower()
            if side in counts:
                if counts[side] >= self.max_same_side_positions:
                    dropped += 1
                    continue
                counts[side] += 1
            kept.append(s)
        if dropped:
            logger.info(
                "Correlation cap: dropped %d same-side candidate(s) over max %d "
                "concurrent (long=%d short=%d)",
                dropped, self.max_same_side_positions, counts["long"], counts["short"],
            )
        return kept

    def _aggregate_directional_scores(self, scored: List[Dict]) -> Tuple[float, float]:
        """
        Aggregate long vs short conviction across all candidates.
        This is the "forced convergence" insight from ChatGPT — we compute
        an overall directional bias even though we execute multiple trades.
        """
        long_score = 0.0
        short_score = 0.0

        for s in scored:
            direction = s.get("_decision_side", "neutral")
            composite = s.get("_composite_score", 0)

            if direction == "long":
                long_score += composite
            elif direction == "short":
                short_score += composite

        return round(long_score, 4), round(short_score, 4)

    def _log_decision(self, scored: List[Dict],
                      regime_data: Optional[Dict],
                      available_slots: int,
                      executions: Optional[List] = None,
                      disqualified: Optional[List] = None,
                      overflow: Optional[List] = None,
                      long_score: float = 0,
                      short_score: float = 0):
        """
        Produce the FINAL_DECISION log block that ChatGPT identified as missing.
        This is the key audit artifact.
        """
        regime = regime_data.get("overall_regime", "unknown") if regime_data else "unknown"
        executions = executions or []
        disqualified = disqualified or []
        overflow = overflow or []

        # Compact decision log — one line per candidate, not 20+ lines
        bias_str = ""
        if long_score > 0 or short_score > 0:
            bias_str = "LONG" if long_score > short_score else "SHORT" if short_score > long_score else "NEUTRAL"

        logger.info("DECISION #%d | regime=%s slots=%d/%d candidates=%d bias=%s",
                    self._cycle_count, regime, available_slots, self.max_positions, len(scored), bias_str or "N/A")

        # Log only top 5 candidates on one line each
        for i, s in enumerate(scored[:5]):
            coin = s.get("_decision_coin", "?")
            side = s.get("_decision_side", "?")
            composite = s.get("_composite_score", 0)
            marker = " <- PRESCREEN" if s in executions else " (open already)" if s.get("_already_open") else ""
            logger.info("  #%d %s %s composite=%.4f%s", i + 1, side.upper(), coin, composite, marker)

        if executions:
            logger.info("-> PRESCREENED %d candidate(s) for executable ranking", len(executions))
        else:
            reason = "no candidates" if not scored else \
                     "below threshold" if not [s for s in scored if s.get("_composite_score", 0) >= self.min_decision_score] else \
                     "no slots" if available_slots == 0 else "open already, or enough on that side"
            logger.info("-> NO TRADE this cycle (%s)", reason)

    def get_stats(self) -> Dict:
        """Return decision engine statistics."""
        return {
            **self.stats,
            "cycles": self._cycle_count,
            "total_prescreened_candidates": self.stats["total_executions"],
            "execution_rate": (self.stats["total_executions"] /
                              max(self.stats["total_candidates"], 1)),
            "no_trade_rate": (self.stats["total_no_trade"] /
                             max(self.stats["total_decisions"], 1)),
            "recent_decisions": list(self._decision_history)[-10:],
        }
