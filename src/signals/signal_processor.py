"""
Signal Processor — Deduplication, Conflict Resolution, Aggregation, Culling
=============================================================================
Built from production log analysis showing:
  - 914 strategies generated per cycle (7447 accumulated)
  - momentum_long 0.90 AND momentum_short 0.90 simultaneously
  - concentrated_bet appearing with mediocre 0.46 confidence
  - 14 signals after regime filter still overwhelming firewall

This module sits BETWEEN strategy scoring and paper trading execution:
  Strategy Scorer → Signal Processor → Paper Trader Pipeline

Four layers:
  1. Strategy Culling — kill garbage strategies early
  2. Deduplication — collapse same coin+side+type into one signal
  3. Conflict Resolution — handle opposing signals on same coin
  4. Decision Compression — pick top N candidates from survivors
"""
import logging
from typing import Dict, List, Optional
from collections import defaultdict

from src.analysis.regime_detector import coin_phase, own_trend
from src.core.coin_names import strategy_coins
from src.signals.strategy_side import strategy_parameters, strategy_side, strategy_type

logger = logging.getLogger(__name__)


class SignalProcessor:
    """
    Pre-processes strategy signals before they reach the execution pipeline.
    Eliminates noise, resolves conflicts, and compresses decisions.
    """

    def __init__(self, config: Optional[Dict] = None):
        cfg = config or {}

        # ─── Culling thresholds ─────────────────────────
        # Lowered from 0.50 → 0.30: early-stage strategies with thin sample
        # sizes get heavily penalized by the scorer (5 trades = 0.35x), so
        # a 0.50 bar culls nearly everything before the firewall even sees it.
        self.min_score_threshold = cfg.get("min_score_threshold", 0.30)
        self.min_trades_for_cull = cfg.get("min_trades_for_cull", 10)
        self.concentrated_bet_min_confidence = cfg.get("concentrated_bet_min_confidence", 0.85)

        # ─── Dedup settings ─────────────────────────────
        # When multiple strategies say "long BTC momentum", merge them
        self.dedup_enabled = cfg.get("dedup_enabled", True)

        # ─── Conflict resolution ────────────────────────
        self.conflict_resolution = cfg.get("conflict_resolution", "own_trend")
        # Options: "own_trend" (the side of the coin's own trend, else of the best score),
        #          "block_both" (if opposing, skip the coin entirely)
        self._detect_phase = cfg.get("coin_phase")  # asked for the phase of a coin that regime_data lacks
        # Whether a trade of this coin and side pays at the moment (moments.is_good).  Such ideas stay whatever
        # their score: what the strategy did at other moments says nothing about them.
        self._is_good_moment = cfg.get("is_good_moment")

        # ─── Compression ────────────────────────────────
        self.max_signals_out = cfg.get("max_signals_out", 8)

        # Stats
        self.stats = {
            "total_in": 0,
            "culled": 0,
            "deduped": 0,
            "conflicts_resolved": 0,
            "compressed": 0,
            "total_out": 0,
        }

    def _side(self, strategy: Dict, regime_data: Optional[Dict]) -> str:
        return strategy_side(strategy, lambda coin: own_trend(coin, regime_data, self._detect_phase))

    def process(self, strategies: List[Dict],
                regime_data: Optional[Dict] = None) -> List[Dict]:
        """
        Full processing pipeline:
          strategies → cull → dedup → conflict resolve → compress → output

        Args:
            strategies: List of strategy dicts (from scorer.get_top_strategies)
            regime_data: The market phase of each coin

        Returns:
            Cleaned, deduplicated, conflict-resolved, compressed list of strategies
        """
        self.stats["total_in"] += len(strategies)

        if not strategies:
            return []

        for s in strategies if self._is_good_moment else ():
            coins = strategy_coins(strategy_parameters(s))
            s["_good_moment"] = bool(coins) and self._is_good_moment(coins[0], self._side(s, regime_data))

        # Step 1: Cull garbage
        survivors = self._cull(strategies, regime_data=regime_data)
        culled_count = len(strategies) - len(survivors)
        self.stats["culled"] += culled_count
        if culled_count > 0:
            logger.info(f"SignalProcessor: culled {culled_count} low-quality strategies "
                       f"({len(survivors)} remaining)")

        # Step 2: Deduplicate
        dedup_count = 0
        if self.dedup_enabled:
            before_dedup = len(survivors)
            survivors = self._deduplicate(survivors, regime_data=regime_data)
            dedup_count = before_dedup - len(survivors)
            self.stats["deduped"] += dedup_count
            if dedup_count > 0:
                logger.info(f"SignalProcessor: merged {dedup_count} duplicate strategies "
                           f"({len(survivors)} remaining)")

        # Step 3: Resolve conflicts (opposing signals on same coin)
        before_conflict = len(survivors)
        survivors = self._resolve_conflicts(survivors, regime_data)
        # Conflict count should never be negative — it's the count of signals DROPPED
        # due to conflicts. If the count is negative or zero, log separately.
        conflict_count = max(0, before_conflict - len(survivors))
        self.stats["conflicts_resolved"] += conflict_count
        if conflict_count > 0:
            logger.info(f"SignalProcessor: resolved {conflict_count} conflicting signals "
                       f"({len(survivors)} remaining)")
        elif len(survivors) > before_conflict:
            # Safety check: if survivors increased, something went wrong
            logger.warning(f"SignalProcessor: conflict resolution increased strategies "
                          f"({before_conflict} -> {len(survivors)}), possible dedup/copy issue")

        # Step 4: Compress — keep only top N
        before_compress = len(survivors)
        survivors = self._compress(survivors)
        compressed_count = before_compress - len(survivors)
        self.stats["compressed"] += compressed_count
        if compressed_count > 0:
            logger.info(f"SignalProcessor: compressed {compressed_count} excess signals "
                       f"({len(survivors)} remaining)")

        self.stats["total_out"] += len(survivors)

        logger.info(f"SignalProcessor: {len(strategies)} in -> {len(survivors)} out "
                   f"(culled={culled_count}, deduped={dedup_count}, "
                   f"conflicts={conflict_count}, compressed={compressed_count})")

        return survivors

    # ─── Step 1: Culling ────────────────────────────────────────

    def _cull(self, strategies: List[Dict],
              regime_data: Optional[Dict] = None) -> List[Dict]:
        """
        Remove strategies that shouldn't exist:
          - Score below threshold (after enough trades to judge)
          - concentrated_bet with sub-0.85 confidence
          - Unknown/empty strategy types

        The bar is lower for mean reversion on a coin that has no trend.
        """
        survivors = []

        # Ranging-friendly strategy types get a lower cull threshold
        _RANGING_FAVORED = {"mean_reversion", "delta_neutral", "grid", "market_making",
                            "mean_reversion_short", "mean_reversion_long"}

        for s in strategies:
            if s.get("_good_moment"):
                survivors.append(s)
                continue
            kind = strategy_type(s)
            score = s.get("current_score", 0)
            trade_count = s.get("trade_count", 0)

            threshold = self.min_score_threshold
            if kind in _RANGING_FAVORED and score < threshold:
                coins = strategy_coins(strategy_parameters(s))
                if coins and coin_phase(coins[0], regime_data, self._detect_phase)[0] == "ranging":
                    threshold *= 0.6

            # Kill strategies with enough history but poor performance
            if trade_count >= self.min_trades_for_cull and score < threshold:
                logger.debug(f"Culled {kind} (score={score:.2f}, "
                           f"trades={trade_count}) -- below threshold {threshold:.2f}")
                continue

            # concentrated_bet requires high conviction by definition
            if kind == "concentrated_bet" and score < self.concentrated_bet_min_confidence:
                logger.debug(f"Culled concentrated_bet (score={score:.2f} "
                           f"< {self.concentrated_bet_min_confidence})")
                continue

            # Skip empty/null strategy types
            if not kind:
                continue

            survivors.append(s)

        return survivors

    # ─── Step 2: Deduplication ──────────────────────────────────

    def _deduplicate(
        self,
        strategies: List[Dict],
        regime_data: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Merge strategies that are functionally identical:
          - Same coin + same implied direction = merge (regardless of strategy_type)
          - Keep the one with highest score, but boost confidence by
            number of agreeing wallets (consensus signal)

        CRITICAL FIX: Use canonical key (coin, direction) not (type, direction, coin).
        This ensures all longs on BTC merge into ONE signal, not 3 separate ones
        from momentum_long, trend_following, and breakout all trying to trade BTC long.
        """
        groups: Dict[str, List[Dict]] = defaultdict(list)

        for s in strategies:
            direction = self._side(s, regime_data)
            coins = strategy_coins(strategy_parameters(s))
            coin_key = coins[0] if coins else "any"

            # CANONICAL KEY: (coin, direction) — ignore strategy_type
            # This merges all longs on BTC into one, regardless of which strategy detected it
            key = f"{coin_key}:{direction}"
            groups[key].append(s)

        # Merge each group
        merged = []
        for key, group in groups.items():
            if len(group) == 1:
                merged.append(group[0])
            else:
                # Pick the best one, boost its score by consensus factor
                group.sort(key=lambda x: x.get("current_score", 0), reverse=True)
                best = group[0].copy()

                # Consensus boost: more agreeing wallets = higher confidence, but capped.  A wallet that was
                # found again on another day stands in the table twice and is still one opinion.
                opinions = len({strategy_parameters(s).get("source_wallet") or id(s) for s in group})
                consensus_factor = min(1.0 + 0.05 * (opinions - 1), 1.20)
                original_score = best.get("current_score", 0)
                best["current_score"] = min(original_score * consensus_factor, 1.0)
                best["_dedup_count"] = opinions
                best["_dedup_boost"] = consensus_factor

                logger.debug(f"Merged {len(group)} strategies for {key} "
                           f"(score {original_score:.2f} -> {best['current_score']:.2f})")
                merged.append(best)

        return merged

    # ─── Step 3: Conflict Resolution ────────────────────────────

    def _resolve_conflicts(self, strategies: List[Dict],
                           regime_data: Optional[Dict] = None) -> List[Dict]:
        """
        Handle cases where we have both LONG and SHORT signals on the same coin.

        The side that pays at this moment stays, else that of the coin's own trend, else that of the best-scored one.
        """
        # Group by coin (using a primary coin key only). A strategy may carry
        # multiple coins in params, but appending the same dict to every coin
        # bucket can duplicate survivors during conflict resolution.
        coin_signals: Dict[str, List[Dict]] = defaultdict(list)
        no_coin_signals = []  # Strategies without clear coin assignment

        for s in strategies:
            coins = strategy_coins(strategy_parameters(s))
            if coins:
                coin_signals[coins[0]].append(s)
            else:
                no_coin_signals.append(s)

        resolved = []

        for coin, sigs in coin_signals.items():
            sides = [self._side(s, regime_data) for s in sigs]
            if not {"long", "short"} <= set(sides):
                resolved.extend(sigs)
                continue

            if self.conflict_resolution == "block_both":
                logger.debug("Conflict: blocking ALL signals for %s (long+short both present)", coin)
                continue

            best = max(range(len(sigs)), key=lambda i: sigs[i].get("current_score", 0) if sides[i] != "neutral" else -1)
            good = next((side for s, side in zip(sigs, sides) if s.get("_good_moment")), "")
            wanted = good or own_trend(coin, regime_data, self._detect_phase) or sides[best]
            resolved.extend(s for s, side in zip(sigs, sides) if side == wanted)
            logger.debug("Conflict on %s: keeping %s, dropped %d opposing signal(s)",
                         coin, wanted, len(sigs) - sides.count(wanted))

        # Add back strategies without specific coins
        resolved.extend(no_coin_signals)

        # Final guard: preserve order while removing duplicate object references.
        # This catches accidental fan-out where the same strategy object appears
        # in multiple buckets.
        unique = []
        seen_refs = set()
        for s in resolved:
            ref = id(s)
            if ref in seen_refs:
                continue
            seen_refs.add(ref)
            unique.append(s)
        return unique

    # ─── Step 4: Decision Compression ───────────────────────────

    def _compress(self, strategies: List[Dict]) -> List[Dict]:
        """
        Keep only the top N strategies by score.
        This prevents firewall saturation (5/5 slots full blocking everything).
        """
        if len(strategies) <= self.max_signals_out:
            return strategies

        # Sort by score, keep top N
        strategies.sort(key=lambda x: (x.get("_good_moment", False), x.get("current_score", 0)), reverse=True)
        return strategies[:self.max_signals_out]

    # ─── Stats ──────────────────────────────────────────────────

    def get_stats(self) -> Dict:
        """Return processing statistics."""
        total_in = self.stats["total_in"]
        total_out = self.stats["total_out"]
        return {
            **self.stats,
            "reduction_rate": 1 - (total_out / total_in) if total_in > 0 else 0,
        }
