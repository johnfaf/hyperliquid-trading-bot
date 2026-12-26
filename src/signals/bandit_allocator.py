"""Rate each signal source by its wins and losses (off by default).

Every source has a Beta distribution for its chance to win.  A sample from it
is mixed into the weight of the source, so that a source with little history
still gets its turn, and one with a long good history leads.  Old results fade
with a half-life.  The state is kept in memory only.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from threading import Lock
from typing import Dict, Optional


# Default Beta prior. (1, 1) is the uniform distribution on [0, 1] — the
# "no opinion" prior, which guarantees brand-new sources are sampled with
# the same expected weight as a coin-flip.
DEFAULT_PRIOR_ALPHA = 1.0
DEFAULT_PRIOR_BETA = 1.0

# Decay half-life expressed in *days of elapsed time*, not in trade
# count. Crypto regime change is wall-clock-driven; a source that was
# great in October should not retain full posterior weight in January.
DEFAULT_DECAY_HALF_LIFE_DAYS = 30.0

# For the 95% lower bound of the Wilson interval, which the snapshot shows.
WILSON_Z_95 = 1.96


@dataclass
class ArmState:
    """Beta(α, β) posterior for a single source.

    α and β are stored as *effective* counts after decay (not raw
    cumulative). When an outcome arrives, the current α/β are decayed
    to "now" first, then incremented by 1 on the corresponding side.
    """
    source: str
    alpha: float = DEFAULT_PRIOR_ALPHA
    beta: float = DEFAULT_PRIOR_BETA
    n_observed: int = 0                     # raw count of outcomes seen
    last_update_ts: float = field(default_factory=time.time)
    half_life_days: float = DEFAULT_DECAY_HALF_LIFE_DAYS

    def posterior_mean(self) -> float:
        return self.alpha / max(self.alpha + self.beta, 1e-12)

    def wilson_lower_95(self) -> float:
        """Wilson score lower bound on the win-probability estimate.

        Conservative confidence interval — even with very few trials
        this never collapses to 0 or 1, which is the right behaviour
        for an allocator that funds real capital. Returns
        ``posterior_mean`` for arms below evidence threshold so callers
        don't have to special-case.
        """
        n = self.alpha + self.beta - DEFAULT_PRIOR_ALPHA - DEFAULT_PRIOR_BETA
        if n <= 0:
            return self.posterior_mean()
        p_hat = self.alpha / max(self.alpha + self.beta, 1e-12)
        z = WILSON_Z_95
        denom = 1.0 + z**2 / n
        centre = (p_hat + z**2 / (2 * n)) / denom
        margin = z * math.sqrt(max(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2), 0.0)) / denom
        return max(centre - margin, 0.0)

    def _decay_to(self, now_ts: float) -> None:
        """Apply exponential decay of (α-prior, β-prior) to ``now_ts``.

        Only the *informative* mass (α - prior, β - prior) decays — the
        prior itself is the noise floor and stays put. This is the
        right behaviour: an arm with no recent evidence reverts to the
        uniform prior, not to zero observations.
        """
        if self.half_life_days <= 0:
            self.last_update_ts = now_ts
            return
        elapsed_days = max((now_ts - self.last_update_ts) / 86400.0, 0.0)
        if elapsed_days <= 0:
            return
        decay = 0.5 ** (elapsed_days / self.half_life_days)
        info_a = max(self.alpha - DEFAULT_PRIOR_ALPHA, 0.0) * decay
        info_b = max(self.beta - DEFAULT_PRIOR_BETA, 0.0) * decay
        self.alpha = DEFAULT_PRIOR_ALPHA + info_a
        self.beta = DEFAULT_PRIOR_BETA + info_b
        self.last_update_ts = now_ts

    def update(self, won: bool, now_ts: Optional[float] = None) -> None:
        """Apply a single outcome (won/lost) to the posterior."""
        now = now_ts if now_ts is not None else time.time()
        self._decay_to(now)
        if won:
            self.alpha += 1.0
        else:
            self.beta += 1.0
        self.n_observed += 1


class ThompsonAllocator:
    """One Beta distribution per source.  Thread-safe."""

    def __init__(
        self,
        *,
        prior_alpha: float = DEFAULT_PRIOR_ALPHA,
        prior_beta: float = DEFAULT_PRIOR_BETA,
        half_life_days: float = DEFAULT_DECAY_HALF_LIFE_DAYS,
        rng: Optional[random.Random] = None,
    ) -> None:
        self._arms: Dict[str, ArmState] = {}
        self._prior_alpha = float(prior_alpha)
        self._prior_beta = float(prior_beta)
        self._half_life_days = float(half_life_days)
        self._rng = rng if rng is not None else random.Random()
        self._lock = Lock()

    # ── State management ──────────────────────────────────────────────

    def _arm(self, source: str) -> ArmState:
        """Return (creating if necessary) the ArmState for ``source``."""
        if source not in self._arms:
            self._arms[source] = ArmState(
                source=source,
                alpha=self._prior_alpha,
                beta=self._prior_beta,
                half_life_days=self._half_life_days,
            )
        return self._arms[source]

    def update(self, source: str, won: bool, now_ts: Optional[float] = None) -> None:
        """Record a binary outcome for the named source."""
        with self._lock:
            self._arm(source).update(won, now_ts=now_ts)

    # ── Sampling ──────────────────────────────────────────────────────

    def sample(self, source: str, now_ts: Optional[float] = None) -> float:
        """Sample a single value from the Beta posterior of ``source``.

        Lazily decays state to ``now_ts`` before sampling so a long-idle
        arm reverts toward its prior.
        """
        with self._lock:
            arm = self._arm(source)
            arm._decay_to(now_ts if now_ts is not None else time.time())
            return self._rng.betavariate(arm.alpha, arm.beta)

    # ── Introspection / persistence ───────────────────────────────────

    def arm_snapshot(self, source: str) -> Optional[Dict]:
        with self._lock:
            if source not in self._arms:
                return None
            a = self._arms[source]
            return {
                "source": a.source,
                "alpha": a.alpha,
                "beta": a.beta,
                "n_observed": a.n_observed,
                "last_update_ts": a.last_update_ts,
                "posterior_mean": a.posterior_mean(),
                "wilson_lower_95": a.wilson_lower_95(),
            }
