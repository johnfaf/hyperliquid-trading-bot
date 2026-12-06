"""A paired, non-executing opportunity ledger for capital research."""

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from math import fsum, isfinite


SLEEVE = 75.0
STRESS_BPS = 16.0
STATES = {"filled", "skip", "no_fill", "unmeasured", "unmatched", "occupied"}


@dataclass(frozen=True)
class Outcome:
    state: str
    reason: str
    net: float | None = None
    stress: float | None = None
    entry_ms: int | None = None
    exit_ms: int | None = None

    def __post_init__(self):
        if self.state not in STATES or not self.reason:
            raise ValueError("invalid outcome")
        if self.state == "filled":
            if any(v is None or not isfinite(v) for v in (self.net, self.stress)):
                raise ValueError("a filled outcome needs finite costs and P&L")
            if self.entry_ms is None or self.exit_ms is None or self.exit_ms <= self.entry_ms:
                raise ValueError("a filled outcome needs chronological execution evidence")
        elif self.net is not None or self.stress is not None:
            raise ValueError("nonfills cannot carry a P&L")

    def value(self, stress=False):
        if self.state == "filled":
            return self.stress if stress else self.net
        if self.state in {"skip", "occupied", "no_fill"}:
            return 0.0
        return None


@dataclass(frozen=True)
class Opportunity:
    at_ms: int
    through_ms: int
    key: str
    arms: dict[str, Outcome]


def occupied():
    return Outcome("occupied", "shared_slot_reserved")


class ShadowBook:
    """Reserve identical windows across arms, then compare only paired outcomes.

    One research lane is one independent sleeve. Results across lanes are not a
    portfolio, and a nonfill or an unmeasured exit cannot free a slot early.
    """

    def __init__(self, *arms):
        if len(arms) < 2 or len(set(arms)) != len(arms) or "cash" in arms:
            raise ValueError("declare at least two distinct non-cash arms")
        self.arms = (*arms, "cash")
        self.rows = []
        self.reserved_to = -1

    def add(self, at_ms, through_ms, key, evaluate):
        if through_ms <= at_ms or (self.rows and at_ms <= self.rows[-1].at_ms):
            raise ValueError("opportunities must have unique ascending timestamps")
        if at_ms < self.reserved_to:
            arms = {arm: occupied() for arm in self.arms if arm != "cash"}
        else:
            self.reserved_to = through_ms
            arms = evaluate()
            if set(arms) != set(self.arms) - {"cash"}:
                raise ValueError("missing or unexpected policy arm")
        self.rows.append(Opportunity(at_ms, through_ms, key, {**arms, "cash": Outcome("skip", "cash_benchmark")}))

    def report(self):
        eligible = [row for row in self.rows if row.arms[self.arms[0]].state != "occupied"]
        paired = [row for row in eligible if all(outcome.value() is not None for outcome in row.arms.values())]
        summary = {}
        for arm in self.arms:
            values = [r.arms[arm].value(True) for r in paired]
            scored = [r.arms[arm] for r in eligible if r.arms[arm].value() is not None]
            total = fsum(values) if values else None
            summary[arm] = {
                "states": dict(Counter(r.arms[arm].state for r in self.rows)),
                "reasons": dict(Counter(r.arms[arm].reason for r in eligible)),
                "paired_fills": sum(r.arms[arm].state == "filled" for r in paired),
                "paired_net": fsum(r.arms[arm].value() for r in paired) if paired else None,
                "paired_stress": total,
                "stress_per_paired_opportunity": total / len(paired) if paired else None,
                "stress_without_best": total - max(0., max(values)) if values else None,
                "observed_stress_including_unpaired": fsum(o.value(True) for o in scored) if scored else None,
            }
        # Pairwise deltas use the same rows as the displayed totals.
        for arm in self.arms:
            summary[arm]["stress_lift_vs"] = {
                other: (summary[arm]["paired_stress"] - summary[other]["paired_stress"]) if paired else None
                for other in self.arms if other != arm
            }
        return {
            "opportunities": len(self.rows),
            "reserved_opportunities": len(eligible),
            "paired": len(paired),
            "unpaired": len(eligible) - len(paired),
            "paired_utc_days": len({datetime.fromtimestamp(r.at_ms / 1000, UTC).date() for r in paired}),
            "arms": summary,
            "trace": self.rows,
        }
