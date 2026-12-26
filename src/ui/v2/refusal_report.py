"""Why ideas did not become trades, in plain words, and whether refusing them was right."""
from datetime import datetime, timezone

from src.analysis import refused_signals
from src.data import decision_journal, refusals
from src.ui.v2.parts import IDEAS

WINDOWS = ((6, "6h"), (24, "24h"), (168, "7d"))
SOURCES = {source: name for source, name, *_ in IDEAS}
JUDGED = {refusals.IDEA, refusals.MARKET, refusals.RECORD}   # these say that the trade would lose
VERDICTS = {"too early": ("Too few yet", "neutral"), "loses": ("Right", "good"), "wins": ("Too strict", "bad"),
            "unclear": ("Not clear", "warn")}


def verdict(kind, played):
    if kind in refusals.NEEDS_ATTENTION:
        return "Should not happen", "bad"
    if kind not in JUDGED:
        return "Limits the risk", "neutral"
    return VERDICTS[played["verdict"]] if played else ("Not checked yet", "neutral")


def report(hours: int) -> dict:
    decided = decision_journal.summarize_recent_decisions(hours=hours)
    if not decided["available"]:
        return {"available": False, "hours": hours}
    played = refused_signals.summary()
    rules = []
    for name, count in decided["reasons"]:
        refusal, result = refusals.explain(name), played["rules"].get(name)
        rules.append({"title": refusal.title, "meaning": refusal.meaning, "kind": refusal.kind, "count": count,
                      "latest": decided["latest"][name], "played": result, "verdict": verdict(refusal.kind, result)})
    until = played["played_until"]
    return {
        "available": True, "hours": hours, "total": decided["total"], "executed": decided["executed"],
        "refused": decided["rejected"], "open": decided["other"], "rules": rules,
        "sources": [{"name": SOURCES.get(row["source"], row["source"].replace("_", " ").capitalize()),
                     "ideas": row["ideas"], "trades": row["executed"], "played": played["sources"].get(row["source"]),
                     "refused": refusals.explain(row["reasons"][0][0]).title if row["reasons"] else None}
                    for row in decided["by_source"]],
        "allowed": played["allowed"], "played": sum(row["trades"] for row in played["rules"].values()),
        "played_until": until and datetime.fromtimestamp(until / 1000, timezone.utc),
    }
