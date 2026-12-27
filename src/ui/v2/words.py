"""Plain words for the names that the bot writes into its records."""
import re

PHASES = {
    "trending_up": "Rising", "trending_down": "Falling", "ranging": "Without direction", "volatile": "Wild",
    "low_liquidity": "Hardly traded", "unknown": "Unknown",
    "bullish": "Rising", "bearish": "Falling", "neutral": "Without direction", "crash": "Crash",
    "trend": "With a trend", "range": "Without direction", "any": "Any",
}
STEPS = {
    "candidate": "The idea arrived", "candidate_pool": "Compared with the other ideas", "direction_check": "Long or short?",
    "copy_prescreen": "First check", "firewall_prescreen": "First check", "firewall_execution": "Last check",
    "trade_memory": "Compared with past trades", "llm_filter": "Second look", "rotation": "Is there room?",
    "execution_cap": "Enough trades at once", "copy_execution_observation_v1": "Copied wallet looked at",
    "paper_execution": "Paper trade", "paper_open": "Paper trade", "paper_close": "Paper trade closed",
}


RESULTS = {"paper_opened": "Opened", "paper_closed": "Closed", "observed": "Done"}
_PHASES_IN_TEXT = re.compile(r"\b(trending_up|trending_down|ranging|low_liquidity)\b")


def words(name) -> str:
    text = str(name or "").replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def phase(name) -> str:
    return PHASES.get(name) or words(name)


def step(name) -> str:
    return STEPS.get(name) or words(name)


def outcome(name) -> str:
    return RESULTS.get(name) or ("Refused" if str(name or "").endswith("rejected") else words(name))


def plain(reason) -> str:
    """A reason from the journal, without the bot's own names in it."""
    text = str(reason or "")
    return _PHASES_IN_TEXT.sub(lambda found: phase(found[0]).lower(), text) if " " in text else words(text)
