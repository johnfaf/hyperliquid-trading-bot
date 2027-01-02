"""One name and one plain sentence for every reason the bot can turn a trade down.

A rule writes its reason with the numbers of the moment, such as "Low confidence 14% < 40%".
Counting and explaining reasons needs the rule without the numbers.
"""
import re
from typing import NamedTuple

IDEA = "Weak idea"
TIMING = "Already busy"
LIMIT = "Account limit"
MARKET = "Market"
RECORD = "Past losses"
DATA = "Missing data"
FAULT = "Fault"
NEEDS_ATTENTION = frozenset({DATA, FAULT})  # the bot could not judge the idea; the other kinds are its rules at work


class Refusal(NamedTuple):
    name: str
    title: str
    meaning: str
    kind: str
    pattern: str


# The first pattern that fits the start of the text wins. Spaces also stand for underscores.
# A rule marked "until December 2026" is gone; its name stays for the decisions of that time.
KNOWN = (
    # The idea itself
    Refusal("low_confidence", "Too little confidence",
            "The idea's own confidence is below what every trade needs.", IDEA,
            r"low confidence|confidence too low|confidence \d+% below bucket"),
    Refusal("score_too_low", "Strategy scores too low",
            "The strategy's score for this kind of market is too low to trade it.", IDEA, r"score too low"),
    Refusal("ev_below_threshold", "Expected gain too small",  # until December 2026
            "After fees, slippage and funding, too little gain is left to expect.", IDEA,
            r"ev below threshold|ev lcb negative|edge below cost"),
    Refusal("below_minimum_conviction", "Options flow too even",
            "Options traders do not lean clearly enough to one side.", IDEA, r"below minimum conviction"),
    Refusal("short_lacks_confirmation", "Short without a second sign",  # until December 2026
            "An unsure short needs volume, options flow or a clear expected gain behind it.", IDEA,
            r"short lacks confirmation"),
    Refusal("signals_disagree", "Signals disagree",
            "Other signals point the other way for the same coin.", IDEA,
            r"conflicting long and short|signal conflict"),
    Refusal("model_says_no", "Language model said no",
            "The language model that may look at each idea found a reason against this one.", IDEA,
            r"claude re(ject|duced)"),
    Refusal("no_trend", "No trend to follow",
            "The strategy follows trends, and this coin has none right now.", IDEA, r"missing direction"),
    Refusal("no_signal", "No idea right now", "The strategy sees nothing to do.", IDEA, r"no signal"),
    # Market
    Refusal("forecast_against", "The forecast spoke against it",  # until December 2026
            "A forecast of the next hour expected the opposite. It is no longer in the bot.", MARKET,
            r"(synthetic )?forecast|regime disagreement"),
    Refusal("against_market", "Against the coin's trend",
            "This coin clearly moves the other way.", MARKET, r".*blocks (long|short)|cycle countertrend block"),
    Refusal("regime_pause", "Coin's phase does not suit",
            "This kind of strategy rests while the coin is in its present phase.", MARKET, r"regime .*pauses"),
    Refusal("event_risk", "News ahead", "Important news is out or due shortly.", MARKET, r"event risk"),
    Refusal("too_late", "Price already fell far",
            "The price is far below its 20-hour average. After such a fall prices rather recover, so no short.", MARKET,
            r"entry too extended"),
    Refusal("poor_moment", "No good moment",
            "On average since 2020, a trade opened at such a moment brought too little within a day, after costs.", MARKET,
            r"no good moment"),
    Refusal("watch_conflict", "Short against a fresh rise",  # until December 2026
            "The price just crossed above its 24-hour average, so no short.", MARKET,
            r"watch conflict|\S+ short conflicts with"),
    Refusal("ran_far", "Price ran far already",  # until December 2026
            "The price had risen or fallen a lot, so it was thought to turn.", MARKET, r"exhaustion block"),
    Refusal("economy", "Economy looked risky",  # until December 2026
            "The part that watched the whole economy allowed no new trades.", MARKET, r"macro regime blocks"),
    Refusal("costs_too_high", "Costs too much",
            "Fees, spread and funding are too large for what this trade can win.", MARKET, r"costs too high"),
    Refusal("funding_cost", "Funding too dear",
            "Holding this side would cost too much funding.", MARKET,
            r"(positive|negative) funding cost"),
    # Past results
    Refusal("past_losses", "This kind lost money lately",
            "Similar trades lost money. One small paper trade a day may still try again.", RECORD,
            r"recent .*underperforming|(long|short)-side (guardrail|policy)|short (block|confidence)|"
            r"scoped short-side|similar setups mostly lost|(trade )?memory( block)?:"),
    Refusal("source_paused", "Source paused",
            "This source lost money. One small paper trade a day may still try again.", RECORD,
            r"source allocator paused|hard cutoff"),
    Refusal("source_needs_more", "Source must be surer",  # until December 2026
            "A new or weak source needs more confidence than others.", RECORD, r"source allocator requires"),
    Refusal("quarantine", "Source in quarantine",  # until December 2026
            "Its confidence was far from what it really won. It leaves on its own once that fits again.", RECORD,
            r"calibration quarantine|quarantine ece"),
    Refusal("source_accuracy", "Source wrong too often", "Too few of the source's trades won.", RECORD,
            r"source accuracy"),  # until December 2026
    Refusal("watch_cooldown", "Pause after a loss",
            "A short in this coin just lost money, so shorts in it rest for some hours.", RECORD, r"watch cooldown"),
    # Already busy
    Refusal("already_open", "Already in this trade",
            "The account holds this coin on this side.", TIMING,
            r"pyramiding blocked|same side limit|copy already open|matching strategy position|copy coin position"),
    Refusal("opposite_position", "Holds the opposite side",
            "The account holds this coin the other way round.", TIMING,
            r"conflict: have|opposing position|conflicting position side"),
    Refusal("cooldown", "Just traded this coin",
            "A coin rests for some minutes after each trade.", TIMING,
            r"(pyramiding )?cooldown|\S+ in forced-exit cooldown|blocked immediate"),
    Refusal("adds_to_loser", "Would add to a losing trade",
            "The open trade in this coin is losing, so nothing is added.", TIMING, r"losing average-down"),
    Refusal("cycle_cap", "Enough for this round",
            "Better ideas filled the few places of this round.", TIMING,
            r"cycle cap|copy execution cap|copy candidate cap"),
    Refusal("daily_limit", "Source used up its day",
            "Each source may open only a few trades a day, a new one even fewer.", TIMING, r"source/day cap"),
    Refusal("last_places", "Last places kept free",
            "The last free places are only for very sure ideas.", TIMING, r"reserved slots held"),
    Refusal("swapped_enough", "Swapped enough trades",
            "Enough open trades had to make room for new ones lately.", TIMING,
            r"replacement (budget|cap)"),
    Refusal("no_swap", "Would replace an open trade",
            "While the price watch runs, no open trade is closed to make room for a new one.", TIMING,
            r"rotation (disabled|dry run)|watch rotation"),
    Refusal("not_better", "Not better than what is held",
            "All places are taken and the idea does not beat the weakest open trade.", TIMING,
            r"improvement|all incumbents|reserved high-conviction|incumbent not found|candidate .* below|.*beats incumbent"),
    # The account's own limits
    Refusal("account_unavailable", "Account value unknown",
            "The account's value could not be worked out, mostly because an open trade had no price just then.", DATA,
            r"(paper|portfolio) equity risk.* equity (snapshot|quotes|baseline|history)|live balance unavailable|"
            r"(paper|live|account).*(balance|margin|account) unavailable|copy guardrail unavailable"),
    Refusal("position_limit", "All places taken",
            "The account holds as many trades as it may, in total or in this coin.", LIMIT, r"max positions|copy position cap"),
    Refusal("exposure_limit", "Too much money at work",
            "Open trades already use as much of the account as allowed.", LIMIT, r"aggregate (exposure|margin)"),
    Refusal("correlated", "Too much of the same", "The account already holds similar coins.", LIMIT,
            r"correlation block|.*concentration"),
    Refusal("one_sided", "Too many trades on one side",  # until December 2026
            "Nearly all recent trades went this way, so another needs more confidence.", LIMIT, r"side imbalance"),
    Refusal("loss_limit", "Loss limit reached",
            "The account lost more than it may in a day or since its best value, so nothing new opens.", LIMIT,
            r"paper equity risk|daily loss limit|portfolio equity risk"),
    Refusal("stop_budget", "Could lose too much at the stop",
            "At its stop, the trade or all trades together would lose more than allowed.", LIMIT,
            r"(per entry|portfolio) stop budget|legacy risk limits"),
    Refusal("blocklist", "On the block list", "A setting turns off this coin and side, or this wallet.", LIMIT,
            r"\S+ \S+ is on the per-coin-side blocklist|source \S+ on copy trader blocked"),
    # Something was missing
    Refusal("data_missing", "Market data missing",
            "Prices, volume or indicators for this coin did not arrive in time.", DATA,
            r"data readiness missing|watch (history|sizing)|funding rate is not finite"),
    Refusal("price_missing", "No fresh price", "No usable price arrived for this coin.", DATA,
            r"quote unavailable|stale quote|quote stale|missing price|invalid entry price|portfolio marks|"
            r"position risk unmeasured"),
    Refusal("watch_behind", "Price watch is behind",
            "The quick check of open trades is late. Nothing opens until it has caught up.", DATA,
            r"watch (stale|uncovered)"),
    # Something is wrong
    Refusal("copy_off", "Copy trading is off", "COPY_TRADER_ENABLED is off.", LIMIT, r"copy trader disabled"),
    Refusal("llm_unavailable", "AI filter did not answer", "The AI filter is on, but its service failed.", FAULT,
            r"llm "),
    Refusal("unknown_source", "Unknown source", "The signal does not say where it comes from.", FAULT,
            r"unknown source key|truncated source|source policy unavailable|invalid (source policy|or zero allocation)"),
    Refusal("invalid_signal", "Incomplete signal",
            "The signal lacks a coin, a side, a size or a stop.", FAULT,
            r"invalid|missing asset|signal (schema|size)|copy size modifier|wrong side stop|"
            r"initial stop invalid|approval missing|unsupported copy signal"),
    Refusal("open_failed", "Trade could not be opened",
            "Every check said yes, but opening the trade failed.", FAULT,
            r"open (paper trade failed|error)|(rotation )?victim close failed|entry error|no confirmation"),
)
_PATTERNS = [(re.compile(rule.pattern), rule) for rule in KNOWN]
_BY_NAME = {rule.name: rule for rule in KNOWN}


def explain(reason) -> Refusal:
    """The rule behind a recorded reason.  An unknown reason becomes a rule of its own, without its numbers."""
    text = str(reason or "").strip()
    if text in _BY_NAME:
        return _BY_NAME[text]
    plain = text.lower().replace("_", " ")
    for pattern, rule in _PATTERNS:
        if pattern.match(plain):
            return rule
    words = re.sub(r"\S*\d\S*", " ", re.split(r"[:(]", plain, maxsplit=1)[0])
    words = " ".join(re.findall(r"[a-z][a-z'-]*", words))[:60].strip() or "unknown"
    return Refusal(words.replace(" ", "_"), words[0].upper() + words[1:], text[:160] if " " in text else "", IDEA, "")


def name(reason) -> str:
    return explain(reason).name
