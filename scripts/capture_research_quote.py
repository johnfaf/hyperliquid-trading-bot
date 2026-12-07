"""Collect one public quote against an existing committed research decision."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path

from scripts.run_copy_forward import l2, quote
from src.backtest.research_counterfactual import ENTRY, EXIT, GRACE, HOUR, SYMBOLS
from src.learning.research_trials import canonical, read_pinned


def capture(row, phase, *, clock=lambda:datetime.now(UTC), feed=l2):
    hour = row.get("hour")
    coin = row.get("coin")
    decision = row.get("decision_ms")
    if (type(hour) is not int or hour % HOUR or coin not in SYMBOLS or row.get("state")!="candidate"
            or row.get("unchanged_gates")!="passed" or type(decision) is not int
            or not hour*1000<=decision<(hour+ENTRY)*1000):
        raise ValueError("no committed eligible candidate for this slot")
    if phase not in ("entry","exit") or phase in row:
        raise ValueError("research quote already committed or phase invalid")
    target = hour+(ENTRY if phase=="entry" else EXIT)
    if not target<=clock().timestamp()<=target+GRACE:
        raise ValueError("outside the original quote slot; do not backfill")
    anchor = row.get("forecast_ms",decision)
    if type(anchor) is not int or not decision<=anchor<(hour+ENTRY)*1000:
        raise ValueError("decision was not committed before entry")
    if phase=="exit":
        prior = row.get("entry")
        if not isinstance(prior,dict) or type(prior.get("observed_ms")) is not int:
            raise ValueError("exit cannot substitute for a missing entry capture")
        anchor = prior["observed_ms"]
    raw = feed(coin)
    q = quote(raw,coin,target,clock())
    if q.venue_ms<=anchor:
        raise ValueError("quote predates its decision or entry")
    return {**row,phase:{k:str(v) if k in ("bid","ask","bid_qty","ask_qty") else v for k,v in vars(q).items()}}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("entry","exit"),required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    row = read_pinned(args.input,args.sha256)
    if not isinstance(row,dict):
        p.error("expected a committed decision object")
    result = capture(row,args.phase)
    with args.out.open("x",encoding="ascii") as f:
        f.write(canonical(result)+"\n")


if __name__=="__main__":
    main()
