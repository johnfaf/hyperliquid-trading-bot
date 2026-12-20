"""Render a self-contained private snapshot. Only summaries leave the study machine."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from scripts.pilot_report import report


def render(history, snapshot, out):
    data = {"history": history, "snapshot": snapshot}
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("pilot_dashboard.html").read_text(encoding="utf-8")
    out.write_text(template.replace("/*DATA*/null", raw), encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.state:
        print(json.dumps(report(args.state), allow_nan=False))
    elif args.history and args.out:
        render(json.loads((args.history / "summary.json").read_bytes()), json.load(sys.stdin), args.out)
    else:
        parser.error("provide --state or --history and --out with snapshot on stdin")
