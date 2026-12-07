"""Read-only paper funding diagnostics from frozen closes and public receipts."""
from argparse import ArgumentParser
from datetime import UTC, datetime
import json
from pathlib import Path

from src.trading.paper_funding_health import funding_health


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--paper-db", required=True, type=Path)
    parser.add_argument("--days", type=int, choices=range(1, 31), default=1, metavar="1-30")
    parser.add_argument("--coin")
    parser.add_argument("--strategy-type")
    parser.add_argument("--source")
    args = parser.parse_args()
    result = funding_health(args.paper_db, datetime.now(UTC), days=args.days, coin=args.coin,
                            strategy_type=args.strategy_type, source=args.source)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result["available"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
