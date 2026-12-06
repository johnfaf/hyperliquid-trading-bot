"""Read-only BTC paper-scalping audit (JSON)."""
from argparse import ArgumentParser
from datetime import UTC, datetime
import json
from pathlib import Path

from src.analysis.scalping_audit import audit


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--days", type=int, default=30, choices=range(1, 91), metavar="1-90")
    parser.add_argument("--immutable", action="store_true", help="Use only for a standalone, frozen SQLite snapshot")
    args = parser.parse_args()
    result = audit(args.db, now=datetime.now(UTC), days=args.days, immutable=args.immutable)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result["available"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
