#!/usr/bin/env python3
"""Publish aggregate copy execution evidence without accessing a broker."""

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.learning.copy_execution_review import review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-db", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = review(args.paper_db, datetime.now(UTC))
    payload = json.dumps(report, allow_nan=False, sort_keys=True) + "\n"
    with NamedTemporaryFile(
        dir=args.output.parent, mode="w", encoding="ascii", delete=False
    ) as file:
        temporary = Path(file.name)
        try:
            file.write(payload)
            file.close()
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)
    print(
        json.dumps(
            {
                "copy_evaluations": report["intake"]["attempts"],
                "events": report["events"],
                "paper_links": report["intake"]["paper_links"],
            }
        )
    )


if __name__ == "__main__":
    main()
