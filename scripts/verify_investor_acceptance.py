"""Verify pinned statement/risk or forward evidence offline; never approves funding."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.frozen_holdout import evaluate
from src.trading.account_statement import read_pinned_json, reconcile, utc_risk


def main(argv=None):
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="check", required=True)
    statement = sub.add_parser("statement")
    for role in ("broker", "journal"):
        statement.add_argument(f"--{role}", required=True, type=Path)
        statement.add_argument(f"--{role}-sha256", required=True)
    statement.add_argument("--as-of", required=True)
    statement.add_argument("--daily-budget-usd", required=True)
    statement.add_argument("--peak-budget-usd", required=True)
    forward = sub.add_parser("forward")
    for role in ("plan", "observations"):
        forward.add_argument(f"--{role}", required=True, type=Path)
        forward.add_argument(f"--{role}-sha256", required=True)
    args = cli.parse_args(argv)
    try:
        if args.check == "statement":
            if args.broker.resolve(strict=True) == args.journal.resolve(strict=True) or args.broker_sha256 == args.journal_sha256:
                raise ValueError("supply two independently obtained evidence artifacts")
            broker = read_pinned_json(args.broker, args.broker_sha256)
            journal = read_pinned_json(args.journal, args.journal_sha256)
            matched = reconcile(broker, journal)
            risk = utc_risk(broker, as_of=args.as_of, daily_budget=args.daily_budget_usd,
                            peak_budget=args.peak_budget_usd) if matched["reconciled"] else {
                                "state": "statement_not_reconciled", "blocked": True,
                            }
            result = {"schema": 1, "statement": matched, "utc_risk": risk,
                      "broker_sha256": args.broker_sha256, "journal_sha256": args.journal_sha256,
                      "provenance_requires_independent_review": True, "live_approved": False}
            passed = matched["reconciled"] and not risk["blocked"]
        else:
            plan = read_pinned_json(args.plan, args.plan_sha256)
            observations = read_pinned_json(args.observations, args.observations_sha256)
            if observations.get("plan_sha256") != args.plan_sha256:
                raise ValueError("observations do not reference the exact frozen plan")
            result = evaluate(plan, observations)
            result.update(plan_sha256=args.plan_sha256, observations_sha256=args.observations_sha256)
            passed = result["passed"]
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
        print(json.dumps({"state": "invalid_evidence", "error_type": type(exc).__name__, "live_approved": False}))
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
