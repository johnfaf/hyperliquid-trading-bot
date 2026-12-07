"""Read research memory, register bounded proposals, or settle a matched offline replay."""
from argparse import ArgumentParser
from contextlib import closing
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re

from src.backtest.research_counterfactual import HOUR, PARAMETERS, PROTOCOL
from src.data.decision_coverage import open_readonly
from src.learning.copy_execution_review import funnel
from src.learning.research_trials import (
    MAX_INPUT, canonical, digest, freeze_forward, normalize, proposal_packet, read_pinned, recent, record_rejection, reserve,
    run, score_forward,
)


def copy_coverage(path, now):
    with closing(open_readonly(path)) as db:
        evidence = funnel(db, (now-timedelta(days=1)).isoformat(), now.isoformat())
    return {"observed_at":now.isoformat(), **evidence,
            "counterfactual_outcome":"unmeasured: guard-only downstream approval and matched quotes required"}


def assemble(directory, family, start, end):
    if start % HOUR or end % HOUR or not HOUR<=end-start<=45*24*HOUR:
        raise ValueError("use bounded hourly UTC tape windows")
    slots = []
    for path in sorted(directory.glob("*.json")):
        if len(slots)>=(end-start)//HOUR or not re.fullmatch(r"[0-9]+\.json",path.name) or path.is_symlink():
            raise ValueError("each terminal record needs one UTC hour filename")
        with path.open("rb") as stream:
            raw = stream.read(16385)
        if len(raw)>16384:
            raise ValueError("oversized opportunity receipt")
        row = json.loads(raw)
        hour = row.get("hour") if isinstance(row,dict) else None
        if type(hour) is not int or hour % HOUR or not start<=hour<end or path.name!=f"{hour}.json":
            raise ValueError("record does not belong to its filename and window")
        slots.append(row)
    raw = (canonical({"protocol":PROTOCOL,"family":family,"slots":slots})+"\n").encode("ascii")
    if len(raw)>MAX_INPUT:
        raise ValueError("assembled tape exceeds its input budget")
    return raw, len(slots)


def main():
    p = ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    for name in ("propose", "list", "register", "score"):
        sub = actions.add_parser(name)
        sub.add_argument("--db", type=Path, required=True)
        if name == "register":
            sub.add_argument("--batch", required=True)
            sub.add_argument("--proposal", type=Path, required=True)
            sub.add_argument("--proposal-sha256", required=True)
            for window in ("train", "validation"):
                sub.add_argument(f"--{window}-start", required=True, type=int, metavar="UNIX_UTC")
                sub.add_argument(f"--{window}-end", required=True, type=int, metavar="UNIX_UTC")
                sub.add_argument(f"--{window}-sha256", required=True)
        if name == "score":
            sub.add_argument("id")
            sub.add_argument("--train", type=Path, required=True)
            sub.add_argument("--validation", type=Path, required=True)
    actions.add_parser("copy-coverage").add_argument("--paper-db", type=Path, required=True)
    tape = actions.add_parser("assemble")
    for name in ("start","end"):
        tape.add_argument(f"--{name}",type=int,required=True)
    for name in ("directory","out"):
        tape.add_argument(f"--{name}",type=Path,required=True)
    tape.add_argument("--family",choices=sorted(PARAMETERS),required=True)
    freeze = actions.add_parser("freeze-forward")
    freeze.add_argument("--proposal", type=Path, required=True)
    freeze.add_argument("--proposal-sha256", required=True)
    freeze.add_argument("--start", type=int, required=True)
    freeze.add_argument("--end", type=int, required=True)
    freeze.add_argument("--out", type=Path, required=True)
    forward = actions.add_parser("score-forward")
    for name in ("plan","tape"):
        forward.add_argument(f"--{name}",type=Path,required=True)
        forward.add_argument(f"--{name}-sha256",required=True)
    args = p.parse_args()
    if args.action == "propose":
        result = proposal_packet(args.db)
    elif args.action == "list":
        result = recent(args.db)
    elif args.action == "register":
        try:
            proposal = read_pinned(args.proposal,args.proposal_sha256)
        except json.JSONDecodeError:
            record_rejection(args.db,batch=args.batch,proposal_digest=args.proposal_sha256)
            raise
        try:
            normalize(proposal)
        except ValueError:
            record_rejection(args.db,batch=args.batch,proposal_digest=digest(proposal))
            raise
        result = reserve(args.db, proposal, batch=args.batch,
                         train={"start":args.train_start,"end":args.train_end,"sha256":args.train_sha256},
                         validation={"start":args.validation_start,"end":args.validation_end,
                                     "sha256":args.validation_sha256})
    elif args.action == "score":
        result = run(args.db,args.id,train_path=args.train,validation_path=args.validation)
    elif args.action == "assemble":
        raw, slots = assemble(args.directory,args.family,args.start,args.end)
        with args.out.open("xb") as stream:
            stream.write(raw)
        result = {"sha256":sha256(raw).hexdigest(),"captured_slots":slots}
    elif args.action == "freeze-forward":
        plan = freeze_forward(read_pinned(args.proposal,args.proposal_sha256),args.start,args.end)
        raw = (canonical(plan)+"\n").encode("ascii")
        with args.out.open("xb") as stream:
            stream.write(raw)
        result = {"sha256":sha256(raw).hexdigest(),"plan":plan}
    elif args.action == "score-forward":
        result = score_forward(read_pinned(args.plan,args.plan_sha256),read_pinned(args.tape,args.tape_sha256))
    else:
        result = copy_coverage(args.paper_db,datetime.now(UTC))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
