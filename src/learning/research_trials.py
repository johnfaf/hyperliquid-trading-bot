"""Append-only experiment memory. No worker configuration comes from this ledger."""
from contextlib import closing
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from src.backtest.research_counterfactual import HOUR, PARAMETERS, PROTOCOL, config, evaluate
from src.core import clock_provider

SHA = re.compile(r"[a-f0-9]{64}")
BATCH = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
TRIAL_LIMIT = 8
MAX_DRAW_DOWN = 10.0
MAX_INPUT = 2_000_000
CODE = ("src/backtest/research_counterfactual.py", "src/backtest/copy_forward.py", "src/learning/research_trials.py")
SCHEMA = """
CREATE TABLE IF NOT EXISTS trial_plans (
  id TEXT PRIMARY KEY, batch TEXT NOT NULL, created_at TEXT NOT NULL, plan TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trial_results (
  id TEXT PRIMARY KEY REFERENCES trial_plans(id), completed_at TEXT NOT NULL, result TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trial_rejections (
  id TEXT PRIMARY KEY, batch TEXT NOT NULL, observed_at TEXT NOT NULL, reason TEXT NOT NULL
);
"""


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data):
    return sha256(canonical(data).encode()).hexdigest()


def code_identity():
    root = Path(__file__).resolve().parents[2]
    return digest({name: sha256((root/name).read_text(encoding="utf-8").encode()).hexdigest() for name in CODE})


def now():
    return clock_provider.utc_now()


def read_pinned(path, expected):
    if not isinstance(expected, str) or not SHA.fullmatch(expected):
        raise ValueError("pin the exact input SHA-256")
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_INPUT+1)
    if len(raw) > MAX_INPUT or sha256(raw).hexdigest() != expected:
        raise ValueError("research input failed its size or SHA-256 check")
    return json.loads(raw)


def normalize(proposal):
    if not isinstance(proposal, dict) or set(proposal) not in (
        {"family", "params", "hypothesis"}, {"family", "params", "hypothesis", "model_sha256"}
    ):
        raise ValueError("proposal must contain only research fields")
    family, hypothesis = proposal["family"], proposal["hypothesis"]
    params = config(family, proposal["params"])
    if not isinstance(hypothesis, str) or not 5 <= len(hypothesis.strip()) <= 240 or not hypothesis.isprintable():
        raise ValueError("give one short, printable hypothesis")
    model = proposal.get("model_sha256")
    if (family == "kronos_skip" and (not isinstance(model, str) or not SHA.fullmatch(model))
            or family == "copy_guard" and "model_sha256" in proposal):
        raise ValueError("pin the forecasting model for Kronos proposals only")
    return {"family": family, "params": params, "hypothesis": hypothesis.strip(), "model_sha256": model}


def _window(raw):
    if not isinstance(raw, dict) or set(raw) != {"start", "end", "sha256"}:
        raise ValueError("window needs exact times and an independently pinned artifact")
    a,b,s = raw["start"],raw["end"],raw["sha256"]
    if (type(a) is not int or type(b) is not int or a % HOUR or b % HOUR
            or not HOUR <= b-a <= 45*24*HOUR or not isinstance(s, str) or not SHA.fullmatch(s)):
        raise ValueError("invalid research window")
    return dict(raw)


def _db(path, *, write=False):
    path = Path(path).resolve()
    if not path.name.endswith(".research.sqlite3"):
        raise ValueError("use a dedicated .research.sqlite3 database")
    conn = sqlite3.connect(path.as_uri()+("?mode=rwc" if write else "?mode=ro"), uri=True, timeout=2)
    conn.row_factory = sqlite3.Row
    if write:
        # A wrong existing database should never acquire research tables.
        allowed = {"trial_plans", "trial_results", "trial_rejections"}
        actual = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if actual - allowed:
            conn.close()
            raise ValueError("refusing to write into a non-research database")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA recursive_triggers=ON")
        conn.executescript(SCHEMA + "".join(
            f"CREATE TRIGGER IF NOT EXISTS append_{name}_{action} BEFORE {action.upper()} ON {name} "
            "BEGIN SELECT RAISE(ABORT, 'research records are append-only'); END;\n"
            for name in sorted(allowed) for action in ("update", "delete")
        ))
    return conn


def reserve(path, proposal, *, batch, train, validation):
    if not isinstance(batch, str) or not BATCH.fullmatch(batch):
        raise ValueError("invalid research batch name")
    p, train, val = normalize(proposal), _window(train), _window(validation)
    if val["start"] < train["end"] or val["end"] > now().timestamp() or train["sha256"] == val["sha256"]:
        raise ValueError("train and validation must be separate completed chronological windows")
    identity = {k:v for k,v in p.items() if k != "hypothesis"}
    identity.update(train=train, validation=val, protocol=PROTOCOL, code_sha256=code_identity())
    key = digest(identity)
    plan = {**identity, "hypothesis": p["hypothesis"]}
    with closing(_db(path, write=True)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM trial_plans WHERE id=?", (key,)).fetchone():
            return {"id": key, "status": "duplicate"}
        attempted = db.execute("""SELECT
            (SELECT count(*) FROM trial_plans WHERE batch=?) +
            (SELECT count(*) FROM trial_rejections WHERE batch=?)""", (batch,batch)).fetchone()[0]
        if attempted >= TRIAL_LIMIT:
            raise ValueError("research batch budget exhausted")
        db.execute("INSERT INTO trial_plans VALUES(?,?,?,?)", (key,batch,now().isoformat(),canonical(plan)))
    return {"id":key, "status":"registered"}


def record_rejection(path, *, batch, proposal_digest):
    if not BATCH.fullmatch(batch) or not SHA.fullmatch(proposal_digest):
        raise ValueError("invalid proposal receipt")
    key = digest({"batch":batch,"proposal":proposal_digest})
    with closing(_db(path, write=True)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM trial_rejections WHERE id=?", (key,)).fetchone():
            return
        if db.execute("""SELECT (SELECT count(*) FROM trial_plans WHERE batch=?)+
                                 (SELECT count(*) FROM trial_rejections WHERE batch=?)""",(batch,batch)).fetchone()[0] >= TRIAL_LIMIT:
            raise ValueError("research batch budget exhausted")
        db.execute("INSERT INTO trial_rejections VALUES(?,?,?,?)",(key,batch,now().isoformat(),"invalid_proposal"))


def gate(family, reports):
    reasons = []
    for label, value in reports.items():
        counts = value["counts"]
        diag = [k for k,v in counts.items() if v and k not in {
            "filtered", "no_signal", "priced_candidate", "measured", "control_trades", "candidate_trades",
            "differing_opportunities", "simple_differences", "other_gates_blocked"}]
        if counts.get("measured", 0) < .9*value["expected"]:
            reasons.append([label,"unmeasured",",".join(sorted(diag)) or "coverage"])
        if (value["days"] < 7 or min(counts.get("control_trades",0), counts.get("candidate_trades",0)) < 20
                or counts.get("differing_opportunities",0) < 5
                or (family == "kronos_skip" and counts.get("simple_differences",0) < 5)):
            reasons.append([label,"insufficient_sample","days, paired trades or distinct decisions"])
        if value["scores"] is None:
            continue
        for mode in ("base","stress"):
            score = value["scores"][mode]
            rivals = ("control", "cash", "simple") if family == "kronos_skip" else ("control", "cash")
            c = score["candidate"]
            if c["net"] <= max(score[k]["net"] for k in rivals):
                reasons.append([label,"net_after_costs",mode])
            if c["drawdown"] > min(MAX_DRAW_DOWN,score["control"]["drawdown"]):
                reasons.append([label,"drawdown",mode])
            if c["without_best_day"] <= 0 or min(score["paired_lift_without_best_day"][key] for key in rivals) <= 0:
                reasons.append([label,"best_day_concentration",mode])
    return {"state":"blocked" if reasons else "eligible_for_paper_review", "reasons":reasons,
            "paper_approved":False, "live_approved":False}


def run(path, key, *, train_path, validation_path):
    with closing(_db(path)) as db:
        row = db.execute("SELECT plan FROM trial_plans WHERE id=?", (key,)).fetchone()
        prior = db.execute("SELECT result FROM trial_results WHERE id=?", (key,)).fetchone()
    if prior:
        return json.loads(prior[0])
    if row is None:
        raise ValueError("unknown trial")
    plan = json.loads(row[0])
    if plan["code_sha256"] != code_identity():
        raise ValueError("registered evaluator code changed; do not regrade this trial")
    family, reports = plan["family"], {}
    for label, source in (("train",train_path),("validation",validation_path)):
        w = plan[label]
        artifact = read_pinned(source,w["sha256"])
        if (not isinstance(artifact, dict) or set(artifact) != {"protocol","family","slots"}
                or artifact["protocol"] != PROTOCOL or artifact["family"] != family):
            raise ValueError("research tape does not match the registered split")
        reports[label] = evaluate(family,plan["params"],w["start"],w["end"],artifact["slots"],
                                  forecast_model=plan["model_sha256"])
    result = {"id":key, "family":family, "windows":reports, **gate(family,reports),
              "evidence_class":"modeled_training_validation_only"}
    with closing(_db(path, write=True)) as db, db:
        db.execute("INSERT OR IGNORE INTO trial_results VALUES(?,?,?)", (key,now().isoformat(),canonical(result)))
    return result


def freeze_forward(proposal, start, end, *, clock=now):
    config = normalize(proposal)
    w = _window({"start":start,"end":end,"sha256":"0"*64})
    declared = clock()
    if declared.utcoffset() is None or start < declared.timestamp()+24*HOUR:
        raise ValueError("declare the holdout at least a day before its start")
    w.pop("sha256")
    return {**config, **w, "protocol":PROTOCOL, "code_sha256":code_identity(),"declared_at":declared.isoformat()}


def score_forward(plan, tape, *, clock=now):
    if (not isinstance(plan,dict) or set(plan) != {"family","params","hypothesis","model_sha256",
                                                  "start","end","protocol","code_sha256","declared_at"}
            or plan["code_sha256"] != code_identity() or plan["protocol"] != PROTOCOL):
        raise ValueError("forward evaluator does not match the locked plan")
    fields = ("family","params","hypothesis") + (("model_sha256",) if plan["family"]=="kronos_skip" else ())
    normalized = normalize({key:plan[key] for key in fields})
    w = _window({"start":plan["start"],"end":plan["end"],"sha256":"0"*64})
    declared = datetime.fromisoformat(plan["declared_at"])
    if (declared.utcoffset() is None or declared.timestamp()+24*HOUR>w["start"] or clock().timestamp()<w["end"]):
        raise ValueError("holdout not declared in time or not finished")
    if (not isinstance(tape,dict) or set(tape)!={"protocol","family","slots"}
            or tape["protocol"] != PROTOCOL or tape["family"]!=normalized["family"]):
        raise ValueError("holdout tape doesn't match its plan")
    metrics = evaluate(normalized["family"],normalized["params"],w["start"],w["end"],tape["slots"],
                       forecast_model=normalized["model_sha256"])
    return {"results":metrics, **gate(normalized["family"],{"forward":metrics}),
            "evidence_class":"operator_pinned_modeled_forward"}


def recent(path):
    """Private dashboard rows; no venue identifiers, raw inputs or model access."""
    try:
        with closing(_db(path)) as db:
            rows = db.execute("""SELECT p.id,p.batch,p.created_at,p.plan,r.result
                                 FROM trial_plans p LEFT JOIN trial_results r USING(id)
                                 ORDER BY p.created_at DESC LIMIT 30""").fetchall()
            blocked = db.execute("""SELECT id,batch,observed_at,reason FROM trial_rejections
                                    ORDER BY observed_at DESC LIMIT 30""").fetchall()
    except (OSError, sqlite3.Error):
        return {"available":False,"trials":[],"rejected_proposals":[]}
    return {"available":True,"trials":[{"id":r["id"],"batch":r["batch"],"at":r["created_at"],
             "family":json.loads(r["plan"])["family"],"hypothesis":json.loads(r["plan"])["hypothesis"],
             "result":json.loads(r["result"]) if r["result"] else None} for r in rows],
            "rejected_proposals":[dict(row) for row in blocked]}


def proposal_packet(path):
    # Never include raw observations, free-text history, or any test/holdout data.
    memory = recent(path)
    notes = [{"family":r["family"],"state":r["result"]["state"],"reasons":r["result"]["reasons"]}
             for r in memory["trials"] if r["result"] is not None]
    return {"task":"Suggest one testable paper-research hypothesis within the JSON allowlist.",
            "rule":"Use prior validation failure reasons to avoid repeats. No live settings, orders, or test access.",
            "schema":{"family":"one allowlisted family","params":"one value per listed parameter",
                      "hypothesis":"short reason for trying it","model_sha256":"required only for Kronos"},
            "allowlist":PARAMETERS,"history":notes[:12],"batch_budget":TRIAL_LIMIT}
