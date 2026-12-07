"""Rehearse, commit or settle the isolated five-minute Kronos comparison."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from hashlib import sha256
import os
from pathlib import Path
import sys
from time import perf_counter

from scripts.fetch_hyperliquid_replay_market import INFO
from scripts.fetch_kronos_five_minute import DAYS
from scripts.record_kronos_shadow import verified_bundle
from src.backtest.kronos_intrahour import (
    ASSETS, BAR, DAY, HISTORICAL_HOURS, HOUR, LOOKBACK, MODELS, PATHS, PROTOCOL, SPREAD, STEPS,
    decisions, evaluate, fit, inputs, settle_candles, summarize_paths, valid_candle,
)
from src.backtest.replay import network_sandbox
from src.backtest.research_counterfactual import COSTS, _quote, _settle
from src.learning.research_trials import canonical, digest, read_pinned

NAMES = {"mini":(256,4), "small":(512,8)}


def load_market_artifact(raw):
    if (not isinstance(raw,dict) or raw.get("format")!=PROTOCOL or raw.get("source")!=INFO
            or set(raw.get("assets",{}))!=set(ASSETS)):
        raise ValueError("unexpected market capture")
    start,end,captured = (raw[k] for k in ("start","end","captured_at"))
    if (any(type(t) is not int for t in (start,end,captured)) or start%DAY or end-start!=DAYS*DAY
            or not end<=captured<start+(5000-LOOKBACK)*BAR):
        raise ValueError("invalid complete capture window")
    expected = range(start-LOOKBACK*BAR,end,BAR)
    books = {}
    for coin in ASSETS:
        book = {}
        for time,row in zip(expected,raw["assets"][coin],strict=True):
            if len(row)!=6 or type(row[0]) is not int or row[0]!=time:
                raise ValueError("missing, duplicated or unaligned candle")
            values = tuple(row[1:])
            if not valid_candle(values):
                raise ValueError("invalid candle geometry")
            book[time]=values
        books[coin]=book
    return start,end,books


def bundles(args):
    result = {}
    source = None
    for name,expected in NAMES.items():
        expected_sha = getattr(args,f"{name}_sha256")
        root = verified_bundle(getattr(args,name),expected_sha)
        manifest = read_pinned(root/"manifest.json",expected_sha)
        source_pin = {k:v for k,v in manifest["files"].items() if k.startswith("source/")}
        if source is not None and source_pin!=source:
            raise ValueError("compare both checkpoints with identical reviewed model source")
        source = source_pin
        config = read_pinned(root/"predictor/config.json",manifest["files"]["predictor/config.json"])
        if (config["d_model"],config["n_layers"])!=expected:
            raise ValueError(f"{name} has the wrong architecture")
        result[name]=(root,expected_sha)
    return result


def sampler(root):
    if any(k.startswith(("HL_", "LIGHTER_", "ALPACA_", "STOCK_", "LIVE_")) for k in os.environ):
        raise ValueError("the research process must not receive broker settings")
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHON_DOTENV_DISABLED="1")
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(root/"source"))
    import pandas as pd
    import torch
    from model import Kronos, KronosPredictor, KronosTokenizer

    torch.set_num_threads(2)
    tok = KronosTokenizer.from_pretrained(str(root/"tokenizer"),local_files_only=True)
    model = Kronos.from_pretrained(str(root/"predictor"),local_files_only=True)
    tok.eval()
    model.eval()
    runner = KronosPredictor(model,tok,device="cpu",max_context=512)

    def forecast(history, *, coin, hour):
        cols = ("open","high","low","close")
        frame = pd.DataFrame(history,columns=("t",*cols,"volume"))
        x = pd.to_datetime(frame.pop("t"),unit="ms")
        y = pd.Series(pd.date_range(x.iloc[-1]+pd.Timedelta(milliseconds=BAR),
                                    periods=STEPS,freq=pd.Timedelta(milliseconds=BAR)))
        seed = int.from_bytes(sha256(f"{coin}:{hour}:{PROTOCOL}".encode()).digest()[:4],"big")
        torch.manual_seed(seed)
        with torch.inference_mode():
            # One path per identical series prevents Kronos from averaging them.
            paths = runner.predict_batch([frame]*PATHS,[x]*PATHS,[y]*PATHS,pred_len=STEPS,
                                         T=1.,top_p=.9,sample_count=1,verbose=False)
        return summarize_paths([p[list(cols)].values.tolist() for p in paths])
    return forecast


def rehearsal(start, end, books, predictors):
    rows = []
    latency = {name:0. for name in MODELS}
    for day in range(start,end,DAY):
        for hh in HISTORICAL_HOURS:
            hour = day+hh*HOUR
            for coin in ASSETS:
                history,row = inputs(books[coin],hour)
                if not row["side"]:
                    continue
                row.update(hour=hour,coin=coin,models={})
                for name in MODELS:
                    begin = perf_counter()
                    row["models"][name] = predictors[name](history,coin=coin,hour=hour)
                    latency[name] += perf_counter()-begin
                rows.append(row)
    # Future prices are only accessed after every prediction is committed in memory.
    for row in rows:
        row.update(settle_candles(books[row["coin"]],row["hour"],row["side"]))
    days = (end-start)//DAY
    if days!=DAYS:
        raise ValueError("wrong preregistered study length")
    a,b = start+7*DAY,start+10*DAY
    train = [r for r in rows if r["hour"]<a]
    validation = [r for r in rows if a<=r["hour"]<b]
    test = [r for r in rows if r["hour"]>=b]
    policy = fit(train,validation)
    return {
        "policy":policy,"split":{"start":start,"train_end":a,"validation_end":b,"test_end":end,
                                "train_n":len(train),"validation_n":len(validation),"test_n":len(test)},
        "held_out_historical_proxy":evaluate(test,policy),
        "per_coin_test":{coin:evaluate([r for r in test if r["coin"]==coin],policy) for coin in ASSETS},
        "inference_seconds":{name:round(seconds,2) for name,seconds in latency.items()},
    }


def commit(candidate, history, predictors, model_pins, policy_sha, *, clock=lambda:datetime.now(UTC)):
    if (not isinstance(candidate,dict) or set(candidate)!={"hour","coin","side","decision_ms","unchanged_gates"}
            or candidate["coin"] not in ASSETS or candidate["side"] not in ("long","short")
            or candidate["unchanged_gates"]!="passed" or not isinstance(history,list) or len(history)!=LOOKBACK):
        raise ValueError("use a verified existing paper candidate")
    hour,decision = candidate["hour"],candidate["decision_ms"]
    if type(hour) is not int or hour%3600 or type(decision) is not int:
        raise ValueError("invalid candidate clock")
    ms = hour*1000
    through = ms+2*BAR
    if not through<=decision<ms+3*BAR:
        raise ValueError("candidate must be committed after :10 and before :15")
    book = {}
    for t,row in zip(range(through-LOOKBACK*BAR,through,BAR),history,strict=True):
        if (not isinstance(row,dict) or set(row)!={"t","received_ms","open","high","low","close","volume"} or row["t"]!=t
                or type(row["received_ms"]) is not int or not t+BAR<=row["received_ms"]<=decision):
            raise ValueError("incomplete candle prefix or future data")
        values = tuple(row[k] for k in ("open","high","low","close","volume"))
        if not valid_candle(values):
            raise ValueError("invalid candle geometry")
        book[t]=values
    prefix,signals = inputs(book,ms)
    sign = 1 if candidate["side"]=="long" else -1
    previous,last = prefix[-2][4],prefix[-1][4]
    def now_checked():
        value = int(clock().timestamp()*1000)
        if not decision<=value<ms+3*BAR:
            raise ValueError("forecast commitment is outside the decision window")
        return value
    now_checked()
    values = {m:predictors[m](prefix,coin=candidate["coin"],hour=ms) for m in MODELS}
    when = now_checked()
    return {
        **candidate,"protocol":PROTOCOL,"state":"candidate","forecast_ms":when,"inputs_through_ms":through,
        "inputs_sha256":digest(history),"model_pins":model_pins,"policy_sha256":policy_sha,
        "simple":sign*10_000*(last/previous-1),"trailing_range":signals["trailing_range"],"models":values,
    }


def policy_matches(policy, pins, hour_ms):
    return (
        isinstance(policy,dict) and policy.get("protocol")==PROTOCOL and policy.get("model_pins")==pins
        and type(policy.get("study_end_ms")) is int and isinstance(policy.get("policy"),dict)
        and type(policy["policy"].get("fit_through")) is int
        and policy["policy"]["fit_through"]<policy["study_end_ms"]<=hour_ms
    )


def book_case(row, policy_artifact, policy_sha):
    """Apply one fixed policy to contemporaneous quotes, with no candle fallback."""
    h = row["hour"]
    stamp = row["forecast_ms"]
    if (row.get("protocol")!=PROTOCOL or type(h) is not int or h%3600 or row["coin"] not in ASSETS
            or row.get("state")!="candidate" or row.get("unchanged_gates")!="passed"
            or row["side"] not in ("long","short") or type(stamp) is not int
            or row["inputs_through_ms"]!=(h+600)*1000 or not (h+600)*1000<=row["decision_ms"]<=stamp<(h+900)*1000
            or row["policy_sha256"]!=policy_sha or not policy_matches(policy_artifact,row["model_pins"],h*1000)):
        raise ValueError("commitment does not match its past, pinned calibration")
    entry = _quote(row.get("entry"),h+900,after=stamp)
    leave = _quote(row.get("exit"),h+2400,after=entry.observed_ms)
    sign = 1 if row["side"]=="long" else -1
    choices = decisions({**row,"side":sign},policy_artifact["policy"])
    results = {mode:_settle(row["coin"],row["side"],entry,leave,costs) for mode,costs in COSTS.items()}
    if any(value is None for value in results.values()):
        return {"state":"unmeasured_depth","paper_approved":False,"live_approved":False}
    return {"state":"modeled_quote_pair","choices":choices,
            "net_by_arm":{cost:{arm:value if keep else 0. for arm,keep in choices.items()}
                          for cost,value in results.items()},
            "realized_intrahour_volatility":None,"paper_approved":False,"live_approved":False}


def add_models(parser):
    for name in MODELS:
        parser.add_argument(f"--{name}",type=Path,required=True)
        parser.add_argument(f"--{name}-sha256",required=True)


def write_once(path, value):
    data = (canonical(value)+"\n").encode("ascii")
    with path.open("xb") as output:
        output.write(data)
    return sha256(data).hexdigest()


def main():
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action",required=True)
    replay = sub.add_parser("rehearse")
    add_models(replay)
    replay.add_argument("--market",type=Path,required=True)
    replay.add_argument("--market-sha256",required=True)
    replay.add_argument("--out",type=Path,required=True)
    replay.add_argument("--policy-out",type=Path,required=True)
    record = sub.add_parser("commit")
    add_models(record)
    settle = sub.add_parser("book-score")
    for cmd, keys in ((record,("candidate","history","policy")),(settle,("receipt","policy"))):
        for key in keys:
            cmd.add_argument(f"--{key}",type=Path,required=True)
            cmd.add_argument(f"--{key}-sha256",required=True)
    record.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    if args.action=="book-score":
        row = read_pinned(args.receipt,args.receipt_sha256)
        end = row.get("exit",{}).get("observed_ms")
        if type(end) is not int or end>int(datetime.now(UTC).timestamp()*1000):
            p.error("an observed exit is required before scoring the quote pair")
        print(canonical(book_case(row,read_pinned(args.policy,args.policy_sha256),args.policy_sha256)))
        return
    roots = bundles(args)
    pins = {name:pin for name,(_,pin) in roots.items()}
    network_sandbox.engage(allow_loopback=False)
    try:
        if args.action=="rehearse":
            start,end,books = load_market_artifact(read_pinned(args.market,args.market_sha256))
            predictors = {name:sampler(root) for name,(root,_) in roots.items()}
            report = rehearsal(start,end,books,predictors)
            policy = {"protocol":PROTOCOL,"model_pins":pins,"study_end_ms":end,"policy":report.pop("policy")}
            report.update(protocol=PROTOCOL,market_sha256=args.market_sha256,model_pins=pins,
                          policy_sha256=write_once(args.policy_out,policy),costs=COSTS_SAFE,
                          evidence="historical candle-open proxy, no historical order-book quotes",
                          paper_approved=False,live_approved=False)
            print(canonical({"report_sha256":write_once(args.out,report),"split":report["split"]}))
        else:
            candidate = read_pinned(args.candidate,args.candidate_sha256)
            history = read_pinned(args.history,args.history_sha256)
            policy = read_pinned(args.policy,args.policy_sha256)
            if (not isinstance(candidate,dict) or type(candidate.get("hour")) is not int
                    or not policy_matches(policy,pins,candidate["hour"]*1000)):
                p.error("policy must match both checkpoints and predate the candidate")
            pending = {name:(lambda series, *, coin, hour, root=root:sampler(root)(series,coin=coin,hour=hour))
                       for name,(root,_) in roots.items()}
            result = commit(candidate,history,pending,pins,args.policy_sha256)
            print(canonical({"receipt_sha256":write_once(args.out,result)}))
    finally:
        network_sandbox.disengage()


COSTS_SAFE = {name:{"slippage_bps_per_side":float(slip),"fee_bps_per_side":float(fee),
                    "candle_proxy_half_spread_bps":SPREAD[name]} for name,(slip,fee) in COSTS.items()}


if __name__=="__main__":
    main()
