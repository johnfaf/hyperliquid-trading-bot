"""Commit a local Kronos forecast from completed candles before the paper quote window."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from hashlib import file_digest
from math import isfinite
import os
from pathlib import Path, PurePosixPath
import sys

from src.backtest.candle_exit_replay import BAR_MS
from src.backtest.replay import network_sandbox
from src.backtest.research_counterfactual import ENTRY, HOUR
from src.learning.research_trials import SHA, canonical, digest, read_pinned

LOOKBACK = 100
PREDICT_BARS = 2
FIXED = {"predictor/config.json","predictor/model.safetensors",
         "tokenizer/config.json","tokenizer/model.safetensors"}
COLUMNS = ("open","high","low","close","volume")


def verified_bundle(root, digest_hex):
    root = Path(root).resolve(strict=True)
    manifest = read_pinned(root/"manifest.json",digest_hex)
    if not isinstance(manifest, dict) or set(manifest) != {"upstream_revision","files"}:
        raise ValueError("invalid Kronos bundle manifest")
    revision, files = manifest["upstream_revision"], manifest["files"]
    if (not isinstance(revision, str) or len(revision) != 40 or not set(revision) <= set("0123456789abcdef")
            or not isinstance(files, dict) or len(files)>40 or not FIXED <= set(files)
            or "source/model/__init__.py" not in files):
        raise ValueError("pin both safetensors checkpoints and the reviewed Kronos source")
    observed = {p.relative_to(root).as_posix() for part in ("source","predictor","tokenizer")
                for p in (root/part).rglob("*") if not p.is_dir() or p.is_symlink()}
    if observed != set(files):
        raise ValueError("Kronos bundle has unpinned or missing files")
    total = 0
    for name,checksum in files.items():
        p = PurePosixPath(name)
        target = root.joinpath(*p.parts)
        if (p.is_absolute() or ".." in p.parts or target.resolve(strict=True)!=target
                or (name not in FIXED and not (name.startswith("source/model/") and p.suffix==".py"))
                or not isinstance(checksum,str) or not SHA.fullmatch(checksum)):
            raise ValueError("untrusted model bundle member")
        total += target.stat().st_size
        if total > 1024**3:
            raise ValueError("model bundle exceeds offline size budget")
        with target.open("rb") as stream:
            if file_digest(stream,"sha256").hexdigest()!=checksum:
                raise ValueError("model bundle digest mismatch")
    return root


def commit(history, decision, model_sha, predict, *, clock=lambda: datetime.now(UTC)):
    if (not isinstance(model_sha,str) or not SHA.fullmatch(model_sha) or not isinstance(decision,dict)
            or set(decision)!={"hour","decision_ms","coin","side","unchanged_gates"}
            or decision["coin"]!="BTC" or decision["side"] not in ("long","short")
            or decision["unchanged_gates"]!="passed"):
        raise ValueError("a verified BTC baseline candidate is required")
    hour, observed = decision["hour"],decision["decision_ms"]
    if (type(hour) is not int or hour % HOUR or type(observed) is not int
            or not hour*1000 <= observed < (hour+ENTRY)*1000
            or not isinstance(history,list) or len(history)!=LOOKBACK):
        raise ValueError("the forecast needs a complete bounded hourly decision and candle prefix")
    last = (observed//BAR_MS-1)*BAR_MS
    prefix = []
    for expected,row in zip(range(last-(LOOKBACK-1)*BAR_MS,last+1,BAR_MS),history,strict=True):
        if (not isinstance(row,dict) or set(row)!={"t","received_ms",*COLUMNS}
                or row["t"]!=expected or type(row["received_ms"]) is not int
                or not expected+BAR_MS <= row["received_ms"] <= observed):
            raise ValueError("missing, incomplete or future candle")
        vals = [row[k] for k in COLUMNS]
        if any(type(n) not in (int,float) or not isfinite(n) for n in vals):
            raise ValueError("invalid candle values")
        o,h,low,c,v = vals
        if not 0 < low <= min(o,c) <= max(o,c) <= h or v<0:
            raise ValueError("invalid candle geometry")
        prefix.append((expected,*vals))
    def on_time():
        value = int(clock().timestamp()*1000)
        if not observed <= value < (hour+ENTRY)*1000:
            raise ValueError("forecast commitment is outside its original decision window")
        return value
    on_time()
    close = float(predict(tuple(prefix)))
    seen = on_time()
    if not isfinite(close) or close <= 0:
        raise ValueError("invalid forecast")
    return {**decision,"state":"candidate","forecast_ms":seen,"forecast_bps":1e4*(close/prefix[-1][4]-1),
            "last_return_bps":1e4*(prefix[-1][4]/prefix[-2][4]-1),"model_sha256":model_sha,
            "inputs_sha256":digest(history),"inputs_through_ms":last+BAR_MS}


def predictor(root):
    if any(key.startswith(("HL_", "LIGHTER_", "ALPACA_", "STOCK_", "LIVE_"))
           for key in os.environ):
        raise ValueError("run forecasts in a credential-free environment")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHON_DOTENV_DISABLED="1")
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

    def predict(rows):
        frame = pd.DataFrame(rows,columns=("t",*COLUMNS))
        x = pd.to_datetime(frame.pop("t"),unit="ms")
        y = pd.Series(pd.date_range(x.iloc[-1]+pd.Timedelta(milliseconds=BAR_MS),
                                    periods=PREDICT_BARS,freq=pd.Timedelta(milliseconds=BAR_MS)))
        torch.manual_seed(712)
        with torch.inference_mode():
            outcome = runner.predict(df=frame,x_timestamp=x,y_timestamp=y,pred_len=PREDICT_BARS,
                                     sample_count=3,T=1.,top_p=.9,verbose=False)
        return float(outcome["close"].iloc[-1])
    return predict


def main():
    p = ArgumentParser(description=__doc__)
    for key in ("bundle","history","decision","out"):
        p.add_argument(f"--{key}",type=Path,required=True)
    for key in ("bundle","history","decision"):
        p.add_argument(f"--{key}-sha256",required=True)
    args = p.parse_args()
    root = verified_bundle(args.bundle,args.bundle_sha256)
    data = read_pinned(args.history,args.history_sha256)
    decision = read_pinned(args.decision,args.decision_sha256)
    network_sandbox.engage(allow_loopback=False)
    try:
        # Initialize lazily so an expired slot never loads model weights.
        result = commit(data,decision,args.bundle_sha256,lambda rows: predictor(root)(rows))
    finally:
        network_sandbox.disengage()
    with args.out.open("x",encoding="ascii") as f:
        f.write(canonical(result)+"\n")


if __name__ == "__main__":
    main()
