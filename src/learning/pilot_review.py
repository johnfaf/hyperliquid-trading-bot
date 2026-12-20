"""A human release is separate from scores, environment variables and Telegram."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from time import time_ns

REVIEW = Path("/etc/hyperliquid-mainnet-review")
RELEASES = Path("/opt/hyperliquid-releases")
CODE = Path(__file__).resolve().parents[2]


def trusted(path, directory=False):
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if info.st_uid != 0 or info.st_mode & 0o022 or not kind(info.st_mode):
        raise ValueError("untrusted release input")


def reviewed(binding):
    """Require explicit human signoff on both evidence files for this immutable release."""
    if (os.name != "posix" or CODE.parent != RELEASES or not re.fullmatch("[a-f0-9]{40}", CODE.name)
            or not re.fullmatch("[a-f0-9]{64}", binding)):
        return False
    for directory in (REVIEW.parent, REVIEW, RELEASES.parent, RELEASES, CODE):
        trusted(directory, True)
    path = REVIEW / "approval.json"
    trusted(path)
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record["decision"] != "approve-single-telegram-mainnet-pilot"
            or record["commit"] != CODE.name or record["authorization_sha256"] != binding
            or not isinstance(record["reviewer"], str) or not record["reviewer"].strip()
            or type(record["expires"]) is not int or time_ns() // 1_000_000 >= record["expires"]):
        return False
    for key in ("strategy", "execution"):
        evidence = REVIEW / (key + ".md")
        trusted(evidence)
        data = evidence.read_bytes()
        if not data.strip() or record[key + "_sha256"] != sha256(data).hexdigest():
            return False
    return True
