"""Which version of the code is running."""
from __future__ import annotations

from functools import lru_cache
import os
import re
import subprocess
from datetime import datetime, timezone

PROCESS_STARTED_AT = datetime.now(timezone.utc).isoformat()
_UNKNOWN = "unknown"


def _local_git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=2)
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


@lru_cache(maxsize=1)
def get_build_info() -> dict:
    """The commit, and whether the image says so (the update script writes it in) or the local git folder."""
    commit, source = os.environ.get("BOT_BUILD_REVISION", "").strip().lower(), "image"
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        commit, source = _local_git_commit(), "git"
    if not commit:
        commit = source = _UNKNOWN
    return {"commit": commit, "short": commit[:10], "source": source, "process_started_at": PROCESS_STARTED_AT}


def build_banner() -> str:
    build = get_build_info()
    return f"BUILD commit={build['short']} src={build['source']} started={build['process_started_at']}"
