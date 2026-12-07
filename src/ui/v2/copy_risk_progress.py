"""Read the aggregate-only copy replay status, never the raw research journal."""
from datetime import datetime
import json
from pathlib import Path

REPORT = Path("/research-status/copy_guard_research.json")
COUNTS = ("completed_hours","candidates","quote_pairs","verified_admissions","off_still_blocked",
          "guard_disagreements","unmeasured","measured")


def read_progress(now, *, path=None):
    path = path if path is not None else REPORT
    try:
        if path.is_symlink():
            return {}
        with path.open(encoding="ascii") as stream:
            raw = stream.read(4097)
        data = json.loads(raw)
        at = datetime.fromisoformat(data["observed_at"])
        if (len(raw)>4096 or data.get("protocol")!="copy-risk-progress-v1" or at.utcoffset() is None
                or not 0 <= (now-at).total_seconds() <= 900 or data.get("paper_approved") is not False
                or data.get("live_approved") is not False
                or any(type(data[key]) is not int or not 0 <= data[key] <= 672 for key in COUNTS)):
            return {}
        hours,candidates,pairs = (data[key] for key in ("completed_hours","candidates","quote_pairs"))
        if (not data["verified_admissions"] <= candidates <= hours or pairs>candidates
                or data["unmeasured"]+data["measured"]!=hours):
            return {}
        return {key:data[key] for key in COUNTS}
    except (AttributeError, KeyError, OSError, TypeError, ValueError, OverflowError):
        return {}
