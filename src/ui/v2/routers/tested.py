"""What was tried on past prices, and how it ended.  Nothing is calculated here."""
from hashlib import sha256
import json
import logging
from pathlib import Path
import sqlite3

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, RedirectResponse

from src.data import signal_log
from src.signals.moments import table
from src.ui.v2.auth import verify_cookie
from src.ui.v2.cache import get_ttl
from src.ui.v2.refusal_report import source_name

log = logging.getLogger(__name__)
router = APIRouter()
INVESTMENT_REPORT = Path("/research-status/investment.json")
INVESTMENT_DIGEST = "a1a3fe7e2a7d6b0e425b6fd5bf8426aff74250168404dfef8d23cb566da5a86e"
ENTRY_RULES = json.loads(Path(__file__).parents[1].joinpath("entry_rules.json").read_text(encoding="utf-8"))  # scripts/check_entry_rules.py
USED = {"refused": ("Refused", "warn"), "allowed": ("Allowed again", "good"), "less sure": ("Counts against", "neutral"),
        "surer": ("Counts for it", "neutral"), "dropped": ("Removed", "neutral"), "not built": ("Not built", "neutral")}


def recorded():
    """How many ideas of each source wait for a later test."""
    path = signal_log.path_for()
    try:
        seen = signal_log.summary(path) if path.exists() else None
    except sqlite3.Error as exc:
        log.warning("The recorded ideas cannot be read: %s", exc)
        return {"broken": True, "sources": []}
    if not seen or not seen["sources"]:
        return None
    return {"days": seen["days"], "ideas": sum(row["entries"] or 0 for row in seen["sources"]),
            "sources": sorted(({**row, "name": source_name(row["source"])[0]} for row in seen["sources"]),
                              key=lambda row: -(row["entries"] or 0))}


@router.get("/tested", response_class=HTMLResponse)
async def tested_page(request: Request):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    return get_templates().TemplateResponse(request, "tested.html", {
        "title": "What was tested", "rules": ENTRY_RULES, "used": USED, "good": table()["good"],
        "recorded": await run_in_threadpool(get_ttl, "recorded", 60, recorded)})


@router.get("/backtest", include_in_schema=False)
async def old_address():
    return RedirectResponse("/tested", status_code=301)


def investment_report():
    """Only serve the aggregate snapshot reviewed with this release."""
    try:
        if INVESTMENT_REPORT.is_symlink() or not INVESTMENT_REPORT.is_file():
            return None
        with INVESTMENT_REPORT.open("rb") as stream:
            raw = stream.read(1_000_001)
        if len(raw) > 1_000_000 or sha256(raw).hexdigest() != INVESTMENT_DIGEST:
            return None
        return json.loads(raw)
    except (OSError, ValueError):
        return None


@router.get("/investment", response_class=HTMLResponse)
async def investment_page(request: Request):
    if not verify_cookie(request):
        return RedirectResponse("/login", status_code=303)
    from src.ui.v2.app import get_templates
    return get_templates().TemplateResponse(
        request, "investment.html", {"report": investment_report(), "standalone": False},
    )
