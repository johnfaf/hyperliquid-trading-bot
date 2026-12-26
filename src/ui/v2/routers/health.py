"""Health & readiness endpoints for the v2 dashboard.

Mirrors v1's contract so existing probes (Railway, Telegram, etc.)
keep working when v2 is fronted by the same port.
"""
from __future__ import annotations

import logging
import os

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from src.core.readiness import latest_readiness, public_readiness

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/api/health")
async def health() -> JSONResponse:
    # Surface the running build so "is the bot even on the merged commit?"
    # is answerable without shelling into the container. Best-effort.
    version: dict = {}
    try:
        from src.core.build_info import get_build_info

        build = get_build_info()
        version = {key: build[key] for key in ("commit", "short", "source")}
    except Exception as exc:  # never let health fail on this
        logger.debug("health: build_info unavailable: %s", exc)
    return JSONResponse({"status": "ok", "version": version})


@router.get("/api/execution-mode")
async def execution_mode() -> JSONResponse:
    """Fast mode attestation, deliberately independent of full DB readiness."""
    import config
    from src.learning.strategy_evidence import live_entry_hold
    from src.ui.v2.state import get_components
    components = get_components()
    trader = components.live_trader
    hedger = components.cross_venue_hedger
    signed_hedger = bool(hedger is not None and not getattr(hedger, "dry_run", False))
    requested = bool(config.LIVE_TRADING_ENABLED or config.LIGHTER_LIVE_TRADING_ENABLED
                     or getattr(trader, "live_requested", False) or signed_hedger)
    signer = bool(getattr(trader, "signer", None) or getattr(trader, "private_key", None) or signed_hedger)
    bound = trader is not None
    paper = bound and os.getenv("BOT_RUN_MODE") == "paper" and not requested and not signer
    return JSONResponse({"runtime_bound": bound, "paper_only": paper,
                         "live_requested": requested, "signer_available": signer,
                         "live_entry_hold": live_entry_hold()}, status_code=200 if bound else 503)


@router.get("/api/ready")
async def ready() -> JSONResponse:
    """Aggregated readiness check.

    Surfaces whatever ``evaluate_readiness`` reports today; the
    dashboard renders this in the header bar so operators see degraded
    state at a glance.
    """
    payload, status = public_readiness()
    return JSONResponse(payload, status_code=status)


@router.get("/api/live_ready")
async def live_ready() -> JSONResponse:
    """Same probe as ``/api/ready`` but expected to be hit by the
    exchange-facing health monitor. Kept separate so we can later
    diverge the strictness without breaking operator dashboards."""
    payload, status = public_readiness(live=True)
    return JSONResponse(payload, status_code=status)


@router.get("/api/health/strip")
async def health_strip() -> JSONResponse:
    """Compact health snapshot for the dashboard header strip.

    Returns ``{tone, label, summary, reasons}`` where ``tone`` is one
    of ``green | amber | rose`` so the frontend can colour without
    interpreting the readiness payload.
    """
    payload: dict = {"tone": "amber", "label": "unknown", "summary": "no data", "reasons": []}
    result = latest_readiness()

    ready_flag = bool(result.get("ready"))
    live_ready_flag = bool(result.get("live_ready"))
    reasons = result.get("reasons") or []
    if ready_flag and live_ready_flag:
        payload = {
            "tone": "green",
            "label": "live ready",
            "summary": "all checks ok",
            "reasons": [],
        }
    elif ready_flag and not live_ready_flag:
        payload = {
            "tone": "amber",
            "label": "paper only",
            "summary": "ready but not live-deployable",
            "reasons": reasons[:5],
        }
    else:
        payload = {
            "tone": "rose",
            "label": "not ready",
            "summary": "core checks failing",
            "reasons": reasons[:5],
        }
    return JSONResponse(payload)
