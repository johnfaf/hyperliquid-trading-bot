"""Separate public trading-pattern evidence from copy eligibility and identity."""

from datetime import UTC, datetime, timedelta
import json
from math import isfinite

MIN_OBSERVATIONS = 50
COPY_OBSERVATION = "copy_execution_observation_v1"
MAX_EVIDENCE_AGE = timedelta(days=7)


def aware_time(value):
    try:
        parsed = datetime.fromisoformat(value)
        return parsed.astimezone(UTC) if parsed.utcoffset() is not None else None
    except (ValueError, TypeError, OverflowError):
        return None


def copy_wallet_receipt(raw):
    """Copy only the discovery fields required to reconstruct the as-of group."""
    try:
        meta = raw if isinstance(raw, dict) else json.loads(raw or "{}")
    except (ValueError, TypeError):
        return {}
    if not isinstance(meta, dict):
        return {}
    evidence = meta.get("bot_detector")
    if not isinstance(evidence, dict) or evidence.get("method") != "adaptive_v1":
        return {}
    return {
        "scan_utc": evidence.get("observed_utc")
        if aware_time(evidence.get("observed_utc"))
        else None,
        "score": numeric(evidence.get("score")),
        "confidence": numeric(evidence.get("confidence")),
        "threshold": numeric(evidence.get("threshold")),
        "flagged": evidence.get("flagged")
        if type(evidence.get("flagged")) is bool
        else None,
        "observations": evidence.get("observations")
        if type(evidence.get("observations")) is int
        else None,
        "capped": meta.get("sample_is_capped")
        if type(meta.get("sample_is_capped")) is bool
        else None,
    }


def copy_evidence_group(receipt, seen):
    scanned = aware_time(receipt.get("scan_utc"))
    score, confidence = (
        numeric(receipt.get("score")),
        numeric(receipt.get("confidence")),
    )
    threshold = numeric(receipt.get("threshold"))
    n, flagged = receipt.get("observations"), receipt.get("flagged")
    if (
        scanned is None
        or not timedelta(0) <= seen - scanned <= MAX_EVIDENCE_AGE
        or None in (score, confidence, threshold)
        or type(flagged) is not bool
    ):
        return "unverified"
    if flagged:  # Hard cutoffs may flag a wallet without a long history.
        return "detector_flagged"
    if (
        type(n) is not int
        or n < MIN_OBSERVATIONS
        or receipt.get("capped") is not False
        or confidence < 0.5
    ):
        return "unverified"
    return "automation_signals" if score >= 0.30 else "low_evidence"


def numeric(value, low=0.0, high=1.0):
    if type(value) is bool:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if isfinite(number) and low <= number <= high else None


def detector_receipt(result, threshold, observations):
    signals = {
        k: value for k, v in result.signals.items() if (value := numeric(v)) is not None
    }
    return {
        "method": "adaptive_v1",
        "score": numeric(result.bot_probability),
        "confidence": numeric(result.confidence),
        "threshold": numeric(threshold),
        "flagged": bool(result.is_bot),
        "observations": observations,
        "signals": signals,
    }


def automation_label(metadata, *, stored_score=None, excluded=False):
    evidence = metadata.get("bot_detector")
    evidence = (
        evidence
        if isinstance(evidence, dict) and evidence.get("method") == "adaptive_v1"
        else {}
    )
    score = numeric(evidence.get("score"))
    confidence = numeric(evidence.get("confidence"))
    observations = evidence.get("observations")
    sufficient = (
        type(observations) is int
        and observations >= MIN_OBSERVATIONS
        and metadata.get("sample_is_capped") is False
        and confidence is not None
        and confidence >= 0.5
    )
    legacy = numeric(stored_score, high=100.0)
    if legacy is None:
        legacy = numeric(metadata.get("bot_score"), high=100.0)
    status = metadata.get("status")
    if status == "bot_detected" or evidence.get("flagged") is True:
        tone, label = "bot", "Detector flagged"
    elif excluded:
        tone, label = "excluded", "Excluded"
    elif (score is not None and score >= 0.30) or (legacy is not None and legacy >= 1):
        tone, label = "suspect", "Automation signals"
    elif sufficient and score is not None:
        tone, label = "low", "Low automation evidence"
    else:
        tone, label = "unknown", "Unverified"
    return {
        "bot_tone": tone,
        "automation_label": label,
        "bot_score": legacy,
        "automation_score": score,
        "automation_confidence": confidence,
        "automation_observations": observations if type(observations) is int else None,
    }
