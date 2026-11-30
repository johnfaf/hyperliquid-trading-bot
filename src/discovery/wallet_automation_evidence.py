"""Separate public trading-pattern evidence from copy eligibility and identity."""

from math import isfinite

MIN_OBSERVATIONS = 50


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
