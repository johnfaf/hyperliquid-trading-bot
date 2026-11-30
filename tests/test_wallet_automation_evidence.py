from types import SimpleNamespace

import pytest

from src.discovery.adaptive_bot_detector import AdaptiveBotDetector
from src.discovery.wallet_automation_evidence import automation_label, detector_receipt


@pytest.mark.parametrize("score", [None, 0, "0", float("nan"), float("inf"), False])
def test_absence_of_bot_flags_is_not_evidence_of_wallet_identity(score):
    label = automation_label({"bot_score": score})
    assert label["automation_label"] == "Unverified"
    assert label["automation_score"] is None


def test_detector_reason_reports_evidence_not_identity():
    detector = AdaptiveBotDetector(threshold=.8)
    assert detector._build_reason(.1, False, {}, []).startswith("Low automation evidence")
    assert detector._build_reason(.7, False, {}, []).startswith("Automation signals below flag threshold")
    assert detector._build_reason(.8, True, {}, []).startswith("Detector flagged")


def test_display_distinguishes_capped_evidence_flags_and_operational_exclusion():
    receipt = detector_receipt(
        SimpleNamespace(
            bot_probability=0.1,
            confidence=0.7,
            is_bot=False,
            signals={"burst": 0.2, "invalid": float("nan")},
        ),
        0.65,
        100,
    )
    assert receipt["signals"] == {"burst": 0.2} and receipt["threshold"] == 0.65
    meta = {"bot_detector": receipt, "bot_score": 0, "sample_is_capped": True}
    assert automation_label(meta)["automation_label"] == "Unverified"
    assert automation_label(meta, excluded=True)["automation_label"] == "Excluded"
    assert (
        automation_label({**meta, "sample_is_capped": False})["automation_label"]
        == "Low automation evidence"
    )
    assert (
        automation_label({"bot_score": 2})["automation_label"] == "Automation signals"
    )
    assert (
        automation_label({"bot_detector": {**receipt, "score": 0.9, "flagged": True}})[
            "automation_label"
        ]
        == "Detector flagged"
    )
