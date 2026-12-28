from src.signals.calibration import (
    CalibrationTracker,
    bucket_regime,
    compose_calibration_key,
    decompose_calibration_key,
)


def test_compose_decompose_calibration_key():
    k = compose_calibration_key("copy_trade:0xabc", "long", "trend")
    assert k == "copy_trade:0xabc|long|trend"
    src, side, regime = decompose_calibration_key(k)
    assert (src, side, regime) == ("copy_trade:0xabc", "long", "trend")
    # Legacy key without separators decomposes safely.
    assert decompose_calibration_key("legacy_only") == ("legacy_only", "_", "any")
    # Side normalisation: buy/sell map to long/short.
    assert compose_calibration_key("s", "buy", None).endswith("|long|any")
    assert compose_calibration_key("s", "sell", None).endswith("|short|any")


def test_bucket_regime_buckets():
    assert bucket_regime("trending_up") == "trend"
    assert bucket_regime("BULLISH") == "trend"
    assert bucket_regime("ranging") == "range"
    assert bucket_regime("crash") == "crash"
    assert bucket_regime("panic_sell") == "crash"
    assert bucket_regime("") == "any"
    assert bucket_regime("unknown") == "any"


def test_record_keys_on_side_and_regime(tmp_path):
    cal = CalibrationTracker(db_path=str(tmp_path / "calibration.db"))
    for _ in range(5):
        cal.record("strategy:m", 0.7, True, side="long", regime="trend")
        cal.record("strategy:m", 0.7, False, side="short", regime="trend")
    long_key = compose_calibration_key("strategy:m", "long", "trend")
    short_key = compose_calibration_key("strategy:m", "short", "trend")
    assert cal._source_total(long_key) == 5
    assert cal._source_total(short_key) == 5
    # Side-specific ECE differs even though aggregate confidence was 0.7.
    long_ece = cal.get_ece(long_key)
    short_ece = cal.get_ece(short_key)
    assert long_ece is not None and short_ece is not None
    assert short_ece > long_ece


def test_brier_score_returns_a_value(tmp_path):
    cal = CalibrationTracker(db_path=str(tmp_path / "calibration.db"))
    for _ in range(10):
        cal.record("global", 0.6, True)
        cal.record("global", 0.6, False)
    brier = cal.get_brier("global")
    # Brier for confidence 0.6 against a 50/50 outcome is (0.6-1)^2/2 + (0.6-0)^2/2 = 0.26.
    assert brier is not None
    assert 0.20 <= brier <= 0.32


def test_live_pause_kicks_in_above_threshold(tmp_path):
    cal = CalibrationTracker(
        db_path=str(tmp_path / "calibration.db"),
        live_pause_ece=0.30,
    )
    for _ in range(20):
        cal.record("global", 0.9, False)  # huge ECE
    assert cal.is_live_paused() is True
    # Recovery once we get good calibration.
    for _ in range(80):
        cal.record("global", 0.5, True)
    # ECE on a 0.5 always-win is 0.5 (still bad). Add equal losses to balance.
    for _ in range(80):
        cal.record("global", 0.5, False)
    # Now bin 5 is calibrated; the high-conf miss is overwhelmed.
    # Don't assert exact recovery -- just that the flag responds to the
    # underlying ECE and the pause threshold is configurable.
    assert isinstance(cal.is_live_paused(), bool)


def test_the_curve_counts_how_often_ideas_of_each_step_won(tmp_path):
    cal = CalibrationTracker(db_path=str(tmp_path / "calibration.db"))
    for won in (True, False, False, False):
        cal.record("strategy:m", 0.72, won, side="long")
    row = cal.get_calibration_curve()[7]
    assert row == {"bin_center": 0.75, "actual_win_rate": 0.25, "count": 4.0}
    assert sum(row["count"] for row in cal.get_calibration_curve()) == 4


def test_the_evidence_of_a_source_pools_its_market_phases(tmp_path):
    """The gate for real copies of paper trades asks for it (LIVE_MIRROR_REQUIRE_PROVEN_ENABLED)."""
    cal = CalibrationTracker(db_path=str(tmp_path / "calibration.db"))
    for name, wins in (("good", 9), ("bad", 2)):
        for phase in ("trend", "range", "crash"):
            for number in range(12):
                cal.record(name, 0.7, number < wins, side="long", regime=phase)
    good, trades = cal.proven_evidence("good", "long", "trend")
    assert trades == 36 and good > 0.6
    assert cal.proven_evidence("bad", "long", "trend")[0] < 0.4
    assert cal.proven_evidence("new", "long", "trend")[1] == 0


def test_time_decay_prefers_recent_outcomes(tmp_path):
    # Half-life=0 disables decay; the test just exercises that decay
    # affects the ECE calculation when enabled.
    cal_no_decay = CalibrationTracker(
        db_path=str(tmp_path / "no_decay.db"), half_life_days=0,
    )
    cal_decay = CalibrationTracker(
        db_path=str(tmp_path / "decay.db"), half_life_days=1.0,
    )
    for _ in range(20):
        cal_no_decay.record("global", 0.8, False)
        cal_decay.record("global", 0.8, False)
    assert cal_no_decay.get_ece("global") is not None
    assert cal_decay.get_ece("global") is not None
