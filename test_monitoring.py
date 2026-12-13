import numpy as np
import pandas as pd
import pytest

# monitoring.py imports evidently at module level.
pytest.importorskip("evidently")

from src.monitoring import DRIFT_THRESHOLD, detect_drift  # noqa: E402


def make_frames(shift_columns=()):
    rng = np.random.default_rng(42)
    n = 500
    ref = pd.DataFrame(
        {
            "RR": rng.gamma(2.0, 3.0, n),
            "RH_avg": rng.normal(80, 5, n),
            "Tavg": rng.normal(28, 1.5, n),
            "ss": rng.normal(5, 2, n),
        }
    )
    cur = pd.DataFrame(
        {
            "RR": rng.gamma(2.0, 3.0, n),
            "RH_avg": rng.normal(80, 5, n),
            "Tavg": rng.normal(28, 1.5, n),
            "ss": rng.normal(5, 2, n),
        }
    )
    for col in shift_columns:
        cur[col] = cur[col] * 1.8 + 10
    return ref, cur


def test_no_drift_on_same_distribution():
    ref, cur = make_frames()
    result = detect_drift(ref, cur)
    assert result["total_features_tested"] == 4
    assert result["drift_share"] < DRIFT_THRESHOLD


def test_drift_detected_on_shifted_features():
    ref, cur = make_frames(shift_columns=["RR", "RH_avg"])
    result = detect_drift(ref, cur)
    assert "RR" in result["drifted_features"]
    assert "RH_avg" in result["drifted_features"]
    assert result["drift_share"] >= DRIFT_THRESHOLD


def test_drift_share_is_fraction_of_tested_features():
    ref, cur = make_frames(shift_columns=["RR"])
    result = detect_drift(ref, cur)
    expected = len(result["drifted_features"]) / result["total_features_tested"]
    assert result["drift_share"] == pytest.approx(expected)


def test_no_numeric_features_raises():
    ref = pd.DataFrame({"c": ["a", "b", "c"]})
    with pytest.raises(ValueError):
        detect_drift(ref, ref.copy())
