from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mandi_forecast.alerts import (
    AlertError,
    breach_alarm,
    interval_breaches,
    rolling_breach_monitor,
)
from mandi_forecast.drift import DriftError, calibrate_threshold, drift_report, psi


def test_psi_of_a_distribution_against_itself_is_about_zero() -> None:
    rng = np.random.default_rng(0)
    sample = rng.normal(size=5000)
    assert psi(sample, sample) < 1e-6


def test_psi_grows_with_the_size_of_the_shift() -> None:
    rng = np.random.default_rng(1)
    reference = rng.normal(size=5000)
    small = psi(reference, rng.normal(loc=0.2, size=5000))
    large = psi(reference, rng.normal(loc=1.5, size=5000))
    assert 0 < small < large


def test_psi_is_finite_even_when_a_bin_empties() -> None:
    """Without the epsilon this is log(0) and the monitor reports inf forever."""
    reference = np.linspace(0, 100, 1000)
    current = np.linspace(0, 10, 1000)  # occupies only the lowest bins
    value = psi(reference, current)
    assert np.isfinite(value) and value > 1


def test_psi_of_a_constant_feature_is_zero_not_nan() -> None:
    assert psi(np.ones(500), np.ones(500)) == 0.0


def test_psi_needs_enough_reference_rows_to_bin() -> None:
    assert np.isnan(psi([1.0, 2.0], [1.0, 2.0], bins=10))


def test_calibrated_threshold_sits_above_the_null_noise() -> None:
    """The point of calibrating: on a stable feature the threshold must be high
    enough that sampling noise alone does not trip it."""
    rng = np.random.default_rng(2)
    stable = rng.normal(size=3000)
    calibration = calibrate_threshold(stable, window=60, samples=120, quantile=0.99)
    assert calibration.threshold > calibration.null_median > 0
    assert calibration.threshold <= calibration.null_p99 * 1.5
    assert "PSI threshold" in calibration.summary()


def test_the_calibrated_threshold_is_far_looser_than_the_textbook_one() -> None:
    """At a 60-row window, PSI noise dwarfs the conventional 0.25 band. This is
    the finding that motivates calibrating at all -- if it ever stops being
    true, the drift docs need rewriting."""
    rng = np.random.default_rng(3)
    calibration = calibrate_threshold(rng.normal(size=3000), window=60, samples=150)
    assert calibration.threshold > 0.25


def test_calibration_refuses_a_series_too_short_to_measure() -> None:
    with pytest.raises(DriftError, match="at least"):
        calibrate_threshold(np.arange(50.0), window=60)


def test_drift_report_flags_only_the_feature_that_moved() -> None:
    rng = np.random.default_rng(4)
    reference = pd.DataFrame({"stable": rng.normal(size=4000), "moved": rng.normal(size=4000)})
    current = pd.DataFrame(
        {"stable": rng.normal(size=1000), "moved": rng.normal(loc=2.0, size=1000)}
    )
    report = drift_report(reference, current, default_threshold=0.25)
    flagged = set(report.loc[report["drifted"], "feature"])
    assert flagged == {"moved"}


def test_drift_report_needs_shared_columns() -> None:
    with pytest.raises(DriftError, match="share no columns"):
        drift_report(pd.DataFrame({"a": [1.0]}), pd.DataFrame({"b": [1.0]}))


# -- alerts -----------------------------------------------------------------


def test_breaches_are_detected_on_both_sides() -> None:
    flags = interval_breaches([50.0, 100.0, 150.0], [90.0] * 3, [110.0] * 3)
    assert flags.tolist() == [True, False, True]


def test_a_missing_actual_is_not_counted_as_a_breach() -> None:
    flags = interval_breaches([np.nan, 100.0], [90.0, 90.0], [110.0, 110.0])
    assert flags.tolist() == [False, False]


def test_mismatched_shapes_are_rejected() -> None:
    with pytest.raises(AlertError, match="same shape"):
        interval_breaches([1.0, 2.0], [1.0], [3.0])


def test_the_alarm_stays_quiet_at_exactly_the_expected_breach_rate() -> None:
    """20 forecasts, 4 breaches, nominal 80% coverage: precisely as designed.
    An alarm that fires here would be muted within a week."""
    flags = np.array([True] * 4 + [False] * 16)
    alarm = breach_alarm(flags, nominal_coverage=0.8)
    assert not alarm.fired
    assert alarm.expected == pytest.approx(4.0)


def test_the_alarm_fires_when_breaches_are_implausible() -> None:
    flags = np.array([True] * 14 + [False] * 14)
    alarm = breach_alarm(flags, nominal_coverage=0.8)
    assert alarm.fired and alarm.p_value < 0.01
    assert "FIRED" in alarm.summary()


def test_a_run_with_no_breaches_at_all_is_never_an_alarm() -> None:
    alarm = breach_alarm(np.zeros(30, dtype=bool), nominal_coverage=0.8)
    assert not alarm.fired and alarm.p_value == 1.0


def test_the_alarm_needs_observations() -> None:
    with pytest.raises(AlertError, match="No observations"):
        breach_alarm(np.array([], dtype=bool))


def test_the_monitor_names_the_dates_it_fired_on() -> None:
    dates = pd.date_range("2026-01-01", periods=60, freq="D")
    actual = np.full(60, 100.0)
    lower, upper = np.full(60, 95.0), np.full(60, 105.0)
    # The last 30 days blow straight through the interval.
    actual[30:] = 200.0
    frame = pd.DataFrame(
        {
            "target_date": dates,
            "actual": actual,
            "predicted": np.full(60, 100.0),
            "lower": lower,
            "upper": upper,
        }
    )
    history = rolling_breach_monitor(frame, window=20, nominal_coverage=0.8, alpha=0.01)
    assert not history["fired"].iloc[0]
    assert history["fired"].iloc[-1]
    assert history["realised_mape"].iloc[-1] > 40
    assert "window_end_date" in history.columns


def test_the_monitor_rejects_a_window_too_small_to_mean_anything() -> None:
    frame = pd.DataFrame(
        {
            "target_date": pd.date_range("2026-01-01", periods=10),
            "actual": 1.0,
            "predicted": 1.0,
            "lower": 0.5,
            "upper": 1.5,
        }
    )
    with pytest.raises(AlertError, match="window below 5"):
        rolling_breach_monitor(frame, window=3)


def test_the_monitor_names_missing_columns() -> None:
    with pytest.raises(AlertError, match="missing"):
        rolling_breach_monitor(pd.DataFrame({"actual": [1.0]}))
