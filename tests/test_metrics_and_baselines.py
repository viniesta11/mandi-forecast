from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mandi_forecast.baselines import BASELINES, naive, seasonal_naive
from mandi_forecast.metrics import (
    interval_coverage,
    interval_width,
    mae,
    mape,
    mase,
    naive_scale,
    pinball_loss,
    summarise,
    wape,
)


def test_mase_of_one_means_exactly_as_good_as_the_naive_scale() -> None:
    actual = np.array([100.0, 110.0, 120.0])
    predicted = actual + 10.0
    assert mase(actual, predicted, scale=10.0) == pytest.approx(1.0)
    assert mase(actual, predicted, scale=20.0) == pytest.approx(0.5)


def test_mase_is_nan_rather_than_infinite_when_the_scale_is_degenerate() -> None:
    assert np.isnan(mase([1.0], [2.0], scale=0.0))
    assert np.isnan(mase([1.0], [2.0], scale=float("nan")))


def test_naive_scale_uses_the_seasonal_period() -> None:
    values = pd.Series([1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15, 16, 17], dtype=float)
    # Every value differs from the one 7 places back by exactly 10.
    assert naive_scale(values, period=7) == pytest.approx(10.0)


def test_naive_scale_is_nan_on_a_series_shorter_than_the_period() -> None:
    assert np.isnan(naive_scale(pd.Series([1.0, 2.0, 3.0]), period=7))


def test_metrics_ignore_rows_where_either_side_is_missing() -> None:
    actual = [100.0, np.nan, 300.0]
    predicted = [110.0, 200.0, 280.0]
    assert mae(actual, predicted) == pytest.approx(15.0)
    assert summarise(actual, predicted)["n"] == 2.0


def test_mape_skips_zeros_instead_of_dividing_by_them() -> None:
    assert mape([0.0, 100.0], [10.0, 110.0]) == pytest.approx(10.0)


def test_wape_weights_by_the_size_of_the_actual() -> None:
    # One big series and one small one: WAPE follows the rupees, MAPE does not.
    actual = [10.0, 1000.0]
    predicted = [20.0, 1000.0]
    assert mape(actual, predicted) == pytest.approx(50.0)
    assert wape(actual, predicted) == pytest.approx(10 / 1010 * 100)


def test_shape_mismatch_is_an_error_not_a_broadcast() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        mae([1.0, 2.0], [1.0])


def test_pinball_loss_penalises_the_wrong_side_asymmetrically() -> None:
    # At q=0.9 an under-prediction should cost 9x an over-prediction.
    under = pinball_loss([100.0], [90.0], 0.9)
    over = pinball_loss([100.0], [110.0], 0.9)
    assert under == pytest.approx(9 * over)


def test_pinball_rejects_a_quantile_outside_the_open_unit_interval() -> None:
    with pytest.raises(ValueError, match="strictly between"):
        pinball_loss([1.0], [1.0], 1.0)


def test_interval_coverage_and_width_disagree_about_a_useless_interval() -> None:
    actual = [100.0, 200.0]
    assert interval_coverage(actual, [0.0, 0.0], [1e9, 1e9]) == 1.0
    # Coverage is perfect and the width says why that is worthless.
    assert interval_width([0.0, 0.0], [1e9, 1e9], actual) > 1e6


def test_seasonal_naive_at_horizon_seven_is_the_same_as_naive(grid) -> None:
    """A sanity check with teeth: at h=7 and period 7 the seasonal lookup lands
    exactly on the origin, so the two baselines must agree to the rupee. If they
    ever diverge, the date offset arithmetic is wrong."""
    index = grid.index[-400:]
    a = naive(grid, index, 7)
    b = seasonal_naive(grid, index, 7)
    pd.testing.assert_series_equal(a, b, check_names=False)


def test_seasonal_naive_at_horizon_one_looks_back_six_days(grid) -> None:
    index = grid.index[-400:]
    predicted = seasonal_naive(grid, index, 1)
    dates = index.get_level_values("date")
    expected_dates = dates - pd.Timedelta(days=6)
    expected = grid["modal_price"].groupby(level="series_id").ffill().reindex(
        pd.MultiIndex.from_arrays([index.get_level_values("series_id"), expected_dates])
    )
    np.testing.assert_allclose(
        predicted.to_numpy(), expected.to_numpy(), equal_nan=True
    )


def test_every_baseline_produces_a_prediction_for_every_requested_row(grid) -> None:
    index = grid.index[-200:]
    for name, fn in BASELINES.items():
        out = fn(grid, index, 3)
        assert len(out) == len(index), name
        assert out.notna().sum() > 0, name


def test_no_baseline_ever_reads_past_the_origin(grid) -> None:
    """Every baseline must give the same answer whether or not the future exists."""
    cutoff = grid.index.get_level_values("date").max() - pd.Timedelta(days=30)
    truncated = grid.loc[grid.index.get_level_values("date") <= cutoff]
    index = truncated.index[-200:]
    for name, fn in BASELINES.items():
        np.testing.assert_allclose(
            fn(grid, index, 3).to_numpy(),
            fn(truncated, index, 3).to_numpy(),
            equal_nan=True,
            err_msg=f"{name} changed when future data was added",
        )
