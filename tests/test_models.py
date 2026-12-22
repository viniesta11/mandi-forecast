from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mandi_forecast.features import build_design, feature_columns, origin_features
from mandi_forecast.models import GBDTForecaster, ModelError


@pytest.fixture(scope="module")
def design(grid):
    feats = origin_features(grid)
    X, y = build_design(grid, 3, origin_feats=feats)
    return X[feature_columns(X)], y


def test_residual_and_log_target_must_agree() -> None:
    with pytest.raises(ModelError, match="log scale"):
        GBDTForecaster(residual=True, log_target=False)


def test_quantiles_must_be_ordered_and_inside_the_unit_interval() -> None:
    for bad in [(0.9, 0.1), (0.0, 0.9), (0.1, 1.0)]:
        with pytest.raises(ModelError, match="quantiles"):
            GBDTForecaster(quantiles=bad)


def test_calibration_fraction_is_bounded() -> None:
    with pytest.raises(ModelError, match="calibration_fraction"):
        GBDTForecaster(calibration_fraction=0.9)


def test_predicting_before_fitting_is_an_error(design) -> None:
    X, _ = design
    with pytest.raises(ModelError, match="not fitted"):
        GBDTForecaster().predict(X)


def test_a_missing_feature_column_is_named_not_silently_ignored(design) -> None:
    X, y = design
    model = GBDTForecaster(quantiles=None).fit(X.iloc[:800], y.iloc[:800])
    with pytest.raises(ModelError, match="missing columns"):
        model.predict(X.drop(columns=["lag_0"]))


def test_the_residual_model_predicts_a_multiple_of_the_anchor(design) -> None:
    """The point of the residual framing: the forecast is the naive forecast
    times exp(whatever the model learned), so it can never be wildly away from
    the last observed price."""
    X, y = design
    model = GBDTForecaster(quantiles=None, residual=True).fit(X.iloc[:1500], y.iloc[:1500])
    sample = X.iloc[1500:1600]
    ratio = model.predict(sample) / sample["lag_0"].fillna(sample["last_obs"]).to_numpy()
    assert np.all(ratio > 0.5) and np.all(ratio < 2.0)


def test_a_residual_model_refuses_rows_with_no_anchor(design) -> None:
    X, y = design
    model = GBDTForecaster(quantiles=None, residual=True).fit(X.iloc[:800], y.iloc[:800])
    broken = X.iloc[800:900].copy()
    broken["lag_0"] = np.nan
    broken["last_obs"] = np.nan
    with pytest.raises(ModelError, match="no usable anchor"):
        model.predict(broken)


def test_log_target_refuses_a_non_positive_price(design) -> None:
    X, y = design
    poisoned = y.copy()
    poisoned.iloc[0] = 0.0
    with pytest.raises(ModelError, match="strictly positive"):
        GBDTForecaster(quantiles=None).fit(X, poisoned)


def test_interval_bounds_never_cross(design) -> None:
    X, y = design
    model = GBDTForecaster().fit(X.iloc[:1500], y.iloc[:1500])
    lo, hi = model.predict_interval(X.iloc[1500:1700])
    assert np.all(hi >= lo)


def test_conformal_calibration_widens_the_interval(design) -> None:
    """The whole reason conformalization is on by default."""
    X, y = design
    plain = GBDTForecaster(conformal=False).fit(X.iloc[:1500], y.iloc[:1500])
    calibrated = GBDTForecaster(conformal=True).fit(X.iloc[:1500], y.iloc[:1500])
    assert plain.conformal_offset_ == 0.0
    assert calibrated.conformal_offset_ > 0.0
    assert calibrated.calibration_rows_ > 0

    sample = X.iloc[1500:1600]
    lo_p, hi_p = plain.predict_interval(sample)
    lo_c, hi_c = calibrated.predict_interval(sample)
    assert np.mean(hi_c - lo_c) > np.mean(hi_p - lo_p)


def test_conformal_split_is_by_date_not_at_random(design) -> None:
    """Every calibration row must be dated at or after every fitting row."""
    X, _ = design
    model = GBDTForecaster()
    fit_mask, cal_mask = model._time_split(X)
    dates = pd.DatetimeIndex(X.index.get_level_values("date"))
    assert dates[fit_mask].max() < dates[cal_mask].min()


def test_conformal_needs_a_date_index(design) -> None:
    X, y = design
    with pytest.raises(ModelError, match="'date' level"):
        GBDTForecaster().fit(X.reset_index(drop=True), y.reset_index(drop=True))


def test_asking_for_an_interval_without_quantiles_is_an_error(design) -> None:
    X, y = design
    model = GBDTForecaster(quantiles=None).fit(X.iloc[:800], y.iloc[:800])
    with pytest.raises(ModelError, match="without quantiles"):
        model.predict_interval(X.iloc[800:810])


def test_nominal_coverage_comes_from_the_quantiles() -> None:
    assert GBDTForecaster(quantiles=(0.1, 0.9)).nominal_coverage == pytest.approx(0.8)
    assert GBDTForecaster(quantiles=(0.05, 0.95)).nominal_coverage == pytest.approx(0.9)


def test_permutation_importance_puts_the_anchor_lag_first(design) -> None:
    X, y = design
    model = GBDTForecaster(quantiles=None, residual=False).fit(X.iloc[:1500], y.iloc[:1500])
    importance = model.feature_importance(X.iloc[1500:1800], y.iloc[1500:1800], n_repeats=2)
    assert importance.index[0] == "lag_0"
