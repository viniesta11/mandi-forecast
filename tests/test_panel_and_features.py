from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mandi_forecast.features import (
    build_design,
    calendar_features,
    feature_columns,
    origin_features,
)
from mandi_forecast.panel import PanelError, build_panel, coverage_report, to_grid
from mandi_forecast.store import add_series_id, coerce_types


def test_closed_days_stay_missing_and_are_never_forward_filled(small_records) -> None:
    """3 March is absent from the records; the grid must say so, not invent 2100."""
    panel = build_panel(add_series_id(coerce_types(small_records)))
    grid = to_grid(panel)
    closed = grid.xs(pd.Timestamp("2025-03-03"), level="date")
    assert closed["modal_price"].isna().all()
    assert not closed["observed"].any()


def test_the_grid_spans_every_calendar_day_between_first_and_last(small_records) -> None:
    panel = build_panel(add_series_id(coerce_types(small_records)))
    grid = to_grid(panel)
    dates = grid.index.get_level_values("date").unique()
    assert len(dates) == 4  # 1,2,3,4 March - including the closed day


def test_days_since_last_obs_counts_the_gap(small_records) -> None:
    panel = build_panel(add_series_id(coerce_types(small_records)))
    feats = origin_features(to_grid(panel))
    gaps = feats["days_since_last_obs"].droplevel("series_id")
    assert gaps[pd.Timestamp("2025-03-02")] == 0  # quoted that day
    assert gaps[pd.Timestamp("2025-03-03")] == 1  # one day since the last quote
    assert gaps[pd.Timestamp("2025-03-04")] == 0  # quoted again


def test_lag_zero_is_the_origin_days_own_price(small_records) -> None:
    panel = build_panel(add_series_id(coerce_types(small_records)))
    feats = origin_features(to_grid(panel)).droplevel("series_id")
    assert feats.loc[pd.Timestamp("2025-03-02"), "lag_0"] == 2100
    assert feats.loc[pd.Timestamp("2025-03-02"), "lag_1"] == 2000


def test_last_obs_carries_forward_but_lag_does_not(small_records) -> None:
    panel = build_panel(add_series_id(coerce_types(small_records)))
    feats = origin_features(to_grid(panel)).droplevel("series_id")
    row = feats.loc[pd.Timestamp("2025-03-03")]
    assert np.isnan(row["lag_0"])    # the market was shut: there is no price
    assert row["last_obs"] == 2100   # but we know the most recent one


def test_build_design_target_is_the_price_h_days_after_the_origin(grid) -> None:
    X, y = build_design(grid, 3)
    series, origin = X.index[0]
    expected = grid.loc[(series, origin + pd.Timedelta(days=3)), "modal_price"]
    assert y.iloc[0] == pytest.approx(expected)


def test_build_design_drops_rows_with_no_known_target_by_default(grid) -> None:
    X, y = build_design(grid, 7)
    assert y.notna().all()
    assert X["lag_0"].notna().all()


def test_build_design_keeps_unknown_targets_when_predicting(grid) -> None:
    X_train, _ = build_design(grid, 7)
    X_pred, y_pred = build_design(grid, 7, require_target=False)
    assert len(X_pred) > len(X_train)
    assert y_pred.isna().any()


def test_horizon_zero_is_rejected(grid) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        build_design(grid, 0)


def test_calendar_features_describe_the_target_date_not_the_origin(grid) -> None:
    X, _ = build_design(grid, 7)
    origin = X.index.get_level_values("date")[0]
    row = X.iloc[0]
    expected = calendar_features(pd.DatetimeIndex([origin + pd.Timedelta(days=7)]))
    assert row["tgt_dow"] == expected["tgt_dow"].iloc[0]


def test_feature_columns_are_numeric_and_stable(grid) -> None:
    X, _ = build_design(grid, 1)
    cols = feature_columns(X)
    assert cols == sorted(cols)
    assert all(X[c].dtype.kind in "ifb" for c in cols)
    assert "lag_0" in cols and "tgt_days_to_festival" in cols


def test_an_empty_panel_is_refused() -> None:
    with pytest.raises(PanelError, match="No records"):
        build_panel(pd.DataFrame())


def test_a_panel_of_only_missing_prices_is_refused(small_records) -> None:
    records = add_series_id(coerce_types(small_records))
    records["modal_price"] = np.nan
    with pytest.raises(PanelError, match="missing modal_price"):
        build_panel(records)


def test_coverage_report_shows_the_sunday_gaps(panel) -> None:
    report = coverage_report(panel)
    assert len(report) == 12
    assert (report["coverage"] < 1.0).all()      # markets close
    assert (report["longest_gap_days"] >= 2).all()
