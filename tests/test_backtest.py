from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mandi_forecast.backtest import (
    BacktestError,
    BacktestSpec,
    assert_no_future_targets,
    rolling_origins,
    run_backtest,
    trading_days,
)
from mandi_forecast.panel import build_panel, to_grid


def test_a_spec_with_a_zero_horizon_is_rejected() -> None:
    with pytest.raises(BacktestError, match="horizons"):
        BacktestSpec(horizons=(0, 1))


def test_origins_leave_room_for_the_longest_horizon(grid) -> None:
    spec = BacktestSpec(horizons=(1, 7), n_origins=5, step_days=14, min_train_days=200)
    origins = rolling_origins(grid, spec)
    last_date = grid.index.get_level_values("date").max()
    assert max(origins) + pd.Timedelta(days=7) <= last_date
    assert origins == sorted(origins)
    assert len(origins) == 5


def test_origins_are_at_least_the_step_apart(grid) -> None:
    spec = BacktestSpec(horizons=(1,), n_origins=4, step_days=21, min_train_days=200)
    origins = rolling_origins(grid, spec)
    gaps = [(b - a).days for a, b in zip(origins, origins[1:])]
    assert min(gaps) >= 21


def test_no_origin_lands_on_a_day_the_markets_were_shut(grid) -> None:
    """The bug this guards: the grid's last date can be a Sunday on which one
    market in twelve reported, and every origin derived from it inherits a day
    with nothing to forecast from."""
    spec = BacktestSpec(horizons=(1, 7), n_origins=12, step_days=14, min_train_days=200)
    origins = rolling_origins(grid, spec)
    open_days = set(trading_days(grid))
    assert all(o in open_days for o in origins)
    assert not any(o.dayofweek == 6 for o in origins)


def test_origins_are_not_locked_to_one_weekday(grid) -> None:
    """A step that is a multiple of the trading week silently measures a single
    day of the week. h=7 MASE came out at 0.141 against 0.757 at h=5 before this
    was fixed, which is impossible for a longer horizon."""
    spec = BacktestSpec(horizons=(1, 7), n_origins=12, step_days=14, min_train_days=200)
    origins = rolling_origins(grid, spec)
    assert len({o.dayofweek for o in origins}) >= 3


def test_asking_for_more_origins_than_fit_yields_fewer_not_a_cluster(grid) -> None:
    spec = BacktestSpec(horizons=(1,), n_origins=500, step_days=30, min_train_days=200)
    origins = rolling_origins(grid, spec)
    gaps = [(b - a).days for a, b in zip(origins, origins[1:])]
    assert len(origins) < 500
    assert min(gaps) >= 30


def test_a_stricter_coverage_requirement_admits_fewer_origins(grid) -> None:
    lenient = trading_days(grid, 0.3)
    strict = trading_days(grid, 1.0)
    assert len(strict) < len(lenient) < grid.index.get_level_values("date").nunique()


def test_an_out_of_range_coverage_fraction_is_rejected() -> None:
    with pytest.raises(BacktestError, match="min_series_fraction"):
        BacktestSpec(min_series_fraction=0.0)


def test_a_cell_with_too_few_test_rows_is_skipped_and_noted(grid) -> None:
    """A horizon scored on two rows produces a number that looks like a
    measurement and is not one."""
    spec = BacktestSpec(
        horizons=(1,), n_origins=3, step_days=21, min_train_days=200, min_test_rows=99
    )
    with pytest.raises(BacktestError, match="No origin produced any prediction"):
        run_backtest(grid, spec, models=None)


def test_too_little_history_is_refused_with_the_numbers(grid) -> None:
    short = grid.loc[grid.index.get_level_values("date") <= grid.index.get_level_values("date").min() + pd.Timedelta(days=60)]
    with pytest.raises(BacktestError, match="Not enough history"):
        rolling_origins(short, BacktestSpec(horizons=(7,), min_train_days=365))


def test_the_purge_check_fires_on_a_training_target_past_the_origin() -> None:
    """The guard that makes the backtest a backtest."""
    origin = pd.Timestamp("2025-06-30")
    # A training row at 2025-06-28 with h=7 has its target on 2025-07-05.
    leaky = pd.DatetimeIndex(["2025-06-01", "2025-06-28"])
    with pytest.raises(BacktestError, match="Leakage"):
        assert_no_future_targets(leaky, 7, origin)


def test_the_purge_check_passes_when_targets_land_on_the_origin() -> None:
    origin = pd.Timestamp("2025-06-30")
    clean = pd.DatetimeIndex(["2025-06-01", "2025-06-23"])  # 06-23 + 7 == 06-30
    assert_no_future_targets(clean, 7, origin)  # must not raise


def test_an_empty_training_index_is_not_a_leak() -> None:
    assert_no_future_targets(pd.DatetimeIndex([]), 7, pd.Timestamp("2025-06-30"))


def test_the_backtest_never_trains_on_a_target_after_the_origin(grid) -> None:
    """End-to-end version of the same property, asserted on the real walk.

    A recording model captures the dates it was trained on, so the assertion is
    about what actually happened rather than about what the code intends.
    """
    seen: list[tuple[pd.Timestamp, int, pd.Timestamp]] = []

    class Recorder:
        def __init__(self) -> None:
            self.last: float = 0.0

        def fit(self, X, y):
            dates = pd.DatetimeIndex(X.index.get_level_values("date"))
            self.horizon = int(X["horizon"].iloc[0])
            self.max_train_origin = dates.max()
            self.last = float(np.median(y))
            return self

        def predict(self, X):
            seen.append((X.index.get_level_values("date").max(), self.horizon, self.max_train_origin))
            return np.full(len(X), self.last)

    spec = BacktestSpec(horizons=(1, 7), n_origins=3, step_days=21, min_train_days=200)
    run_backtest(grid, spec, models={"recorder": Recorder}, include_baselines=False)

    assert seen
    for origin, horizon, max_train_origin in seen:
        assert max_train_origin + pd.Timedelta(days=horizon) <= origin


def test_baselines_and_models_are_scored_on_identical_rows(grid) -> None:
    spec = BacktestSpec(horizons=(1, 3), n_origins=3, step_days=21, min_train_days=200)

    class Flat:
        def fit(self, X, y):
            self.value = float(np.median(y))
            return self

        def predict(self, X):
            return np.full(len(X), self.value)

    result = run_backtest(grid, spec, models={"flat": Flat})
    counts = result.predictions.groupby("model").size()
    assert counts.nunique() == 1, counts.to_dict()


def test_scoring_reports_mase_against_a_pre_origin_scale(grid) -> None:
    spec = BacktestSpec(horizons=(1,), n_origins=3, step_days=21, min_train_days=200)
    result = run_backtest(grid, spec, models=None)
    scored = result.scored()
    assert set(scored["model"]) == {"naive", "seasonal_naive", "rolling_mean_7", "drift_28"}
    assert scored["mase"].notna().all()
    # The MASE denominator must come from before the first origin.
    assert result.scales.notna().all()


def test_scoring_can_be_grouped_by_horizon(grid) -> None:
    spec = BacktestSpec(horizons=(1, 3), n_origins=3, step_days=21, min_train_days=200)
    result = run_backtest(grid, spec, models=None)
    scored = result.scored(by=["horizon"])
    assert set(scored["horizon"]) == {1, 3}
