"""Baselines the model has to beat.

These are not decoration. A gradient-boosting model that cannot beat
``seasonal_naive`` is a liability: it costs retraining, monitoring and an
on-call rotation to reproduce a one-line rule. So every baseline here is
evaluated on exactly the same origins, the same horizons and the same metrics as
the model, and reported next to it in the same table.

All four take the price grid and a set of origins, and return the forecast for
``origin + horizon``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import SEASONAL_PERIOD
from .panel import TARGET


def _last_observed(grid: pd.DataFrame) -> pd.Series:
    """Most recent observed price at or before each (series, date)."""
    return grid[TARGET].groupby(level="series_id").ffill()


def naive(grid: pd.DataFrame, index: pd.MultiIndex, horizon: int) -> pd.Series:
    """Tomorrow looks like today. The hardest baseline to beat on a price series."""
    return _last_observed(grid).reindex(index).rename("naive")


def seasonal_naive(
    grid: pd.DataFrame, index: pd.MultiIndex, horizon: int, *, period: int = SEASONAL_PERIOD
) -> pd.Series:
    """The price on the most recent day sharing the target's day of week.

    For target ``o + h`` that is ``o + h - period*ceil(h/period)``, which is at or
    before the origin for every ``h``. Mandi prices have a real weekly shape --
    Monday carries the weekend's arrivals -- so this is the baseline that
    matters, and the one MASE is denominated in.
    """
    k = int(np.ceil(horizon / period))
    offset = pd.Timedelta(days=horizon - period * k)
    last = _last_observed(grid)
    shifted_index = pd.MultiIndex.from_arrays(
        [index.get_level_values("series_id"), index.get_level_values("date") + offset],
        names=index.names,
    )
    return pd.Series(
        last.reindex(shifted_index).to_numpy(), index=index, name="seasonal_naive"
    )


def rolling_mean(
    grid: pd.DataFrame, index: pd.MultiIndex, horizon: int, *, window: int = 7
) -> pd.Series:
    """Mean of the trailing window. Smoother than naive, slower to turn."""
    rolled = (
        grid[TARGET]
        .groupby(level="series_id")
        .transform(lambda s: s.rolling(window, min_periods=2).mean())
    )
    return rolled.reindex(index).rename(f"rolling_mean_{window}")


def drift(
    grid: pd.DataFrame, index: pd.MultiIndex, horizon: int, *, window: int = 28
) -> pd.Series:
    """Last value plus the trailing trend, extrapolated ``horizon`` days.

    Included because it is what a spreadsheet does, and because on a trending
    commodity it can beat naive -- worth knowing before claiming the model's
    gain comes from anything cleverer.
    """
    last = _last_observed(grid)
    past = last.groupby(level="series_id").shift(window)
    slope = (last - past) / window
    return (last + slope * horizon).reindex(index).rename(f"drift_{window}")


#: name -> callable(grid, index, horizon)
BASELINES = {
    "naive": naive,
    "seasonal_naive": seasonal_naive,
    "rolling_mean_7": rolling_mean,
    "drift_28": drift,
}
