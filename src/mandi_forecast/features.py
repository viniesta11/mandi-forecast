"""Feature construction. Past-only by construction, and tested to be.

Two kinds of feature, and the distinction is the whole design:

**Origin features** -- lags, rolling statistics, returns. Computed from prices
observed *at or before the origin*, where the origin is the last day whose
prices are known. ``lag_0`` is the origin day's own price, which a trader does
have at the close of that day.

**Target-date calendar features** -- day of week of the day being predicted,
signed distance to the nearest festival, monsoon offset. These describe a
*future* date and are still legitimate, because a calendar is known years ahead.
Leaving them out would be the mistake: "the day I am predicting is three days
before Diwali" is the single most useful thing the model knows.

Nothing here reads a price later than the origin. That is not a comment, it is
``tests/test_no_leakage.py``: features built from the full history are asserted
identical, column for column, to features built from history truncated at the
origin. If a future value ever leaks in, the two disagree and the test fails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .calendar_in import days_to_nearest_festival, monsoon_day_offset, monsoon_phase
from .panel import TARGET

LAGS: tuple[int, ...] = (0, 1, 2, 3, 7, 14, 21, 28)
WINDOWS: tuple[int, ...] = (7, 14, 28)

#: Monsoon phase is categorical; these are the codes the model sees.
PHASE_CODES = {"pre": 0, "onset": 1, "active": 2, "withdrawal": 3, "post": 4}


def _days_since_last_observation(observed: np.ndarray) -> np.ndarray:
    """0 on a day with a quote, otherwise days back to the most recent one."""
    n = len(observed)
    positions = np.where(observed, np.arange(n, dtype=float), np.nan)
    last = pd.Series(positions).ffill().to_numpy()
    return np.arange(n, dtype=float) - last


def origin_features(grid: pd.DataFrame) -> pd.DataFrame:
    """Per-series features that use only prices up to and including the origin."""
    if grid.empty:
        raise ValueError("Cannot build features from an empty grid.")

    frames: list[pd.DataFrame] = []
    for series, chunk in grid.groupby(level="series_id", sort=True):
        chunk = chunk.droplevel("series_id").sort_index()
        price = chunk[TARGET]
        observed = price.notna().to_numpy()

        out = pd.DataFrame(index=chunk.index)
        for lag in LAGS:
            out[f"lag_{lag}"] = price.shift(lag)

        # The carried-forward last real price. Used for returns and as the
        # fallback level, but never substituted for a missing lag -- the model
        # is told the value is missing and told how stale the last one is.
        last_obs = price.ffill()
        out["last_obs"] = last_obs
        out["days_since_last_obs"] = _days_since_last_observation(observed)

        for window in WINDOWS:
            roll = price.rolling(window, min_periods=2)
            out[f"roll{window}_mean"] = roll.mean()
            out[f"roll{window}_std"] = roll.std()
            out[f"roll{window}_min"] = roll.min()
            out[f"roll{window}_max"] = roll.max()
            out[f"roll{window}_obs"] = price.notna().rolling(window, min_periods=1).sum()

        with np.errstate(divide="ignore", invalid="ignore"):
            log_last = np.log(last_obs.where(last_obs > 0))
        out["ret_1"] = log_last - log_last.shift(1)
        out["ret_7"] = log_last - log_last.shift(7)
        out["ret_28"] = log_last - log_last.shift(28)

        # Position of the current price inside its own recent range: a
        # scale-free "is this high or low for this series right now" signal,
        # which is what makes one model over all commodities possible.
        span = out["roll28_max"] - out["roll28_min"]
        out["pos_in_range28"] = ((last_obs - out["roll28_min"]) / span.where(span > 0)).clip(0, 1)
        out["rel_to_mean28"] = last_obs / out["roll28_mean"].where(out["roll28_mean"] > 0)

        if {"min_price", "max_price"}.issubset(chunk.columns):
            spread = (chunk["max_price"] - chunk["min_price"]) / chunk[TARGET].where(
                chunk[TARGET] > 0
            )
            out["spread_rel"] = spread.ffill()
            out["spread_rel_mean7"] = spread.rolling(7, min_periods=2).mean()

        out["series_id"] = series
        frames.append(out.reset_index())

    features = pd.concat(frames, ignore_index=True)
    return features.set_index(["series_id", "date"]).sort_index()


def calendar_features(dates: pd.DatetimeIndex, *, prefix: str = "tgt_") -> pd.DataFrame:
    """Calendar features for a set of dates. Known in advance, so never leakage."""
    idx = pd.DatetimeIndex(dates)
    dow = idx.dayofweek.to_numpy()
    doy = idx.dayofyear.to_numpy()
    out = pd.DataFrame(index=idx)
    out[f"{prefix}dow"] = dow
    out[f"{prefix}dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out[f"{prefix}dow_cos"] = np.cos(2 * np.pi * dow / 7)
    out[f"{prefix}doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out[f"{prefix}doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out[f"{prefix}month"] = idx.month.to_numpy()
    out[f"{prefix}days_to_festival"] = days_to_nearest_festival(idx).to_numpy()
    out[f"{prefix}festival_window"] = (
        (out[f"{prefix}days_to_festival"] >= -7) & (out[f"{prefix}days_to_festival"] <= 2)
    ).astype(int)
    out[f"{prefix}monsoon_offset"] = monsoon_day_offset(idx).to_numpy()
    out[f"{prefix}monsoon_phase"] = (
        monsoon_phase(idx).map(PHASE_CODES).astype("int8").to_numpy()
    )
    return out


def build_design(
    grid: pd.DataFrame,
    horizon: int,
    *,
    origin_feats: pd.DataFrame | None = None,
    require_target: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Design matrix and target for one horizon.

    Row ``(series, o)`` holds features known at origin ``o`` plus calendar
    features of day ``o + horizon``; the target is the price on ``o + horizon``.

    With ``require_target=False`` the rows whose target is not yet known are
    kept, which is what prediction needs.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1")

    feats = origin_features(grid) if origin_feats is None else origin_feats
    origins = feats.index.get_level_values("date")
    target_dates = origins + pd.Timedelta(days=horizon)

    calendar = calendar_features(pd.DatetimeIndex(target_dates.unique()))
    design = feats.join(calendar.reindex(target_dates).set_axis(feats.index), how="left")
    design["horizon"] = horizon

    target = (
        grid[TARGET]
        .reindex(pd.MultiIndex.from_arrays([feats.index.get_level_values("series_id"), target_dates]))
        .to_numpy()
    )
    y = pd.Series(target, index=feats.index, name=f"y_h{horizon}")

    if require_target:
        keep = y.notna() & design["lag_0"].notna()
        design, y = design.loc[keep], y.loc[keep]
    return design, y


def feature_columns(design: pd.DataFrame) -> list[str]:
    """Numeric model inputs, in a stable order."""
    return sorted(c for c in design.columns if design[c].dtype.kind in "ifb")
