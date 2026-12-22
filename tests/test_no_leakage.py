"""The test this project exists to be able to pass.

Every feature is meant to use only information available at the forecast origin.
Comments claiming that are worth nothing. This asserts it: build features from
the full history, build them again from history truncated at a cutoff, and
require the overlapping rows to be identical, column for column, value for
value.

If any feature ever reaches forward -- a centred rolling window, a groupby
transform over the whole series, a fillna that borrows from later rows -- the
truncated build sees different data and the frames disagree.
"""

from __future__ import annotations

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from mandi_forecast.features import build_design, origin_features
from mandi_forecast.panel import build_panel, to_grid

CUTOFF = pd.Timestamp("2025-03-15")


def test_origin_features_do_not_depend_on_the_future(panel: pd.DataFrame) -> None:
    full = origin_features(to_grid(panel))
    truncated = origin_features(to_grid(build_panel(panel.loc[panel["date"] <= CUTOFF])))

    dates = full.index.get_level_values("date")
    overlap = full.loc[dates <= CUTOFF].sort_index()
    truncated = truncated.sort_index()

    assert not overlap.empty
    assert_frame_equal(overlap, truncated.loc[overlap.index], check_exact=True)


@pytest.mark.parametrize("horizon", [1, 3, 7])
def test_design_matrix_does_not_depend_on_the_future(panel: pd.DataFrame, horizon: int) -> None:
    """Rows whose target is already known by the cutoff must also be identical."""
    X_full, y_full = build_design(to_grid(panel), horizon)
    truncated_panel = build_panel(panel.loc[panel["date"] <= CUTOFF])
    X_cut, y_cut = build_design(to_grid(truncated_panel), horizon)

    # Only rows whose target date is at or before the cutoff exist in both.
    usable = X_cut.index.get_level_values("date") <= CUTOFF - pd.Timedelta(days=horizon)
    index = X_cut.index[usable]
    assert len(index) > 100

    assert_frame_equal(
        X_full.loc[index].sort_index(), X_cut.loc[index].sort_index(), check_exact=True
    )
    assert_series_equal(
        y_full.loc[index].sort_index(), y_cut.loc[index].sort_index(), check_exact=True
    )


def _peek_ahead(grid: pd.DataFrame) -> pd.Series:
    """A price from a week after the origin. The classic leak."""
    return grid["modal_price"].groupby(level="series_id").shift(-7)


def _global_mean(grid: pd.DataFrame) -> pd.Series:
    """Normalising by a statistic computed over train *and* test.

    Subtler than shift(-1) and far more common in real pipelines, because it
    looks like ordinary preprocessing.
    """
    return grid["modal_price"].groupby(level="series_id").transform("mean")


@pytest.mark.parametrize("leak", [_peek_ahead, _global_mean], ids=["peek_ahead", "global_mean"])
def test_the_leakage_test_would_actually_catch_leakage(panel: pd.DataFrame, leak) -> None:
    """Guard against a vacuous test: a deliberate leak must break the assertions.

    Without this the tests above would still pass if ``origin_features`` returned
    an empty frame, or if the cutoff happened to fall outside the data.

    This caught a flaw in its own first version: the leak was ``shift(-1)`` and
    the cutoff was a Saturday, so the day it reached into was a closed Sunday and
    the "leaked" value was NA in both frames. The test passed by luck of the
    calendar. A leak has to reach past a market closure to be detectable, hence
    shift(-7).
    """
    grid_full = to_grid(panel)
    grid_cut = to_grid(build_panel(panel.loc[panel["date"] <= CUTOFF]))

    def leaky(grid: pd.DataFrame) -> pd.DataFrame:
        out = origin_features(grid).copy()
        out["leaked"] = leak(grid)
        return out

    full, cut = leaky(grid_full), leaky(grid_cut)
    overlap = full.loc[full.index.get_level_values("date") <= CUTOFF].sort_index()
    aligned = cut.sort_index().loc[overlap.index]

    # Precondition: the leak must genuinely differ somewhere, or the assertion
    # below would be checking nothing.
    differs = (
        overlap["leaked"].fillna(-1).to_numpy() != aligned["leaked"].fillna(-1).to_numpy()
    ).sum()
    assert differs > 0, "the planted leak changed nothing; this test proves nothing"

    with pytest.raises(AssertionError):
        assert_frame_equal(overlap, aligned, check_exact=True)
