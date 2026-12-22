"""Turn stored records into a per-series daily grid.

The one decision that matters here: **closed-market days are left missing, not
filled.**

A mandi shuts on Sundays and on scattered holidays. The tempting fix is to
forward-fill the last price so every series has a value every day. Don't. A
forward-filled Sunday teaches the model that prices are flat on Sundays, and
then the Monday lag -- the one that actually matters, because Monday carries the
weekend's backlog of arrivals -- is computed against an invented number.

Instead the grid is reindexed to a complete calendar with NA on closed days, and
two features carry the information explicitly: ``last_obs`` (the most recent real
price) and ``days_since_last_obs``. The gradient-boosting model handles NA
natively, so nothing has to be invented at all.
"""

from __future__ import annotations

import pandas as pd

from .store import ROW_KEY, add_series_id

TARGET = "modal_price"

#: Per-series attributes that do not vary by date.
ATTRIBUTE_COLUMNS = tuple(ROW_KEY[1:])


class PanelError(RuntimeError):
    """The stored records cannot be shaped into a usable panel."""


def build_panel(records: pd.DataFrame) -> pd.DataFrame:
    """Tidy long panel: one row per (series_id, date) that was actually quoted."""
    if records.empty:
        raise PanelError("No records to build a panel from. Run ingest or synth first.")

    frame = records if "series_id" in records.columns else add_series_id(records)
    frame = frame.rename(columns={"arrival_date": "date"})

    if frame["date"].isna().any():
        raise PanelError("Panel input contains rows with no date.")

    frame = frame.loc[frame[TARGET].notna()].copy()
    if frame.empty:
        raise PanelError(f"Every row has a missing {TARGET}; nothing to forecast.")

    # A market can quote the same series twice in a day (re-reported correction).
    # Keep the last, which is the correction.
    frame = frame.sort_values(["series_id", "date"]).drop_duplicates(
        subset=["series_id", "date"], keep="last"
    )

    keep = ["series_id", "date", TARGET, "min_price", "max_price", *ATTRIBUTE_COLUMNS]
    if "arrivals" in frame.columns:
        keep.append("arrivals")
    keep = [c for c in keep if c in frame.columns]
    return frame[keep].reset_index(drop=True)


def series_attributes(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per series carrying its static attributes."""
    cols = [c for c in ATTRIBUTE_COLUMNS if c in panel.columns]
    return (
        panel.sort_values("date")
        .groupby("series_id", as_index=False)[cols]
        .last()
        .set_index("series_id")
    )


def to_grid(panel: pd.DataFrame, *, end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Complete (series_id x calendar day) grid, NA where the market was closed.

    ``end`` extends the grid past the last observation, which is what lets the
    feature builder produce a row for a future origin at prediction time.
    """
    if panel.empty:
        raise PanelError("Cannot build a grid from an empty panel.")

    start = panel["date"].min()
    stop = end if end is not None else panel["date"].max()
    if stop < start:
        raise PanelError("Grid end is before the first observation.")

    calendar = pd.date_range(start, stop, freq="D", name="date")
    series = pd.Index(sorted(panel["series_id"].unique()), name="series_id")
    index = pd.MultiIndex.from_product([series, calendar])

    value_cols = [c for c in (TARGET, "min_price", "max_price", "arrivals") if c in panel.columns]
    grid = (
        panel.set_index(["series_id", "date"])[value_cols]
        .reindex(index)
        .sort_index()
    )
    grid["observed"] = grid[TARGET].notna()
    return grid


def coverage_report(panel: pd.DataFrame) -> pd.DataFrame:
    """Per-series observation counts and gaps -- read this before trusting a model."""
    grouped = panel.groupby("series_id")["date"]
    report = pd.DataFrame(
        {
            "observations": grouped.size(),
            "first": grouped.min(),
            "last": grouped.max(),
        }
    )
    report["calendar_days"] = (report["last"] - report["first"]).dt.days + 1
    report["coverage"] = (report["observations"] / report["calendar_days"]).round(3)

    gaps = (
        panel.sort_values(["series_id", "date"])
        .assign(gap=lambda d: d.groupby("series_id")["date"].diff().dt.days)
        .groupby("series_id")["gap"]
        .max()
    )
    report["longest_gap_days"] = gaps
    return report.sort_values("observations", ascending=False)
