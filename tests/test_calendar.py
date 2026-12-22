from __future__ import annotations

import pandas as pd
import pytest

from mandi_forecast.calendar_in import (
    CalendarError,
    days_to_nearest_festival,
    festival_table,
    monsoon_day_offset,
    monsoon_phase,
)


def test_the_same_festival_offset_in_years_eleven_days_apart() -> None:
    """The whole reason the module stores dates rather than months.

    Diwali 2024 fell on 31 Oct and Diwali 2025 on 20 Oct. Three days before each
    must be the same feature value, even though the calendar dates differ by 11.
    """
    dates = pd.to_datetime(["2024-10-28", "2025-10-17"])
    offsets = days_to_nearest_festival(dates)
    assert offsets.tolist() == [-3.0, -3.0]


def test_offset_is_zero_on_the_festival_itself() -> None:
    assert days_to_nearest_festival(pd.to_datetime(["2024-10-31"])).iloc[0] == 0.0


def test_offset_sign_distinguishes_before_from_after() -> None:
    before, after = days_to_nearest_festival(pd.to_datetime(["2025-10-18", "2025-10-22"]))
    assert before < 0 < after


def test_an_uncovered_year_raises_rather_than_returning_a_huge_number() -> None:
    with pytest.raises(CalendarError, match="2035"):
        days_to_nearest_festival(pd.to_datetime(["2035-06-01"]))


def test_festival_table_is_sorted_and_dated() -> None:
    table = festival_table()
    assert table["date"].is_monotonic_increasing
    assert set(table["provenance"]) <= {"fixed", "approx"}


def test_monsoon_offset_is_negative_before_onset_and_positive_after() -> None:
    offsets = monsoon_day_offset(pd.to_datetime(["2025-05-01", "2025-07-01"]))
    assert offsets.iloc[0] < 0 < offsets.iloc[1]


def test_monsoon_phase_walks_through_every_phase_in_a_year() -> None:
    year = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    assert set(monsoon_phase(year)) == {"pre", "onset", "active", "withdrawal", "post"}
