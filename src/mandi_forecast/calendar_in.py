"""Indian agricultural calendar: festivals and monsoon phase.

Why this module exists at all
-----------------------------
Mandi prices move around festivals and around the monsoon, and neither is a
function of the calendar month.

The festival problem is the interesting one. Most of the festivals that matter
for food demand are lunisolar: Diwali fell on 4 Nov in 2021 and on 20 Oct in
2025. A ``month`` or ``week_of_year`` feature therefore learns nothing stable --
"late October" means pre-Diwali in one year and post-Diwali in the next, and the
model averages two opposite demand regimes into one coefficient.

So festivals are stored as **explicit dates per year**, and the feature handed to
the model is a **signed distance in days** to the nearest one. "Three days before
a major festival" is then the same feature value in every year, which is what the
demand effect actually keys on.

That design also makes the table's own accuracy cheap. A signed-distance feature
degrades gracefully: a date that is wrong by one day shifts the feature by one,
whereas a one-hot "is_diwali" flag that is wrong by one day is simply false on
the day it matters. Dates below are good to about +/-1 day for the lunisolar
entries, which is inside that tolerance -- see ``provenance``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

#: Festivals that move food demand in Maharashtra, with the date each fell on.
#:
#: provenance:
#:   "fixed"  -- solar, same Gregorian date every year, reliable
#:   "approx" -- lunisolar, reconstructed to about +/-1 day
#:
#: Replace with an authoritative panchang feed before anyone trades on this.
FESTIVALS: tuple[tuple[str, str, str], ...] = (
    # Makar Sankranti -- solar, harvest festival
    ("2021-01-14", "makar_sankranti", "fixed"),
    ("2022-01-14", "makar_sankranti", "fixed"),
    ("2023-01-14", "makar_sankranti", "fixed"),
    ("2024-01-15", "makar_sankranti", "fixed"),
    ("2025-01-14", "makar_sankranti", "fixed"),
    ("2026-01-14", "makar_sankranti", "fixed"),
    ("2027-01-15", "makar_sankranti", "fixed"),
    # Holi
    ("2021-03-29", "holi", "approx"),
    ("2022-03-18", "holi", "approx"),
    ("2023-03-08", "holi", "approx"),
    ("2024-03-25", "holi", "approx"),
    ("2025-03-14", "holi", "approx"),
    ("2026-03-04", "holi", "approx"),
    ("2027-03-22", "holi", "approx"),
    # Gudi Padwa -- Maharashtrian new year
    ("2021-04-13", "gudi_padwa", "approx"),
    ("2022-04-02", "gudi_padwa", "approx"),
    ("2023-03-22", "gudi_padwa", "approx"),
    ("2024-04-09", "gudi_padwa", "approx"),
    ("2025-03-30", "gudi_padwa", "approx"),
    ("2026-03-19", "gudi_padwa", "approx"),
    ("2027-04-07", "gudi_padwa", "approx"),
    # Eid al-Fitr
    ("2021-05-13", "eid_al_fitr", "approx"),
    ("2022-05-03", "eid_al_fitr", "approx"),
    ("2023-04-22", "eid_al_fitr", "approx"),
    ("2024-04-11", "eid_al_fitr", "approx"),
    ("2025-03-31", "eid_al_fitr", "approx"),
    ("2026-03-20", "eid_al_fitr", "approx"),
    ("2027-03-09", "eid_al_fitr", "approx"),
    # Ganesh Chaturthi -- the big one in Maharashtra
    ("2021-09-10", "ganesh_chaturthi", "approx"),
    ("2022-08-31", "ganesh_chaturthi", "approx"),
    ("2023-09-19", "ganesh_chaturthi", "approx"),
    ("2024-09-07", "ganesh_chaturthi", "approx"),
    ("2025-08-27", "ganesh_chaturthi", "approx"),
    ("2026-09-14", "ganesh_chaturthi", "approx"),
    ("2027-09-04", "ganesh_chaturthi", "approx"),
    # Dussehra
    ("2021-10-15", "dussehra", "approx"),
    ("2022-10-05", "dussehra", "approx"),
    ("2023-10-24", "dussehra", "approx"),
    ("2024-10-12", "dussehra", "approx"),
    ("2025-10-02", "dussehra", "approx"),
    ("2026-10-20", "dussehra", "approx"),
    ("2027-10-09", "dussehra", "approx"),
    # Diwali
    ("2021-11-04", "diwali", "approx"),
    ("2022-10-24", "diwali", "approx"),
    ("2023-11-12", "diwali", "approx"),
    ("2024-10-31", "diwali", "approx"),
    ("2025-10-20", "diwali", "approx"),
    ("2026-11-08", "diwali", "approx"),
    ("2027-10-29", "diwali", "approx"),
)

#: Climatological south-west monsoon onset and withdrawal over Maharashtra.
#: These are long-period averages, not the actual dates each year -- the actual
#: onset varies by a week or more and IMD publishes it only in-season. Using
#: climatology makes the feature available for a future date, which a forecast
#: needs; the cost is that an early or late monsoon is not represented. Said
#: out loud because it is the kind of approximation that quietly becomes a lie.
MONSOON_ONSET = (6, 10)        # ~10 June
MONSOON_WITHDRAWAL = (10, 8)   # ~8 October


class CalendarError(RuntimeError):
    """The calendar cannot cover the dates it was asked about."""


@dataclass(frozen=True)
class Festival:
    date: pd.Timestamp
    name: str
    provenance: str


def festival_table() -> pd.DataFrame:
    """The festival table as a sorted DataFrame."""
    df = pd.DataFrame(FESTIVALS, columns=["date", "name", "provenance"])
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def covered_years() -> set[int]:
    return set(festival_table()["date"].dt.year.unique().tolist())


def check_coverage(dates: pd.Series | pd.DatetimeIndex) -> None:
    """Refuse to build festival features for a year the table does not cover.

    Without this the feature silently becomes "distance to the nearest festival
    in a different year", which is a large number rather than a missing value --
    a wrong feature is worse than an absent one because nothing flags it.
    """
    years = set(pd.DatetimeIndex(dates).year.unique().tolist())
    missing = sorted(years - covered_years())
    if missing:
        raise CalendarError(
            f"FESTIVALS has no entries for {missing}. Add them to calendar_in.FESTIVALS "
            "before building features for those years."
        )


def days_to_nearest_festival(dates: pd.Series | pd.DatetimeIndex) -> pd.Series:
    """Signed days to the nearest festival: negative before, positive after.

    -3 means "three days before a festival", on any date in any year. That is
    the whole point of the module.
    """
    idx = pd.DatetimeIndex(dates)
    check_coverage(idx)
    festivals = festival_table()["date"].to_numpy(dtype="datetime64[ns]")
    target = idx.to_numpy(dtype="datetime64[ns]")
    # Full pairwise difference in days; the table is ~50 rows, so this is cheap
    # and obviously correct, which beats a clever searchsorted here.
    diff_days = (target[:, None] - festivals[None, :]) / np.timedelta64(1, "D")
    nearest = np.take_along_axis(diff_days, np.abs(diff_days).argmin(axis=1)[:, None], axis=1)
    return pd.Series(nearest.ravel(), index=idx, name="days_to_nearest_festival")


def monsoon_day_offset(dates: pd.Series | pd.DatetimeIndex) -> pd.Series:
    """Signed days relative to climatological monsoon onset for that date's year.

    Negative before onset, positive after. Same reasoning as the festival
    feature: "twelve days into the monsoon" is a real regime, "June" is not.
    """
    idx = pd.DatetimeIndex(dates)
    onset = pd.to_datetime(
        {"year": idx.year, "month": MONSOON_ONSET[0], "day": MONSOON_ONSET[1]}
    )
    offset = (idx.to_numpy(dtype="datetime64[ns]") - onset.to_numpy(dtype="datetime64[ns]"))
    return pd.Series(offset / np.timedelta64(1, "D"), index=idx, name="monsoon_day_offset")


def monsoon_phase(dates: pd.Series | pd.DatetimeIndex) -> pd.Series:
    """Coarse phase label: pre / onset / active / withdrawal / post."""
    idx = pd.DatetimeIndex(dates)
    onset = pd.to_datetime({"year": idx.year, "month": MONSOON_ONSET[0], "day": MONSOON_ONSET[1]})
    withdrawal = pd.to_datetime(
        {"year": idx.year, "month": MONSOON_WITHDRAWAL[0], "day": MONSOON_WITHDRAWAL[1]}
    )
    days_from_onset = (
        idx.to_numpy(dtype="datetime64[ns]") - onset.to_numpy(dtype="datetime64[ns]")
    ) / np.timedelta64(1, "D")
    days_from_withdrawal = (
        idx.to_numpy(dtype="datetime64[ns]") - withdrawal.to_numpy(dtype="datetime64[ns]")
    ) / np.timedelta64(1, "D")

    phase = np.full(len(idx), "post", dtype=object)
    phase[days_from_onset < -15] = "pre"
    phase[(days_from_onset >= -15) & (days_from_onset < 10)] = "onset"
    phase[(days_from_onset >= 10) & (days_from_withdrawal < -15)] = "active"
    phase[(days_from_withdrawal >= -15) & (days_from_withdrawal < 15)] = "withdrawal"
    phase[days_from_withdrawal >= 15] = "post"
    return pd.Series(phase, index=idx, name="monsoon_phase")
