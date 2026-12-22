"""A deterministic synthetic mandi panel.

Why ship this at all
--------------------
The live resource needs a free data.gov.in key, and -- more awkwardly -- may
serve only the current day's snapshot, in which case a fresh checkout has no
history to backtest on for months. A portfolio repo that cannot be run by the
person reading it is a screenshot.

So the harness runs on a synthetic panel out of the box, and every number
produced from it is labelled synthetic at the point of production, not in a
footnote.

How it is built, and why that matters
-------------------------------------
The generator is not noise. Real mandi prices are **highly persistent** -- which
is exactly why seasonal naive is a hard baseline to beat, and why a project that
reports beating it by 40% is lying. The series here are therefore:

``log price = level + random walk + annual season + day-of-week + monsoon
+ festival demand + rare shock``

The latent level has two parts, and both matter for realism.

It is **mean-reverting** (AR(1), ``WALK_PHI``) rather than a pure random walk.
The first version was a pure cumulative sum, and over six years the twelve
series drifted arbitrarily far apart -- the forecast output showed tomato at
Rs 12,295/quintal in Pune next to Rs 360 in Solapur on the same day, a 34x
spread for one commodity across three markets in one state. Mean reversion keeps
the persistence that makes naive strong while bounding the level.

It is also **split into a commodity-wide component and a market-local one**
(``COMMON_SHARE``). Markets in one state share a growing season, a monsoon and a
road network, so a supply shock moves all of them together and only the local
basis differs. Treating the markets as independent walks was what let the
spread blow out in the first place; with a common factor, cross-market spread
stays in the 1-3x range that these commodities actually trade in.

The walk supplies the persistence, so a naive forecast is genuinely good.
The seasonal, festival and monsoon terms are the only *learnable* structure, so a
model can beat naive -- but modestly, by the amount that structure is worth. That
is the point: the synthetic panel is tuned so the honest answer is "a few per
cent", not "we crushed it".

Markets also close. Rows are dropped for Sundays and for scattered holidays,
which is what produces the real-world gap pattern the feature builder has to
survive.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ..calendar_in import days_to_nearest_festival, monsoon_day_offset

SOURCE_NAME = "synthetic"


@dataclass(frozen=True)
class CommoditySpec:
    """Per-commodity behaviour, roughly calibrated to how these actually trade."""

    name: str
    variety: str
    base_price: float          # Rs per quintal
    annual_amplitude: float    # log-scale amplitude of the harvest/lean cycle
    harvest_doy: int           # day of year of the seasonal trough (glut)
    walk_sigma: float          # daily log-scale innovation of the AR(1) walk
    festival_lift: float       # log-scale demand bump near a festival
    monsoon_lift: float        # log-scale effect during the monsoon
    shock_rate: float          # probability per day of a price shock
    shock_sigma: float
    spread: float              # typical (max-min)/modal


COMMODITIES: tuple[CommoditySpec, ...] = (
    # Onion: famously volatile, big monsoon and storage effects
    CommoditySpec("Onion", "Local", 1800, 0.35, 15, 0.030, 0.05, 0.18, 0.010, 0.22, 0.28),
    # Tomato: short shelf life, violent swings, strong monsoon damage effect
    CommoditySpec("Tomato", "Hybrid", 1500, 0.45, 60, 0.045, 0.07, 0.25, 0.018, 0.30, 0.35),
    # Potato: cold-stored, the most stable of the four
    CommoditySpec("Potato", "Jyoti", 1200, 0.20, 75, 0.018, 0.04, 0.08, 0.005, 0.15, 0.18),
    # Soyabean: a field crop on an MSP floor, strong post-harvest trough
    CommoditySpec("Soyabean", "Yellow", 4200, 0.14, 300, 0.012, 0.01, 0.04, 0.004, 0.12, 0.10),
)

MARKETS: tuple[tuple[str, str, str, float], ...] = (
    # (state, district, market, level multiplier)
    ("Maharashtra", "Nashik", "Lasalgaon", 1.00),
    ("Maharashtra", "Pune", "Pune", 1.09),
    ("Maharashtra", "Solapur", "Solapur", 0.95),
)

#: AR(1) coefficient of the latent level. Near 1 for strong persistence, strictly
#: below 1 so the level cannot wander without bound: stationary sd is
#: sigma / sqrt(1 - phi**2), so 0.998 with sigma 0.03 gives roughly +/-0.47 in
#: logs, i.e. a level that ranges over about 0.4x to 2.5x of base.
WALK_PHI = 0.998

#: Share of the latent level's variance that is common to every market quoting
#: the same commodity. The remainder is market-local basis.
COMMON_SHARE = 0.75

#: Day-of-week effect on log price. Monday carries the weekend's backlog of
#: arrivals, so prices soften; Saturday thins out and firms.
DOW_EFFECT = np.array([-0.030, -0.005, 0.0, 0.005, 0.010, 0.020, 0.0])

#: Market closure. Sunday is near-universally shut.
SUNDAY_CLOSED_P = 0.92
WEEKDAY_CLOSED_P = 0.04


def _annual_term(doy: np.ndarray, spec: CommoditySpec) -> np.ndarray:
    """Cosine cycle with its trough at the harvest peak."""
    phase = 2 * np.pi * (doy - spec.harvest_doy) / 365.25
    return -spec.annual_amplitude * np.cos(phase)


def _festival_term(signed_days: np.ndarray, spec: CommoditySpec) -> np.ndarray:
    """Demand builds in the week before a festival and falls away just after."""
    lift = np.exp(-((signed_days + 2.0) ** 2) / (2 * 3.0**2))
    lift[signed_days > 4] *= 0.3
    lift[signed_days < -14] = 0.0
    return spec.festival_lift * lift


def _monsoon_term(offset: np.ndarray, spec: CommoditySpec) -> np.ndarray:
    """Supply disruption during the active monsoon lifts prices."""
    active = np.clip(offset, 0, None) * np.clip(120 - offset, 0, None)
    normalised = active / (60.0 * 60.0)
    return spec.monsoon_lift * np.clip(normalised, 0, 1)


def generate_panel(
    start: date,
    end: date,
    *,
    seed: int = 20261222,
    commodities: tuple[CommoditySpec, ...] = COMMODITIES,
    markets: tuple[tuple[str, str, str, float], ...] = MARKETS,
) -> pd.DataFrame:
    """Build the synthetic panel for ``[start, end]`` inclusive.

    Deterministic in ``seed``: the same arguments give byte-identical output, so
    a reported number can be reproduced from the command that made it.
    """
    if end < start:
        raise ValueError("end must not be before start")

    dates = pd.date_range(start, end, freq="D")
    doy = dates.dayofyear.to_numpy()
    dow = dates.dayofweek.to_numpy()
    fest = days_to_nearest_festival(dates).to_numpy()
    monsoon = monsoon_day_offset(dates).to_numpy()
    n = len(dates)

    def ar1(innovations: np.ndarray) -> np.ndarray:
        out = np.empty(len(innovations))
        level = 0.0
        for i, shock in enumerate(innovations):
            level = WALK_PHI * level + shock
            out[i] = level
        return out - out.mean()

    # One commodity-wide level per commodity, shared by every market. Drawn from
    # its own stream so that adding a market cannot change it.
    common: dict[int, np.ndarray] = {}
    for commodity_index, spec in enumerate(commodities):
        rng_common = np.random.default_rng([seed, 9_999, commodity_index])
        sigma = spec.walk_sigma * np.sqrt(COMMON_SHARE)
        common[commodity_index] = ar1(rng_common.normal(0.0, sigma, n))

    rows: list[pd.DataFrame] = []
    for market_index, (state, district, market, level_mult) in enumerate(markets):
        for commodity_index, spec in enumerate(commodities):
            # One stream per series, derived from the seed, so adding a series
            # does not change any existing series' numbers.
            rng = np.random.default_rng([seed, market_index, commodity_index])

            local_sigma = spec.walk_sigma * np.sqrt(1 - COMMON_SHARE)
            walk = common[commodity_index] + ar1(rng.normal(0.0, local_sigma, n))

            shock_hits = rng.random(n) < spec.shock_rate
            shock_size = rng.normal(0.0, spec.shock_sigma, n) * shock_hits
            # Shocks decay over about a fortnight rather than vanishing next day.
            shock = np.zeros(n)
            carried = 0.0
            for i in range(n):
                carried = carried * 0.90 + shock_size[i]
                shock[i] = carried

            log_price = (
                np.log(spec.base_price * level_mult)
                + walk
                + _annual_term(doy, spec)
                + DOW_EFFECT[dow]
                + _festival_term(fest, spec)
                + _monsoon_term(monsoon, spec)
                + shock
                + rng.normal(0.0, 0.012, n)  # daily quoting noise
            )
            modal = np.round(np.exp(log_price), 0)

            spread = spec.spread * (1 + rng.normal(0.0, 0.25, n))
            spread = np.clip(spread, 0.03, None)
            min_price = np.round(modal * (1 - spread / 2), 0)
            max_price = np.round(modal * (1 + spread / 2), 0)

            closed = np.where(dow == 6, rng.random(n) < SUNDAY_CLOSED_P, rng.random(n) < WEEKDAY_CLOSED_P)

            frame = pd.DataFrame(
                {
                    "arrival_date": dates,
                    "state": state,
                    "district": district,
                    "market": market,
                    "commodity": spec.name,
                    "variety": spec.variety,
                    "grade": "FAQ",
                    "min_price": min_price,
                    "max_price": max_price,
                    "modal_price": modal,
                }
            )
            rows.append(frame.loc[~closed])

    panel = pd.concat(rows, ignore_index=True)
    panel["source"] = SOURCE_NAME
    return panel.sort_values(["arrival_date", "market", "commodity"]).reset_index(drop=True)


def write_panel(store, start: date, end: date, **kwargs) -> int:
    """Generate and persist the panel one partition per day. Returns rows written."""
    panel = generate_panel(start, end, **kwargs)
    written = 0
    day = start
    while day <= end:
        chunk = panel.loc[panel["arrival_date"].dt.date == day]
        if not chunk.empty:
            written += store.write_day(day, chunk, source=SOURCE_NAME).rows
        day += timedelta(days=1)
    return written
