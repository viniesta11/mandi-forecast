from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mandi_forecast.panel import build_panel, to_grid  # noqa: E402
from mandi_forecast.sources.synthetic import generate_panel  # noqa: E402
from mandi_forecast.store import add_series_id, coerce_types  # noqa: E402

#: Short enough that the suite stays fast, long enough that 28-day windows fill.
PANEL_START = date(2024, 1, 1)
PANEL_END = date(2025, 6, 30)


@pytest.fixture(scope="session")
def raw_records() -> pd.DataFrame:
    return add_series_id(coerce_types(generate_panel(PANEL_START, PANEL_END)))


@pytest.fixture(scope="session")
def panel(raw_records: pd.DataFrame) -> pd.DataFrame:
    return build_panel(raw_records)


@pytest.fixture(scope="session")
def grid(panel: pd.DataFrame) -> pd.DataFrame:
    return to_grid(panel)


@pytest.fixture
def small_records() -> pd.DataFrame:
    """Three days of one series, hand-written so expectations are checkable by eye."""
    rows = []
    for day, modal in [("01/03/2025", 2000), ("02/03/2025", 2100), ("04/03/2025", 1900)]:
        rows.append(
            {
                "arrival_date": day,
                "state": "Maharashtra",
                "district": "Nashik",
                "market": "Lasalgaon",
                "commodity": "Onion",
                "variety": "Local",
                "grade": "FAQ",
                "min_price": modal - 200,
                "max_price": modal + 200,
                "modal_price": modal,
            }
        )
    return pd.DataFrame(rows)
