from __future__ import annotations

import json
from datetime import date

import pandas as pd
import pytest

from mandi_forecast.store import Store, StoreError, coerce_types


def day_frame(day: str, modal: float = 2000.0, market: str = "Lasalgaon") -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "arrival_date": day,
                "state": "Maharashtra",
                "district": "Nashik",
                "market": market,
                "commodity": "Onion",
                "variety": "Local",
                "grade": "FAQ",
                "min_price": modal - 100,
                "max_price": modal + 100,
                "modal_price": modal,
            }
        ]
    )


def test_writing_the_same_day_twice_does_not_duplicate(tmp_path) -> None:
    store = Store(tmp_path)
    frame = day_frame("01/03/2025")
    first = store.write_day(date(2025, 3, 1), frame, source="test")
    second = store.write_day(date(2025, 3, 1), frame, source="test")
    assert first.rows == second.rows == 1
    assert len(store.load()) == 1


def test_duplicate_rows_within_one_payload_are_collapsed(tmp_path) -> None:
    store = Store(tmp_path)
    doubled = pd.concat([day_frame("01/03/2025", 2000), day_frame("01/03/2025", 2500)])
    info = store.write_day(date(2025, 3, 1), doubled, source="test")
    assert info.rows == 1
    # keep="last": a re-reported price is a correction, not a second quote.
    assert store.load()["modal_price"].iloc[0] == 2500


def test_a_partition_refuses_rows_from_another_day(tmp_path) -> None:
    store = Store(tmp_path)
    with pytest.raises(StoreError, match="holds exactly one arrival date"):
        store.write_day(date(2025, 3, 1), day_frame("02/03/2025"), source="test")


def test_unparseable_dates_are_refused_not_dropped(tmp_path) -> None:
    store = Store(tmp_path)
    frame = day_frame("01/03/2025")
    frame.loc[0, "arrival_date"] = "not a date"
    with pytest.raises(StoreError, match="unparseable arrival_date"):
        store.write_day(date(2025, 3, 1), frame, source="test")


def test_an_empty_payload_is_refused(tmp_path) -> None:
    store = Store(tmp_path)
    with pytest.raises(StoreError, match="empty partition"):
        store.write_day(date(2025, 3, 1), pd.DataFrame(), source="test")


def test_missing_required_columns_are_named(tmp_path) -> None:
    store = Store(tmp_path)
    frame = day_frame("01/03/2025").drop(columns=["modal_price"])
    with pytest.raises(StoreError, match="modal_price"):
        store.write_day(date(2025, 3, 1), frame, source="test")


def test_loading_refuses_to_mix_synthetic_and_live(tmp_path) -> None:
    store = Store(tmp_path)
    store.write_day(date(2025, 3, 1), day_frame("01/03/2025"), source="datagov")
    store.write_day(date(2025, 3, 2), day_frame("02/03/2025"), source="synthetic")
    with pytest.raises(StoreError, match="mixes sources"):
        store.load()
    assert len(store.load(allow_mixed_sources=True)) == 2


def test_verify_catches_an_interrupted_write(tmp_path) -> None:
    store = Store(tmp_path)
    store.write_day(date(2025, 3, 1), day_frame("01/03/2025"), source="test")
    assert store.verify() == []

    manifest_path = tmp_path / "date=2025-03-01" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["rows"] = 9000
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    problems = store.verify()
    assert len(problems) == 1 and "interrupted write" in problems[0]


def test_prices_that_cannot_be_parsed_become_missing_not_zero() -> None:
    frame = pd.DataFrame({"modal_price": ["2000", "n/a", ""], "arrival_date": ["01/03/2025"] * 3})
    out = coerce_types(frame)
    assert out["modal_price"].tolist()[0] == 2000.0
    assert out["modal_price"].isna().sum() == 2


def test_partitions_and_summary_describe_the_store(tmp_path) -> None:
    store = Store(tmp_path)
    assert store.partitions() == [] and store.summary() == {"partitions": 0}
    store.write_day(date(2025, 3, 1), day_frame("01/03/2025"), source="test")
    store.write_day(date(2025, 3, 3), day_frame("03/03/2025"), source="test")
    assert store.partitions() == [date(2025, 3, 1), date(2025, 3, 3)]
    summary = store.summary()
    assert summary["partitions"] == 2
    assert summary["calendar_days_spanned"] == 3  # the gap is visible
    assert summary["sources"] == ["test"]
