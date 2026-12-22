from __future__ import annotations

from datetime import date

import httpx
import pytest

from mandi_forecast.config import Settings
from mandi_forecast.sources.datagov import (
    MAX_PAGE,
    DataGovClient,
    DataGovError,
    RateLimiter,
    normalise_record,
    probe_history,
)


def settings(tmp_path) -> Settings:
    return Settings(
        api_key="test-key",
        resource_id="abc",
        user_agent="test-agent",
        rps=1000.0,
        data_dir=tmp_path,
    )


def client_for(tmp_path, handler, **kwargs) -> DataGovClient:
    transport = httpx.MockTransport(handler)
    return DataGovClient(
        settings(tmp_path),
        client=httpx.Client(transport=transport),
        limiter=RateLimiter(1000.0, sleep=lambda _s: None, clock=lambda: 0.0),
        sleep=lambda _s: None,
        **kwargs,
    )


def test_field_names_are_normalised_across_resource_versions() -> None:
    record = normalise_record(
        {"State": "Maharashtra", "Modal_x0020_Price": "2500", "Arrival_Date": "14/12/2026"}
    )
    assert record == {
        "state": "Maharashtra",
        "modal_price": "2500",
        "arrival_date": "14/12/2026",
    }


def test_an_unrecognised_column_is_kept_not_dropped() -> None:
    """A silently dropped column is a feature that vanishes without a trace."""
    assert normalise_record({"Some New Field": 1}) == {"some_new_field": 1}


def test_the_rate_limiter_spaces_calls_by_the_interval() -> None:
    slept: list[float] = []
    limiter = RateLimiter(4.0, sleep=slept.append, clock=lambda: 0.0)
    for _ in range(3):
        limiter.wait()
    assert slept == [0.25, 0.25]


def test_a_non_positive_rate_is_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        RateLimiter(0.0)


def test_paging_walks_offsets_until_a_short_page(tmp_path) -> None:
    pages = {0: 3, 3: 3, 6: 1}

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        count = pages[offset]
        return httpx.Response(
            200,
            json={"records": [{"state": "MH", "n": offset + i} for i in range(count)]},
        )

    with client_for(tmp_path, handler) as client:
        records = list(client.iter_records(page_size=3))
    assert [r["n"] for r in records] == [0, 1, 2, 3, 4, 5, 6]


def test_max_records_stops_paging_early(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"records": [{"i": 1}] * 50})

    with client_for(tmp_path, handler) as client:
        assert len(list(client.iter_records(page_size=50, max_records=20))) == 20


def test_a_server_that_ignores_offset_does_not_loop_forever(tmp_path) -> None:
    """data.gov.in has been seen to clamp or ignore offset rather than error.

    This test is why the guard compares the *response* rather than the requested
    offset: the first version tracked requested offsets, which increase
    monotonically, so it was a safety net that could never fire.
    """
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        # Same page every time, whatever offset was asked for.
        return httpx.Response(200, json={"records": [{"i": j} for j in range(5)]})

    with client_for(tmp_path, handler) as client:
        records = list(client.iter_records(page_size=5, max_records=1000))
    assert len(records) == 5  # page 1 only; the repeat is detected and stops it
    assert calls["n"] == 2


def test_paging_stops_once_the_reported_total_is_reached(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        return httpx.Response(
            200,
            json={"total": 8, "records": [{"i": offset + j} for j in range(5)]},
        )

    with client_for(tmp_path, handler) as client:
        records = list(client.iter_records(page_size=5))
    # Two pages: 0-4 then 5-9, which crosses the reported total of 8.
    assert [r["i"] for r in records] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def test_page_size_above_the_api_maximum_is_rejected(tmp_path) -> None:
    with client_for(tmp_path, lambda r: httpx.Response(200, json={"records": []})) as client:
        with pytest.raises(ValueError, match=str(MAX_PAGE)):
            list(client.iter_records(page_size=MAX_PAGE + 1))


def test_an_unauthorised_key_fails_immediately_without_retrying(tmp_path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(403, text='{"error": "Key not authorised"}')

    with client_for(tmp_path, handler) as client:
        with pytest.raises(DataGovError, match="not authorised"):
            list(client.iter_records())
    assert calls["n"] == 1  # retrying a bad key only wastes the rate budget


def test_a_missing_resource_says_the_id_may_have_changed(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="not found")

    with client_for(tmp_path, handler) as client:
        with pytest.raises(DataGovError, match="DATAGOV_RESOURCE_ID"):
            list(client.iter_records())


def test_a_server_error_is_retried_then_given_up_on(tmp_path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503, text="unavailable")

    with client_for(tmp_path, handler, max_retries=3) as client:
        with pytest.raises(DataGovError, match="Gave up after 3"):
            list(client.iter_records())
    assert calls["n"] == 3


def test_a_transient_error_recovers_on_retry(tmp_path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(500, text="boom")
        return httpx.Response(200, json={"records": [{"state": "MH"}]})

    with client_for(tmp_path, handler) as client:
        assert len(list(client.iter_records())) == 1


def test_html_served_with_a_200_is_an_error_not_a_record(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>Access Denied</html>")

    with client_for(tmp_path, handler) as client:
        with pytest.raises(DataGovError, match="non-JSON"):
            list(client.iter_records())


def test_fetch_day_sends_the_date_in_the_format_the_api_wants(tmp_path) -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(request.url.params)
        return httpx.Response(200, json={"records": []})

    with client_for(tmp_path, handler) as client:
        client.fetch_day(date(2026, 12, 14), state="Maharashtra")
    assert seen["filters[arrival_date]"] == "14/12/2026"
    assert seen["filters[state]"] == "Maharashtra"


def test_probe_reports_when_the_resource_carries_no_arrivals_column(tmp_path) -> None:
    """The project plan assumed arrival volume was available. The probe is how
    that assumption gets checked instead of inherited."""

    def handler(request: httpx.Request) -> httpx.Response:
        if "filters[arrival_date]" in request.url.params:
            return httpx.Response(200, json={"records": []})
        return httpx.Response(
            200,
            json={
                "total": 9000,
                "records": [
                    {"State": "MH", "Arrival_Date": "14/12/2026", "Modal_Price": "2500"}
                ],
            },
        )

    with client_for(tmp_path, handler) as client:
        result = probe_history(client, today=date(2026, 12, 14))
    assert not result.has_arrivals
    assert not result.filtered_date_supported
    assert any("collect forward" in note for note in result.notes)
    assert "prices only" in result.summary()


def test_probe_reports_history_when_a_past_date_returns_rows(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "total": 9000,
                "records": [
                    {
                        "State": "MH",
                        "Arrival_Date": "14/11/2026",
                        "Modal_Price": "2500",
                        "Arrivals": "120",
                    }
                ],
            },
        )

    with client_for(tmp_path, handler) as client:
        result = probe_history(client, today=date(2026, 12, 14))
    assert result.has_arrivals and result.filtered_date_supported
    assert any("backfill is possible" in note for note in result.notes)
