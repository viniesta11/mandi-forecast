"""Client for the Agmarknet mandi price resource on api.data.gov.in.

Three things this client refuses to assume.

**Field names.** The same dataset has shipped as ``state`` and as ``State`` on
different resource versions. The client normalises case and underscores and maps
a small alias table, then keeps anything it did not recognise under its original
name instead of dropping it. A silently dropped column is a feature that
disappears from the model without anyone noticing.

**That the resource has history.** The published Agmarknet resource may serve
only the current day's snapshot. That is the difference between "backfill three
years and backtest" and "collect forward for three months first", so it is not
something to assume -- :func:`probe_history` measures it and reports.

**That arrivals are present.** The price resource may carry prices only. The
project plan assumed arrival volume was available; the ingest records whatever
numeric columns actually arrive and the pipeline treats arrivals as optional.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Iterator

import httpx

from ..config import Settings

#: Canonical name -> the raw spellings seen in the wild.
FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "state": ("state", "state_name"),
    "district": ("district", "district_name"),
    "market": ("market", "market_name"),
    "commodity": ("commodity", "commodity_name"),
    "variety": ("variety",),
    "grade": ("grade",),
    "arrival_date": ("arrival_date", "date", "price_date"),
    "min_price": ("min_price", "minimum_price", "min_x0020_price"),
    "max_price": ("max_price", "maximum_price", "max_x0020_price"),
    "modal_price": ("modal_price", "modal_x0020_price"),
    "arrivals": ("arrivals", "arrival", "arrivals_in_qtl", "arrivals_in_tonnes"),
}

_ALIAS_LOOKUP: dict[str, str] = {
    alias: canonical for canonical, aliases in FIELD_ALIASES.items() for alias in aliases
}

#: data.gov.in caps page size. 1000 is the documented maximum for this API.
MAX_PAGE = 1000


class DataGovError(RuntimeError):
    """The API refused, or answered with something this client cannot read."""


def _normalise_key(key: str) -> str:
    cleaned = key.strip().lower().replace(" ", "_").replace("-", "_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return _ALIAS_LOOKUP.get(cleaned, cleaned)


def normalise_record(record: dict[str, Any]) -> dict[str, Any]:
    """Map one API record onto canonical keys, keeping unrecognised ones."""
    out: dict[str, Any] = {}
    for key, value in record.items():
        out[_normalise_key(str(key))] = value
    return out


class RateLimiter:
    """Minimum-interval limiter. Deliberately simple: one process, one key."""

    def __init__(self, rps: float, *, sleep=time.sleep, clock=time.monotonic) -> None:
        if rps <= 0:
            raise ValueError("rps must be positive")
        self._interval = 1.0 / rps
        self._sleep = sleep
        self._clock = clock
        self._last: float | None = None

    def wait(self) -> None:
        now = self._clock()
        if self._last is not None:
            elapsed = now - self._last
            if elapsed < self._interval:
                self._sleep(self._interval - elapsed)
                now = self._clock()
        self._last = now


@dataclass
class ProbeResult:
    """What :func:`probe_history` found out about the resource."""

    total_records: int
    fields: list[str]
    has_arrivals: bool
    distinct_dates_seen: list[str]
    history_depth_days: int | None
    filtered_date_supported: bool
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"total records visible : {self.total_records:,}",
            f"fields                : {', '.join(self.fields)}",
            f"arrivals column       : {'yes' if self.has_arrivals else 'NO - prices only'}",
            f"date filter honoured  : {'yes' if self.filtered_date_supported else 'no'}",
            f"distinct dates in page: {', '.join(self.distinct_dates_seen) or '(none)'}",
        ]
        if self.history_depth_days is None:
            lines.append("history depth         : unknown")
        else:
            lines.append(f"history depth         : >= {self.history_depth_days} days")
        lines.extend(f"note: {note}" for note in self.notes)
        return "\n".join(lines)


class DataGovClient:
    """Paginating, rate-limited, retrying client for one data.gov.in resource."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.Client | None = None,
        limiter: RateLimiter | None = None,
        max_retries: int = 4,
        sleep=time.sleep,
    ) -> None:
        self._settings = settings
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(30.0),
            headers={"User-Agent": settings.user_agent, "Accept": "application/json"},
        )
        self._limiter = limiter or RateLimiter(settings.rps)
        self._max_retries = max_retries
        self._sleep = sleep

    def __enter__(self) -> "DataGovClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    # -- HTTP ---------------------------------------------------------------

    def _get(self, params: dict[str, Any]) -> dict[str, Any]:
        query = {
            "api-key": self._settings.api_key,
            "format": "json",
            **params,
        }
        last_error: Exception | None = None
        for attempt in range(self._max_retries):
            self._limiter.wait()
            try:
                response = self._client.get(self._settings.resource_url, params=query)
            except httpx.HTTPError as exc:  # network-level
                last_error = exc
                self._sleep(2.0**attempt)
                continue

            if response.status_code == 200:
                try:
                    payload = response.json()
                except ValueError as exc:
                    raise DataGovError(
                        f"Resource returned HTTP 200 with a non-JSON body "
                        f"({response.text[:120]!r})."
                    ) from exc
                if not isinstance(payload, dict):
                    raise DataGovError(f"Expected a JSON object, got {type(payload).__name__}.")
                return payload

            if response.status_code in (401, 403):
                raise DataGovError(
                    f"HTTP {response.status_code} from data.gov.in: {response.text[:200]}. "
                    "The key is missing, wrong, or not authorised for this resource."
                )
            if response.status_code == 404:
                raise DataGovError(
                    f"HTTP 404 for resource {self._settings.resource_id}. "
                    "data.gov.in has re-published this dataset before -- check the id "
                    "and set DATAGOV_RESOURCE_ID."
                )
            if response.status_code == 429 or response.status_code >= 500:
                last_error = DataGovError(f"HTTP {response.status_code}: {response.text[:120]}")
                self._sleep(2.0**attempt)
                continue
            raise DataGovError(f"HTTP {response.status_code}: {response.text[:200]}")

        raise DataGovError(
            f"Gave up after {self._max_retries} attempts. Last error: {last_error}"
        )

    # -- paging -------------------------------------------------------------

    def iter_records(
        self,
        *,
        filters: dict[str, str] | None = None,
        page_size: int = MAX_PAGE,
        max_records: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield normalised records, paging until the resource is exhausted."""
        if page_size < 1 or page_size > MAX_PAGE:
            raise ValueError(f"page_size must be between 1 and {MAX_PAGE}")

        params: dict[str, Any] = {"limit": page_size, "offset": 0}
        for key, value in (filters or {}).items():
            params[f"filters[{key}]"] = value

        emitted = 0
        previous_page: tuple[int, str] | None = None
        while True:
            offset = int(params["offset"])
            payload = self._get(params)
            records = payload.get("records") or []
            if not isinstance(records, list):
                raise DataGovError("'records' was not a list.")
            if not records:
                return

            # An API that silently clamps or ignores offset returns page 1
            # forever, and a loop that trusts the offset it asked for never
            # ends. Comparing the *response* is the only thing that catches
            # that -- the requested offset always increases, so tracking it
            # would be a guard that cannot fire.
            page = (len(records), repr(records[0]) + repr(records[-1]))
            if previous_page is not None and page == previous_page:
                return
            previous_page = page

            for record in records:
                if not isinstance(record, dict):
                    continue
                yield normalise_record(record)
                emitted += 1
                if max_records is not None and emitted >= max_records:
                    return

            if len(records) < page_size:
                return

            total = payload.get("total")
            try:
                if total is not None and offset + len(records) >= int(total):
                    return
            except (TypeError, ValueError):
                pass  # a resource that reports a non-numeric total just pages on

            params["offset"] = offset + page_size

    def fetch_day(self, day: date, *, state: str | None = None) -> list[dict[str, Any]]:
        """Fetch one arrival date. Dates go to the API as DD/MM/YYYY."""
        filters = {"arrival_date": day.strftime("%d/%m/%Y")}
        if state:
            filters["state"] = state
        return list(self.iter_records(filters=filters))


def probe_history(client: DataGovClient, *, today: date | None = None) -> ProbeResult:
    """Find out what the resource actually serves, instead of assuming.

    Answers the one question that decides the shape of this project: can we
    backfill history, or must we collect forward?
    """
    today = today or date.today()
    notes: list[str] = []

    payload = client._get({"limit": 100, "offset": 0})  # noqa: SLF001 - probe is intimate by design
    records = [normalise_record(r) for r in (payload.get("records") or []) if isinstance(r, dict)]
    if not records:
        raise DataGovError("Resource returned no records at all; nothing to probe.")

    fields = sorted({key for record in records for key in record})
    total = int(payload.get("total") or payload.get("count") or len(records))
    dates = sorted({str(r.get("arrival_date")) for r in records if r.get("arrival_date")})

    # Does an explicit past-date filter return anything?
    probe_day = today - timedelta(days=30)
    filtered = client.fetch_day(probe_day)
    filtered_supported = bool(filtered)
    if filtered_supported:
        notes.append(
            f"A filter for {probe_day:%d/%m/%Y} returned {len(filtered)} records, "
            "so the resource keeps history and a backfill is possible."
        )
    else:
        notes.append(
            f"A filter for {probe_day:%d/%m/%Y} returned nothing. Either the resource "
            "serves only the current snapshot, or no market reported that day. Try a few "
            "dates before concluding; if all come back empty, this project must collect "
            "forward with the daily ingest rather than backfill."
        )

    history_depth = None
    if len(dates) > 1:
        try:
            parsed = sorted(
                date(int(d.split("/")[2]), int(d.split("/")[1]), int(d.split("/")[0]))
                for d in dates
            )
            history_depth = (parsed[-1] - parsed[0]).days
        except (ValueError, IndexError):
            notes.append(f"Could not parse arrival_date values as DD/MM/YYYY: {dates[:3]}")

    has_arrivals = "arrivals" in fields
    if not has_arrivals:
        notes.append(
            "No arrivals column. The forecast target is modal_price only; the arrival-volume "
            "half of the original plan is not available from this resource."
        )

    return ProbeResult(
        total_records=total,
        fields=fields,
        has_arrivals=has_arrivals,
        distinct_dates_seen=dates[:10],
        history_depth_days=history_depth,
        filtered_date_supported=filtered_supported,
        notes=notes,
    )
