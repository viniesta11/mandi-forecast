"""Date-partitioned record store: idempotent, backfill-safe, provenance-carrying.

Layout::

    <root>/date=YYYY-MM-DD/records.parquet
    <root>/date=YYYY-MM-DD/manifest.json

**Why partition by date.** Idempotency comes free. Re-ingesting a day replaces
that day's partition wholesale, so running the daily job twice, or backfilling a
range that overlaps what is already there, cannot duplicate a row. The
alternative -- one big file plus a dedupe pass -- gets this wrong the first time
someone interrupts a write.

**Why a manifest per partition.** Row count, fetch time and source are recorded
next to the data. A partition whose parquet says 4,000 rows and whose manifest
says 9,000 was written by an interrupted run, and :meth:`Store.verify` finds it.

**Why ``source`` is enforced.** This project ships a synthetic panel so the
harness is runnable before a real key exists. Synthetic rows reaching a store of
real ones, or the reverse, would silently corrupt every number the project
reports. The loader therefore refuses a mixed store unless explicitly told to
allow it.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

#: Columns that together identify one quoted price row on one day.
ROW_KEY = ("arrival_date", "state", "district", "market", "commodity", "variety", "grade")

#: Columns every stored partition carries.
REQUIRED_COLUMNS = (*ROW_KEY, "min_price", "max_price", "modal_price", "source")

NUMERIC_COLUMNS = ("min_price", "max_price", "modal_price", "arrivals")


class StoreError(RuntimeError):
    """The store is inconsistent, or was asked to do something unsafe."""


def series_id(row: pd.Series | dict[str, object]) -> str:
    """Stable, human-readable identifier for one price series."""
    parts = [str(row.get(col, "") or "").strip().lower() for col in ROW_KEY[1:]]
    return "|".join(parts)


def add_series_id(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["series_id"] = (
        out[list(ROW_KEY[1:])]
        .astype("string")
        .fillna("")
        .apply(lambda s: s.str.strip().str.lower())
        .agg("|".join, axis=1)
    )
    return out


def coerce_types(frame: pd.DataFrame) -> pd.DataFrame:
    """Parse dates and numbers, leaving unparseable values as NA rather than 0.

    A price that failed to parse must not become zero: zero is a plausible
    number that would be silently averaged into a forecast, whereas NA is
    visible and gets excluded.
    """
    out = frame.copy()
    if "arrival_date" in out.columns and not pd.api.types.is_datetime64_any_dtype(
        out["arrival_date"]
    ):
        parsed = pd.to_datetime(out["arrival_date"], format="%d/%m/%Y", errors="coerce")
        fallback = pd.to_datetime(out["arrival_date"], errors="coerce", format="mixed")
        out["arrival_date"] = parsed.fillna(fallback)
    for col in NUMERIC_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in ROW_KEY[1:]:
        if col in out.columns:
            out[col] = out[col].astype("string").str.strip()
    return out


@dataclass(frozen=True)
class PartitionInfo:
    day: date
    rows: int
    source: str
    written_at: str


class Store:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    # -- paths --------------------------------------------------------------

    def _dir(self, day: date) -> Path:
        return self.root / f"date={day.isoformat()}"

    def _parquet(self, day: date) -> Path:
        return self._dir(day) / "records.parquet"

    def _manifest(self, day: date) -> Path:
        return self._dir(day) / "manifest.json"

    # -- write --------------------------------------------------------------

    def write_day(
        self, day: date, records: list[dict[str, object]] | pd.DataFrame, *, source: str
    ) -> PartitionInfo:
        """Replace one day's partition. Safe to call repeatedly with the same input."""
        frame = pd.DataFrame(records) if not isinstance(records, pd.DataFrame) else records.copy()
        if frame.empty:
            raise StoreError(f"Refusing to write an empty partition for {day.isoformat()}.")

        frame = coerce_types(frame)
        frame["source"] = source

        missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
        if missing:
            raise StoreError(
                f"Records for {day.isoformat()} are missing required columns {missing}. "
                f"Got: {sorted(frame.columns)}"
            )

        bad_dates = frame["arrival_date"].isna().sum()
        if bad_dates:
            raise StoreError(
                f"{bad_dates} of {len(frame)} records for {day.isoformat()} have an "
                "unparseable arrival_date. Refusing to store rows whose date is unknown."
            )

        wrong_day = frame.loc[frame["arrival_date"].dt.date != day]
        if not wrong_day.empty:
            others = sorted({str(d) for d in wrong_day["arrival_date"].dt.date.unique()})[:5]
            raise StoreError(
                f"Partition {day.isoformat()} was handed {len(wrong_day)} rows dated {others}. "
                "A partition holds exactly one arrival date, or the idempotency guarantee "
                "that this layout exists to provide is void."
            )

        before = len(frame)
        frame = frame.drop_duplicates(subset=list(ROW_KEY), keep="last").reset_index(drop=True)
        deduped = before - len(frame)

        target_dir = self._dir(day)
        target_dir.mkdir(parents=True, exist_ok=True)
        tmp = self._parquet(day).with_suffix(".parquet.tmp")
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, self._parquet(day))  # atomic within the directory

        info = PartitionInfo(
            day=day,
            rows=len(frame),
            source=source,
            written_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        manifest = {
            "date": day.isoformat(),
            "rows": info.rows,
            "source": source,
            "written_at": info.written_at,
            "duplicates_dropped": deduped,
            "columns": sorted(frame.columns.tolist()),
        }
        tmp_manifest = self._manifest(day).with_suffix(".json.tmp")
        tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(tmp_manifest, self._manifest(day))
        return info

    # -- read ---------------------------------------------------------------

    def partitions(self) -> list[date]:
        if not self.root.is_dir():
            return []
        days: list[date] = []
        for child in self.root.iterdir():
            if child.is_dir() and child.name.startswith("date="):
                try:
                    days.append(date.fromisoformat(child.name.removeprefix("date=")))
                except ValueError:
                    continue
        return sorted(days)

    def load(
        self,
        *,
        start: date | None = None,
        end: date | None = None,
        allow_mixed_sources: bool = False,
    ) -> pd.DataFrame:
        days = [
            d
            for d in self.partitions()
            if (start is None or d >= start) and (end is None or d <= end)
        ]
        if not days:
            return pd.DataFrame(columns=list(REQUIRED_COLUMNS))

        frames = [pd.read_parquet(self._parquet(d)) for d in days if self._parquet(d).is_file()]
        if not frames:
            return pd.DataFrame(columns=list(REQUIRED_COLUMNS))

        combined = pd.concat(frames, ignore_index=True)
        sources = sorted(combined["source"].dropna().unique().tolist())
        if len(sources) > 1 and not allow_mixed_sources:
            raise StoreError(
                f"This store mixes sources {sources}. Synthetic and live rows in one panel "
                "would corrupt every number this project reports. Keep them in separate "
                "roots, or pass allow_mixed_sources=True if you really mean it."
            )
        return add_series_id(coerce_types(combined))

    def verify(self) -> list[str]:
        """Cross-check each partition against its manifest. Returns problems found."""
        problems: list[str] = []
        for day in self.partitions():
            parquet, manifest_path = self._parquet(day), self._manifest(day)
            if not parquet.is_file():
                problems.append(f"{day}: manifest or directory present but records.parquet missing")
                continue
            if not manifest_path.is_file():
                problems.append(f"{day}: records.parquet present but manifest.json missing")
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            actual = len(pd.read_parquet(parquet))
            if actual != manifest.get("rows"):
                problems.append(
                    f"{day}: parquet has {actual} rows, manifest claims {manifest.get('rows')} "
                    "- likely an interrupted write"
                )
        return problems

    def summary(self) -> dict[str, object]:
        days = self.partitions()
        if not days:
            return {"partitions": 0}
        sources, rows = set(), 0
        for day in days:
            path = self._manifest(day)
            if path.is_file():
                manifest = json.loads(path.read_text(encoding="utf-8"))
                sources.add(str(manifest.get("source")))
                rows += int(manifest.get("rows") or 0)
        return {
            "partitions": len(days),
            "first_date": days[0].isoformat(),
            "last_date": days[-1].isoformat(),
            "calendar_days_spanned": (days[-1] - days[0]).days + 1,
            "rows": rows,
            "sources": sorted(sources),
        }
