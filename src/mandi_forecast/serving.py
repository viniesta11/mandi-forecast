"""FastAPI service.

Two deliberate properties.

**The service never trains.** It loads a bundle and serves it. Training inside a
request handler is how a forecast endpoint acquires a 90-second p99 and a memory
ceiling nobody can explain; retraining is a scheduled job that writes a new
bundle, and the service picks it up on restart or via ``POST /reload``.

**Every response carries its provenance.** Source, bundle id, training window and
origin date ride along with the numbers. A forecast that cannot say what it was
trained on is not auditable, and an unauditable number is one no procurement
desk should act on -- least of all one computed from the synthetic panel, which
is flagged in the payload as well as in the banner.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .pipeline import forecast as run_forecast
from .registry import ModelBundle, RegistryError, latest_bundle
from .store import Store


def build_app(*, data_dir: str = "data", source: str = "synthetic", model_root: str = "models"):
    from fastapi import FastAPI, HTTPException, Query

    sub = {"live": "raw", "synthetic": "synthetic"}[source]
    store = Store(Path(data_dir) / sub)

    state: dict[str, Any] = {"bundle": None, "path": None, "error": None}

    def _load() -> None:
        try:
            path = latest_bundle(model_root)
            bundle = ModelBundle.load(path)
            if bundle.manifest.source != source:
                raise RegistryError(
                    f"bundle source {bundle.manifest.source!r} does not match served "
                    f"store source {source!r}"
                )
            state.update(bundle=bundle, path=path, error=None)
        except RegistryError as exc:
            state.update(bundle=None, path=None, error=str(exc))

    _load()

    app = FastAPI(
        title="mandi-forecast",
        version=__import__("mandi_forecast").__version__,
        description="Next-7-day modal price forecasts for Indian APMC mandis.",
    )

    def _provenance() -> dict[str, Any]:
        bundle: ModelBundle | None = state["bundle"]
        info: dict[str, Any] = {"source": source, "synthetic": source == "synthetic"}
        if bundle is not None:
            info.update(
                bundle=Path(state["path"]).name,
                trained_on=f"{bundle.manifest.train_start}..{bundle.manifest.train_end}",
                git_commit=bundle.manifest.git_commit,
                horizons=bundle.horizons,
            )
        return info

    @app.get("/health")
    def health() -> dict[str, Any]:
        summary = store.summary()
        ready = state["bundle"] is not None and bool(summary.get("partitions"))
        return {
            "status": "ok" if ready else "degraded",
            "model_loaded": state["bundle"] is not None,
            "model_error": state["error"],
            "store": summary,
            "provenance": _provenance(),
        }

    @app.post("/reload")
    def reload_bundle() -> dict[str, Any]:
        _load()
        if state["bundle"] is None:
            raise HTTPException(status_code=503, detail=state["error"])
        return {"reloaded": Path(state["path"]).name, "provenance": _provenance()}

    @app.get("/series")
    def list_series() -> dict[str, Any]:
        records = store.load()
        if records.empty:
            raise HTTPException(status_code=503, detail="store is empty")
        cols = ["series_id", "state", "district", "market", "commodity", "variety", "grade"]
        table = records[cols].drop_duplicates().sort_values("series_id")
        return {"count": len(table), "series": table.to_dict(orient="records")}

    @app.get("/forecast")
    def forecast(
        series_id: list[str] | None = Query(default=None),
        commodity: str | None = None,
    ) -> dict[str, Any]:
        bundle: ModelBundle | None = state["bundle"]
        if bundle is None:
            raise HTTPException(status_code=503, detail=state["error"] or "no model loaded")
        try:
            frame = run_forecast(store, bundle, series=series_id)
        except (RuntimeError, RegistryError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if commodity:
            frame = frame.loc[frame["commodity"].str.lower() == commodity.lower()]
            if frame.empty:
                raise HTTPException(status_code=404, detail=f"no series for {commodity!r}")

        payload = frame.copy()
        for col in ("origin", "target_date"):
            payload[col] = pd.to_datetime(payload[col]).dt.date.astype(str)
        keep = [
            "series_id", "market", "commodity", "variety",
            "origin", "horizon", "target_date", "predicted",
        ]
        keep += [c for c in ("lower", "upper") if c in payload.columns]
        return {
            "unit": "INR per quintal",
            "provenance": _provenance(),
            "forecasts": payload[keep].round(0).to_dict(orient="records"),
        }

    return app
