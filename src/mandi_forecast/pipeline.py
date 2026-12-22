"""Training and forecasting, wired end to end.

``train`` fits one forecaster per horizon on everything in the store and writes
a bundle. ``forecast`` loads a bundle and predicts forward from the last day
each series was quoted -- not from "today", because a market that has not
reported for three days has a three-day-old origin and saying otherwise would
quietly shift every horizon.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .features import build_design, feature_columns, origin_features
from .models import GBDTForecaster
from .panel import TARGET, build_panel, series_attributes, to_grid
from .registry import ModelBundle, new_manifest
from .store import Store


@dataclass
class TrainedBundle:
    bundle: ModelBundle
    path: Path
    rows_per_horizon: dict[int, int]


def load_grid(store: Store) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Store -> (grid, per-series attributes)."""
    records = store.load()
    if records.empty:
        raise RuntimeError(
            f"No records in {store.root}. Run `mandi-forecast synth` or `mandi-forecast ingest`."
        )
    panel = build_panel(records)
    return to_grid(panel), series_attributes(panel)


def train(
    store: Store,
    *,
    horizons: tuple[int, ...] = (1, 2, 3, 7),
    out_root: str | Path = "models",
    source: str = "unknown",
    quantiles: tuple[float, float] | None = (0.1, 0.9),
    residual: bool = True,
    metrics: dict[str, object] | None = None,
) -> TrainedBundle:
    grid, attrs = load_grid(store)
    feats = origin_features(grid)

    models: dict[int, GBDTForecaster] = {}
    rows: dict[int, int] = {}
    columns: list[str] | None = None
    last_train: pd.DataFrame | None = None

    for horizon in sorted(horizons):
        X, y = build_design(grid, horizon, origin_feats=feats)
        cols = feature_columns(X)
        if columns is None:
            columns = cols
        elif cols != columns:
            raise RuntimeError(
                "Feature columns differ between horizons; the bundle would not have one "
                "feature contract."
            )
        model = GBDTForecaster(quantiles=quantiles, residual=residual)
        model.fit(X[cols], y)
        models[horizon] = model
        rows[horizon] = int(len(X))
        last_train = X

    assert columns is not None and last_train is not None
    manifest = new_manifest(
        source=source,
        horizons=list(models),
        columns=columns,
        train=last_train,
        series_count=int(grid.index.get_level_values("series_id").nunique()),
        model_params={
            "residual": residual,
            "quantiles": list(quantiles) if quantiles else None,
            **GBDTForecaster(quantiles=quantiles, residual=residual).params,
        },
        metrics=metrics,
    )
    bundle = ModelBundle(models, manifest)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = bundle.save(Path(out_root) / stamp)
    return TrainedBundle(bundle=bundle, path=path, rows_per_horizon=rows)


def forecast(
    store: Store, bundle: ModelBundle, *, series: list[str] | None = None
) -> pd.DataFrame:
    """Next-``h``-day forecast per series, from each series' own last quote."""
    grid, attrs = load_grid(store)
    feats = origin_features(grid)

    observed = grid.loc[grid["observed"], TARGET]
    last_seen = observed.reset_index().groupby("series_id")["date"].max()
    if series:
        missing = sorted(set(series) - set(last_seen.index))
        if missing:
            raise RuntimeError(f"Unknown series: {missing[:5]}")
        last_seen = last_seen.loc[series]

    rows: list[pd.DataFrame] = []
    for horizon, model in sorted(bundle.models.items()):
        X, _ = build_design(grid, horizon, origin_feats=feats, require_target=False)
        wanted = pd.MultiIndex.from_arrays(
            [last_seen.index, pd.DatetimeIndex(last_seen.to_numpy())],
            names=["series_id", "date"],
        )
        present = wanted.intersection(X.index)
        if present.empty:
            continue
        frame = X.loc[present]
        cols = feature_columns(frame)
        bundle.check_features(cols)

        out = pd.DataFrame(
            {
                "series_id": present.get_level_values("series_id"),
                "origin": present.get_level_values("date"),
                "horizon": horizon,
                "target_date": present.get_level_values("date") + pd.Timedelta(days=horizon),
                "predicted": model.predict(frame[cols]),
            }
        )
        if model.quantiles is not None:
            lo, hi = model.predict_interval(frame[cols])
            out["lower"], out["upper"] = lo, hi
        rows.append(out)

    if not rows:
        raise RuntimeError("No series had a usable origin; the store may be too short.")

    result = pd.concat(rows, ignore_index=True)
    joined = result.merge(attrs.reset_index(), on="series_id", how="left")
    return joined.sort_values(["series_id", "horizon"]).reset_index(drop=True)
