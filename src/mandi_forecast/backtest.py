"""Rolling-origin backtesting.

Why not a random train/test split
---------------------------------
A random split puts Tuesday in train and Monday in test. The model then has
access to the price *after* the one it is predicting, through the lag features of
neighbouring rows and through the fitted level of that week. Reported error
collapses, and none of it survives contact with production, where the future is
genuinely unavailable. Random splits on time series do not measure forecasting;
they measure interpolation.

So: pick a sequence of **forecast origins**, and at each one train on what was
knowable then and predict forward. Walk the origin forward and repeat.

The purge, which is the part that is usually got wrong
-----------------------------------------------------
"Train on data up to the origin" is not sufficient. A training row keyed at
origin ``o'`` has its *target* at ``o' + h``. If ``o'`` is close to the test
origin ``O``, that target lies **after** ``O`` -- a future price, in the training
set, every time.

The rule this module enforces is therefore::

    o' + h <= O

Training rows are purged back by the full horizon, so no training target is ever
later than the moment of forecast. At ``h = 7`` that drops the last week of
origins from each fit. It costs a little data and it is the difference between a
backtest and a flattering number: :func:`assert_no_future_targets` re-checks it
for every fit, and :mod:`tests.test_backtest` asserts the check actually fires.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from .baselines import BASELINES
from .features import build_design, feature_columns, origin_features
from .metrics import naive_scale, summarise
from .panel import TARGET


class BacktestError(RuntimeError):
    """The backtest cannot be run as specified, or a leakage check failed."""


@dataclass
class BacktestSpec:
    horizons: tuple[int, ...] = (1, 2, 3, 7)
    n_origins: int = 10
    step_days: int = 21
    min_train_days: int = 365
    quantiles: tuple[float, float] = (0.1, 0.9)
    #: An origin must be a day on which at least this share of series quoted.
    min_series_fraction: float = 0.5
    #: A (origin, horizon) cell scored on fewer rows than this is skipped.
    min_test_rows: int = 4

    def __post_init__(self) -> None:
        if not self.horizons or min(self.horizons) < 1:
            raise BacktestError("horizons must all be >= 1")
        if self.n_origins < 1:
            raise BacktestError("need at least one origin")
        if self.step_days < 1:
            raise BacktestError("step_days must be >= 1")
        if not 0 < self.min_series_fraction <= 1:
            raise BacktestError("min_series_fraction must be in (0, 1]")


def trading_days(grid: pd.DataFrame, min_series_fraction: float = 0.5) -> pd.DatetimeIndex:
    """Dates on which enough of the panel actually quoted to forecast from.

    Mandis shut on Sundays. A "forecast origin" on a day when 92% of markets
    reported nothing is not an origin -- there is almost nothing to forecast from
    and almost nothing to score against.
    """
    observed = grid["observed"].groupby(level="date").sum()
    n_series = grid.index.get_level_values("series_id").nunique()
    qualifying = observed[observed >= n_series * min_series_fraction]
    return pd.DatetimeIndex(qualifying.index)


def rolling_origins(grid: pd.DataFrame, spec: BacktestSpec) -> list[pd.Timestamp]:
    """Origins stepped back through the panel's *trading* days.

    Two traps this avoids, both of which produced wrong numbers before the
    coverage filter existed.

    **Anchoring to the last calendar date.** The grid ends on whatever day the
    last quote happened to fall, which can be a Sunday on which one market out of
    twelve reported. Every origin derived from it then inherits a day with no
    data.

    **Stepping by a multiple of seven.** ``step_days=14`` or ``21`` pins every
    origin to the *same weekday*. If that weekday is a Sunday the backtest scores
    a handful of rows and reports nonsense -- h=7 MASE came out at 0.141 against
    0.757 at h=5, which is impossible for a longer horizon. If it is a Saturday,
    the backtest silently measures only the best trading day of the week.

    So origins are drawn from :func:`trading_days` and spread **evenly across the
    whole usable window** rather than stepped back in a trailing block. Even
    spacing over a non-integer stride breaks the modular lock on weekday, and
    covering the full history is what makes a stability claim mean anything -- a
    trailing block of origins measures one season.

    ``step_days`` is then a *minimum* spacing in trading days: asking for more
    origins than the window can hold at that spacing yields fewer, not a denser
    cluster.
    """
    dates = grid.index.get_level_values("date")
    first, last = dates.min(), dates.max()
    max_h = max(spec.horizons)

    open_days = trading_days(grid, spec.min_series_fraction)
    if open_days.empty:
        raise BacktestError(
            f"No date has {spec.min_series_fraction:.0%} of series quoting; the panel is "
            "too sparse to backtest."
        )

    earliest_allowed = first + pd.Timedelta(days=spec.min_train_days + max_h)
    usable = open_days[
        (open_days <= last - pd.Timedelta(days=max_h)) & (open_days >= earliest_allowed)
    ]
    if usable.empty:
        raise BacktestError(
            f"Not enough history: data spans {first.date()}..{last.date()} "
            f"({(last - first).days} days) but the spec needs at least "
            f"{spec.min_train_days + 2 * max_h} days of it before the first origin. "
            "Lower min_train_days, or collect more."
        )

    max_count = max(1, (len(usable) - 1) // spec.step_days + 1)
    count = min(spec.n_origins, max_count, len(usable))
    if count <= 1:
        return [usable[-1]]
    positions = np.unique(np.round(np.linspace(0, len(usable) - 1, count)).astype(int))
    return sorted(usable[int(i)] for i in positions)


def assert_no_future_targets(train_origins: pd.DatetimeIndex, horizon: int, origin: pd.Timestamp) -> None:
    """Fail loudly if any training target lands at or after the forecast origin."""
    if len(train_origins) == 0:
        return
    latest_target = train_origins.max() + pd.Timedelta(days=horizon)
    if latest_target > origin:
        raise BacktestError(
            f"Leakage: training rows for horizon {horizon} at origin {origin.date()} "
            f"include a target dated {latest_target.date()}, which is after the origin. "
            "The purge rule o' + h <= O was not applied."
        )


#: A model factory returns an object with .fit(X, y) and .predict(X).
ModelFactory = Callable[[], object]


@dataclass
class BacktestResult:
    predictions: pd.DataFrame
    origins: list[pd.Timestamp]
    spec: BacktestSpec
    scales: pd.Series
    notes: list[str] = field(default_factory=list)

    def scored(self, by: Sequence[str] = ()) -> pd.DataFrame:
        """Metric table per model, optionally grouped (e.g. by horizon, commodity)."""
        frame = self.predictions
        group_cols = ["model", *by]
        rows = []
        for keys, chunk in frame.groupby(group_cols, sort=True):
            keys = keys if isinstance(keys, tuple) else (keys,)
            # One MASE scale per series, so a grouped slice averages the
            # per-series ratios rather than mixing rupee errors across commodities.
            per_series = []
            for series, sub in chunk.groupby("series_id"):
                scale = self.scales.get(series, np.nan)
                if np.isfinite(scale) and scale > 0:
                    per_series.append(
                        np.mean(np.abs(sub["actual"] - sub["predicted"])) / scale
                    )
            record = dict(zip(group_cols, keys))
            record.update(summarise(chunk["actual"], chunk["predicted"]))
            record["mase"] = float(np.mean(per_series)) if per_series else float("nan")
            rows.append(record)
        out = pd.DataFrame(rows).sort_values(["mase", *group_cols], na_position="last")
        return out.reset_index(drop=True)


def run_backtest(
    grid: pd.DataFrame,
    spec: BacktestSpec,
    *,
    models: dict[str, ModelFactory] | None = None,
    include_baselines: bool = True,
    attributes: pd.DataFrame | None = None,
    progress: Callable[[str], None] | None = None,
) -> BacktestResult:
    """Walk the origin forward, fitting and scoring at each one."""
    origins = rolling_origins(grid, spec)
    feats = origin_features(grid)
    notes: list[str] = []

    # MASE scale from history strictly before the first origin, so the
    # denominator is training-only for every origin in the walk.
    cutoff = origins[0]
    history = grid.loc[grid.index.get_level_values("date") < cutoff, TARGET]
    scales = history.groupby(level="series_id").apply(naive_scale)
    unscalable = scales[~np.isfinite(scales)].index.tolist()
    if unscalable:
        notes.append(
            f"{len(unscalable)} series have too little pre-origin history for a MASE scale; "
            "their rupee errors still count, their MASE does not."
        )

    designs: dict[int, tuple[pd.DataFrame, pd.Series]] = {}
    for horizon in spec.horizons:
        designs[horizon] = build_design(grid, horizon, origin_feats=feats)

    records: list[pd.DataFrame] = []
    for origin in origins:
        for horizon in spec.horizons:
            X, y = designs[horizon]
            dates = X.index.get_level_values("date")

            train_mask = dates <= origin - pd.Timedelta(days=horizon)
            test_mask = dates == origin
            if int(test_mask.sum()) < spec.min_test_rows:
                # Scoring a horizon on two rows produces a number that looks like
                # a measurement and is not one.
                notes.append(
                    f"origin {origin.date()} h={horizon}: only {int(test_mask.sum())} test "
                    f"rows (< {spec.min_test_rows}), skipped"
                )
                continue
            if train_mask.sum() < 100:
                notes.append(
                    f"origin {origin.date()} h={horizon}: only {int(train_mask.sum())} "
                    "training rows, skipped"
                )
                continue

            assert_no_future_targets(
                pd.DatetimeIndex(dates[train_mask]), horizon, origin
            )

            X_train, y_train = X.loc[train_mask], y.loc[train_mask]
            X_test, y_test = X.loc[test_mask], y.loc[test_mask]
            cols = feature_columns(X_train)

            base = pd.DataFrame(
                {
                    "series_id": X_test.index.get_level_values("series_id"),
                    "origin": origin,
                    "horizon": horizon,
                    "target_date": origin + pd.Timedelta(days=horizon),
                    "actual": y_test.to_numpy(),
                }
            )

            if include_baselines:
                for name, fn in BASELINES.items():
                    preds = fn(grid, X_test.index, horizon)
                    frame = base.copy()
                    frame["model"] = name
                    frame["predicted"] = preds.to_numpy()
                    records.append(frame)

            for name, factory in (models or {}).items():
                estimator = factory()
                estimator.fit(X_train[cols], y_train)
                frame = base.copy()
                frame["model"] = name
                frame["predicted"] = np.asarray(estimator.predict(X_test[cols]), dtype=float)
                if hasattr(estimator, "predict_interval"):
                    lo, hi = estimator.predict_interval(X_test[cols])
                    frame["lower"] = np.asarray(lo, dtype=float)
                    frame["upper"] = np.asarray(hi, dtype=float)
                records.append(frame)

            if progress:
                progress(f"origin {origin.date()} h={horizon} train={int(train_mask.sum())}")

    if not records:
        raise BacktestError("No origin produced any prediction; check the spec against the data.")

    predictions = pd.concat(records, ignore_index=True)
    predictions = predictions.loc[predictions["actual"].notna()].reset_index(drop=True)

    if attributes is not None:
        predictions = predictions.merge(
            attributes.reset_index()[["series_id", "commodity", "market"]],
            on="series_id",
            how="left",
        )

    return BacktestResult(
        predictions=predictions, origins=origins, spec=spec, scales=scales, notes=notes
    )
