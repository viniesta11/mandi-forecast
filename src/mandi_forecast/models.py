"""The model: direct multi-horizon gradient boosting with quantile intervals.

Three choices worth defending in an interview, because each has a real cost.

**Histogram gradient boosting from scikit-learn, not LightGBM.**
``HistGradientBoostingRegressor`` is the same algorithm family -- histogram-binned
GBDT -- with native missing-value handling and native quantile loss, and it
arrives with scikit-learn. LightGBM would be modestly faster and offers
categorical splits this does not need at 12 series. Adding a compiled binary
dependency to a repo whose point is that a reader can clone and run it is a bad
trade. If the series count went to 10,000 the arithmetic changes.

**Direct multi-horizon, not recursive.** One model per horizon ``h``, each
predicting ``h`` days ahead from the same origin features. The recursive
alternative -- predict day 1, feed it back, predict day 2 -- compounds its own
error and, worse, makes day 7's accuracy depend on day 1's bias in a way nothing
in the metrics table shows. Direct costs ``H`` models instead of one, and each
horizon gets its own feature importances, which is how you find out that the
festival feature matters at h=7 and not at h=1.

**Trained on the log *ratio* to the naive forecast, not on the price level.**
The first version of this model predicted ``log(price)`` directly, and the
per-horizon backtest table showed it losing to a plain naive forecast at h=1
(MASE 0.44 against 0.41) while winning comfortably at h=2 and h=3. That is the
signature of a model spending its capacity re-learning something it was already
told: ``lag_0`` is 95% of the answer on a persistent price series, and 300
regularised trees reconstruct it only approximately.

The fix is to residualise against the baseline. The target becomes
``log(y) - log(lag_0)``, so predicting zero *is* the naive forecast and the model
only has to learn the departure from it -- the festival lift, the weekly shape,
the monsoon regime. The baseline is then a floor the model cannot fall through
by accident rather than a competitor it might lose to. Set
``residual=False`` to get the level-target version back; both are in the
README's results table, because the comparison is the finding.

**Intervals are conformalized, because the raw quantile models were wrong.**
The first backtest with intervals reported 71.8% empirical coverage for a
nominal 80% interval. Two quantile regressions fitted on the same data they are
evaluated against are optimistically narrow, and a "80%" interval that covers
72% is not conservative, it is simply false -- and the breach alarm downstream
assumes the nominal rate is real, so an uncalibrated interval poisons the
monitoring as well as the forecast.

The fix is conformalized quantile regression (Romano, Patterson & Candes, 2019):
hold out the most recent slice of training data, measure how far actuals
actually fall outside the predicted quantiles there, and inflate both bounds by
the appropriate empirical quantile of that error. It is distribution-free and it
is calibrated by construction. The holdout is taken **by date, never at random**,
for the same reason the backtest is rolling-origin.

**Trained on log price with absolute-error loss.** Mandi prices are
multiplicative: a Rs 200 error is noise on soyabean and a third of the price on
cheap tomato. Logs make the error proportional. Absolute-error loss fits the
conditional *median*, and because ``exp`` is monotone the back-transformed
median is the median on the rupee scale too -- which is the MAE-optimal point
forecast, matching what the metrics table reports. Squared-error loss would fit
the mean, whose back-transform is biased low, and would be optimising something
this project does not report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

DEFAULT_PARAMS: dict[str, object] = {
    "max_iter": 300,
    "learning_rate": 0.06,
    "max_depth": 6,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 0,
}


class ModelError(RuntimeError):
    """The model was asked to do something it cannot."""


#: Column used as the naive anchor, with its fallback when the market was shut
#: on the origin day.
ANCHOR_COLUMN = "lag_0"
ANCHOR_FALLBACK = "last_obs"


def _anchor(X: pd.DataFrame) -> np.ndarray:
    """The naive forecast the residual model predicts a departure from."""
    if ANCHOR_COLUMN not in X.columns:
        raise ModelError(
            f"Residual training needs the {ANCHOR_COLUMN!r} feature; "
            f"got {sorted(X.columns)[:8]}..."
        )
    anchor = X[ANCHOR_COLUMN]
    if ANCHOR_FALLBACK in X.columns:
        anchor = anchor.fillna(X[ANCHOR_FALLBACK])
    values = np.asarray(anchor, dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        bad = int(np.sum(~np.isfinite(values) | (values <= 0)))
        raise ModelError(
            f"{bad} rows have no usable anchor price. A residual model cannot forecast a "
            "series whose last observation is unknown; drop those rows or use residual=False."
        )
    return values


def _to_log(y: np.ndarray) -> np.ndarray:
    if np.any(y <= 0):
        raise ModelError(
            "Log-target training needs strictly positive prices; "
            f"{int(np.sum(y <= 0))} target values are <= 0."
        )
    return np.log(y)


class GBDTForecaster:
    """Point forecast plus an optional prediction interval, for one horizon."""

    def __init__(
        self,
        *,
        quantiles: tuple[float, float] | None = (0.1, 0.9),
        log_target: bool = True,
        residual: bool = True,
        conformal: bool = True,
        calibration_fraction: float = 0.2,
        params: dict[str, object] | None = None,
    ) -> None:
        if not 0.05 <= calibration_fraction <= 0.5:
            raise ModelError(
                f"calibration_fraction must be between 0.05 and 0.5, got {calibration_fraction}"
            )
        if residual and not log_target:
            raise ModelError(
                "residual=True is defined on the log scale (log y - log anchor); "
                "set log_target=True or residual=False."
            )
        if quantiles is not None:
            lo, hi = quantiles
            if not 0 < lo < hi < 1:
                raise ModelError(f"quantiles must satisfy 0 < lo < hi < 1, got {quantiles}")
        self.quantiles = quantiles
        self.log_target = log_target
        self.residual = residual
        self.conformal = conformal and quantiles is not None
        self.calibration_fraction = calibration_fraction
        self.conformal_offset_: float = 0.0
        self.calibration_rows_: int = 0
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.point_: HistGradientBoostingRegressor | None = None
        self.lower_: HistGradientBoostingRegressor | None = None
        self.upper_: HistGradientBoostingRegressor | None = None
        self.columns_: list[str] = []

    @property
    def nominal_coverage(self) -> float:
        if self.quantiles is None:
            raise ModelError("No quantiles, so no nominal coverage.")
        lo, hi = self.quantiles
        return hi - lo

    def _time_split(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Split rows into (fit, calibrate) by date -- never at random.

        A random holdout would put a calibration row between two fitting rows of
        the same week, and the conformity scores would be measured against a
        model that had effectively seen them.
        """
        if "date" not in (X.index.names or []):
            raise ModelError(
                "Conformal calibration needs a 'date' level on the index to split by time. "
                "Pass the design matrix as built by features.build_design, or set "
                "conformal=False."
            )
        dates = pd.DatetimeIndex(X.index.get_level_values("date"))
        unique = np.sort(dates.unique())
        if unique.size < 10:
            raise ModelError(
                f"Only {unique.size} distinct dates; too few to hold out a calibration slice."
            )
        cut_at = unique[int(np.floor(len(unique) * (1 - self.calibration_fraction)))]
        fit_mask = np.asarray(dates < cut_at)
        cal_mask = ~fit_mask
        if fit_mask.sum() < 50 or cal_mask.sum() < 20:
            raise ModelError(
                f"Time split left {int(fit_mask.sum())} fitting and {int(cal_mask.sum())} "
                "calibration rows; not enough for either."
            )
        return fit_mask, cal_mask

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "GBDTForecaster":
        self.columns_ = list(X.columns)
        target = np.asarray(y, dtype=float)
        target = _to_log(target) if self.log_target else target
        if self.residual:
            target = target - np.log(_anchor(X))

        # The point model uses every row: conformalization is about the
        # interval, and holding data back from the point forecast would cost
        # accuracy for nothing.
        self.point_ = HistGradientBoostingRegressor(loss="absolute_error", **self.params)
        self.point_.fit(X, target)

        if self.quantiles is None:
            return self

        lo_q, hi_q = self.quantiles
        if not self.conformal:
            self.lower_ = HistGradientBoostingRegressor(
                loss="quantile", quantile=lo_q, **self.params
            ).fit(X, target)
            self.upper_ = HistGradientBoostingRegressor(
                loss="quantile", quantile=hi_q, **self.params
            ).fit(X, target)
            self.conformal_offset_ = 0.0
            return self

        fit_mask, cal_mask = self._time_split(X)
        X_fit, y_fit = X.loc[fit_mask], target[fit_mask]
        X_cal, y_cal = X.loc[cal_mask], target[cal_mask]

        self.lower_ = HistGradientBoostingRegressor(
            loss="quantile", quantile=lo_q, **self.params
        ).fit(X_fit, y_fit)
        self.upper_ = HistGradientBoostingRegressor(
            loss="quantile", quantile=hi_q, **self.params
        ).fit(X_fit, y_fit)

        # CQR conformity score: how far outside the predicted band each
        # calibration actual fell. Negative means comfortably inside.
        lo_hat = self.lower_.predict(X_cal)
        hi_hat = self.upper_.predict(X_cal)
        scores = np.maximum(lo_hat - y_cal, y_cal - hi_hat)
        scores = scores[np.isfinite(scores)]
        n = scores.size
        if n == 0:
            raise ModelError("No finite conformity scores; cannot calibrate the interval.")
        level = min(np.ceil((n + 1) * self.nominal_coverage) / n, 1.0)
        self.conformal_offset_ = float(np.quantile(scores, level))
        self.calibration_rows_ = int(n)
        return self

    def _check(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.point_ is None:
            raise ModelError("Model is not fitted.")
        missing = [c for c in self.columns_ if c not in X.columns]
        if missing:
            raise ModelError(f"Prediction frame is missing columns {missing[:6]}.")
        return X[self.columns_]

    def _back(self, values: np.ndarray, X: pd.DataFrame) -> np.ndarray:
        if self.residual:
            values = values + np.log(_anchor(X))
        return np.exp(values) if self.log_target else values

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        frame = self._check(X)
        return self._back(self.point_.predict(frame), frame)

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if self.lower_ is None or self.upper_ is None:
            raise ModelError("This forecaster was built without quantiles.")
        frame = self._check(X)
        offset = self.conformal_offset_
        lo = self._back(self.lower_.predict(frame) - offset, frame)
        hi = self._back(self.upper_.predict(frame) + offset, frame)
        # Quantile models are fitted independently and can cross on thin slices.
        # Sorting is the honest repair: it preserves both bounds' information
        # without pretending the crossing did not happen.
        return np.minimum(lo, hi), np.maximum(lo, hi)

    def feature_importance(self, X: pd.DataFrame, y, *, n_repeats: int = 5, seed: int = 0):
        """Permutation importance -- the only kind that means anything for a
        tree ensemble on correlated lag features."""
        from sklearn.inspection import permutation_importance

        frame = self._check(X)
        target = np.asarray(y, dtype=float)
        target = _to_log(target) if self.log_target else target
        if self.residual:
            target = target - np.log(_anchor(frame))
        result = permutation_importance(
            self.point_, frame, target, n_repeats=n_repeats, random_state=seed
        )
        return (
            pd.Series(result.importances_mean, index=self.columns_, name="importance")
            .sort_values(ascending=False)
        )


def default_factory(**kwargs):
    """Factory for the backtest: a fresh, unfitted forecaster each call."""

    def make() -> GBDTForecaster:
        return GBDTForecaster(**kwargs)

    return make
