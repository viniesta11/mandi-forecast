"""Forecast error metrics.

Why MASE is the headline and MAPE is not
----------------------------------------
These series run from ~Rs 200/quintal to ~Rs 12,000/quintal. A mean absolute
error of Rs 150 is excellent on soyabean and catastrophic on cheap tomato, so a
single MAE across commodities is meaningless and a weighted average of MAPEs is
dominated by whichever commodity happens to be cheapest.

MASE divides each series' error by the error a **seasonal naive forecast** makes
in sample on the same series. It is scale-free, it is defined when a price is
zero (MAPE is not), and -- the reason it is the headline here -- **1.0 means
"exactly as good as doing nothing clever".** Any number this project reports is
therefore automatically read against the baseline, which is the only honest way
to report a forecasting result.

MAPE is still computed, because operations teams ask for it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEASONAL_PERIOD = 7


def _aligned(actual, predicted) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if a.shape != p.shape:
        raise ValueError(f"shape mismatch: actual {a.shape} vs predicted {p.shape}")
    mask = np.isfinite(a) & np.isfinite(p)
    return a[mask], p[mask]


def mae(actual, predicted) -> float:
    a, p = _aligned(actual, predicted)
    return float(np.mean(np.abs(a - p))) if a.size else float("nan")


def rmse(actual, predicted) -> float:
    a, p = _aligned(actual, predicted)
    return float(np.sqrt(np.mean((a - p) ** 2))) if a.size else float("nan")


def mape(actual, predicted) -> float:
    """Percentage error, undefined rows dropped rather than clamped."""
    a, p = _aligned(actual, predicted)
    nz = a != 0
    return float(np.mean(np.abs((a[nz] - p[nz]) / a[nz])) * 100) if nz.any() else float("nan")


def smape(actual, predicted) -> float:
    a, p = _aligned(actual, predicted)
    denom = (np.abs(a) + np.abs(p)) / 2
    nz = denom != 0
    return float(np.mean(np.abs(a[nz] - p[nz]) / denom[nz]) * 100) if nz.any() else float("nan")


def wape(actual, predicted) -> float:
    """Total absolute error over total actual. What a procurement team feels."""
    a, p = _aligned(actual, predicted)
    total = np.sum(np.abs(a))
    return float(np.sum(np.abs(a - p)) / total * 100) if total else float("nan")


def naive_scale(history: pd.Series, *, period: int = SEASONAL_PERIOD) -> float:
    """In-sample seasonal-naive MAE for one series: the MASE denominator.

    Computed from **training history only**. Deriving it from the test window
    would make MASE depend on the thing being measured.
    """
    values = history.dropna().to_numpy(dtype=float)
    if values.size <= period:
        return float("nan")
    diffs = np.abs(values[period:] - values[:-period])
    return float(np.mean(diffs)) if diffs.size else float("nan")


def mase(actual, predicted, scale: float) -> float:
    """MAE divided by the seasonal-naive scale. 1.0 == no better than naive."""
    if not np.isfinite(scale) or scale <= 0:
        return float("nan")
    value = mae(actual, predicted)
    return float(value / scale) if np.isfinite(value) else float("nan")


def pinball_loss(actual, predicted, quantile: float) -> float:
    """Quantile (pinball) loss -- the proper score for an interval bound."""
    if not 0 < quantile < 1:
        raise ValueError("quantile must be strictly between 0 and 1")
    a, p = _aligned(actual, predicted)
    if not a.size:
        return float("nan")
    diff = a - p
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))


def interval_coverage(actual, lower, upper) -> float:
    """Share of actuals inside [lower, upper]. A nominal 80% interval that
    covers 55% is not a conservative interval, it is a wrong one."""
    a = np.asarray(actual, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    mask = np.isfinite(a) & np.isfinite(lo) & np.isfinite(hi)
    if not mask.any():
        return float("nan")
    inside = (a[mask] >= lo[mask]) & (a[mask] <= hi[mask])
    return float(np.mean(inside))


def interval_width(lower, upper, actual=None) -> float:
    """Mean interval width, relative to the actual level when given.

    Coverage alone is gameable: an interval of [0, infinity) covers everything.
    Width is what stops that being a win."""
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    mask = np.isfinite(lo) & np.isfinite(hi)
    if not mask.any():
        return float("nan")
    widths = hi[mask] - lo[mask]
    if actual is None:
        return float(np.mean(widths))
    a = np.asarray(actual, dtype=float)[mask]
    nz = np.isfinite(a) & (a != 0)
    return float(np.mean(widths[nz] / a[nz]) * 100) if nz.any() else float("nan")


def summarise(
    actual, predicted, *, scale: float | None = None, prefix: str = ""
) -> dict[str, float]:
    out = {
        f"{prefix}n": float(len(_aligned(actual, predicted)[0])),
        f"{prefix}mae": mae(actual, predicted),
        f"{prefix}rmse": rmse(actual, predicted),
        f"{prefix}mape": mape(actual, predicted),
        f"{prefix}smape": smape(actual, predicted),
        f"{prefix}wape": wape(actual, predicted),
    }
    if scale is not None:
        out[f"{prefix}mase"] = mase(actual, predicted, scale)
    return out
