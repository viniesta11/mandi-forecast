"""Alerting on prediction-interval breaches.

Why a single breach is not an alert
-----------------------------------
An 80% prediction interval is *supposed* to be wrong 20% of the time. Alerting
on one breach generates an alert every fifth forecast, and the first thing the
operations team does is turn it off.

So the alarm is a statistical test, not a comparison. Over a window of ``n``
forecasts, breaches are Binomial(n, 1 - coverage) if the model is behaving.
:func:`breach_alarm` computes the probability of seeing at least as many
breaches as observed under that null and fires only when it falls below
``alpha``. At the default -- a 28-forecast window, nominal 80% coverage,
alpha 0.01 -- that means roughly 13 breaches where 5.6 were expected.

The same window also carries realised MAPE, because an interval can stay
honestly wide while the point forecast quietly rots, and only the second of
those costs anyone money.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_WINDOW = 28
DEFAULT_ALPHA = 0.01


class AlertError(RuntimeError):
    """The alert cannot be evaluated as asked."""


@dataclass(frozen=True)
class BreachAlarm:
    fired: bool
    breaches: int
    observations: int
    expected: float
    p_value: float
    alpha: float
    realised_mape: float | None = None

    def summary(self) -> str:
        verdict = "FIRED" if self.fired else "ok"
        line = (
            f"[{verdict}] {self.breaches}/{self.observations} forecasts outside the interval "
            f"(expected {self.expected:.1f}), p={self.p_value:.4f} vs alpha={self.alpha}"
        )
        if self.realised_mape is not None:
            line += f", realised MAPE {self.realised_mape:.1f}%"
        return line


def interval_breaches(actual, lower, upper) -> np.ndarray:
    a = np.asarray(actual, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if not (a.shape == lo.shape == hi.shape):
        raise AlertError(
            f"actual {a.shape}, lower {lo.shape} and upper {hi.shape} must have the same shape"
        )
    valid = np.isfinite(a) & np.isfinite(lo) & np.isfinite(hi)
    breach = np.zeros(a.shape, dtype=bool)
    breach[valid] = (a[valid] < lo[valid]) | (a[valid] > hi[valid])
    return np.where(valid, breach, False)


def breach_alarm(
    breaches,
    *,
    nominal_coverage: float = 0.8,
    alpha: float = DEFAULT_ALPHA,
    realised_mape: float | None = None,
) -> BreachAlarm:
    """One-sided binomial test: are there more breaches than the interval allows?"""
    if not 0 < nominal_coverage < 1:
        raise AlertError("nominal_coverage must be strictly between 0 and 1")
    flags = np.asarray(breaches, dtype=bool)
    n = int(flags.size)
    if n == 0:
        raise AlertError("No observations to test.")
    k = int(flags.sum())
    rate = 1 - nominal_coverage
    # P(X >= k) under the null that the interval is correctly calibrated.
    p_value = float(stats.binom.sf(k - 1, n, rate)) if k > 0 else 1.0
    return BreachAlarm(
        fired=p_value < alpha,
        breaches=k,
        observations=n,
        expected=n * rate,
        p_value=p_value,
        alpha=alpha,
        realised_mape=realised_mape,
    )


def rolling_breach_monitor(
    predictions: pd.DataFrame,
    *,
    window: int = DEFAULT_WINDOW,
    nominal_coverage: float = 0.8,
    alpha: float = DEFAULT_ALPHA,
) -> pd.DataFrame:
    """Run the alarm over a rolling window of a prediction log.

    Expects columns: target_date, actual, predicted, lower, upper. Returns one
    row per window end, so the output is the alert history you can show someone
    -- including the dates it fired, which is the thing a diagram cannot do.

    The window counts **forecasts, not days.** With 12 series quoting on the same
    date, a 28-forecast window spans a bit over two days, and several windows can
    therefore end on the same date. That is deliberate -- the binomial test is
    about how many forecasts breached, and a monitor that waited 28 *days* to
    notice a broken interval would be useless -- but it means ``window_end_date``
    is the date of the window's last forecast, not a unique key.
    """
    required = {"target_date", "actual", "predicted", "lower", "upper"}
    missing = required - set(predictions.columns)
    if missing:
        raise AlertError(f"Prediction log is missing {sorted(missing)}.")
    if window < 5:
        raise AlertError("A window below 5 cannot distinguish breach rates from noise.")

    frame = predictions.sort_values("target_date").reset_index(drop=True)
    breach = interval_breaches(frame["actual"], frame["lower"], frame["upper"])
    frame = frame.assign(breach=breach)

    rows = []
    for end in range(window, len(frame) + 1):
        chunk = frame.iloc[end - window : end]
        with np.errstate(divide="ignore", invalid="ignore"):
            nz = chunk["actual"] != 0
            realised = (
                float(
                    np.mean(
                        np.abs(
                            (chunk.loc[nz, "actual"] - chunk.loc[nz, "predicted"])
                            / chunk.loc[nz, "actual"]
                        )
                    )
                    * 100
                )
                if nz.any()
                else None
            )
        alarm = breach_alarm(
            chunk["breach"].to_numpy(),
            nominal_coverage=nominal_coverage,
            alpha=alpha,
            realised_mape=realised,
        )
        rows.append(
            {
                "window_end_date": chunk["target_date"].iloc[-1],
                "breaches": alarm.breaches,
                "expected": alarm.expected,
                "p_value": alarm.p_value,
                "fired": alarm.fired,
                "realised_mape": alarm.realised_mape,
            }
        )
    return pd.DataFrame(rows)
