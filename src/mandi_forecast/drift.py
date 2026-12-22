"""Feature drift detection by Population Stability Index.

How the threshold is set, which is the only hard part
----------------------------------------------------
Everyone quotes the same thresholds -- PSI < 0.1 stable, 0.1-0.25 moderate,
> 0.25 significant. Those numbers come from credit scorecards with tens of
thousands of accounts per window. Applied to a 60-day window of 12 mandi series,
they fire constantly, because PSI on a small sample is noisy even when nothing
has changed. A monitor that cries wolf gets muted, and a muted monitor is worse
than none: it looks like coverage.

So :func:`calibrate_threshold` measures the null instead of assuming it. It
takes a stretch of history believed to be stable, repeatedly splits it into two
windows of the size the monitor will actually use, and computes the PSI you get
from sampling noise alone. The threshold is then a high quantile of that
empirical distribution -- by default the 99th, i.e. about one false alarm per
hundred checks, which at a daily check is roughly one every four months.

The literature thresholds are still reported next to it, because when the
calibrated number lands far from them that is itself worth knowing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

#: Conventional scorecard bands, reported for comparison, not used as the gate.
CONVENTIONAL_BANDS = {"stable": 0.10, "moderate": 0.25}

#: Mass added to every bin so an empty bin gives a large finite PSI, not inf.
EPSILON = 1e-6


class DriftError(RuntimeError):
    """Drift cannot be computed as asked."""


def psi(reference: np.ndarray | pd.Series, current: np.ndarray | pd.Series, *, bins: int = 10) -> float:
    """Population Stability Index of ``current`` against ``reference``.

    Bin edges come from the reference quantiles, so the reference is uniform
    across bins by construction and all the signal is in how the current window
    departs from it.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if ref.size < bins or cur.size == 0:
        return float("nan")

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if edges.size < 3:
        # A near-constant feature cannot drift in distribution in a way PSI sees.
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_share = ref_counts / max(ref_counts.sum(), 1) + EPSILON
    cur_share = cur_counts / max(cur_counts.sum(), 1) + EPSILON
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


@dataclass(frozen=True)
class ThresholdCalibration:
    threshold: float
    null_median: float
    null_p95: float
    null_p99: float
    samples: int
    window: int
    quantile: float

    def summary(self) -> str:
        return (
            f"PSI threshold {self.threshold:.3f} at the {self.quantile:.0%} quantile of "
            f"{self.samples} null comparisons (window={self.window}); "
            f"null median {self.null_median:.3f}, p95 {self.null_p95:.3f}, "
            f"p99 {self.null_p99:.3f}. Conventional bands: "
            f"stable<{CONVENTIONAL_BANDS['stable']}, moderate<{CONVENTIONAL_BANDS['moderate']}."
        )


def calibrate_threshold(
    values: np.ndarray | pd.Series,
    *,
    window: int,
    bins: int = 10,
    samples: int = 200,
    quantile: float = 0.99,
    seed: int = 0,
) -> ThresholdCalibration:
    """Empirical PSI threshold from a stable stretch of the same feature."""
    series = np.asarray(values, dtype=float)
    series = series[np.isfinite(series)]
    if series.size < 3 * window:
        raise DriftError(
            f"Need at least {3 * window} stable observations to calibrate a window of "
            f"{window}; got {series.size}."
        )
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(samples):
        a = rng.choice(series, size=window, replace=False)
        b = rng.choice(series, size=window, replace=False)
        value = psi(a, b, bins=bins)
        if np.isfinite(value):
            nulls.append(value)
    if not nulls:
        raise DriftError("Every null comparison produced a non-finite PSI.")
    arr = np.array(nulls)
    return ThresholdCalibration(
        threshold=float(np.quantile(arr, quantile)),
        null_median=float(np.median(arr)),
        null_p95=float(np.quantile(arr, 0.95)),
        null_p99=float(np.quantile(arr, 0.99)),
        samples=len(nulls),
        window=window,
        quantile=quantile,
    )


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    thresholds: dict[str, float] | None = None,
    default_threshold: float = 0.25,
    bins: int = 10,
) -> pd.DataFrame:
    """PSI per feature with a pass/flag verdict against calibrated thresholds."""
    shared = [c for c in reference.columns if c in current.columns]
    if not shared:
        raise DriftError("Reference and current frames share no columns.")

    rows = []
    for column in shared:
        if reference[column].dtype.kind not in "ifb":
            continue
        threshold = (thresholds or {}).get(column, default_threshold)
        value = psi(reference[column], current[column], bins=bins)
        rows.append(
            {
                "feature": column,
                "psi": value,
                "threshold": threshold,
                "drifted": bool(np.isfinite(value) and value > threshold),
                "ref_n": int(reference[column].notna().sum()),
                "cur_n": int(current[column].notna().sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
