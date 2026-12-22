"""Model bundles on disk, with a manifest that makes a forecast reproducible.

Deliberately not MLflow. MLflow earns its keep when several people run many
experiments and need a shared server to compare them; here it would add a
service to a repo whose selling point is ``git clone && run``, and the tracking
URI would be the first thing to rot.

What is actually needed is weaker and achievable: given a forecast, be able to
say which code, which data and which parameters produced it. That is a joblib
bundle plus a JSON manifest carrying the git commit, the row count and date span
of the training data, a hash of the feature columns, the backtest metrics the
bundle was accepted on, and the time it was trained. If that manifest cannot
explain a number, nothing in a tracking server would have either.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


class RegistryError(RuntimeError):
    """A bundle is missing, incomplete, or does not match the code asking for it."""


def git_commit(repo: str | Path = ".") -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def columns_hash(columns: list[str]) -> str:
    """Stable fingerprint of the feature contract.

    A bundle trained on 43 features and served a frame with 42 would otherwise
    fail somewhere deep in sklearn, or worse, silently succeed on a reordering.
    """
    return hashlib.sha256("\n".join(columns).encode("utf-8")).hexdigest()[:16]


@dataclass
class BundleManifest:
    created_at: str
    source: str
    horizons: list[int]
    feature_columns: list[str]
    feature_hash: str
    train_rows: int
    train_start: str
    train_end: str
    series_count: int
    model_params: dict[str, Any]
    git_commit: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class ModelBundle:
    """One forecaster per horizon plus the manifest that explains them."""

    def __init__(self, models: dict[int, Any], manifest: BundleManifest) -> None:
        self.models = models
        self.manifest = manifest

    @property
    def horizons(self) -> list[int]:
        return sorted(self.models)

    def save(self, directory: str | Path) -> Path:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.models, path / "models.joblib")
        (path / "manifest.json").write_text(
            json.dumps(asdict(self.manifest), indent=2), encoding="utf-8"
        )
        return path

    @classmethod
    def load(cls, directory: str | Path) -> "ModelBundle":
        path = Path(directory)
        models_path, manifest_path = path / "models.joblib", path / "manifest.json"
        if not models_path.is_file() or not manifest_path.is_file():
            raise RegistryError(
                f"{path} is not a model bundle (expected models.joblib and manifest.json). "
                "Run `mandi-forecast train` first."
            )
        manifest = BundleManifest(**json.loads(manifest_path.read_text(encoding="utf-8")))
        models = joblib.load(models_path)
        return cls({int(k): v for k, v in models.items()}, manifest)

    def check_features(self, columns: list[str]) -> None:
        if columns_hash(columns) != self.manifest.feature_hash:
            missing = sorted(set(self.manifest.feature_columns) - set(columns))
            extra = sorted(set(columns) - set(self.manifest.feature_columns))
            raise RegistryError(
                "Feature contract mismatch between this bundle and the current code. "
                f"missing={missing[:5]} extra={extra[:5]}. Retrain, or check out the commit "
                f"the bundle was trained at ({self.manifest.git_commit})."
            )


def latest_bundle(root: str | Path) -> Path:
    path = Path(root)
    if not path.is_dir():
        # A missing directory is the ordinary first-run state, not an exception
        # for the caller to discover as a raw OSError. The service in particular
        # must be able to start without a model and report itself degraded.
        raise RegistryError(
            f"No model directory at {path}. Run `mandi-forecast train` first."
        )
    candidates = sorted(
        (d for d in path.iterdir() if d.is_dir() and (d / "manifest.json").is_file()),
        key=lambda d: d.name,
    )
    if not candidates:
        raise RegistryError(f"No model bundle under {path}. Run `mandi-forecast train` first.")
    return candidates[-1]


def new_manifest(
    *,
    source: str,
    horizons: list[int],
    columns: list[str],
    train: pd.DataFrame,
    series_count: int,
    model_params: dict[str, Any],
    metrics: dict[str, Any] | None = None,
    notes: list[str] | None = None,
) -> BundleManifest:
    dates = train.index.get_level_values("date")
    return BundleManifest(
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        source=source,
        horizons=sorted(horizons),
        feature_columns=list(columns),
        feature_hash=columns_hash(list(columns)),
        train_rows=int(len(train)),
        train_start=str(pd.Timestamp(dates.min()).date()),
        train_end=str(pd.Timestamp(dates.max()).date()),
        series_count=series_count,
        model_params=model_params,
        git_commit=git_commit(),
        metrics=metrics or {},
        notes=notes or [],
    )
