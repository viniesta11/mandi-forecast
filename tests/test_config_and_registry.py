from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from mandi_forecast.config import ConfigError, load_dotenv, load_settings
from mandi_forecast.registry import (
    BundleManifest,
    ModelBundle,
    RegistryError,
    columns_hash,
    latest_bundle,
)


def test_a_missing_key_names_where_to_get_one() -> None:
    with pytest.raises(ConfigError, match="data.gov.in"):
        load_settings({})


def test_the_shipped_placeholder_key_is_refused() -> None:
    with pytest.raises(ConfigError, match="example value"):
        load_settings({"DATAGOV_API_KEY": "change-me"})


def test_a_placeholder_contact_in_the_user_agent_does_not_block_the_key() -> None:
    """The UA is a courtesy, not a credential: a default is fine, a fake key is not."""
    settings = load_settings({"DATAGOV_API_KEY": "real", "DATAGOV_USER_AGENT": ""})
    assert settings.user_agent.startswith("mandi-forecast/")


def test_a_rate_above_the_self_imposed_ceiling_is_refused() -> None:
    with pytest.raises(ConfigError, match="req/sec"):
        load_settings({"DATAGOV_API_KEY": "real", "DATAGOV_RPS": "25"})


def test_a_non_numeric_rate_is_refused() -> None:
    with pytest.raises(ConfigError, match="must be a number"):
        load_settings({"DATAGOV_API_KEY": "real", "DATAGOV_RPS": "fast"})


def test_the_resource_id_is_configuration_with_a_default() -> None:
    default = load_settings({"DATAGOV_API_KEY": "real"})
    override = load_settings({"DATAGOV_API_KEY": "real", "DATAGOV_RESOURCE_ID": "xyz"})
    assert default.resource_id != "xyz"
    assert override.resource_url.endswith("/xyz")


def test_dotenv_never_overrides_an_explicit_environment_variable(tmp_path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("DATAGOV_API_KEY=from-file\n# a comment\n\n", encoding="utf-8")
    monkeypatch.setenv("DATAGOV_API_KEY", "from-environment")
    load_dotenv(env_file)
    assert load_settings().api_key == "from-environment"


def test_dotenv_on_a_missing_file_is_not_an_error(tmp_path) -> None:
    load_dotenv(tmp_path / "nope.env")  # must not raise


# -- registry ---------------------------------------------------------------


class FakeModel:
    def predict(self, X):
        return [1.0] * len(X)


def manifest_for(columns: list[str]) -> BundleManifest:
    return BundleManifest(
        created_at="2026-12-22T00:00:00+00:00",
        source="synthetic",
        horizons=[1, 7],
        feature_columns=columns,
        feature_hash=columns_hash(columns),
        train_rows=100,
        train_start="2024-01-01",
        train_end="2026-12-20",
        series_count=12,
        model_params={},
    )


def test_a_bundle_round_trips_through_disk(tmp_path) -> None:
    bundle = ModelBundle({1: FakeModel(), 7: FakeModel()}, manifest_for(["a", "b"]))
    path = bundle.save(tmp_path / "20261222T000000Z")
    loaded = ModelBundle.load(path)
    assert loaded.horizons == [1, 7]
    assert loaded.manifest.source == "synthetic"


def test_loading_a_directory_that_is_not_a_bundle_says_so(tmp_path) -> None:
    with pytest.raises(RegistryError, match="not a model bundle"):
        ModelBundle.load(tmp_path)


def test_a_changed_feature_set_is_caught_before_it_produces_numbers(tmp_path) -> None:
    """The failure this exists to prevent: code drifts, the bundle does not, and
    a stale model quietly serves predictions from a different feature space."""
    bundle = ModelBundle({1: FakeModel()}, manifest_for(["a", "b", "c"]))
    bundle.check_features(["a", "b", "c"])  # matching: fine
    with pytest.raises(RegistryError, match="Feature contract mismatch"):
        bundle.check_features(["a", "b"])


def test_the_feature_hash_is_order_sensitive() -> None:
    assert columns_hash(["a", "b"]) != columns_hash(["b", "a"])


def test_latest_bundle_picks_the_newest_timestamp(tmp_path) -> None:
    for stamp in ["20260101T000000Z", "20261222T000000Z", "20260601T000000Z"]:
        ModelBundle({1: FakeModel()}, manifest_for(["a"])).save(tmp_path / stamp)
    assert latest_bundle(tmp_path).name == "20261222T000000Z"


def test_latest_bundle_on_an_empty_root_tells_you_to_train(tmp_path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(RegistryError, match="train"):
        latest_bundle(tmp_path)
