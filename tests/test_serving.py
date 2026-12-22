from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mandi_forecast.cli import main  # noqa: E402
from mandi_forecast.serving import build_app  # noqa: E402


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    root = tmp_path_factory.mktemp("serve")
    base = ["--data-dir", str(root / "data"), "--source", "synthetic",
            "--model-root", str(root / "models")]
    assert main([*base, "synth", "--start", "2025-01-01", "--end", "2026-06-30"]) == 0
    assert main([*base, "train", "--horizons", "1", "3"]) == 0
    app = build_app(data_dir=str(root / "data"), source="synthetic",
                    model_root=str(root / "models"))
    return TestClient(app), root


def test_health_reports_the_store_and_the_loaded_model(served) -> None:
    client, _ = served
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["store"]["sources"] == ["synthetic"]


def test_health_marks_synthetic_data_in_the_payload(served) -> None:
    """Not only in a log line -- a consumer reading JSON must see it too."""
    client, _ = served
    assert client.get("/health").json()["provenance"]["synthetic"] is True


def test_series_lists_every_series_with_its_attributes(served) -> None:
    client, _ = served
    body = client.get("/series").json()
    assert body["count"] == 12
    assert {"market", "commodity", "series_id"} <= set(body["series"][0])


def test_forecast_returns_priced_rows_with_provenance(served) -> None:
    client, _ = served
    body = client.get("/forecast", params={"commodity": "Onion"}).json()
    assert body["unit"] == "INR per quintal"
    assert body["provenance"]["trained_on"]
    assert len(body["forecasts"]) == 6  # 3 markets x 2 horizons
    row = body["forecasts"][0]
    assert row["predicted"] > 0
    assert row["lower"] <= row["predicted"] <= row["upper"]


def test_an_unknown_commodity_is_a_404(served) -> None:
    client, _ = served
    assert client.get("/forecast", params={"commodity": "Durian"}).status_code == 404


def test_reload_picks_up_the_bundle_again(served) -> None:
    client, _ = served
    body = client.post("/reload").json()
    assert body["reloaded"]


def test_a_service_with_no_bundle_is_degraded_not_crashed(tmp_path) -> None:
    """A missing model must degrade honestly, not 500 on every request."""
    main(["--data-dir", str(tmp_path / "data"), "--source", "synthetic",
          "synth", "--start", "2026-01-01", "--end", "2026-06-30"])
    app = build_app(data_dir=str(tmp_path / "data"), source="synthetic",
                    model_root=str(tmp_path / "no-models"))
    client = TestClient(app)
    health = client.get("/health").json()
    assert health["status"] == "degraded"
    assert health["model_loaded"] is False
    assert client.get("/forecast").status_code == 503
