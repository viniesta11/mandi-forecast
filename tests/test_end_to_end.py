"""The repo as a user meets it: synth, status, backtest, train, forecast.

Deliberately exercised through ``cli.main`` with real argv, because that is the
surface anyone reading the README actually touches, and a module that works
while its command does not is not a working project.
"""

from __future__ import annotations

import json
from datetime import date

import pytest

from mandi_forecast.cli import main


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    """A synthetic store with just enough history for a short backtest."""
    root = tmp_path_factory.mktemp("workspace")
    code = main(
        [
            "--data-dir", str(root / "data"),
            "--source", "synthetic",
            "synth",
            "--start", "2024-06-01",
            "--end", "2026-06-30",
        ]
    )
    assert code == 0
    return root


def test_synth_writes_a_store_and_says_it_is_synthetic(workspace, capsys) -> None:
    code = main(["--data-dir", str(workspace / "data"), "--source", "synthetic", "status"])
    out = capsys.readouterr().out
    assert code == 0
    summary = json.loads(out.split("\n\n")[0])
    assert summary["sources"] == ["synthetic"]
    assert summary["partitions"] > 600
    assert "all partitions agree" in out


def test_status_on_an_empty_live_store_exits_nonzero(workspace, capsys) -> None:
    assert main(["--data-dir", str(workspace / "data"), "--source", "live", "status"]) == 1
    assert "empty" in capsys.readouterr().out


def test_coverage_flags_the_source_in_its_banner(workspace, capsys) -> None:
    code = main(["--data-dir", str(workspace / "data"), "--source", "synthetic", "coverage"])
    out = capsys.readouterr().out
    assert code == 0
    assert "<<< SYNTHETIC DATA" in out
    assert "12 series" in out


def test_backtest_reports_the_model_against_every_baseline(workspace, capsys) -> None:
    code = main(
        [
            "--data-dir", str(workspace / "data"),
            "--source", "synthetic",
            "backtest",
            "--horizons", "1", "3",
            "--origins", "2",
            "--step", "14",
            "--min-train-days", "300",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    for name in ("naive", "seasonal_naive", "rolling_mean_7", "drift_28", "gbdt_residual"):
        assert name in out
    assert "MASE by horizon" in out
    assert "interval calibration" in out


def test_train_then_forecast_produces_priced_rows(workspace, capsys) -> None:
    args = ["--data-dir", str(workspace / "data"), "--source", "synthetic",
            "--model-root", str(workspace / "models")]
    assert main([*args, "train", "--horizons", "1", "3"]) == 0
    train_out = capsys.readouterr().out
    assert "feature hash" in train_out

    assert main([*args, "forecast", "--commodity", "Onion"]) == 0
    out = capsys.readouterr().out
    assert "Rs/quintal" in out
    assert "Onion" in out and "Tomato" not in out
    # 3 markets x 2 horizons
    assert out.count("Onion") == 6


def test_forecasting_an_unknown_commodity_exits_nonzero(workspace, capsys) -> None:
    code = main(
        ["--data-dir", str(workspace / "data"), "--source", "synthetic",
         "--model-root", str(workspace / "models"), "forecast", "--commodity", "Durian"]
    )
    assert code == 1
    assert "no series for" in capsys.readouterr().err


def test_a_synthetic_bundle_refuses_to_serve_the_live_store(workspace, capsys) -> None:
    """The guard that stops simulated numbers being presented as real ones."""
    main(["--data-dir", str(workspace / "data"), "--source", "synthetic",
          "--model-root", str(workspace / "models"), "train", "--horizons", "1"])
    capsys.readouterr()
    code = main(
        ["--data-dir", str(workspace / "data"), "--source", "live",
         "--model-root", str(workspace / "models"), "forecast"]
    )
    assert code == 1
    assert "refusing to forecast" in capsys.readouterr().err


def test_probe_without_a_key_fails_with_a_config_error(tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.delenv("DATAGOV_API_KEY", raising=False)
    code = main(["--data-dir", str(tmp_path), "--env-file", str(tmp_path / "absent.env"), "probe"])
    assert code == 1
    assert "DATAGOV_API_KEY" in capsys.readouterr().err


def test_ingest_without_a_key_fails_before_touching_the_network(tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.delenv("DATAGOV_API_KEY", raising=False)
    code = main(
        ["--data-dir", str(tmp_path), "--env-file", str(tmp_path / "absent.env"),
         "ingest", "--start", "2026-12-01", "--end", "2026-12-02"]
    )
    assert code == 1
    assert "DATAGOV_API_KEY" in capsys.readouterr().err


def test_monitor_without_a_prediction_log_says_how_to_make_one(tmp_path, capsys) -> None:
    code = main(["monitor", "--predictions", str(tmp_path / "nothing.parquet")])
    assert code == 1
    assert "backtest --out" in capsys.readouterr().err


def test_the_gate_records_then_passes_against_itself(workspace, tmp_path, capsys) -> None:
    thresholds = tmp_path / "thresholds.json"
    args = ["--data-dir", str(workspace / "data"), "--source", "synthetic", "gate",
            "--thresholds", str(thresholds), "--horizons", "1", "--origins", "2",
            "--min-train-days", "300"]

    # Checking before recording must say so rather than crash or pass vacuously.
    assert main(args) == 1
    assert "gate --record" in capsys.readouterr().err

    assert main([*args, "--record"]) == 0
    recorded = json.loads(thresholds.read_text(encoding="utf-8"))
    assert set(recorded["metrics"]) >= {"overall_mase", "margin_over_best_baseline"}

    assert main(args) == 0
    assert "all gates pass" in capsys.readouterr().out


def test_the_gate_fails_when_a_recorded_metric_is_tightened(workspace, tmp_path, capsys) -> None:
    """A gate that cannot fail is not a gate."""
    thresholds = tmp_path / "tight.json"
    args = ["--data-dir", str(workspace / "data"), "--source", "synthetic", "gate",
            "--thresholds", str(thresholds), "--horizons", "1", "--origins", "2",
            "--min-train-days", "300"]
    assert main([*args, "--record"]) == 0
    capsys.readouterr()

    payload = json.loads(thresholds.read_text(encoding="utf-8"))
    payload["metrics"]["overall_mase"] *= 0.5   # demand twice the accuracy
    thresholds.write_text(json.dumps(payload), encoding="utf-8")

    assert main(args) == 1
    captured = capsys.readouterr()
    assert "REGRESSED" in captured.out
    assert "overall_mase" in captured.err


def test_the_gate_refuses_to_compare_across_different_panels(workspace, tmp_path, capsys) -> None:
    """Measuring a different panel and calling the difference a regression is
    worse than having no gate: a red build with a wrong explanation."""
    thresholds = tmp_path / "other-panel.json"
    args = ["--data-dir", str(workspace / "data"), "--source", "synthetic", "gate",
            "--thresholds", str(thresholds), "--horizons", "1", "--origins", "2",
            "--min-train-days", "300"]
    assert main([*args, "--record"]) == 0
    capsys.readouterr()

    payload = json.loads(thresholds.read_text(encoding="utf-8"))
    assert payload["store"]["first_date"]
    payload["store"]["last_date"] = "2099-01-01"
    thresholds.write_text(json.dumps(payload), encoding="utf-8")

    assert main(args) == 1
    assert "store mismatch" in capsys.readouterr().err
