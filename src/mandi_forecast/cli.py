"""Command line interface.

Every command that reads price data prints which store it read and which source
those rows came from, in its first line. The repo ships a synthetic panel so it
can be run without an API key, and a number produced from synthetic data that
does not say so is the single most damaging thing this project could emit.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from . import __version__
from .alerts import rolling_breach_monitor
from .backtest import BacktestSpec, run_backtest
from .config import ConfigError, load_dotenv, load_settings
from .drift import calibrate_threshold, drift_report
from .features import feature_columns, origin_features
from .metrics import interval_coverage, interval_width
from .models import default_factory
from .panel import build_panel, coverage_report, series_attributes, to_grid
from .pipeline import forecast as run_forecast
from .pipeline import load_grid, train
from .registry import ModelBundle, RegistryError, latest_bundle
from .sources.synthetic import SOURCE_NAME as SYNTHETIC_SOURCE
from .sources.synthetic import write_panel
from .store import Store

SOURCE_DIRS = {"live": "raw", "synthetic": "synthetic"}


def _fix_console() -> None:
    """Windows consoles default to cp1252 and mangle the output. Force UTF-8."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


def _store(args: argparse.Namespace) -> Store:
    return Store(Path(args.data_dir) / SOURCE_DIRS[args.source])


def _banner(args: argparse.Namespace, store: Store) -> None:
    summary = store.summary()
    marker = "  <<< SYNTHETIC DATA" if args.source == "synthetic" else ""
    print(f"store: {store.root}  source={args.source}{marker}")
    if summary.get("partitions"):
        print(
            f"       {summary['rows']:,} rows over {summary['partitions']} days "
            f"({summary['first_date']} .. {summary['last_date']})"
        )
    print()


def _parse_day(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected YYYY-MM-DD, got {value!r}") from exc


# -- commands ---------------------------------------------------------------


def cmd_probe(args: argparse.Namespace) -> int:
    from .sources.datagov import DataGovClient, DataGovError, probe_history

    load_dotenv(args.env_file)
    try:
        settings = load_settings(data_dir=args.data_dir)
    except ConfigError as exc:
        print(f"config: {exc}", file=sys.stderr)
        return 1
    print(f"resource: {settings.resource_url}")
    print(f"rate limit: {settings.rps} req/sec\n")
    try:
        with DataGovClient(settings) as client:
            print(probe_history(client).summary())
    except DataGovError as exc:
        print(f"data.gov.in: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    from .sources.datagov import DataGovClient, DataGovError

    load_dotenv(args.env_file)
    try:
        settings = load_settings(data_dir=args.data_dir)
    except ConfigError as exc:
        print(f"config: {exc}", file=sys.stderr)
        return 1

    store = Store(Path(args.data_dir) / "raw")
    end = args.end or date.today()
    start = args.start or end
    if start > end:
        print("start is after end", file=sys.stderr)
        return 2

    written = skipped = 0
    try:
        with DataGovClient(settings) as client:
            day = start
            while day <= end:
                records = client.fetch_day(day, state=args.state)
                if records:
                    info = store.write_day(day, records, source="datagov")
                    written += info.rows
                    print(f"{day.isoformat()}  {info.rows:>6,} rows")
                else:
                    skipped += 1
                    print(f"{day.isoformat()}       0 rows (no data returned)")
                day += timedelta(days=1)
    except DataGovError as exc:
        print(f"data.gov.in: {exc}", file=sys.stderr)
        return 1

    print(f"\nwrote {written:,} rows; {skipped} day(s) returned nothing")
    if skipped and not written:
        print(
            "Every day came back empty. Run `mandi-forecast probe` -- this resource may serve "
            "only the current snapshot, in which case history has to be collected forward."
        )
    return 0


def cmd_synth(args: argparse.Namespace) -> int:
    store = Store(Path(args.data_dir) / "synthetic")
    end = args.end or date.today()
    start = args.start or (end - timedelta(days=args.days))
    rows = write_panel(store, start, end, seed=args.seed)
    print(f"generated {rows:,} synthetic rows, {start.isoformat()} .. {end.isoformat()}")
    print(f"store: {store.root}   source={SYNTHETIC_SOURCE}")
    print("\nThese are simulated prices. Every number derived from them is simulated too.")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    store = _store(args)
    summary = store.summary()
    if not summary.get("partitions"):
        print(f"{store.root}: empty")
        return 1
    print(json.dumps(summary, indent=2))
    problems = store.verify()
    print()
    if problems:
        print(f"{len(problems)} partition problem(s):")
        for problem in problems[:20]:
            print(f"  - {problem}")
        return 1
    print("all partitions agree with their manifests")
    return 0


def cmd_coverage(args: argparse.Namespace) -> int:
    store = _store(args)
    _banner(args, store)
    panel = build_panel(store.load())
    report = coverage_report(panel)
    print(report.to_string())
    print(f"\n{len(report)} series, median coverage {report['coverage'].median():.1%}")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    store = _store(args)
    _banner(args, store)
    grid, attrs = load_grid(store)
    spec = BacktestSpec(
        horizons=tuple(args.horizons),
        n_origins=args.origins,
        step_days=args.step,
        min_train_days=args.min_train_days,
    )
    models = {}
    if not args.baselines_only:
        models["gbdt_residual"] = default_factory(residual=True)
        if args.compare_level:
            models["gbdt_level"] = default_factory(residual=False)

    result = run_backtest(
        grid,
        spec,
        models=models,
        attributes=attrs,
        progress=(lambda msg: print(f"  {msg}", file=sys.stderr)) if args.verbose else None,
    )
    print(f"origins: {result.origins[0].date()} .. {result.origins[-1].date()} "
          f"({len(result.origins)} of them, every {spec.step_days} days)")
    print(f"predictions scored: {len(result.predictions):,}\n")

    print("=== overall ===")
    print(result.scored()[["model", "n", "mae", "mape", "wape", "mase"]].round(3).to_string(index=False))

    print("\n=== MASE by horizon (1.00 = no better than seasonal naive) ===")
    print(result.scored(by=["horizon"]).pivot(index="model", columns="horizon", values="mase").round(3).to_string())

    if "commodity" in result.predictions.columns:
        print("\n=== MASE by commodity ===")
        print(result.scored(by=["commodity"]).pivot(index="model", columns="commodity", values="mase").round(3).to_string())

    intervals = result.predictions.dropna(subset=["lower", "upper"]) if "lower" in result.predictions else pd.DataFrame()
    if not intervals.empty:
        print("\n=== interval calibration (nominal 80%) ===")
        for name, sub in intervals.groupby("model"):
            print(
                f"{name:<16} coverage {interval_coverage(sub['actual'], sub['lower'], sub['upper']):.3f}"
                f"   mean width {interval_width(sub['lower'], sub['upper'], sub['actual']):.1f}% of price"
                f"   n={len(sub)}"
            )

    for note in result.notes:
        print(f"\nnote: {note}")
    if args.out:
        result.predictions.to_parquet(args.out)
        print(f"\npredictions written to {args.out}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    store = _store(args)
    _banner(args, store)
    trained = train(
        store,
        horizons=tuple(args.horizons),
        out_root=args.model_root,
        source=args.source,
        residual=not args.level_target,
    )
    print(f"trained horizons {trained.bundle.horizons}")
    for horizon, rows in trained.rows_per_horizon.items():
        print(f"  h={horizon}: {rows:,} training rows")
    print(f"\nbundle: {trained.path}")
    print(f"git commit: {trained.bundle.manifest.git_commit}")
    print(f"feature hash: {trained.bundle.manifest.feature_hash}")
    return 0


def cmd_forecast(args: argparse.Namespace) -> int:
    store = _store(args)
    _banner(args, store)
    try:
        path = Path(args.bundle) if args.bundle else latest_bundle(args.model_root)
        bundle = ModelBundle.load(path)
    except RegistryError as exc:
        print(f"registry: {exc}", file=sys.stderr)
        return 1

    if bundle.manifest.source != args.source:
        print(
            f"refusing to forecast: bundle was trained on source={bundle.manifest.source!r} "
            f"but the store is source={args.source!r}. Train against the store you serve.",
            file=sys.stderr,
        )
        return 1

    frame = run_forecast(store, bundle, series=args.series or None)
    if args.commodity:
        frame = frame.loc[frame["commodity"].str.lower() == args.commodity.lower()]
        if frame.empty:
            print(f"no series for commodity {args.commodity!r}", file=sys.stderr)
            return 1

    cols = ["market", "commodity", "origin", "horizon", "target_date", "predicted"]
    if "lower" in frame.columns:
        cols += ["lower", "upper"]
    display = frame[cols].copy()
    display["origin"] = display["origin"].dt.date
    display["target_date"] = display["target_date"].dt.date
    for col in ("predicted", "lower", "upper"):
        if col in display.columns:
            display[col] = display[col].round(0).astype("Int64")
    print(display.to_string(index=False))
    print(f"\nprices in Rs/quintal. Bundle {path.name}, trained {bundle.manifest.train_start}"
          f" .. {bundle.manifest.train_end} on source={bundle.manifest.source}.")
    return 0


def cmd_drift(args: argparse.Namespace) -> int:
    store = _store(args)
    _banner(args, store)
    grid, _ = load_grid(store)
    feats = origin_features(grid).dropna(how="all")
    dates = feats.index.get_level_values("date")
    cutoff = dates.max() - pd.Timedelta(days=args.window)
    reference = feats.loc[dates <= cutoff - pd.Timedelta(days=args.window)]
    current = feats.loc[dates > cutoff]
    if reference.empty or current.empty:
        print("not enough history for a reference and a current window", file=sys.stderr)
        return 1

    cols = feature_columns(feats)
    thresholds: dict[str, float] = {}
    print(f"calibrating PSI thresholds on {len(reference):,} reference rows "
          f"(window={args.window}, quantile={args.quantile:.0%})...")
    for column in cols:
        try:
            thresholds[column] = calibrate_threshold(
                reference[column], window=args.window, quantile=args.quantile
            ).threshold
        except Exception:  # noqa: BLE001 - a feature too sparse to calibrate falls back
            continue

    report = drift_report(reference, current, thresholds=thresholds)
    print()
    print(report.round(4).to_string(index=False))
    drifted = report.loc[report["drifted"], "feature"].tolist()
    print(f"\n{len(drifted)} feature(s) past their calibrated threshold"
          + (f": {', '.join(drifted[:8])}" if drifted else ""))
    if thresholds:
        median = pd.Series(thresholds).median()
        print(f"median calibrated threshold {median:.3f} "
              f"(the conventional 0.25 would be {'stricter' if median > 0.25 else 'looser'} here)")
    return 0


def cmd_monitor(args: argparse.Namespace) -> int:
    path = Path(args.predictions)
    if not path.is_file():
        print(f"no prediction log at {path}. Run `backtest --out {path}` first.", file=sys.stderr)
        return 1
    frame = pd.read_parquet(path)
    if args.model:
        frame = frame.loc[frame["model"] == args.model]
    if "lower" not in frame.columns or frame["lower"].isna().all():
        print("prediction log carries no intervals; nothing to monitor", file=sys.stderr)
        return 1
    frame = frame.dropna(subset=["lower", "upper"])
    history = rolling_breach_monitor(
        frame, window=args.window, nominal_coverage=args.coverage, alpha=args.alpha
    )
    fired = history.loc[history["fired"]]
    numeric = history.select_dtypes("number").columns
    display = history.copy()
    display[numeric] = display[numeric].round(4)
    display["window_end_date"] = display["window_end_date"].dt.date
    print(display.tail(args.tail).to_string(index=False))

    print(f"\n{len(fired)} of {len(history)} windows fired "
          f"(window={args.window} forecasts, nominal coverage {args.coverage:.0%}, "
          f"alpha={args.alpha})")
    if not fired.empty:
        # Overlapping windows mean one real episode fires several consecutive
        # windows. Reporting distinct dates stops one event looking like eight.
        episodes = sorted({d.date() for d in fired["window_end_date"]})
        print(f"{len(episodes)} distinct date(s): " + ", ".join(str(d) for d in episodes[:10]))
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    """CI regression gate: re-measure, compare to the committed numbers, fail on a slide.

    This only works because two things are deterministic: the synthetic panel is
    seeded, and the model is fitted with a fixed random_state. A gate on a
    non-reproducible number is a coin toss that blocks merges.
    """
    thresholds_path = Path(args.thresholds)
    if not args.record and not thresholds_path.is_file():
        print(f"no thresholds at {thresholds_path}. Run `gate --record` to write them.",
              file=sys.stderr)
        return 1

    store = _store(args)
    grid, attrs = load_grid(store)
    spec = BacktestSpec(
        horizons=tuple(args.horizons),
        n_origins=args.origins,
        step_days=args.step,
        min_train_days=args.min_train_days,
    )
    result = run_backtest(
        grid, spec, models={"gbdt_residual": default_factory(residual=True)}, attributes=attrs
    )
    scored = result.scored().set_index("model")
    best_baseline = float(scored.drop(index="gbdt_residual")["mase"].min())
    model_mase = float(scored.loc["gbdt_residual", "mase"])
    measured = {
        "overall_mase": model_mase,
        "overall_mae": float(scored.loc["gbdt_residual", "mae"]),
        "best_baseline_mase": best_baseline,
        # The margin, not "does the model win". Whether it wins is a product
        # claim that depends on the horizon mix and belongs in the README with
        # its caveats; what CI can usefully enforce is that the margin does not
        # shrink. Recording it this way means the gate is meaningful even in a
        # configuration where the margin is negative.
        "margin_over_best_baseline": best_baseline - model_mase,
    }
    intervals = result.predictions.dropna(subset=["lower", "upper"])
    if not intervals.empty:
        measured["interval_coverage"] = float(
            interval_coverage(intervals["actual"], intervals["lower"], intervals["upper"])
        )

    # The store itself is part of the comparison. Measuring a different panel and
    # calling the difference a regression is worse than having no gate: it is a
    # red build with a wrong explanation.
    store_summary = store.summary()
    fingerprint = {
        "first_date": store_summary.get("first_date"),
        "last_date": store_summary.get("last_date"),
        "rows": store_summary.get("rows"),
    }

    if args.record:
        payload = {"spec": {"horizons": list(spec.horizons), "n_origins": spec.n_origins,
                            "step_days": spec.step_days, "min_train_days": spec.min_train_days},
                   "source": args.source, "store": fingerprint, "metrics": measured}
        thresholds_path.parent.mkdir(parents=True, exist_ok=True)
        thresholds_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        print(f"\nrecorded to {thresholds_path}")
        return 0

    document = json.loads(thresholds_path.read_text(encoding="utf-8"))
    expected_store = document.get("store")
    if expected_store and expected_store != fingerprint:
        print(
            "store mismatch: these thresholds were recorded on\n"
            f"  {expected_store}\nbut this store is\n  {fingerprint}\n"
            "Rebuild the panel with the same date range, or re-record the thresholds. "
            "Comparing metrics across different data is not a regression test.",
            file=sys.stderr,
        )
        return 1

    recorded = document["metrics"]
    failures: list[str] = []
    print(f"{'metric':<22} {'recorded':>10} {'measured':>10}  verdict")
    for name, limit in recorded.items():
        value = measured.get(name)
        if value is None:
            print(f"{name:<22} {limit:>10.4f} {'n/a':>10}  SKIPPED")
            continue
        if name == "interval_coverage":
            # Coverage must not fall. A wider interval is not a regression.
            ok = value >= limit - args.tolerance
        elif name == "margin_over_best_baseline":
            # The model's edge over the best baseline must not erode.
            #
            # The tolerance is scaled to the *components*, not to the margin.
            # The margin is a small difference between two larger numbers, so a
            # relative tolerance on it is far stricter than the same tolerance
            # on its inputs: CI caught overall_mase moving 0.9% across machines
            # and that showed up as a 7.2% move in the margin, failing a gate
            # that nothing had actually regressed.
            scale = abs(recorded.get("best_baseline_mase") or limit or 1.0)
            ok = value >= limit - scale * args.tolerance - 1e-9
        elif name == "best_baseline_mase":
            # Recorded for context; the baselines are deterministic, so a change
            # here means the data or the harness moved, not the model.
            ok = abs(value - limit) <= max(abs(limit) * args.tolerance, 1e-9)
        else:
            ok = value <= limit * (1 + args.tolerance)
        print(f"{name:<22} {limit:>10.4f} {value:>10.4f}  {'ok' if ok else 'REGRESSED'}")
        if not ok:
            failures.append(name)

    if failures:
        print(f"\n{len(failures)} metric(s) regressed beyond the "
              f"{args.tolerance:.0%} tolerance: {', '.join(failures)}", file=sys.stderr)
        return 1
    print(f"\nall gates pass (tolerance {args.tolerance:.0%})")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print("serving needs the extras: pip install -e '.[serve]'", file=sys.stderr)
        return 1
    from .serving import build_app

    app = build_app(
        data_dir=args.data_dir, source=args.source, model_root=args.model_root
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


# -- parser -----------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mandi-forecast",
        description="Next-7-day modal price forecasts for Indian APMC mandis.",
    )
    parser.add_argument("--version", action="version", version=f"mandi-forecast {__version__}")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--source",
        choices=sorted(SOURCE_DIRS),
        default="synthetic",
        help="which store to read: 'synthetic' (works with no API key) or 'live'",
    )
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--model-root", default="models")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("probe", help="ask the live resource what it actually serves")
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("ingest", help="fetch days from data.gov.in into the live store")
    p.add_argument("--start", type=_parse_day)
    p.add_argument("--end", type=_parse_day)
    p.add_argument("--state", default="Maharashtra")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("synth", help="generate the synthetic panel")
    p.add_argument("--start", type=_parse_day)
    p.add_argument("--end", type=_parse_day)
    p.add_argument("--days", type=int, default=1460)
    p.add_argument("--seed", type=int, default=20261222)
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("status", help="store summary and partition integrity check")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("coverage", help="per-series observation counts and gaps")
    p.set_defaults(func=cmd_coverage)

    p = sub.add_parser("backtest", help="rolling-origin backtest against the baselines")
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 3, 7])
    p.add_argument("--origins", type=int, default=10)
    p.add_argument("--step", type=int, default=21)
    p.add_argument("--min-train-days", type=int, default=365)
    p.add_argument("--baselines-only", action="store_true")
    p.add_argument("--compare-level", action="store_true",
                   help="also fit the level-target model, for the comparison in the README")
    p.add_argument("--out", help="write the prediction log to this parquet path")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("train", help="fit one model per horizon and write a bundle")
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 3, 7])
    p.add_argument("--level-target", action="store_true")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("forecast", help="forecast forward from each series' last quote")
    p.add_argument("--bundle")
    p.add_argument("--series", nargs="*")
    p.add_argument("--commodity")
    p.set_defaults(func=cmd_forecast)

    p = sub.add_parser("drift", help="PSI per feature against calibrated thresholds")
    p.add_argument("--window", type=int, default=60)
    p.add_argument("--quantile", type=float, default=0.99)
    p.set_defaults(func=cmd_drift)

    p = sub.add_parser("monitor", help="interval-breach alarm over a prediction log")
    p.add_argument("--predictions", default="reports/predictions.parquet")
    p.add_argument("--model", default="gbdt_residual")
    p.add_argument("--window", type=int, default=28)
    p.add_argument("--coverage", type=float, default=0.8)
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--tail", type=int, default=15)
    p.set_defaults(func=cmd_monitor)

    p = sub.add_parser("gate", help="CI regression gate against the committed metrics")
    p.add_argument("--thresholds", default="eval/thresholds.json")
    p.add_argument("--record", action="store_true", help="write the current numbers instead of checking")
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 7])
    p.add_argument("--origins", type=int, default=6)
    p.add_argument("--step", type=int, default=21)
    p.add_argument("--min-train-days", type=int, default=400)
    p.add_argument("--tolerance", type=float, default=0.05)
    p.set_defaults(func=cmd_gate)

    p = sub.add_parser("serve", help="run the FastAPI forecast service")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    _fix_console()
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
