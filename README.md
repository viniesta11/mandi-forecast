# mandi-forecast

Next-7-day modal price forecasts for Indian APMC mandis, per commodity per market —
with a baseline the model has to beat, a backtest that cannot see the future, and a
prediction interval whose stated coverage is the coverage it actually delivers.

Built with [Claude Code](https://claude.com/claude-code).

---

## The problem

A food processor or farmer-producer organisation buying from Maharashtra APMC mandis has
to decide, each day, **where to buy and whether to buy now**. Get it wrong and you either
pay a premium into a thin-arrival day or hold stock bought the week before a glut. The
decision needs a price forecast per commodity per mandi, a few days out, with an honest
range around it — a point estimate with no interval is not a procurement input, it is a
guess with a decimal point.

So the deliverable is not "a model". It is: a number, a range that means what it says, and
a monitor that tells you when to stop trusting both.

---

## Quickstart

Runs with no API key and no database. The repo ships a seeded synthetic panel precisely so
that a reader can reproduce every number below.

```bash
pip install -e ".[dev,serve]"

mandi-forecast synth --start 2021-01-01 --end 2026-12-20   # build the synthetic panel
mandi-forecast status                                      # partition integrity
mandi-forecast coverage                                    # per-series gaps
mandi-forecast backtest --compare-level                    # the results table below
mandi-forecast train                                       # one model per horizon
mandi-forecast forecast --commodity Onion
mandi-forecast drift                                       # PSI with calibrated thresholds
mandi-forecast serve                                       # FastAPI on :8000
```

Every command that reads price data prints its source in the first line, and synthetic
stores are marked `<<< SYNTHETIC DATA`. A simulated number that does not announce itself is
the most damaging thing a repo like this can emit.

`forecast` output looks like this:

```
   market commodity     origin  horizon target_date  predicted  lower  upper
Lasalgaon     Onion 2026-12-19        1  2026-12-20       1604   1555   1722
Lasalgaon     Onion 2026-12-19        7  2026-12-26       1587   1376   1779
     Pune     Onion 2026-12-20        1  2026-12-21       1838   1750   1942
     Pune     Onion 2026-12-20        7  2026-12-27       1809   1569   2095
  Solapur     Onion 2026-12-19        1  2026-12-20       1155   1117   1239
  Solapur     Onion 2026-12-19        7  2026-12-26       1144    999   1270

prices in Rs/quintal. Bundle 20261222T153232Z, trained 2021-01-01 .. 2026-12-12 on source=synthetic.
```

Two things in that output are deliberate. **Pune's origin is a day later than the other two**,
because each series is forecast from *its own* last quote — a market that has not reported for
three days has a three-day-old origin, and pretending otherwise would silently shift every
horizon. And the interval widens with horizon, from about ±5% at h=1 to ±12% at h=7, which is
what a calibrated interval should do.

To use real data, register a free key at [data.gov.in](https://data.gov.in), copy
`.env.example` to `.env`, then:

```bash
mandi-forecast probe                      # what does the resource actually serve?
mandi-forecast ingest --start 2026-12-01  # idempotent, backfill-safe
mandi-forecast --source live backtest
```

---

## Results

Rolling-origin backtest, **16 origins spread across 2022-05-23 to 2026-12-12**, covering all
six trading weekdays, 12 series (4 commodities × 3 Maharashtra markets), 627 scored forecasts
per model. Reproduce with:

```bash
mandi-forecast synth --start 2021-01-01 --end 2026-12-20
mandi-forecast backtest --horizons 1 2 3 7 --origins 16 --step 21 --min-train-days 500 --compare-level
```

**MASE is the column that matters. 1.00 means no better than seasonal naive.**

| model | MAE (₹/qtl) | MAPE | WAPE | **MASE** |
|---|---:|---:|---:|---:|
| **gbdt_residual** | **105.3** | **4.66%** | **4.24%** | **0.672** |
| gbdt_level | 114.0 | 4.94% | 4.59% | 0.719 |
| naive | 123.5 | 5.35% | 4.98% | 0.788 |
| drift_28 | 130.1 | 5.57% | 5.25% | 0.828 |
| rolling_mean_7 | 141.9 | 6.17% | 5.72% | 0.888 |
| seasonal_naive | 168.4 | 7.35% | 6.79% | 1.056 |

The model beats the best baseline by **15% in MASE**. Note what the two gradient-boosting rows
show: predicting the price *level* gives 0.719, predicting the *departure from the last price*
gives 0.672. Most of the difference between a mediocre model and a decent one here was a
change in what the target is, not in the algorithm.

### By horizon

| model | h=1 | h=2 | h=3 | h=7 |
|---|---:|---:|---:|---:|
| **gbdt_residual** | **0.472** | **0.545** | **0.674** | **0.943** |
| gbdt_level | 0.517 | 0.593 | 0.730 | 0.981 |
| naive | 0.550 | 0.731 | 0.823 | 1.001 |
| drift_28 | 0.560 | 0.742 | 0.820 | 1.123 |
| rolling_mean_7 | 0.656 | 0.805 | 0.947 | 1.095 |
| seasonal_naive | 1.009 | 1.112 | 1.117 | 1.001 |

The model wins at every horizon, but the margin decays fast: **14% over naive at h=1, 6% at
h=7**. Read the h=7 column honestly — a one-line `naive` rule scores 1.001 and the model
scores 0.943. Both are roughly as good as an in-sample seasonal naive forecast, which is to
say neither is much use. The product promises next-7-day forecasts; the defensible version is
that days 1-3 carry real signal and day 7 is mostly a well-sized interval around the last
price.

### By commodity

| model | Onion | Potato | Soyabean | Tomato |
|---|---:|---:|---:|---:|
| **gbdt_residual** | **0.495** | 0.614 | **0.654** | **0.925** |
| gbdt_level | 0.548 | **0.612** | 0.732 | 0.984 |
| naive | 0.598 | 0.716 | 0.824 | 1.015 |
| drift_28 | 0.599 | 0.736 | 0.878 | 1.099 |

Tomato is where the field struggles: every method sits near or above 1.00, and the model's
0.925 is the best of six rather than a good number. It has the shortest shelf life and the
most violent swings, and it is the commodity a buyer most wants forecast. On potato the level
model is marginally ahead (0.612 against 0.614) — a difference well inside the noise of 627
observations, and reported rather than rounded away.

### The finding I would lead with in an interview

Per origin, the model beat the best baseline in **9 of 16** origins, and the *median* origin is
a dead heat: **0.616 against 0.619**.

So the 15% overall margin does not come from being slightly better everywhere. It comes from
the hard origins — 2024-07-08 (1.443 against 1.585), 2026-12-12 (0.492 against 0.746),
2022-09-10 (0.631 against 0.826). In calm periods the model and a one-line rule are
indistinguishable; when a series turns, the model degrades less.

**That changes what the thing is for.** It is not an accuracy improvement, it is variance
reduction in the weeks that cost money — a better product argument than the mean MASE, and one
the mean MASE actively hides.

### Prediction intervals, before and after conformalization

Nominal 80% interval, same 16 origins, same horizons:

| | overall | h=1 | h=2 | h=3 | h=7 | mean width |
|---|---:|---:|---:|---:|---:|---:|
| raw quantile regression | 0.676 | 0.699 | 0.712 | 0.646 | 0.652 | 11.4% of price |
| **+ conformal (CQR)** | **0.783** | 0.767 | 0.804 | 0.728 | 0.823 | 14.3% of price |

An "80%" interval covering 67.6% is not conservative, it is false — and the breach alarm's
entire null hypothesis is that the nominal rate is real, so an uncalibrated interval breaks
the monitoring as well as the forecast.

CQR closes most of that gap but **not all of it: 78.3% against a nominal 80%, and h=3 is still
down at 72.8%.** CQR guarantees marginal coverage *given an exchangeable calibration set*, and
a calibration window drawn from the three weeks before the origin is not exchangeable with the
test window when the level is moving. Reported as a residual defect rather than declared
fixed; the next step is a per-horizon offset instead of one shared across horizons.

The level model is better calibrated (0.804) but pays 19% in width (17.0% of price against
14.3%) — predicting a departure from the last price leaves less for the interval to absorb.

---

## Three things most portfolio forecasting projects skip

### 1. A baseline it has to beat, reported in the same table

Four baselines run on exactly the same origins, horizons and metrics as the model:
`naive` (last observed price), `seasonal_naive` (same weekday, previous week), 
`rolling_mean_7`, and `drift_28` (last value plus the trailing trend).

The headline metric is **MASE** — mean absolute error divided by the error a seasonal naive
forecast makes in sample on the same series. It is scale-free, which matters when the
series run from ₹200/quintal to ₹12,000/quintal, and **1.00 means "exactly as good as doing
nothing clever"**. Every number in this repo is therefore read against the baseline
automatically, which is the only honest way to report a forecasting result.

A model that cannot beat `seasonal_naive` is not a neutral outcome. It is a liability: it
costs retraining, monitoring and an on-call rotation to reproduce a one-line rule.

### 2. Rolling-origin backtesting, with the purge

A random train/test split puts Tuesday in train and Monday in test. The model then reaches
the price *after* the one it is predicting, reported error collapses, and none of it
survives production. Random splits on time series do not measure forecasting; they measure
interpolation.

But "train on everything up to the origin" is **not sufficient**, and this is the part
usually got wrong. A training row keyed at origin `o'` has its *target* at `o' + h`. If
`o'` is near the test origin `O`, that target lies **after** `O` — a future price, in the
training set, at every origin. So the rule enforced here is:

```
o' + h <= O
```

Training rows are purged back by the full horizon. At `h = 7` that discards the last week
of origins from each fit. It costs data, and it is the difference between a backtest and a
flattering number. `assert_no_future_targets` re-checks it at every single fit, and a test
asserts the check actually fires on a planted violation.

### 3. Drift detection calibrated against its own noise

Everyone quotes the same PSI thresholds: below 0.1 stable, above 0.25 significant. Those
come from credit scorecards with tens of thousands of accounts per window. Applied to a
60-row window they fire constantly, the team mutes the monitor, and a muted monitor is
worse than none — it looks like coverage.

So the threshold is **measured, not assumed**. `calibrate_threshold` repeatedly splits a
stable stretch of history into two windows of the size the monitor will really use, and
takes a high quantile of the PSI that sampling noise alone produces.

Measured on this panel at a 60-day window (`mandi-forecast drift --window 60`), the median
calibrated threshold is **1.597** against the conventional **0.25**. Comparing the last 60 days
against earlier history, **22 of 32 features exceed 0.25** while only **3 of 32** exceed their
calibrated thresholds — `roll7_max` (1.74 against a threshold of 1.64), `lag_21` (1.67 against
1.55) and `lag_28` (1.64 against 1.46), all of which are the same genuine level shift seen
through different windows.

That is the difference the calibration buys: 22 alarms become 3, and the 3 point at one real
event instead of being buried among nineteen that mean nothing. Two thirds of a feature set
alarming at once is precisely how a monitor gets switched off in week one.

### …and an alarm that has actually gone off

An 80% prediction interval is *supposed* to be wrong 20% of the time, so alerting on a
single breach produces an alert every fifth forecast. `breach_alarm` is a one-sided binomial
test instead: over a window of forecasts, breaches are Binomial(n, 1−coverage) if the model
is behaving, and the alarm fires only when that probability drops below α.

On a backtest log it fires on a small minority of windows and clusters into a couple of
distinct episodes. Overlapping windows mean one real event trips several consecutive tests,
which is why the CLI reports distinct dates rather than a window count — one episode should
not look like eight.

```bash
mandi-forecast backtest --out reports/predictions.parquet
mandi-forecast monitor --predictions reports/predictions.parquet
```

---

## Design decisions, and what each one costs

| Decision | Why | What it costs |
|---|---|---|
| **sklearn `HistGradientBoostingRegressor`, not LightGBM** | Same algorithm family (histogram-binned GBDT), native NA handling, native quantile loss, and it ships with sklearn. The point of this repo is that a reader can clone and run it. | Modestly slower; no categorical splits. At 10,000 series the arithmetic changes. |
| **Direct multi-horizon, not recursive** | One model per horizon. Recursive forecasting compounds its own error and makes day 7 depend on day 1's bias in a way the metrics table never shows. | *H* models instead of one. Upside: each horizon gets its own feature importances. |
| **Target is the log *ratio* to the naive forecast** | Predicting zero *is* the naive forecast, so the model only learns the departure from it. The baseline becomes a floor rather than a competitor. | One more concept to explain. See the before/after in the results table. |
| **Absolute-error loss on the log scale** | Fits the conditional *median*; `exp` is monotone, so the back-transform is the median on the rupee scale too — which is the MAE-optimal point forecast, matching what the metrics table reports. Squared error would fit the mean, whose back-transform is biased low. | Slightly slower convergence than squared error. |
| **Conformalized intervals (CQR)** | Two quantile regressions fitted on the data they are scored against are optimistically narrow. Measured: 67.6% coverage for a nominal 80% interval. | 20% of training rows held out for calibration (by **date**, never at random). Gets to 78.3%, not 80% — the calibration window is not exchangeable with the test window when the level moves. |
| **Closed-market days stay missing** | A forward-filled Sunday teaches the model that prices are flat on Sundays, and then the Monday lag — the one that matters, because Monday carries the weekend's arrivals — is computed against an invented number. | Missing values everywhere. GBDT handles them natively; `days_since_last_obs` carries the staleness explicitly. |
| **Festivals stored as dates, features as signed distance** | Diwali fell on 31 Oct 2024 and 20 Oct 2025. A `month` feature averages pre-Diwali and post-Diwali demand into one coefficient. "Three days before a festival" is the same feature value in every year. | A table that needs maintaining. A signed distance degrades gracefully: a date wrong by one day shifts the feature by one, where a one-hot flag is simply false on the day it matters. |
| **Partition-by-date store, manifest per partition** | Idempotency comes free — re-ingesting a day replaces its partition wholesale, so running the daily job twice cannot duplicate a row. | More small files. The manifest also catches interrupted writes, which a single big file would not. |
| **A joblib bundle with a manifest, not MLflow** | What is actually needed is: given a forecast, say which code, which data and which parameters produced it. That is a JSON manifest with the git commit, row count, date span and a feature-column hash. | No experiment-comparison UI. MLflow would add a service to a repo whose selling point is `git clone && run`, and the tracking URI would be the first thing to rot. |
| **Synthetic and live rows may never mix** | Simulated prices reaching a store of real ones would silently corrupt every number the project reports. | `Store.load()` refuses a mixed store; the serving layer refuses a bundle whose source does not match the store it is asked to serve. |

---

## What the tests actually prove

155 tests. Most are ordinary, but a few carry the project's real claims.

**`tests/test_no_leakage.py`** is the one worth reading. Every feature is *meant* to use only
information available at the forecast origin; comments saying so are worth nothing. The test
builds features from the full history, builds them again from history truncated at a cutoff,
and requires the overlapping rows to be identical — column for column, value for value, no
tolerance. Any feature that reaches forward (a centred window, a groupby over the whole
series, a fillna borrowing from later rows) makes the two disagree.

It also tests **itself**. Two deliberate leaks are planted — one that peeks a week ahead, one
that normalises by a statistic computed over train *and* test — and each must break the
assertion. That guard earned its place immediately: see the bug list below.

**`tests/test_backtest.py`** asserts the purge with a recording model that captures the dates
it was actually trained on, so the property is checked against what happened rather than what
the code intends.

**`tests/test_metrics_and_baselines.py`** includes a sanity check with teeth: at `h=7` with
period 7, `seasonal_naive` must agree with `naive` to the rupee, because the seasonal lookup
lands exactly on the origin. If the date arithmetic ever breaks, that equality breaks first.

---

## Bugs the tests caught

Listed because the interesting part of a project is not the code that worked.

1. **A safety net that could never fire.** The API client guarded against data.gov.in
   clamping the pagination offset by remembering the offsets it had *requested*. Requested
   offsets increase monotonically, so the guard was unreachable dead code wearing the costume
   of a protection. A test that mocked a clamping server never terminated. Detecting it
   requires comparing the *response*: an identical page means the server ignored the offset.

2. **A leakage test that passed by luck of the calendar.** The anti-vacuity check planted
   `shift(-1)` as a deliberate leak and asserted the frames diverged. They didn't — the
   cutoff was a Saturday and the day it reached into was a closed Sunday, so the "leaked"
   value was NA on both sides. A planted leak must reach past a market closure to be
   detectable at all. Now `shift(-7)`, plus an explicit precondition that the leak changed
   something before the test concludes anything from it.

3. **Every origin on the same weekday.** The worst bug in the project, and it produced a
   *flattering* number rather than a crash. Origins were stepped back from the grid's last
   date in multiples of 7 days, which pins every origin to one weekday. In one configuration
   that weekday was Saturday — the best trading day in the panel — and the reported margin
   over the baselines was 31%. In another the last date was a Sunday, markets are 92% shut on
   Sundays, and the backtest scored 97 rows instead of ~765 and reported **h=7 MASE of 0.141
   against 0.757 at h=5** — error falling off a cliff at a longer horizon, which is
   impossible. That impossibility is what exposed it. Origins are now drawn from days with
   real coverage and spread evenly across the whole window; the honest margin is 13%.

4. **A nominal 80% interval covering 67.6%.** Not a rounding issue: the breach alarm assumes
   the nominal rate is real, so an uncalibrated interval poisons the monitoring as well as
   the forecast. CQR takes it to 78.3% — closer, and still short, which the results section
   says out loud rather than rounding to "calibrated".

5. **A horizon scored on two rows.** Falls out of the same family: with no minimum on test
   rows, a cell could be "measured" on a handful of forecasts and reported to three decimal
   places. Cells below the minimum are now skipped and named in the run's notes.

6. **A service that crashed instead of degrading.** With no trained model on disk,
   `latest_bundle` let a raw `FileNotFoundError` escape, so the FastAPI app died at startup
   rather than reporting itself degraded. First run is the ordinary case for that path.

7. **A CI gate that refused to create the file it exists to create.** `gate --record` bailed
   out when the thresholds file was absent — which is exactly when you run it.

8. **A synthetic panel that no metric could see was wrong.** The generator used a pure
   cumulative random walk, so over six years the twelve series drifted apart without bound.
   The first forecast I actually looked at priced tomato at ₹12,295/quintal in Pune next to
   ₹360 in Solapur **on the same day** — a 34× spread for one commodity across three markets
   in one state, which is not a thing that happens.

   The uncomfortable part is that **every metric in the project was blind to it.** MASE is
   per-series and scale-free precisely so commodities at different price levels can be
   compared, and that is exactly what stopped it noticing. No test failed, no gate tripped;
   it took reading one page of output. The walk is now mean-reverting AR(1) with a
   commodity-wide common factor shared across markets, and the worst cross-market spread
   anywhere in the panel is 2.5× for onion, 1.6× for potato and soyabean, 4.6× for tomato.
   Every number above was re-measured afterwards.

---

## Data

| | |
|---|---|
| **Source** | Agmarknet daily mandi prices via `api.data.gov.in`, Government Open Data License – India |
| **Access** | Free API key. `400 Authorization field missing` with no key, `403 Key not authorised` with a wrong one — correct auth behaviour, no WAF. No `robots.txt` (404). |
| **Rate limit** | None published. This project self-limits to 5 req/sec and refuses to be configured above 10. |
| **Caveat** | `www.data.gov.in` (the portal) *is* WAF-blocked to automated clients. Only the API host is usable, which is all this needs. |

Two assumptions from the original plan did not survive contact with the source, and
`mandi-forecast probe` measures both rather than inheriting them:

- **Arrivals may not exist.** The price resource looks to carry min/max/modal price only. The
  forecast target is therefore **modal price alone** until a key proves otherwise; the
  pipeline treats arrivals as optional throughout.
- **History may not be backfillable.** The resource may serve only the current day's
  snapshot, in which case a fresh checkout has nothing to backtest on and must collect
  forward. `probe` reports which of the two is true.

That second possibility is why the **synthetic panel** exists. It is not noise: real mandi
prices are highly persistent, which is why seasonal naive is hard to beat and why any project
claiming to beat it by 40% is lying. The generator is
`log price = level + random walk + annual season + day-of-week + monsoon + festival demand +
rare shock`, with markets closed on Sundays and scattered holidays. The random walk supplies
the persistence, so naive is genuinely good; the seasonal and festival terms are the only
learnable structure, so the honest answer is "a few per cent", not "we crushed it".

**Every number in this README was produced from the synthetic panel.** They are reproducible
to the decimal — the generator is seeded and the model has a fixed `random_state`, which is
the only reason the CI gate below can exist at all — but they are not measurements of the
Indian agricultural economy, and nothing here should be read as one.

---

## CI

```yaml
- run: python -m pytest -q
- run: mandi-forecast synth --start 2023-01-01 --end 2026-06-30
- run: mandi-forecast gate
```

The gate re-measures the backtest and fails the build if MASE rises, if interval coverage
falls, or if the **margin over the best baseline** erodes past a tolerance. It gates the
margin rather than asserting "the model wins", because whether it wins depends on the horizon
mix — that is a product claim belonging in the results table with its caveats, not a boolean
in CI. Recorded numbers live in `eval/thresholds.json`.

A quality gate on a non-reproducible number is a coin toss that blocks merges at random. This
one works because the panel is seeded and the fit has a fixed `random_state` — but only up to
a point, and the first CI run on a Linux runner is what established where that point is:

- The **baselines reproduced exactly**, to all sixteen digits. They are pure pandas.
- **`overall_mase` moved 0.9%** (0.4781 → 0.4826). `HistGradientBoostingRegressor` sums floats
  in thread-dependent order, so its output shifts when the core count does. CI now pins
  `OMP_NUM_THREADS=1`.
- The gate **failed anyway**, on `margin_over_best_baseline` — because the margin is a small
  difference between two larger numbers, so a 0.9% move in one component became a 7.2% move in
  the margin. Applying the same relative tolerance to a derived difference as to its inputs is
  simply wrong; the tolerance on the margin is now scaled to the components.

So "deterministic" meant "deterministic on one machine". Worth knowing before building a merge
gate on it.

---

## What I would do next, in order

1. **Get a key and run `probe`.** Everything about the project's shape — backfill versus
   collect-forward, price-only versus price-and-arrivals — turns on what the resource
   actually serves, and that is one command away from being known instead of assumed.
2. **Re-measure on real data before touching the model.** The synthetic panel was built to
   make naive hard to beat, but it cannot reproduce the thing that actually breaks
   agricultural forecasts: export bans, MSP changes, and the 2023-style tomato spike. The
   per-commodity table is where that will show up first.
3. **Weather, as the obvious missing feature.** Monsoon phase here is *climatological* — long-
   period average onset dates, because a forecast needs a feature that exists for future
   dates. Actual rainfall would almost certainly beat it, and IMD publishes it.
4. **Tomato, specifically.** Every method in the table fails on it (best MASE 1.209). It has
   the shortest shelf life, the most violent swings, and it is the commodity a buyer most
   wants forecast. A model that worked there would be worth more than a uniform improvement
   everywhere else.
5. **Then, and only then, a better model.** Not before. On this panel the gain is variance
   reduction in hard periods rather than accuracy in normal ones, and the failures are
   per-commodity — which is a data problem before it is an algorithm problem.
