# F1 Race Pace & Tyre Wear Predictor

A reproducible machine learning pipeline using Formula 1 timing, stint, and weather data from the free **OpenF1 API** to isolate clean-air race laps, apply a fuel-load adjustment, and predict **fuel-adjusted race lap times** across dry tyre compounds—with **no F1 account or API key required**.

> **Scope note:** This model predicts **fuel-adjusted race lap time** (overall clean-air race pace given team, compound, tyre age, and track temperature), rather than directly isolating pure compound-specific tyre degradation rates. See [Methodology & Limitations](#methodology--limitations) for details.

![Fuel-Adjusted Lap Time Curves](assets/degradation_curves.png)

## Why This Project?

Raw F1 lap times mix several competing effects: cars get faster as fuel burns off, slower as tyres wear out, slower in dirty air behind another car, and dramatically slower under Safety Cars or pit stops. This project builds a clean preprocessing and modeling pipeline to filter out race-disruption noise, normalize lap times for fuel burn, and benchmark regression models on unseen driver stints.

## Key Engineering Highlights

- **Zero-Auth Data Pipeline (OpenF1):** Pulls historical race data (2023 onward) directly from OpenF1's public REST endpoints (`sessions`, `laps`, `stints`, `pit`, `drivers`, `weather`) with automatic local JSON caching and rate-limit handling, so anyone can clone and run the project without paid credentials.
- **Clean Telemetry Filtering:** Computes dirty-air gaps (`< 1.0s` behind the car ahead) across the full race before dropping Lap 1 (standing start), pit-in/pit-out laps, wet compounds, and slow outliers (`> 1.07x` fastest dry lap, removing Safety Car, VSC, and yellow-flag laps).
- **Fuel-Load Normalization:** Subtracts remaining fuel-weight penalty (`(total_laps - LapNumber) * 0.03s`) to adjust lap times toward an empty-tank baseline.
- **Leak-Free Validation:** Uses `GroupKFold` grouped by `StintId` (`Driver_Stint`) so consecutive laps from the same stint never appear in both training and test splits.
- **Production-Ready `scikit-learn` Pipelines:** Encapsulates feature scaling and `OneHotEncoder(handle_unknown="ignore")` inside reusable pipelines and benchmarks Ridge Regression, Random Forest, and HistGradientBoosting.

## Quick Start

### 1. Clone and install dependencies

```bash
git clone https://github.com/SangwanAbhay/f1-race-pace-predictor.git
cd f1-race-pace-predictor
python -m venv .venv

# Activate virtual environment:
# macOS / Linux:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
# Evaluate models on a race (2023 onward)
python cli.py --year 2024 --race "Bahrain" --session R

# Evaluate and save a lap-time curve plot
python cli.py --year 2024 --race "Bahrain" --save-plot assets/degradation_curves.png
```

## Sample Results (2024 Bahrain GP)

Evaluated with 5-fold `GroupKFold` across **59 unseen driver stints** (**826 clean-air laps**; only `SOFT` and `HARD` compounds were raced):

| Model | MAE (s) | MAE Std (s) | RMSE (s) | R² |
| :--- | :---: | :---: | :---: | :---: |
| **Ridge (Linear Baseline)** | **0.304** | **0.024** | **0.409** | **0.784** |
| HistGradientBoosting | 0.362 | 0.044 | 0.480 | 0.698 |
| Random Forest | 0.431 | 0.061 | 0.560 | 0.582 |

**Key takeaway:** Ridge Regression achieved the lowest error (`MAE = 0.304s ± 0.024s`, `R² = 0.784`) when generalizing to unseen stints, outperforming both tree ensembles which overfit stint-level noise on a single-race dataset. Because the target is fuel-adjusted lap time across the whole grid, a meaningful share of the explained variance (`R²`) reflects team-to-team car performance alongside tyre life and compound offsets.

## Methodology & Limitations

- **Race Pace vs. Pure Tyre Degradation:** The model predicts fuel-adjusted lap time (`AdjustedLapTime`) rather than lap-time loss relative to stint start. In addition, the winning Ridge model uses additive features without a `TyreLife × Compound` interaction term, meaning it fits a single shared tyre-age slope across compounds (parallel curves) rather than separate wear rates per compound.
- **Fuel Penalty Heuristic:** The default `0.03s/lap` adjustment is a simplified baseline (configurable via `--fuel-penalty`). At high-consumption circuits like Bahrain, real fuel burn is closer to `~0.05–0.06s/lap`, so `0.03s/lap` can under-correct fuel loss and make tyre degradation slopes appear flatter.
- **Track Evolution:** As rubber is laid down over a race, grip improves independently of tyre wear. Including `LapNumber` or session-level track evolution features is a natural next step.
- **Data Availability:** OpenF1 provides free, unauthenticated access to historical F1 sessions from **2023 onward** (up to 3 requests/second). Free access may pause temporarily while a live F1 session is in progress; local disk caching in `data/cache/` prevents redundant API calls after the first run.
- **DRS Effects:** Filtering out laps within `1.0s` of the car ahead largely removes DRS-assisted laps, since DRS is only enabled within a 1-second detection gap.

## Future Improvements

- [ ] Predict stint-relative lap-time loss (`DeltaLapTime`) instead of raw lap time to isolate pure tyre degradation from team pace.
- [ ] Add `TyreLife × Compound` interaction terms and non-linear wear features (`TyreLife²`) so each compound learns an independent degradation curve.
- [ ] Add circuit-specific fuel burn coefficients and track evolution terms.

## Tech Stack

- **Data:** OpenF1 REST API, Requests, pandas, NumPy
- **Modeling:** scikit-learn
- **Visualization:** Matplotlib