from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES: list[str] = ["TyreLife", "TrackTemp"]
CATEGORICAL_FEATURES: list[str] = ["Compound", "Team"]
TARGET_COL: str = "AdjustedLapTime"
GROUP_COL: str = "StintId"


@dataclass
class ModelEvaluation:
    name: str
    mae_mean: float
    mae_std: float
    rmse_mean: float
    r2_mean: float
    pipeline: Pipeline


def build_preprocessor() -> ColumnTransformer:
    """Encode categorical features safely and scale numerical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def build_candidate_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Return a dictionary of baseline and non-linear regression pipelines."""
    estimators = {
        "Ridge (Linear Baseline)": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=3,
            random_state=random_state,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_depth=6,
            learning_rate=0.05,
            random_state=random_state,
        ),
    }

    return {
        name: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )
        for name, estimator in estimators.items()
    }


def train_and_evaluate(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[ModelEvaluation]:
    """Evaluate models with GroupKFold on StintId and fit each pipeline on the full dataset."""
    required = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COL, GROUP_COL]
    data = df.dropna(subset=required).copy()
    if data.empty:
        raise ValueError("Input DataFrame has no valid rows for training.")

    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = data[TARGET_COL]
    groups = data[GROUP_COL]

    actual_splits = min(n_splits, groups.nunique())
    if actual_splits < 2:
        raise ValueError("Need at least 2 distinct stints for grouped cross-validation.")

    cv = GroupKFold(n_splits=actual_splits)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    results: list[ModelEvaluation] = []
    for name, pipeline in build_candidate_models(random_state).items():
        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            groups=groups,
            scoring=scoring,
            n_jobs=-1,
        )
        # Fit on all cleaned data for downstream inference and curve plotting
        pipeline.fit(X, y)

        results.append(
            ModelEvaluation(
                name=name,
                mae_mean=float(-np.mean(scores["test_mae"])),
                mae_std=float(np.std(scores["test_mae"])),
                rmse_mean=float(-np.mean(scores["test_rmse"])),
                r2_mean=float(np.mean(scores["test_r2"])),
                pipeline=pipeline,
            )
        )

    # Sort best-to-worst by lowest Mean Absolute Error
    return sorted(results, key=lambda r: r.mae_mean)


def format_evaluation_table(results: list[ModelEvaluation]) -> pd.DataFrame:
    """Convert evaluation results into a clean summary DataFrame."""
    return pd.DataFrame(
        [
            {
                "Model": r.name,
                "MAE (s)": round(r.mae_mean, 3),
                "MAE Std (s)": round(r.mae_std, 3),
                "RMSE (s)": round(r.rmse_mean, 3),
                "R²": round(r.r2_mean, 3),
            }
            for r in results
        ]
    )


def predict_degradation_curves(
    pipeline: Pipeline,
    team: str,
    track_temp: float,
    compounds: tuple[str, ...] = ("SOFT", "MEDIUM", "HARD"),
    max_tyre_life: int = 25,
) -> pd.DataFrame:
    """Generate predicted fuel-adjusted lap times across tyre age for plotting."""
    grid = pd.DataFrame(
        [
            {
                "TyreLife": lap,
                "TrackTemp": track_temp,
                "Compound": compound,
                "Team": team,
            }
            for compound in compounds
            for lap in range(1, max_tyre_life + 1)
        ]
    )
    grid["PredictedLapTime"] = pipeline.predict(grid)
    return grid