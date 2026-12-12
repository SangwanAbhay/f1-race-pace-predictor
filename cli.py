from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from modeling import (
    format_evaluation_table,
    predict_degradation_curves,
    train_and_evaluate,
)
from preprocessing import (
    DEFAULT_DIRTY_AIR_SEC,
    DEFAULT_FUEL_PENALTY_SEC,
    DEFAULT_QUICKLAP_THRESHOLD,
    DRY_COMPOUNDS,
    clean_session_laps,
    load_race_session,
)

COMPOUND_COLORS: dict[str, str] = {
    "SOFT": "#E10600",
    "MEDIUM": "#FFD12E",
    "HARD": "#555555",
}


def _parse_race_arg(value: str) -> int | str:
    """Convert numeric round arguments (e.g., '21') to int while keeping names as str."""
    return int(value) if value.isdigit() else value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="f1-tyre-deg",
        description="Model F1 tyre degradation from FastF1 race timing and weather data.",
    )
    parser.add_argument(
        "--year",
        type=int,
        required=True,
        help="Championship season year (e.g., 2024).",
    )
    parser.add_argument(
        "--race",
        type=_parse_race_arg,
        required=True,
        help="Grand Prix name or round number (e.g., 'Bahrain' or 1).",
    )
    parser.add_argument(
        "--session",
        type=str,
        default="R",
        help="FastF1 session identifier (default: R for Race).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/cache"),
        help="Directory for FastF1 session cache (default: data/cache).",
    )
    parser.add_argument(
        "--fuel-penalty",
        type=float,
        default=DEFAULT_FUEL_PENALTY_SEC,
        help=f"Fuel load lap-time cost in seconds/lap (default: {DEFAULT_FUEL_PENALTY_SEC}).",
    )
    parser.add_argument(
        "--dirty-air",
        type=float,
        default=DEFAULT_DIRTY_AIR_SEC,
        help=f"Minimum gap to car ahead in seconds for clean air (default: {DEFAULT_DIRTY_AIR_SEC}).",
    )
    parser.add_argument(
        "--quicklap-threshold",
        type=float,
        default=DEFAULT_QUICKLAP_THRESHOLD,
        help=f"FastF1 quick-lap multiplier threshold (default: {DEFAULT_QUICKLAP_THRESHOLD}).",
    )
    parser.add_argument(
        "--splits",
        type=int,
        default=5,
        help="Number of GroupKFold cross-validation splits (default: 5).",
    )
    parser.add_argument(
        "--team",
        type=str,
        default=None,
        help="Team name for predicted degradation curves (defaults to most represented team).",
    )
    parser.add_argument(
        "--save-plot",
        type=Path,
        default=None,
        help="Optional output path to save a degradation curve PNG (e.g., assets/degradation_curves.png).",
    )
    return parser


def save_degradation_plot(
    cleaned_df: pd.DataFrame,
    curves_df: pd.DataFrame,
    event_name: str,
    year: int,
    team: str,
    model_name: str,
    output_path: Path,
) -> None:
    """Plot fuel-adjusted laps alongside predicted tyre degradation curves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    team_laps = cleaned_df[cleaned_df["Team"] == team]

    fig, ax = plt.subplots(figsize=(10, 6))

    for compound in DRY_COMPOUNDS:
        curve_subset = curves_df[curves_df["Compound"] == compound]
        if curve_subset.empty:
            continue

        color = COMPOUND_COLORS.get(compound, "#1F77B4")
        actual_subset = team_laps[team_laps["Compound"] == compound]

        if not actual_subset.empty:
            ax.scatter(
                actual_subset["TyreLife"],
                actual_subset["AdjustedLapTime"],
                color=color,
                alpha=0.45,
                s=35,
                label=f"{compound} (actual)",
            )

        ax.plot(
            curve_subset["TyreLife"],
            curve_subset["PredictedLapTime"],
            color=color,
            linewidth=2.5,
            label=f"{compound} (predicted)",
        )

    ax.set_title(
        f"{year} {event_name} — Tyre Degradation Curves ({team})\nModel: {model_name}",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Tyre Life (Laps)")
    ax.set_ylabel("Fuel-Adjusted Lap Time (s)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    print(f"Loading {args.year} {args.race} ({args.session})...")
    session = load_race_session(
        year=args.year,
        race=args.race,
        session_type=args.session,
        cache_dir=args.cache_dir,
    )

    cleaned_df = clean_session_laps(
        session=session,
        fuel_penalty_per_lap=args.fuel_penalty,
        dirty_air_threshold=args.dirty_air,
        quicklap_threshold=args.quicklap_threshold,
    )

    if cleaned_df.empty:
        print("No valid dry, clean-air laps found (e.g., full wet race). Exiting.")
        return 1

    event_name = session.event.get("EventName", str(args.race))
    n_laps = len(cleaned_df)
    n_stints = cleaned_df["StintId"].nunique()
    present_compounds = tuple(
        c for c in DRY_COMPOUNDS if c in set(cleaned_df["Compound"].unique())
    )

    print(f"\nSession: {args.year} {event_name}")
    print(f"Cleaned dataset: {n_laps} laps across {n_stints} stints")
    print(f"Compounds found: {', '.join(present_compounds)}\n")

    results = train_and_evaluate(cleaned_df, n_splits=args.splits)
    summary_table = format_evaluation_table(results)

    print("--- Cross-Validation Results (GroupKFold by Stint) ---")
    print(summary_table.to_string(index=False))

    best_model = results[0]
    print(
        f"\nBest model: {best_model.name} "
        f"(MAE = {best_model.mae_mean:.3f}s ± {best_model.mae_std:.3f}s, "
        f"R² = {best_model.r2_mean:.3f})"
    )

    if args.save_plot is not None:
        available_teams = cleaned_df["Team"].value_counts()
        selected_team = args.team if args.team in available_teams.index else available_teams.index[0]

        if args.team and args.team not in available_teams.index:
            print(
                f"Warning: Team '{args.team}' not found in cleaned data. "
                f"Falling back to '{selected_team}'."
            )

        median_temp = float(cleaned_df["TrackTemp"].median())
        max_life = int(min(cleaned_df["TyreLife"].max(), 30))

        curves = predict_degradation_curves(
            pipeline=best_model.pipeline,
            team=selected_team,
            track_temp=median_temp,
            compounds=present_compounds,
            max_tyre_life=max_life,
        )
        save_degradation_plot(
            cleaned_df=cleaned_df,
            curves_df=curves,
            event_name=event_name,
            year=args.year,
            team=selected_team,
            model_name=best_model.name,
            output_path=args.save_plot,
        )
        print(f"Saved degradation curve plot to: {args.save_plot}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())