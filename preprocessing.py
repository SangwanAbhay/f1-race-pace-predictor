from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import requests

logger = logging.getLogger(__name__)

OPENF1_BASE_URL = "https://api.openf1.org/v1"
DRY_COMPOUNDS: tuple[str, ...] = ("SOFT", "MEDIUM", "HARD")
DEFAULT_FUEL_PENALTY_SEC: float = 0.03
DEFAULT_DIRTY_AIR_SEC: float = 1.0
DEFAULT_QUICKLAP_THRESHOLD: float = 1.07

SESSION_ALIASES: dict[str, str] = {
    "R": "Race",
    "S": "Sprint",
    "Q": "Qualifying",
    "SQ": "Sprint Qualifying",
    "FP1": "Practice 1",
    "FP2": "Practice 2",
    "FP3": "Practice 3",
}


@dataclass
class RaceSession:
    """Lightweight container holding raw OpenF1 tables for a single session."""

    year: int
    session_key: int
    event: dict[str, str]
    laps: pd.DataFrame
    stints: pd.DataFrame
    pits: pd.DataFrame
    drivers: pd.DataFrame
    weather: pd.DataFrame


def _fetch_openf1(
    endpoint: str,
    params: dict[str, Any],
    cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch JSON from OpenF1 with optional disk caching and polite rate limiting."""
    if cache_path and cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    response = requests.get(
        f"{OPENF1_BASE_URL}/{endpoint}",
        params=params,
        timeout=30,
    )
    if response.status_code == 429:
        raise RuntimeError(
            "OpenF1 rate limit reached (3 req/s free tier). Wait a few seconds and retry."
        )
    if response.status_code in (401, 403):
        raise RuntimeError(
            "OpenF1 temporarily restricts free API access while a live F1 session is active. "
            "Try again after the live session ends."
        )
    response.raise_for_status()
    data = response.json()

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(data), encoding="utf-8")

    # Stay well below OpenF1's 3 requests/second free tier limit
    time.sleep(0.4)
    return data


def _resolve_session_metadata(
    year: int,
    race: int | str,
    session_type: str,
    cache_dir: Path,
) -> dict[str, Any]:
    """Find the matching OpenF1 session record by round number or race name."""
    if year < 2023:
        raise ValueError(
            f"OpenF1 historical data starts in 2023 (requested year={year}). "
            "Please choose 2023 or later."
        )

    session_name = SESSION_ALIASES.get(session_type.upper(), session_type)
    sessions = _fetch_openf1(
        "sessions",
        {"year": year, "session_name": session_name},
        cache_path=cache_dir / f"sessions_{year}_{session_name.replace(' ', '_')}.json",
    )

    # Keep non-cancelled sessions in chronological order
    valid_sessions = [
        s for s in sessions if not s.get("is_cancelled", False)
    ]
    valid_sessions.sort(key=lambda s: s.get("date_start", ""))

    if not valid_sessions:
        raise ValueError(f"No '{session_name}' sessions found for {year}.")

    if isinstance(race, int):
        if race < 1 or race > len(valid_sessions):
            raise ValueError(
                f"Round {race} out of range for {year} (1–{len(valid_sessions)})."
            )
        return valid_sessions[race - 1]

    query = race.strip().lower()
    for s in valid_sessions:
        haystack = " ".join(
            str(s.get(field, ""))
            for field in ("country_name", "location", "circuit_short_name")
        ).lower()
        if query in haystack:
            return s

    available = ", ".join(s.get("country_name", "Unknown") for s in valid_sessions)
    raise ValueError(
        f"Could not match race '{race}' in {year}. Available: {available}"
    )


def load_race_session(
    year: int,
    race: int | str,
    session_type: str = "R",
    cache_dir: str | Path = "data/cache",
) -> RaceSession:
    """Download (or load from local cache) all OpenF1 tables needed for a session."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    meta = _resolve_session_metadata(year, race, session_type, cache_path)
    session_key = int(meta["session_key"])
    session_cache = cache_path / f"openf1_{session_key}"

    laps_raw = _fetch_openf1(
        "laps", {"session_key": session_key}, session_cache / "laps.json"
    )
    stints_raw = _fetch_openf1(
        "stints", {"session_key": session_key}, session_cache / "stints.json"
    )
    pits_raw = _fetch_openf1(
        "pit", {"session_key": session_key}, session_cache / "pit.json"
    )
    drivers_raw = _fetch_openf1(
        "drivers", {"session_key": session_key}, session_cache / "drivers.json"
    )
    weather_raw = _fetch_openf1(
        "weather", {"session_key": session_key}, session_cache / "weather.json"
    )

    country = meta.get("country_name", str(race))
    location = meta.get("location", "")
    event_name = f"{country} Grand Prix" if country else location

    return RaceSession(
        year=year,
        session_key=session_key,
        event={"EventName": event_name},
        laps=pd.DataFrame(laps_raw),
        stints=pd.DataFrame(stints_raw),
        pits=pd.DataFrame(pits_raw),
        drivers=pd.DataFrame(drivers_raw),
        weather=pd.DataFrame(weather_raw),
    )


def _compute_clean_air_flags(
    all_laps: pd.DataFrame,
    dirty_air_threshold: float,
) -> pd.DataFrame:
    """Flag laps where a driver crossed the line at least `dirty_air_threshold` behind the car ahead."""
    ordered = (
        all_laps[["driver_number", "lap_number", "LapEndTime"]]
        .dropna(subset=["driver_number", "lap_number", "LapEndTime"])
        .sort_values(by=["lap_number", "LapEndTime"])
        .copy()
    )
    ordered["GapToAhead"] = (
        ordered.groupby("lap_number")["LapEndTime"].diff().dt.total_seconds()
    )
    ordered["IsCleanAir"] = ordered["GapToAhead"].isna() | (
        ordered["GapToAhead"] >= dirty_air_threshold
    )
    return ordered[["driver_number", "lap_number", "IsCleanAir"]]


def apply_fuel_adjustment(
    df: pd.DataFrame,
    total_laps: int,
    fuel_penalty_per_lap: float = DEFAULT_FUEL_PENALTY_SEC,
) -> pd.DataFrame:
    """Normalize lap times to an empty-fuel-tank baseline by subtracting remaining fuel load."""
    result = df.copy()
    remaining_laps = (total_laps - result["LapNumber"]).clip(lower=0)
    result["AdjustedLapTime"] = result["LapTimeSeconds"] - (
        remaining_laps * fuel_penalty_per_lap
    )
    return result


def clean_session_laps(
    session: RaceSession,
    fuel_penalty_per_lap: float = DEFAULT_FUEL_PENALTY_SEC,
    dirty_air_threshold: float = DEFAULT_DIRTY_AIR_SEC,
    quicklap_threshold: float = DEFAULT_QUICKLAP_THRESHOLD,
) -> pd.DataFrame:
    """Filter green-flag, clean-air dry laps, apply fuel correction, and merge track temperature."""
    if session.laps.empty or session.stints.empty:
        return pd.DataFrame()

    laps = session.laps.copy()
    laps["date_start"] = pd.to_datetime(laps["date_start"], format="ISO8601", utc=True)
    laps["lap_duration"] = pd.to_numeric(laps["lap_duration"], errors="coerce")
    laps["LapEndTime"] = laps["date_start"] + pd.to_timedelta(
        laps["lap_duration"], unit="s"
    )

    total_laps = int(laps["lap_number"].max())

    # 1. Compute clean-air flags across ALL laps before dropping slow/pit laps
    clean_air_flags = _compute_clean_air_flags(laps, dirty_air_threshold)

    # 2. Drop Lap 1 (standing start), pit-out laps, pit-in laps, and missing durations
    filtered = laps.dropna(subset=["lap_duration", "date_start"]).copy()
    filtered = filtered[filtered["lap_number"] > 1]

    if "is_pit_out_lap" in filtered.columns:
        filtered = filtered[~filtered["is_pit_out_lap"].fillna(False)]

    if not session.pits.empty and {"driver_number", "lap_number"}.issubset(
        session.pits.columns
    ):
        pit_in_laps = session.pits[["driver_number", "lap_number"]].drop_duplicates()
        pit_in_laps["is_pit_in"] = True
        filtered = filtered.merge(
            pit_in_laps, on=["driver_number", "lap_number"], how="left"
        )
        filtered = filtered[filtered["is_pit_in"].isna()].drop(columns=["is_pit_in"])

    # 3. Attach tyre stint metadata (Compound, Stint, TyreLife)
    stints = session.stints[
        ["driver_number", "stint_number", "compound", "lap_start", "lap_end", "tyre_age_at_start"]
    ].copy()
    stints["lap_end"] = stints["lap_end"].fillna(total_laps)
    stints["tyre_age_at_start"] = stints["tyre_age_at_start"].fillna(0)

    merged = filtered.merge(stints, on="driver_number", how="inner")
    merged = merged[
        (merged["lap_number"] >= merged["lap_start"])
        & (merged["lap_number"] <= merged["lap_end"])
    ].copy()

    merged["Compound"] = merged["compound"].astype(str).str.upper()
    merged = merged[merged["Compound"].isin(DRY_COMPOUNDS)]
    if merged.empty:
        logger.warning("No valid dry compound laps found for session.")
        return pd.DataFrame()

    merged["TyreLife"] = (
        merged["tyre_age_at_start"] + (merged["lap_number"] - merged["lap_start"]) + 1
    )

    # 4. Filter quick laps (removes Safety Car, VSC, yellow-flag, and traffic-ruined laps)
    fastest_lap = merged["lap_duration"].min()
    merged = merged[merged["lap_duration"] <= fastest_lap * quicklap_threshold].copy()

    # 5. Remove dirty-air laps
    merged = merged.merge(clean_air_flags, on=["driver_number", "lap_number"], how="inner")
    merged = merged[merged["IsCleanAir"]].drop(columns=["IsCleanAir"])
    if merged.empty:
        return pd.DataFrame()

    # 6. Attach Driver acronym and Team name
    drivers = (
        session.drivers[["driver_number", "name_acronym", "team_name"]]
        .drop_duplicates(subset=["driver_number"])
        .rename(columns={"name_acronym": "Driver", "team_name": "Team"})
    )
    merged = merged.merge(drivers, on="driver_number", how="left")

    # 7. Standardize column names to match modeling.py and cli.py
    result = merged.rename(
        columns={
            "stint_number": "Stint",
            "lap_number": "LapNumber",
            "date_start": "Time",
            "lap_duration": "LapTimeSeconds",
        }
    )[
        ["Driver", "Team", "Stint", "LapNumber", "Time", "LapTimeSeconds", "TyreLife", "Compound"]
    ].dropna()

    # 8. Apply fuel-burn adjustment
    result = apply_fuel_adjustment(
        result,
        total_laps=total_laps,
        fuel_penalty_per_lap=fuel_penalty_per_lap,
    )

    # 9. Merge nearest TrackTemp reading by UTC timestamp
    if not session.weather.empty and {"date", "track_temperature"}.issubset(
        session.weather.columns
    ):
        weather = session.weather[["date", "track_temperature"]].dropna().copy()
        weather["Time"] = pd.to_datetime(weather["date"], format="ISO8601", utc=True)
        weather = weather.rename(columns={"track_temperature": "TrackTemp"})[
            ["Time", "TrackTemp"]
        ].sort_values("Time")

        result = pd.merge_asof(
            result.sort_values("Time"),
            weather,
            on="Time",
            direction="nearest",
        )
    else:
        result["TrackTemp"] = 30.0

    # 10. Create unique stint identifier for leak-free GroupKFold validation
    result["StintId"] = (
        result["Driver"].astype(str) + "_" + result["Stint"].astype(int).astype(str)
    )

    return result.reset_index(drop=True)    