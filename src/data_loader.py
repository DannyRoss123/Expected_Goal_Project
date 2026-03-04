"""
Data loading from StatsBomb open data.
StatsBomb provides free event data via the statsbombpy library.
All data is provided by StatsBomb under their open data license.
"""

import warnings
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from statsbombpy import sb


def _fetch_shots(match_id: int) -> pd.DataFrame | None:
    """Fetch shot events for a single match. Returns None on failure."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            events = sb.events(match_id=match_id)
        shots = events[events["type"] == "Shot"]
        return shots.copy() if not shots.empty else None
    except Exception:
        return None


def load_all_shots() -> pd.DataFrame:
    """
    Pull shot events from all available La Liga seasons in StatsBomb open data.

    Uses ThreadPoolExecutor to parallelize the per-match HTTP requests —
    fetching each match's event JSON from GitHub in parallel rather than
    serially, reducing download time from ~15 min to ~2 min.

    La Liga (comp_id=11) gives ~630 matches across 18 seasons (2004–2021),
    yielding ~15k shots — enough for a well-fitted xG model.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        competitions = sb.competitions()

    la_liga = competitions[competitions["competition_id"] == 11]
    print(f"Found {len(la_liga)} La Liga seasons in StatsBomb open data.")

    # Collect all match IDs across all seasons up front
    all_match_ids = []
    for _, comp in la_liga.iterrows():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                matches = sb.matches(competition_id=11, season_id=comp["season_id"])
            all_match_ids.extend(matches["match_id"].tolist())
        except Exception:
            continue

    print(f"Fetching {len(all_match_ids)} matches in parallel (10 workers)...")

    all_shots = []
    completed = 0

    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(_fetch_shots, mid): mid for mid in all_match_ids}
        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                all_shots.append(result)
            completed += 1
            if completed % 50 == 0:
                print(f"  {completed}/{len(all_match_ids)} matches done...")

    if not all_shots:
        raise RuntimeError("No shot data found. Check statsbombpy installation.")

    df = pd.concat(all_shots, ignore_index=True)
    print(f"Loaded {len(df):,} shots from {len(all_shots)} matches.")
    return df


def extract_shot_features(raw_shots: pd.DataFrame) -> pd.DataFrame:
    """
    Parse raw StatsBomb shot events into a clean feature DataFrame.
    StatsBomb pitch: 120 x 80 yards, goal centered at (120, 40).
    """
    df = raw_shots.copy()

    # Parse location list into x, y columns
    df["x"] = df["location"].apply(lambda loc: loc[0] if isinstance(loc, list) else np.nan)
    df["y"] = df["location"].apply(lambda loc: loc[1] if isinstance(loc, list) else np.nan)

    df = df.dropna(subset=["x", "y"])

    # Geometry — goal center is at (120, 40)
    GOAL_X, GOAL_Y = 120.0, 40.0
    GOAL_HALF_WIDTH = 3.66  # half of 7.32-yard goal width in yards

    df["distance"] = np.sqrt((df["x"] - GOAL_X) ** 2 + (df["y"] - GOAL_Y) ** 2)

    # Angle subtended by the goal mouth from the shot location
    # Using arctangent formula for the angle to each post
    dx = GOAL_X - df["x"]
    dy_near = (GOAL_Y + GOAL_HALF_WIDTH) - df["y"]
    dy_far  = (GOAL_Y - GOAL_HALF_WIDTH) - df["y"]
    angle_near = np.arctan2(dy_near, dx)
    angle_far  = np.arctan2(dy_far,  dx)
    df["angle"] = np.abs(angle_near - angle_far)

    # statsbombpy returns these as flat strings (already unpacked)
    df["body_part"]  = df["shot_body_part"].fillna("Unknown")
    df["technique"]  = df["shot_technique"].fillna("Unknown")
    df["shot_type"]  = df["shot_type"].fillna("Unknown")
    df["outcome"]    = df["shot_outcome"].fillna("Unknown")

    # Binary features
    df["is_header"]     = (df["body_part"] == "Head").astype(int)
    df["is_penalty"]    = (df["shot_type"] == "Penalty").astype(int)
    df["is_free_kick"]  = (df["shot_type"] == "Free Kick").astype(int)
    df["under_pressure"]= df["under_pressure"].fillna(False).astype(int)
    df["is_first_time"] = df["shot_first_time"].fillna(False).astype(int)
    df["one_on_one"]    = df["shot_one_on_one"].fillna(False).astype(int)

    # Target: 1 = Goal, 0 = everything else
    df["goal"] = (df["outcome"] == "Goal").astype(int)

    feature_cols = [
        "x", "y", "distance", "angle",
        "is_header", "is_penalty", "is_free_kick",
        "under_pressure", "is_first_time", "one_on_one",
        "goal"
    ]

    clean = df[feature_cols].dropna()
    print(f"Cleaned dataset: {len(clean):,} shots | {clean['goal'].sum():,} goals ({clean['goal'].mean()*100:.1f}%)")
    return clean
