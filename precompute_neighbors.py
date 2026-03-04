"""
Precompute shot data for the KNN similar-shot lookup in the app.

Run once (fast — data only, no model training):
    python precompute_neighbors.py

Output: models/shots.parquet
"""

import os
import warnings
import numpy as np
import pandas as pd
import requests_cache
from concurrent.futures import ThreadPoolExecutor, as_completed
from statsbombpy import sb

requests_cache.uninstall_cache()


def _fetch_shots(match_id: int) -> pd.DataFrame | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            events = sb.events(match_id=match_id)
        shots = events[events["type"] == "Shot"].copy()
        if shots.empty:
            return None
        shots["match_id"] = match_id
        return shots
    except Exception:
        return None


def main():
    # ── 1. La Liga match metadata ──────────────────────────────────────────
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        competitions = sb.competitions()

    la_liga = competitions[competitions["competition_id"] == 11]
    print(f"Found {len(la_liga)} La Liga seasons.")

    all_matches = []
    for _, comp in la_liga.iterrows():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                matches = sb.matches(competition_id=11, season_id=comp["season_id"])
            matches["season_name"] = comp["season_name"]
            all_matches.append(matches)
        except Exception:
            continue

    match_df = pd.concat(all_matches, ignore_index=True)

    # statsbombpy column names vary by version — handle both
    home_col = "home_team_name" if "home_team_name" in match_df.columns else "home_team"
    away_col = "away_team_name" if "away_team_name" in match_df.columns else "away_team"

    meta_cols = ["match_id", home_col, away_col, "season_name"]
    if "match_date" in match_df.columns:
        meta_cols.append("match_date")
    match_meta = match_df[meta_cols].drop_duplicates("match_id").copy()
    match_meta.rename(columns={home_col: "home_team", away_col: "away_team"}, inplace=True)

    all_match_ids = match_meta["match_id"].tolist()
    print(f"Fetching shots from {len(all_match_ids)} matches (10 workers)...")

    # ── 2. Parallel shot fetch ─────────────────────────────────────────────
    all_shots, done = [], 0
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_fetch_shots, mid): mid for mid in all_match_ids}
        for f in as_completed(futs):
            r = f.result()
            if r is not None:
                all_shots.append(r)
            done += 1
            if done % 50 == 0:
                print(f"  {done}/{len(all_match_ids)} done...")

    raw = pd.concat(all_shots, ignore_index=True)
    print(f"Raw shots loaded: {len(raw):,}")

    # ── 3. Feature engineering (mirrors data_loader.py) ───────────────────
    GOAL_X, GOAL_Y, HW = 120.0, 40.0, 3.66

    raw["x"] = raw["location"].apply(lambda l: l[0] if isinstance(l, list) else np.nan)
    raw["y"] = raw["location"].apply(lambda l: l[1] if isinstance(l, list) else np.nan)
    raw = raw.dropna(subset=["x", "y"])

    raw["distance"] = np.sqrt((raw["x"] - GOAL_X) ** 2 + (raw["y"] - GOAL_Y) ** 2)
    dx = GOAL_X - raw["x"]
    raw["angle"] = np.abs(
        np.arctan2((GOAL_Y + HW) - raw["y"], dx) -
        np.arctan2((GOAL_Y - HW) - raw["y"], dx)
    )

    raw["body_part"]       = raw["shot_body_part"].fillna("Unknown")
    raw["shot_type_label"] = raw["shot_type"].fillna("Open Play")
    raw["outcome"]         = raw["shot_outcome"].fillna("Unknown")

    raw["is_header"]      = (raw["body_part"] == "Head").astype(int)
    raw["is_penalty"]     = (raw["shot_type_label"] == "Penalty").astype(int)
    raw["is_free_kick"]   = (raw["shot_type_label"] == "Free Kick").astype(int)
    raw["under_pressure"] = raw["under_pressure"].fillna(False).astype(int)
    raw["is_first_time"]  = raw["shot_first_time"].fillna(False).astype(int)
    raw["one_on_one"]     = raw["shot_one_on_one"].fillna(False).astype(int)
    raw["goal"]           = (raw["outcome"] == "Goal").astype(int)

    raw["player_name"] = (raw["player"].fillna("Unknown")
                          if "player" in raw.columns else "Unknown")
    raw["team_name"]   = (raw["team"].fillna("Unknown")
                          if "team" in raw.columns else "Unknown")

    # ── 4. Select and merge ────────────────────────────────────────────────
    keep = [
        "match_id", "x", "y", "distance", "angle",
        "is_header", "is_penalty", "is_free_kick",
        "under_pressure", "is_first_time", "one_on_one",
        "goal", "player_name", "team_name",
        "body_part", "shot_type_label", "outcome",
    ]
    shots = raw[[c for c in keep if c in raw.columns]].dropna(subset=["x", "y"])
    shots = shots.merge(match_meta, on="match_id", how="left")

    os.makedirs("models", exist_ok=True)
    shots.to_parquet("models/shots.parquet", index=False)
    print(f"\nSaved {len(shots):,} shots to models/shots.parquet")
    print("Done.")


if __name__ == "__main__":
    main()
