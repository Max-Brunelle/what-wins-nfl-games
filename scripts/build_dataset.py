"""Build the cleaned team-game table from raw nflverse files.

Input : data/raw/play_by_play_{season}.parquet, data/raw/games.csv
Output: data/cleaned/team_games_2022_2025.csv

One row per team per regular-season game (ties dropped). Each stat is
computed for the team's offense, then expressed as a differential:
stat_diff = team value - opponent value in the same game.

Run from the project root:  python scripts/build_dataset.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEASONS = [2022, 2023, 2024, 2025]
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_PATH = ROOT / "data" / "cleaned" / "team_games_2022_2025.csv"

PBP_COLS = [
    "game_id", "season", "season_type", "posteam", "defteam", "play_type",
    "pass", "rush", "qb_dropback", "epa", "success", "yards_gained", "sack",
    "interception", "fumble_lost", "third_down_converted", "third_down_failed",
    "penalty", "penalty_team", "penalty_yards", "two_point_attempt", "wp",
    "half_seconds_remaining",
]

# Stats that get a team-minus-opponent differential
STATS = [
    "epa_dropback", "epa_rush", "success_rate", "explosive_rate", "sack_rate",
    "turnovers", "third_down_rate", "penalty_yards",
    "pass_rate", "pass_rate_neutral", "epa_rush_neutral",
]


def load_pbp():
    frames = [pd.read_parquet(RAW_DIR / f"play_by_play_{s}.parquet", columns=PBP_COLS)
              for s in SEASONS]
    pbp = pd.concat(frames, ignore_index=True)
    return pbp[pbp["season_type"] == "REG"]


def offense_stats(plays):
    """Per-game offensive efficiency stats from scrimmage plays."""
    p = plays.copy()
    p["is_dropback"] = p["qb_dropback"] == 1
    p["is_designed_rush"] = (p["rush"] == 1) & ~p["is_dropback"]
    p["epa_db"] = p["epa"].where(p["is_dropback"])
    p["epa_ru"] = p["epa"].where(p["is_designed_rush"])
    p["sack_db"] = p["sack"].where(p["is_dropback"])
    p["explosive"] = (((p["pass"] == 1) & (p["yards_gained"] >= 20))
                      | ((p["rush"] == 1) & (p["yards_gained"] >= 10))).astype(int)
    out = p.groupby(["game_id", "posteam"]).agg(
        epa_dropback=("epa_db", "mean"),
        epa_rush=("epa_ru", "mean"),
        success_rate=("success", "mean"),
        explosive_rate=("explosive", "mean"),
        sack_rate=("sack_db", "mean"),
        pass_rate=("qb_dropback", "mean"),
        plays=("epa", "size"),
    )
    return out.reset_index().rename(columns={"posteam": "team"})


def neutral_stats(plays):
    """Play-calling and rushing in neutral game states (removes game-script bias)."""
    p = plays[plays["wp"].between(0.2, 0.8) & (plays["half_seconds_remaining"] > 120)].copy()
    p["epa_ru"] = p["epa"].where((p["rush"] == 1) & (p["qb_dropback"] == 0))
    out = p.groupby(["game_id", "posteam"]).agg(
        pass_rate_neutral=("qb_dropback", "mean"),
        epa_rush_neutral=("epa_ru", "mean"),
        plays_neutral=("epa", "size"),
    )
    return out.reset_index().rename(columns={"posteam": "team"})


def situational_stats(pbp):
    """Turnovers and third downs (all plays) and penalty yards (by penalized team)."""
    sit = pbp.groupby(["game_id", "posteam"]).agg(
        interceptions=("interception", "sum"),
        fumbles_lost=("fumble_lost", "sum"),
        third_conv=("third_down_converted", "sum"),
        third_fail=("third_down_failed", "sum"),
    ).reset_index().rename(columns={"posteam": "team"})
    sit["turnovers"] = sit["interceptions"] + sit["fumbles_lost"]
    sit["third_down_rate"] = sit["third_conv"] / (sit["third_conv"] + sit["third_fail"])

    pen = (pbp[pbp["penalty"] == 1]
           .groupby(["game_id", "penalty_team"])["penalty_yards"].sum()
           .reset_index().rename(columns={"penalty_team": "team"}))
    sit = sit.merge(pen, on=["game_id", "team"], how="left")
    sit["penalty_yards"] = sit["penalty_yards"].fillna(0)
    return sit[["game_id", "team", "turnovers", "third_down_rate", "penalty_yards"]]


def add_differentials(df):
    opp_cols = ["team", "plays_neutral"] + STATS
    opp = df[["game_id"] + opp_cols].rename(columns={c: f"{c}_opp" for c in opp_cols})
    m = df.merge(opp, on="game_id")
    m = m[m["team"] != m["team_opp"]].copy()
    for s in STATS:
        m[f"{s}_diff"] = m[s] - m[f"{s}_opp"]
    return m.rename(columns={"team_opp": "opponent"})


def add_outcome_and_context(m):
    games = pd.read_csv(RAW_DIR / "games.csv")
    games = games[games["season"].isin(SEASONS) & (games["game_type"] == "REG")]
    keep = ["game_id", "season", "week", "home_team", "away_team", "home_score",
            "away_score", "home_rest", "away_rest", "div_game", "roof", "spread_line"]
    m = m.merge(games[keep], on="game_id", how="inner")
    home = m["team"] == m["home_team"]
    m["is_home"] = home.astype(int)
    m["points"] = np.where(home, m["home_score"], m["away_score"])
    m["points_opp"] = np.where(home, m["away_score"], m["home_score"])
    m["margin"] = m["points"] - m["points_opp"]
    m = m[m["margin"] != 0].copy()  # drop ties
    m["win"] = (m["margin"] > 0).astype(int)
    home = m["team"] == m["home_team"]
    m["rest_diff"] = np.where(home, m["home_rest"] - m["away_rest"],
                              m["away_rest"] - m["home_rest"])
    # spread_line is from the home team's perspective (positive = home favored)
    m["spread_team"] = np.where(home, m["spread_line"], -m["spread_line"])
    return m


def main():
    pbp = load_pbp()
    plays = pbp[pbp["play_type"].isin(["pass", "run"]) & pbp["epa"].notna()
                & (pbp["two_point_attempt"] == 0)]

    df = (offense_stats(plays)
          .merge(neutral_stats(plays), on=["game_id", "team"], how="left")
          .merge(situational_stats(pbp), on=["game_id", "team"], how="left"))
    m = add_outcome_and_context(add_differentials(df))

    cols = (["season", "week", "game_id", "team", "opponent", "is_home", "div_game",
             "roof", "rest_diff", "spread_team", "win", "margin", "points", "points_opp",
             "plays", "plays_neutral", "plays_neutral_opp"]
            + STATS + [f"{s}_opp" for s in STATS] + [f"{s}_diff" for s in STATS])
    m = m[cols].sort_values(["season", "week", "game_id", "team"])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(m):,} rows x {len(cols)} columns to {OUT_PATH}")


if __name__ == "__main__":
    main()
