"""Build the data files loaded by the website's interactive pages.

Input : data/cleaned/team_games_2022_2025.csv and data/raw/play_by_play_{season}.parquet
Output: docs/data/team_games.json      one row per team per game (docs/dashboard.html)
        docs/data/team_seasons.json    one row per team per season (docs/story.html)
        docs/data/patriots_stats.json  numbers quoted in docs/story.html

Run from the project root:  python scripts/build_site_data.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEANED = ROOT / "data" / "cleaned" / "team_games_2022_2025.csv"
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "docs" / "data"

SEASONS = [2022, 2023, 2024, 2025]
FOCUS = "NE"
FOCUS_QB = "D.Maye"

GAME_COLS = [
    "season", "week", "game_id", "team", "opponent", "is_home", "win", "margin",
    "epa_dropback_diff", "turnovers_diff",
]


def ordinal(n):
    n = int(n)
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def team_games(cleaned):
    """Team-game rows for the dashboard."""
    df = cleaned[GAME_COLS].copy()
    # Turnover margin is an integer, so points stack on top of each other.
    # A small fixed jitter (seeded, so it never changes between runs) spreads them out.
    rng = np.random.default_rng(4283)
    df["turnovers_jitter"] = df["turnovers_diff"] + rng.uniform(-0.3, 0.3, len(df))
    df["outcome"] = np.where(df["win"] == 1, "Win", "Loss")
    df["season"] = df["season"].astype(str)
    num = df.select_dtypes("number").columns
    df[num] = df[num].round(4)
    return df


def team_seasons(cleaned):
    """One row per team-season: win %, passing edge, turnover edge, and offensive
    EPA per dropback on all plays and on neutral (close-game) plays."""
    ts = cleaned.groupby(["season", "team"]).agg(
        wins=("win", "sum"), games=("win", "size"),
        pass_edge=("epa_dropback_diff", "mean"),
        to_edge=("turnovers_diff", "mean"),
    ).reset_index()
    ts["losses"] = ts["games"] - ts["wins"]
    ts["win_pct"] = ts["wins"] / ts["games"]

    cols = ["season", "season_type", "posteam", "passer_player_name", "play_type",
            "qb_dropback", "epa", "two_point_attempt", "wp", "half_seconds_remaining"]
    pbp = pd.concat([pd.read_parquet(RAW_DIR / f"play_by_play_{s}.parquet", columns=cols)
                     for s in SEASONS], ignore_index=True)
    # Same play filters as scripts/build_dataset.py, dropbacks only
    db = pbp[(pbp["season_type"] == "REG") & pbp["play_type"].isin(["pass", "run"])
             & pbp["epa"].notna() & (pbp["two_point_attempt"] == 0) & (pbp["qb_dropback"] == 1)]
    neutral = db[db["wp"].between(0.2, 0.8) & (db["half_seconds_remaining"] > 120)]
    off = pd.concat([
        db.groupby(["season", "posteam"])["epa"].mean().rename("off_epa_db"),
        neutral.groupby(["season", "posteam"])["epa"].mean().rename("off_epa_db_neutral"),
    ], axis=1).reset_index().rename(columns={"posteam": "team"})
    ts = ts.merge(off, on=["season", "team"], how="left")

    # Rank 1 = best. turnovers_diff is team minus opponent, so lower is better.
    for col, ascending in [("pass_edge", False), ("to_edge", True), ("off_epa_db", False),
                           ("off_epa_db_neutral", False), ("win_pct", False)]:
        ts[col + "_rank"] = ts.groupby("season")[col].rank(ascending=ascending, method="min").astype(int)

    qb = neutral[(neutral["posteam"] == FOCUS) & (neutral["passer_player_name"] == FOCUS_QB)]
    return ts, qb.groupby("season")["epa"].mean()


def patriots_stats(ts, qb_neutral):
    ne = ts[ts["team"] == FOCUS].set_index("season")
    s = {
        "team_seasons": int(len(ts)),
        "r_pass_edge": round(ts["pass_edge"].corr(ts["win_pct"]), 2),
        "r_to_edge": round(ts["to_edge"].corr(ts["win_pct"]), 2),
        "r_neutral": round(ts["off_epa_db_neutral"].corr(ts["win_pct"]), 2),
    }
    for season, r in ne.iterrows():
        k = f"ne_{season}"
        s[k + "_record"] = f"{int(r.wins)}-{int(r.losses)}"
        s[k + "_pass_rank"] = ordinal(r.pass_edge_rank)
        s[k + "_to_rank"] = ordinal(r.to_edge_rank)
        s[k + "_neutral_rank"] = ordinal(r.off_epa_db_neutral_rank)
        s[k + "_off_rank"] = ordinal(r.off_epa_db_rank)
    for season, v in qb_neutral.items():
        s[f"maye_{season}_neutral_epa"] = round(float(v), 2)
    return s


def main():
    cleaned = pd.read_csv(CLEANED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    games = team_games(cleaned)
    games.to_json(OUT_DIR / "team_games.json", orient="records")

    ts, qb_neutral = team_seasons(cleaned)
    stats = patriots_stats(ts, qb_neutral)
    ts["season"] = ts["season"].astype(str)
    num = ts.select_dtypes("number").columns
    ts[num] = ts[num].round(4)
    ts.to_json(OUT_DIR / "team_seasons.json", orient="records")
    (OUT_DIR / "patriots_stats.json").write_text(json.dumps(stats, indent=2))

    print(f"Wrote {len(games):,} team-games, {len(ts)} team-seasons and the Patriots stats to {OUT_DIR}")


if __name__ == "__main__":
    main()
