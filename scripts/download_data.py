"""Download the raw nflverse files used in this project into data/raw/.

Source: https://github.com/nflverse/nflverse-data (public releases).
Run from the project root:  python scripts/download_data.py
"""
from pathlib import Path
from urllib.request import urlretrieve

SEASONS = [2022, 2023, 2024, 2025]
BASE = "https://github.com/nflverse/nflverse-data/releases/download"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

FILES = {"games.csv": f"{BASE}/schedules/games.csv"}
for season in SEASONS:
    FILES[f"play_by_play_{season}.parquet"] = f"{BASE}/pbp/play_by_play_{season}.parquet"
    FILES[f"stats_team_week_{season}.csv"] = f"{BASE}/stats_team/stats_team_week_{season}.csv"


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        dest = RAW_DIR / name
        if dest.exists():
            print(f"skip   {name} (already downloaded)")
            continue
        print(f"fetch  {name}")
        urlretrieve(url, dest)
    print(f"Done. Files are in {RAW_DIR}")


if __name__ == "__main__":
    main()
