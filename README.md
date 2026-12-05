# What Wins NFL Games?

This project asks which in-game performance factors decide NFL games, using every regular-season game from 2022 to 2025 (2,168 team-games). Each factor is measured as a differential: the team's value minus its opponent's value in the same game. Points scored and allowed define the outcome and are never used as predictors.

Team: Brett Beliech, Austin Clark, Dillon Causey, Max Brunelle, Nathan Burnette.

**Project website:** https://max-brunelle.github.io/what-wins-nfl-games/

**Video presentation:** https://youtu.be/jPitNaVaxaw

## How to run

1. Install the requirements (Python 3.10+):

   ```
   pip install -r requirements.txt
   ```

2. Download the raw data (about 90 MB; skip this step if `data/raw/` is already filled):

   ```
   python scripts/download_data.py
   ```

3. Build the cleaned dataset:

   ```
   python scripts/build_dataset.py
   ```

4. Run the key-variable analysis (writes tables to `results/`):

   ```
   python scripts/key_variable_analysis.py
   ```

5. Open the notebooks in `notebooks/` (Jupyter or VS Code) and run each one from top to bottom, in this order:
   1. `01_cleaning.ipynb`: walks through how the raw files become the cleaned dataset, and checks that the result matches it exactly
   2. `Analysis.ipynb`: interprets the model results
   3. `Interactive Charts.ipynb`: the Altair charts; its last cell exports them to `docs/charts/`, which the website loads

The cleaned CSV is already included, so step 4 and the last two notebooks work without the raw data. `01_cleaning.ipynb` rebuilds the dataset from `data/raw/`, so run step 2 first.

## Website

The site is a set of static pages in `docs/`, served by GitHub Pages (Settings → Pages → Deploy from a branch → `main`, folder `/docs`):

- `index.html`: main findings, with the four charts exported from `Interactive Charts.ipynb`
- `dashboard.html`: linked dashboard. Season and team controls drive every chart; dragging a box on the scatter updates the win rate and margin histogram.
- `story.html`: scrollytelling story on the 2025 Patriots, built with Scrollama

To update the site after the data changes, re-run `Interactive Charts.ipynb` (charts on the main page) and `python scripts/build_site_data.py` (data for the dashboard and the story), then commit and push the changed files in `docs/`. The story's numbers are read from `docs/data/patriots_stats.json`, so they update automatically.

To preview locally, run `python -m http.server` inside `docs/` and open http://localhost:8000. Opening the HTML files directly will not load the data.

## Data sources

All data comes from the public [nflverse-data](https://github.com/nflverse/nflverse-data) releases:

- Play-by-play: [pbp release](https://github.com/nflverse/nflverse-data/releases/tag/pbp), `play_by_play_{season}.parquet`
- Schedules and results: [schedules release](https://github.com/nflverse/nflverse-data/releases/tag/schedules), `games.csv`
- Weekly team stats: [stats_team release](https://github.com/nflverse/nflverse-data/releases/tag/stats_team), `stats_team_week_{season}.csv`. This is a cross-check only and is not used in the main analysis.

Column definitions are in the [nflverse play-by-play dictionary](https://nflreadr.nflverse.com/articles/dictionary_pbp.html).

## Folder structure

```
what-wins-nfl-games/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_cleaning.ipynb         # cleaning walkthrough, checked against the cleaned CSV
│   ├── Analysis.ipynb            # interpretation of the model results
│   └── Interactive Charts.ipynb  # Altair charts; exports specs to docs/charts/
├── scripts/
│   ├── download_data.py          # data collection: downloads raw files to data/raw/
│   ├── build_dataset.py          # cleaning: builds data/cleaned/ from data/raw/
│   ├── key_variable_analysis.py  # correlations, logistic models, game-script check
│   └── build_site_data.py        # data files for the dashboard and story pages
├── results/                      # CSV tables written by key_variable_analysis.py
├── data/
│   ├── raw/                      # original nflverse files (not in git; re-download)
│   └── cleaned/
│       └── team_games_2022_2025.csv
└── docs/                         # GitHub Pages website
    ├── index.html                # main findings
    ├── dashboard.html            # linked dashboard
    ├── story.html                # Patriots scrollytelling story
    ├── style.css                 # styles for dashboard.html and story.html
    ├── charts/                   # Vega-Lite specs exported from the charts notebook
    └── data/                     # JSON written by scripts/build_site_data.py
```

## Cleaned dataset: `team_games_2022_2025.csv`

The dataset has one row per team per game (each game appears twice, once from each side). It is filtered to regular-season games, with ties and the canceled 2022 BUF–CIN game removed. Play-level stats use only pass and run plays with a valid EPA. Kneels, spikes, two-point tries and special teams plays are excluded.

| Column | Meaning |
| --- | --- |
| `season`, `week`, `game_id`, `team`, `opponent` | Identifiers |
| `win`, `margin`, `points`, `points_opp` | Outcome; never used as predictors |
| `is_home`, `div_game`, `roof`, `rest_diff`, `spread_team` | Pre-game context (`spread_team` > 0 means the team was favored) |
| `epa_dropback` | Mean EPA on QB dropbacks |
| `epa_rush` | Mean EPA on designed runs |
| `success_rate` | Share of plays with positive EPA |
| `explosive_rate` | Share of plays that are passes of 20+ yards or runs of 10+ yards |
| `sack_rate` | Sacks per dropback |
| `turnovers` | Interceptions + fumbles lost |
| `third_down_rate` | Third downs converted / attempted |
| `penalty_yards` | Penalty yards charged to the team |
| `pass_rate` | Share of plays that are dropbacks |
| `pass_rate_neutral`, `epa_rush_neutral` | Same stats using only neutral plays (win probability 0.2–0.8, more than 2 minutes left in the half) |
| `*_opp`, `*_diff` | Opponent's value, and team minus opponent |
| `plays`, `plays_neutral`, `plays_neutral_opp` | Play counts behind the rates |

Neutral-play stats rest on few plays in blowouts (the median is 35 plays per team-game, but some games have 1). Filter on `plays_neutral` if needed.

## AI use disclosure

The data collection, cleaning and analysis scripts were written with help from Claude (Anthropic). The data itself is real nflverse data, not generated.
