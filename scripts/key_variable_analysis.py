"""Key-variable analysis: which in-game differentials decide NFL games?

Input : data/cleaned/team_games_2022_2025.csv  (built by scripts/build_dataset.py)
Output: results/*.csv and a printed summary

Run from the project root:  python scripts/key_variable_analysis.py

Sections
  1. Correlation of each differential with winning (pooled and by season)
  2. 2024 check: reproduces the numbers in the Variable Selection Guide
  3. Full model, 2022-2025: logistic regression with standard errors,
     odds ratios and cross-validated accuracy
  4. Game-script check: all plays vs. neutral situations
  5. Consistency: the same model fit separately for each season
  6. Collinearity: variance inflation factors (VIF)

Everything is deterministic: no random sampling except the cross-validation
folds, which use a fixed seed.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "cleaned" / "team_games_2022_2025.csv"
RESULTS_DIR = ROOT / "results"
SEED = 4283

# The eight core predictors (team minus opponent, same game)
CORE = [
    "epa_dropback_diff",
    "turnovers_diff",
    "epa_rush_diff",
    "penalty_yards_diff",
    "success_rate_diff",
    "third_down_rate_diff",
    "explosive_rate_diff",
    "sack_rate_diff",
]
LABELS = {
    "epa_dropback_diff": "EPA per dropback",
    "turnovers_diff": "Turnovers",
    "epa_rush_diff": "EPA per rush",
    "penalty_yards_diff": "Penalty yards",
    "success_rate_diff": "Success rate",
    "third_down_rate_diff": "Third-down rate",
    "explosive_rate_diff": "Explosive play rate",
    "sack_rate_diff": "Sack rate",
    "pass_rate_diff": "Pass rate (all plays)",
    "pass_rate_neutral_diff": "Pass rate (neutral plays)",
    "epa_rush_neutral_diff": "EPA per rush (neutral plays)",
}


def save(df, name):
    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULTS_DIR / name, index=False)


def header(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def standardize(X):
    return (X - X.mean()) / X.std(ddof=0)


# ---------------------------------------------------------------------------
# 1. Correlations
# ---------------------------------------------------------------------------
def correlations(df):
    header("1. Correlation of each differential with win (r)")
    cols = CORE + ["pass_rate_diff", "pass_rate_neutral_diff", "epa_rush_neutral_diff"]
    out = pd.DataFrame({"variable": cols, "label": [LABELS[c] for c in cols]})
    out["all_seasons"] = [df[c].corr(df["win"]) for c in cols]
    for season, g in df.groupby("season"):
        out[str(season)] = [g[c].corr(g["win"]) for c in cols]
    out = out.round(3)
    print(out.to_string(index=False))
    save(out, "01_correlations.csv")
    return out


# ---------------------------------------------------------------------------
# 2. 2024 check (matches the Variable Selection Guide)
# ---------------------------------------------------------------------------
def check_2024(df):
    """sklearn defaults, both team rows per game, standardized predictors."""
    header("2. 2024 check (as reported in the guide)")
    g = df[df["season"] == 2024].dropna(subset=CORE)
    Z = StandardScaler().fit_transform(g[CORE])
    model = LogisticRegression(max_iter=1000).fit(Z, g["win"])
    out = pd.DataFrame({
        "variable": CORE,
        "label": [LABELS[c] for c in CORE],
        "r_with_win": [g[c].corr(g["win"]) for c in CORE],
        "logit_coef": model.coef_[0],
    }).sort_values("logit_coef", key=abs, ascending=False).round(2)
    acc = model.score(Z, g["win"])
    print(f"team-games: {len(g)}   in-sample accuracy: {acc:.3f}")
    print(out.to_string(index=False))
    save(out, "02_check_2024.csv")
    return out, acc


# ---------------------------------------------------------------------------
# 3. Full model, 2022-2025
# ---------------------------------------------------------------------------
def full_model(df):
    """One row per game (home team's view) so no game is counted twice.

    Predictors are standardized, so each coefficient is the change in the
    log-odds of a home win per 1 SD of the differential, holding the other
    seven fixed. Because the predictors are also centered, the intercept is the
    log-odds of a home win when every differential is at its average home-team
    value. It is not the home-field advantage at equal play; for that, scale the
    differentials without centering them (about +0.58, see notebooks/Analysis.ipynb).
    """
    header("3. Full model, 2022-2025 (one row per game, home team's view)")
    g = df[df["is_home"] == 1].dropna(subset=CORE).copy()
    X = sm.add_constant(standardize(g[CORE]))
    fit = sm.Logit(g["win"], X).fit(disp=False)
    ci = fit.conf_int()

    out = pd.DataFrame({
        "variable": X.columns,
        "label": ["Intercept (home team, average differentials)"] + [LABELS[c] for c in CORE],
        "coef": fit.params.values,
        "std_err": fit.bse.values,
        "ci_low": ci[0].values,
        "ci_high": ci[1].values,
        "p_value": fit.pvalues.values,
        "odds_ratio": np.exp(fit.params.values),
    })
    out = pd.concat([out.iloc[:1],
                     out.iloc[1:].sort_values("coef", key=abs, ascending=False)])
    out = out.round(4)

    # Out-of-sample accuracy: 5-fold CV, fixed seed
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    cv_acc = cross_val_score(pipe, g[CORE], g["win"], cv=cv, scoring="accuracy")

    in_acc = ((fit.predict(X) >= 0.5).astype(int) == g["win"]).mean()
    print(f"games: {len(g)}   in-sample accuracy: {in_acc:.3f}   "
          f"5-fold CV accuracy: {cv_acc.mean():.3f} (SD {cv_acc.std():.3f})   "
          f"pseudo R^2: {fit.prsquared:.3f}")
    print(out.to_string(index=False))
    save(out, "03_full_model.csv")
    summary = pd.DataFrame([{
        "games": len(g), "in_sample_accuracy": in_acc,
        "cv_accuracy_mean": cv_acc.mean(), "cv_accuracy_sd": cv_acc.std(),
        "pseudo_r2": fit.prsquared,
    }]).round(4)
    save(summary, "03_full_model_fit.csv")
    return out, summary


# ---------------------------------------------------------------------------
# 4. Game-script check
# ---------------------------------------------------------------------------
def game_script(df, min_neutral_plays=10):
    """Leading teams run to burn clock, which makes rushing look like a cause.

    Compare each play-calling / rushing stat on all plays against the same
    stat on neutral plays only (win prob 0.2-0.8, >2 min left in the half).
    Games with fewer than `min_neutral_plays` neutral plays per team are dropped.
    """
    header("4. Game-script check: all plays vs. neutral situations (r with win)")
    g = df[(df["plays_neutral"] >= min_neutral_plays)
           & (df["plays_neutral_opp"] >= min_neutral_plays)]
    pairs = [("pass_rate_diff", "pass_rate_neutral_diff"),
             ("epa_rush_diff", "epa_rush_neutral_diff")]
    rows = []
    for season, s in [("all", g)] + list(g.groupby("season")):
        for full, neutral in pairs:
            rows.append({
                "season": season,
                "stat": LABELS[full].replace(" (all plays)", ""),
                "r_all_plays": s[full].corr(s["win"]),
                "r_neutral_only": s[neutral].corr(s["win"]),
            })
    out = pd.DataFrame(rows)
    out["change"] = out["r_neutral_only"] - out["r_all_plays"]
    out = out.round(3)
    print(f"team-games kept (>= {min_neutral_plays} neutral plays both sides): {len(g)}")
    print(out.to_string(index=False))
    save(out, "04_game_script.csv")
    return out


# ---------------------------------------------------------------------------
# 5. Consistency across seasons
# ---------------------------------------------------------------------------
def by_season(df):
    header("5. Consistency: standardized coefficients fit per season")
    rows = []
    for season, s in df[df["is_home"] == 1].dropna(subset=CORE).groupby("season"):
        X = sm.add_constant(standardize(s[CORE]))
        fit = sm.Logit(s["win"], X).fit(disp=False)
        row = {"season": season, "games": len(s)}
        row.update({LABELS[c]: fit.params[c] for c in CORE})
        rows.append(row)
    out = pd.DataFrame(rows).round(3)
    print(out.set_index("season").drop(columns="games").T.to_string())
    save(out, "05_by_season.csv")
    return out


# ---------------------------------------------------------------------------
# 6. Collinearity
# ---------------------------------------------------------------------------
def collinearity(df):
    """EPA already includes turnovers and sacks, so some overlap is expected.

    VIF above about 5 means a coefficient is hard to separate from the others.
    """
    header("6. Collinearity: variance inflation factors")
    g = df[df["is_home"] == 1].dropna(subset=CORE)
    X = sm.add_constant(standardize(g[CORE]))
    out = pd.DataFrame({
        "variable": CORE,
        "label": [LABELS[c] for c in CORE],
        "vif": [variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])],
    }).sort_values("vif", ascending=False).round(2)
    print(out.to_string(index=False))
    save(out, "06_vif.csv")
    return out


def main():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df):,} team-games from {DATA_PATH.name}")
    correlations(df)
    check_2024(df)
    full_model(df)
    game_script(df)
    by_season(df)
    collinearity(df)
    print(f"\nAll tables saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
