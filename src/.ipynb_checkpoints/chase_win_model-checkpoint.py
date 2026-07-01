from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET_COL = "batting_team_won"
WEIGHT_COL = "sample_weight"

LEAKAGE_COLS = {
    TARGET_COL,
    WEIGHT_COL,
    "match_id",
    "innings",
    "team_batting",
    "team_bowling",
    "teams",
    "series_name",
    "season",
    "event_match_number",
    "city",
    "venue_raw",
    "date",
    "toss_winner",
    "match_type",
    "match_result",
    "gender",
    "years_ago",
    "is_chasing_team",
    "par_at_over",
    "score_vs_par_pace",
    "venue_par_at_over",
    "score_vs_venue_avg_pace",
}

NUMERIC_FEATURES = [
    "over",
    "is_last_over",
    "cum_runs",
    "cum_wkts",
    "phase_1_runs_so_far",
    "phase_1_wkts_so_far",
    "phase_2_runs_so_far",
    "phase_2_wkts_so_far",
    "phase_3_runs_so_far",
    "phase_3_wkts_so_far",
    "phase_4_runs_so_far",
    "phase_4_wkts_so_far",
    "target",
    "runs_required",
    "balls_left",
    "overs_left",
    "wickets_left",
    "CRR",
    "RRR",
    "rr_diff",
    "chase_pressure",
    "max_overs",
    "balls_per_over",
    "venue_avg_1st",
    "venue_avg_2nd",
    "venue_avg",
    "venue_n_1st",
    "venue_n_2nd",
    "par_first_innings",
    "above_par_first_innings",
    "target_vs_above_par",
]

CATEGORICAL_FEATURES = [
    "wickets_cat",
    "phase_bucket",
    "toss_decision",
    "venue",
]

FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

def load_chase_data(csv_path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    chase = df[df["innings"] == 2]
    chase.sort_values(["date", "match_id", "over"], kind="mergesort", inplace=True)
    return chase.reset_index(drop=True)

def time_split_by_match(
    df: pd.DataFrame,
    test_fraction: float = 0.2,
    split_date: str | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    match_dates = df.groupby("match_id")["date"].min().sort_values()
    if split_date is not None:
        cutoff = pd.Timestamp(split_date)
        test_ids = set(match_dates.index[match_dates >= cutoff])
    else:
        n_test = max(1, int(len(match_dates) * test_fraction))
        test_ids = set(match_dates.index[-n_test:])

    train = df[~df["match_id"].isin(test_ids)].copy()
    test = df[df["match_id"].isin(test_ids)].copy()
    return train, test


def build_preprocessor() -> ColumnTransformer:
    try:
        cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
    
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", cat_encoder, CATEGORICAL_FEATURES),
        ]
    )
    
def evaluate_predictions(y_true: Iterable, y_prob: Iterable) -> dict:
    y_true = np.asarray(list(y_true))
    y_prob = np.asarray(list(y_prob))
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "accuracy_at_50pct": float(accuracy_score(y_true, y_pred)),
        "chase_win_rate": float(y_true.mean()),
        "mean_predicted_win_prob": float(y_prob.mean()),
    }
    
def win_prob_by_over(df: pd.DataFrame, prob_col: str = "win_prob") -> pd.DataFrame:
    return (
        df.groupby("over", as_index=False)
        .agg(
            rows=(prob_col, "size"),
            actual_win_rate=(TARGET_COL, "mean"),
            mean_win_prob=(prob_col, "mean"),
        )
        .sort_values("over")
    )