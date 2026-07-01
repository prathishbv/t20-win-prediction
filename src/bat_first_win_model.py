"""1st-innings (bat-first) win probability model — mirror of chase_win_model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer

from chase_win_model import (
    TARGET_COL,
    WEIGHT_COL,
    XGB_PARAM_GRID,
    add_venue_group,
    evaluate_predictions,
    fix_wicket_state,
    time_split_by_match,
    train_val_split_by_match,
    win_prob_by_over,
)
from chase_win_model import build_preprocessor as _build_preprocessor
from chase_win_model import _fit_xgb_with_early_stop
from lightgbm_win_model import LGB_PARAM_GRID, _fit_lgb_with_early_stop  

TARGET_COL_BAT = TARGET_COL
WEIGHT_COL_BAT = WEIGHT_COL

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
    "target",
    "runs_required",
    "balls_left",
    "overs_left",
    "RRR",
    "rr_diff",
    "chase_pressure",
    "target_vs_above_par",
    "venue_avg_2nd",
    "venue_n_2nd",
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
    "wickets_left",
    "CRR",
    "max_overs",
    "balls_per_over",
    "venue_avg_1st",
    "venue_n_1st",
    "par_first_innings",
    "above_par_first_innings",
    "par_at_over",
    "score_vs_par_pace",
    "venue_par_at_over",
    "score_vs_venue_avg_pace",
]

CATEGORICAL_FEATURES = [
    "wickets_cat",
    "phase_bucket",
    "toss_decision",
    "venue",
]

FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Trees: pace deltas encode par/venue-at-over levels.
NUMERIC_FEATURES_XGB = [
    c for c in NUMERIC_FEATURES if c not in {"par_at_over", "venue_par_at_over"}
]
CATEGORICAL_FEATURES_XGB = ["wickets_cat", "phase_bucket", "toss_decision", "venue_group"]
FEATURE_COLS_XGB = NUMERIC_FEATURES_XGB + CATEGORICAL_FEATURES_XGB

SCENARIO_INPUT_COLS_XGB = NUMERIC_FEATURES_XGB + [
    "wickets_cat",
    "phase_bucket",
    "toss_decision",
    "venue",
]

MODEL_BASENAME = "bat_first_win"


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    return _build_preprocessor(
        numeric_features or NUMERIC_FEATURES,
        categorical_features or CATEGORICAL_FEATURES,
    )


def load_bat_first_data(csv_path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    bat = df[df["innings"] == 1].copy()
    bat = fix_wicket_state(bat)
    bat.sort_values(["date", "match_id", "over"], kind="mergesort", inplace=True)
    return bat.reset_index(drop=True)


def tune_xgb_classifier(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    param_grid: list[dict[str, Any]] | None = None,
    top_n_venues: int = 25,
) -> tuple[xgb.XGBClassifier, ColumnTransformer, dict[str, Any], pd.DataFrame]:
    tr = add_venue_group(train_df, train_df, top_n=top_n_venues)
    va = add_venue_group(val_df, train_df, top_n=top_n_venues)

    prep = build_preprocessor(NUMERIC_FEATURES_XGB, CATEGORICAL_FEATURES_XGB)
    X_fit = prep.fit_transform(tr[FEATURE_COLS_XGB])
    X_val = prep.transform(va[FEATURE_COLS_XGB])
    y_fit, y_val = tr[TARGET_COL], va[TARGET_COL]
    w_fit, w_val = tr[WEIGHT_COL], va[WEIGHT_COL]

    rows = []
    best_model = None
    best_prep = prep
    best_cfg: dict[str, Any] = {}
    best_val_logloss = float("inf")

    for i, params in enumerate(param_grid or XGB_PARAM_GRID, start=1):
        model, best_iter = _fit_xgb_with_early_stop(
            params, X_fit, y_fit, w_fit, X_val, y_val, w_val
        )
        val_prob = model.predict_proba(X_val)[:, 1]
        val_metrics = evaluate_predictions(y_val, val_prob)
        row = {
            "config_id": i,
            "best_iteration": best_iter,
            **params,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        rows.append(row)

        if val_metrics["log_loss"] < best_val_logloss:
            best_val_logloss = val_metrics["log_loss"]
            best_model = model
            best_cfg = {"params": params, "best_iteration": best_iter, **val_metrics}

    results = pd.DataFrame(rows).sort_values("val_log_loss")
    if best_model is None:
        raise RuntimeError("XGBoost tuning failed — no models trained.")

    return best_model, best_prep, best_cfg, results


def tune_lgb_classifier(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    param_grid: list[dict[str, Any]] | None = None,
    top_n_venues: int = 25,
) -> tuple[Any, ColumnTransformer, dict[str, Any], pd.DataFrame]:
    """Grid-search LightGBM with early stopping on a validation fold."""
    import lightgbm as lgb

    tr = add_venue_group(train_df, train_df, top_n=top_n_venues)
    va = add_venue_group(val_df, train_df, top_n=top_n_venues)

    prep = build_preprocessor(NUMERIC_FEATURES_XGB, CATEGORICAL_FEATURES_XGB)
    X_fit = prep.fit_transform(tr[FEATURE_COLS_XGB])
    X_val = prep.transform(va[FEATURE_COLS_XGB])
    y_fit, y_val = tr[TARGET_COL], va[TARGET_COL]
    w_fit, w_val = tr[WEIGHT_COL], va[WEIGHT_COL]

    rows = []
    best_model = None
    best_prep = prep
    best_cfg: dict[str, Any] = {}
    best_val_logloss = float("inf")

    for i, params in enumerate(param_grid or LGB_PARAM_GRID, start=1):
        model, best_iter = _fit_lgb_with_early_stop(
            params, X_fit, y_fit, w_fit, X_val, y_val, w_val
        )
        val_prob = model.predict_proba(X_val)[:, 1]
        val_metrics = evaluate_predictions(y_val, val_prob)
        row = {
            "config_id": i,
            "best_iteration": best_iter,
            **params,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        rows.append(row)

        if val_metrics["log_loss"] < best_val_logloss:
            best_val_logloss = val_metrics["log_loss"]
            best_model = model
            best_cfg = {"params": params, "best_iteration": best_iter, **val_metrics}

    results = pd.DataFrame(rows).sort_values("val_log_loss")
    if best_model is None:
        raise RuntimeError("LightGBM tuning failed — no models trained.")

    return best_model, best_prep, best_cfg, results


def refit_lgb_on_full_train(
    train_df: pd.DataFrame,
    params: dict[str, Any],
    n_estimators: int,
    top_n_venues: int = 25,
) -> tuple[Any, ColumnTransformer]:
    """Retrain best LightGBM config on all training rows with fixed tree count."""
    import lightgbm as lgb

    tr = add_venue_group(train_df, train_df, top_n=top_n_venues)
    prep = build_preprocessor(NUMERIC_FEATURES_XGB, CATEGORICAL_FEATURES_XGB)
    X = prep.fit_transform(tr[FEATURE_COLS_XGB])
    y, w = tr[TARGET_COL], tr[WEIGHT_COL]

    model = lgb.LGBMClassifier(
        **params,
        n_estimators=n_estimators,
        objective="binary",
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(X, y, sample_weight=w)
    return model, prep


def predict_bat_first_win_prob_lgb(
    model: Any,
    prep: ColumnTransformer,
    df: pd.DataFrame,
    venue_reference: pd.DataFrame,
    top_n_venues: int = 25,
) -> np.ndarray:
    return predict_bat_first_win_prob(model, prep, df, venue_reference, top_n_venues)


def load_lgb_artifacts(
    model_dir: Path | str,
    data_csv: Path | str | None = None,
    test_fraction: float = 0.2,
) -> tuple[Any, ColumnTransformer, pd.DataFrame, dict[str, Any]]:
    import joblib
    import lightgbm as lgb

    model_dir = Path(model_dir)
    if data_csv is None:
        data_csv = model_dir.parent / "data" / "processed" / "t20_processed_standardized.csv"

    model = joblib.load(model_dir / f"{MODEL_BASENAME}_lgb.joblib")
    prep = joblib.load(model_dir / f"{MODEL_BASENAME}_lgb_preprocessor.joblib")
    metrics = json.loads((model_dir / f"{MODEL_BASENAME}_lgb_metrics.json").read_text())

    bat = load_bat_first_data(data_csv)
    train_df, _ = time_split_by_match(bat, test_fraction=test_fraction)
    return model, prep, train_df, metrics


def refit_xgb_on_full_train(
    train_df: pd.DataFrame,
    params: dict[str, Any],
    n_estimators: int,
    top_n_venues: int = 25,
) -> tuple[xgb.XGBClassifier, ColumnTransformer]:
    tr = add_venue_group(train_df, train_df, top_n=top_n_venues)
    prep = build_preprocessor(NUMERIC_FEATURES_XGB, CATEGORICAL_FEATURES_XGB)
    X = prep.fit_transform(tr[FEATURE_COLS_XGB])
    y, w = tr[TARGET_COL], tr[WEIGHT_COL]

    model = xgb.XGBClassifier(
        **params,
        n_estimators=n_estimators,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y, sample_weight=w, verbose=False)
    return model, prep


def predict_bat_first_win_prob(
    model: xgb.XGBClassifier,
    prep: ColumnTransformer,
    df: pd.DataFrame,
    venue_reference: pd.DataFrame,
    top_n_venues: int = 25,
) -> np.ndarray:
    missing = [c for c in SCENARIO_INPUT_COLS_XGB if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing columns for prediction: {missing}. "
            "Pass SCENARIO_INPUT_COLS_XGB (use venue, not venue_group)."
        )
    scoped = add_venue_group(df, venue_reference, top_n=top_n_venues)
    X = prep.transform(scoped[FEATURE_COLS_XGB])
    return model.predict_proba(X)[:, 1]


def load_xgb_artifacts(
    model_dir: Path | str,
    data_csv: Path | str | None = None,
    test_fraction: float = 0.2,
) -> tuple[xgb.XGBClassifier, ColumnTransformer, pd.DataFrame, dict[str, Any]]:
    import joblib

    model_dir = Path(model_dir)
    if data_csv is None:
        data_csv = model_dir.parent / "data" / "processed" / "t20_processed_standardized.csv"

    model = xgb.XGBClassifier()
    model.load_model(model_dir / f"{MODEL_BASENAME}_xgb.json")
    prep = joblib.load(model_dir / f"{MODEL_BASENAME}_preprocessor.joblib")
    metrics = json.loads((model_dir / f"{MODEL_BASENAME}_metrics.json").read_text())

    bat = load_bat_first_data(data_csv)
    train_df, _ = time_split_by_match(bat, test_fraction=test_fraction)
    return model, prep, train_df, metrics


def predict_bat_first_scenarios(
    scenarios: list[dict[str, Any]],
    model_dir: Path | str,
    data_csv: Path | str | None = None,
) -> pd.DataFrame:
    model, prep, venue_reference, metrics = load_xgb_artifacts(model_dir, data_csv=data_csv)
    top_n = int(metrics.get("top_n_venues", 25))
    df = pd.DataFrame(scenarios).copy()
    df["win_prob"] = predict_bat_first_win_prob(
        model, prep, df, venue_reference, top_n_venues=top_n
    )
    return df


def xgb_feature_names(prep: ColumnTransformer) -> list[str]:
    cat_encoder = prep.named_transformers_["cat"].named_steps["onehot"]
    cat_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES_XGB))
    return NUMERIC_FEATURES_XGB + cat_names
