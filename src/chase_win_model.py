from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from lightgbm_win_model import LGB_PARAM_GRID, _fit_lgb_with_early_stop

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

# Slimmer set for trees: chase_pressure already encodes rr_diff / rate gap.
NUMERIC_FEATURES_XGB = [c for c in NUMERIC_FEATURES if c not in {"RRR", "rr_diff"}]
CATEGORICAL_FEATURES_XGB = ["wickets_cat", "phase_bucket", "toss_decision", "venue_group"]
FEATURE_COLS_XGB = NUMERIC_FEATURES_XGB + CATEGORICAL_FEATURES_XGB

SCENARIO_INPUT_COLS_XGB = NUMERIC_FEATURES_XGB + [
    "wickets_cat",
    "phase_bucket",
    "toss_decision",
    "venue",
]

XGB_PARAM_GRID: list[dict[str, Any]] = [
    {
        "max_depth": 3,
        "learning_rate": 0.05,
        "min_child_weight": 8,
        "subsample": 0.85,
        "colsample_bytree": 0.75,
        "reg_alpha": 0.05,
        "reg_lambda": 1.5,
        "gamma": 0.1,
    },
    {
        "max_depth": 4,
        "learning_rate": 0.03,
        "min_child_weight": 12,
        "subsample": 0.8,
        "colsample_bytree": 0.65,
        "reg_alpha": 0.2,
        "reg_lambda": 2.0,
        "gamma": 0.2,
    },
    {
        "max_depth": 5,
        "learning_rate": 0.02,
        "min_child_weight": 15,
        "subsample": 0.75,
        "colsample_bytree": 0.6,
        "reg_alpha": 0.3,
        "reg_lambda": 3.0,
        "gamma": 0.3,
    },
    {
        "max_depth": 3,
        "learning_rate": 0.08,
        "min_child_weight": 5,
        "subsample": 0.9,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "gamma": 0.0,
    },
]


WICKETS_CAT_BINS = [-0.1, 3, 6, 10.1]
WICKETS_CAT_LABELS = ["Low", "Medium", "High"]


def fix_wicket_state(df: pd.DataFrame) -> pd.DataFrame:
    """Clip impossible wicket counts and back-fill wickets_cat (e.g. cum_wkts > 10)."""
    out = df.copy()
    if "cum_wkts" in out.columns:
        out["cum_wkts"] = out["cum_wkts"].clip(lower=0, upper=10)
    if "wickets_left" in out.columns:
        out["wickets_left"] = out["wickets_left"].clip(lower=0, upper=10)
    elif "cum_wkts" in out.columns:
        out["wickets_left"] = (10 - out["cum_wkts"]).clip(lower=0, upper=10)

    if "wickets_cat" in out.columns and "wickets_left" in out.columns:
        bad = out["wickets_cat"].isna()
        if bad.any():
            out.loc[bad, "wickets_cat"] = pd.cut(
                out.loc[bad, "wickets_left"],
                bins=WICKETS_CAT_BINS,
                labels=WICKETS_CAT_LABELS,
                include_lowest=True,
            )
    return out


def fix_chase_rate_nan(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    mask2 = out["innings"] == 2
    if not mask2.any():
        return out

    won = mask2 & (out["runs_required"] <= 0)
    out.loc[won, "RRR"] = 0.0
    out.loc[mask2, "RRR"] = out.loc[mask2, "RRR"].fillna(0.0)
    if "rr_diff" in out.columns:
        out.loc[mask2, "rr_diff"] = (out.loc[mask2, "RRR"] - out.loc[mask2, "CRR"]).fillna(0.0)
    return out


def load_chase_data(csv_path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    chase = df[df["innings"] == 2].copy()
    chase = fix_wicket_state(chase)
    chase = fix_chase_rate_nan(chase)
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


def _cat_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    num_cols = numeric_features or NUMERIC_FEATURES
    cat_cols = categorical_features or CATEGORICAL_FEATURES
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        ("onehot", _cat_encoder()),
                    ]
                ),
                cat_cols,
            ),
        ]
    )


def add_venue_group(
    df: pd.DataFrame,
    reference: pd.DataFrame,
    top_n: int = 25,
) -> pd.DataFrame:
    """Bucket rare venues into 'Other' using train-set frequency only."""
    out = df.copy()
    top_venues = set(reference["venue"].value_counts().head(top_n).index)
    out["venue_group"] = out["venue"].where(out["venue"].isin(top_venues), "Other")
    return out


def train_val_split_by_match(
    train_df: pd.DataFrame,
    val_fraction: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out the most recent val_fraction of TRAIN matches for early stopping."""
    return time_split_by_match(train_df, test_fraction=val_fraction)


def _fit_xgb_with_early_stop(
    params: dict[str, Any],
    X_fit,
    y_fit,
    w_fit,
    X_val,
    y_val,
    w_val,
    n_estimators: int = 800,
    early_stopping_rounds: int = 40,
) -> tuple[xgb.XGBClassifier, int]:
    model = xgb.XGBClassifier(
        **params,
        n_estimators=n_estimators,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=early_stopping_rounds,
    )
    model.fit(
        X_fit,
        y_fit,
        sample_weight=w_fit,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    best_iter = int(getattr(model, "best_iteration", n_estimators - 1)) + 1
    return model, best_iter


def tune_xgb_classifier(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    param_grid: list[dict[str, Any]] | None = None,
    top_n_venues: int = 25,
) -> tuple[xgb.XGBClassifier, ColumnTransformer, dict[str, Any], pd.DataFrame]:
    """
    Grid-search XGBoost with early stopping on a validation fold.
    Returns best model, fitted preprocessor, best config, and results table.
    """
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


def predict_chase_win_prob_lgb(
    model: Any,
    prep: ColumnTransformer,
    df: pd.DataFrame,
    venue_reference: pd.DataFrame,
    top_n_venues: int = 25,
) -> np.ndarray:
    return predict_chase_win_prob(model, prep, df, venue_reference, top_n_venues)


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

    model = joblib.load(model_dir / "chase_win_lgb.joblib")
    prep = joblib.load(model_dir / "chase_win_lgb_preprocessor.joblib")
    metrics = json.loads((model_dir / "chase_win_lgb_metrics.json").read_text())

    chase = load_chase_data(data_csv)
    train_df, _ = time_split_by_match(chase, test_fraction=test_fraction)
    return model, prep, train_df, metrics


def refit_xgb_on_full_train(
    train_df: pd.DataFrame,
    params: dict[str, Any],
    n_estimators: int,
    top_n_venues: int = 25,
) -> tuple[xgb.XGBClassifier, ColumnTransformer]:
    """Retrain best config on all training rows with fixed tree count."""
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


def predict_chase_win_prob(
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
            "Pass a dataframe with SCENARIO_INPUT_COLS_XGB (use venue, not venue_group)."
        )
    scoped = add_venue_group(df, venue_reference, top_n=top_n_venues)
    X = prep.transform(scoped[FEATURE_COLS_XGB])
    return model.predict_proba(X)[:, 1]


def load_xgb_artifacts(
    model_dir: Path | str,
    data_csv: Path | str | None = None,
    test_fraction: float = 0.2,
) -> tuple[xgb.XGBClassifier, ColumnTransformer, pd.DataFrame, dict[str, Any]]:
    """Load saved model, preprocessor, train-fold venue reference, and metrics JSON."""
    import joblib

    model_dir = Path(model_dir)
    if data_csv is None:
        data_csv = model_dir.parent / "data" / "processed" / "t20_processed_standardized.csv"

    model = xgb.XGBClassifier()
    model.load_model(model_dir / "chase_win_xgb.json")
    prep = joblib.load(model_dir / "chase_win_preprocessor.joblib")
    metrics = json.loads((model_dir / "chase_win_metrics.json").read_text())

    chase = load_chase_data(data_csv)
    train_df, _ = time_split_by_match(chase, test_fraction=test_fraction)
    return model, prep, train_df, metrics


def predict_chase_scenarios(
    scenarios: list[dict[str, Any]],
    model_dir: Path | str,
    data_csv: Path | str | None = None,
) -> pd.DataFrame:
    """Predict win probability for hand-built scenario dicts (see SCENARIO_INPUT_COLS_XGB)."""
    model, prep, venue_reference, metrics = load_xgb_artifacts(model_dir, data_csv=data_csv)
    top_n = int(metrics.get("top_n_venues", 25))
    df = pd.DataFrame(scenarios)
    df = df.copy()
    df["win_prob"] = predict_chase_win_prob(
        model, prep, df, venue_reference, top_n_venues=top_n
    )
    return df


def xgb_feature_names(prep: ColumnTransformer) -> list[str]:
    cat_encoder = prep.named_transformers_["cat"].named_steps["onehot"]
    cat_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES_XGB))
    return NUMERIC_FEATURES_XGB + cat_names


def evaluate_predictions(y_true: Iterable, y_prob: Iterable) -> dict:
    y_true = np.asarray(list(y_true))
    y_prob = np.asarray(list(y_prob))
    y_pred = (y_prob >= 0.5).astype(int)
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
