"""
LightGBM win-probability models for 1st innings (bat-first) and 2nd innings (chase).

Trains tuned LightGBM classifiers with the same splits, features, and metrics as the
existing XGBoost pipeline, then compares results side-by-side.

Run:
    python src/lightgbm_win_model.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer

from bat_first_win_model import (
    FEATURE_COLS_XGB as BAT_FEATURE_COLS_XGB,
    MODEL_BASENAME as BAT_MODEL_BASENAME,
    NUMERIC_FEATURES_XGB as BAT_NUMERIC_FEATURES_XGB,
    CATEGORICAL_FEATURES_XGB as BAT_CATEGORICAL_FEATURES_XGB,
    SCENARIO_INPUT_COLS_XGB as BAT_SCENARIO_INPUT_COLS_XGB,
    build_preprocessor as build_bat_preprocessor,
    load_bat_first_data,
    predict_bat_first_win_prob,
)
from chase_win_model import (
    FEATURE_COLS_XGB as CHASE_FEATURE_COLS_XGB,
    NUMERIC_FEATURES_XGB as CHASE_NUMERIC_FEATURES_XGB,
    CATEGORICAL_FEATURES_XGB as CHASE_CATEGORICAL_FEATURES_XGB,
    SCENARIO_INPUT_COLS_XGB as CHASE_SCENARIO_INPUT_COLS_XGB,
    TARGET_COL,
    WEIGHT_COL,
    add_venue_group,
    build_preprocessor as build_chase_preprocessor,
    evaluate_predictions,
    load_chase_data,
    predict_chase_win_prob,
    time_split_by_match,
    train_val_split_by_match,
)

# LightGBM hyperparameter grid — mirrors XGB_PARAM_GRID in chase_win_model.py.
# min_child_samples approximates XGBoost min_child_weight; min_split_gain ≈ gamma.
LGB_PARAM_GRID: list[dict[str, Any]] = [
    {
        "max_depth": 3,
        "learning_rate": 0.05,
        "min_child_samples": 40,
        "subsample": 0.85,
        "colsample_bytree": 0.75,
        "reg_alpha": 0.05,
        "reg_lambda": 1.5,
        "min_split_gain": 0.1,
    },
    {
        "max_depth": 4,
        "learning_rate": 0.03,
        "min_child_samples": 60,
        "subsample": 0.8,
        "colsample_bytree": 0.65,
        "reg_alpha": 0.2,
        "reg_lambda": 2.0,
        "min_split_gain": 0.2,
    },
    {
        "max_depth": 5,
        "learning_rate": 0.02,
        "min_child_samples": 75,
        "subsample": 0.75,
        "colsample_bytree": 0.6,
        "reg_alpha": 0.3,
        "reg_lambda": 3.0,
        "min_split_gain": 0.3,
    },
    {
        "max_depth": 3,
        "learning_rate": 0.08,
        "min_child_samples": 25,
        "subsample": 0.9,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "min_split_gain": 0.0,
    },
]

CHASE_MODEL_BASENAME = "chase_win"
METRIC_KEYS = ("auc", "log_loss", "brier_score", "accuracy_at_50pct")


@dataclass(frozen=True)
class InningsConfig:
    name: str
    model_basename: str
    load_data: Callable[[Path | str], pd.DataFrame]
    build_preprocessor: Callable[[], ColumnTransformer]
    feature_cols_xgb: list[str]
    numeric_features_xgb: list[str]
    categorical_features_xgb: list[str]
    scenario_input_cols_xgb: list[str]
    predict_fn: Callable


BAT_CONFIG = InningsConfig(
    name="bat-first (1st innings)",
    model_basename=BAT_MODEL_BASENAME,
    load_data=load_bat_first_data,
    build_preprocessor=lambda: build_bat_preprocessor(
        BAT_NUMERIC_FEATURES_XGB, BAT_CATEGORICAL_FEATURES_XGB
    ),
    feature_cols_xgb=BAT_FEATURE_COLS_XGB,
    numeric_features_xgb=BAT_NUMERIC_FEATURES_XGB,
    categorical_features_xgb=BAT_CATEGORICAL_FEATURES_XGB,
    scenario_input_cols_xgb=BAT_SCENARIO_INPUT_COLS_XGB,
    predict_fn=predict_bat_first_win_prob,
)

CHASE_CONFIG = InningsConfig(
    name="chase (2nd innings)",
    model_basename=CHASE_MODEL_BASENAME,
    load_data=load_chase_data,
    build_preprocessor=lambda: build_chase_preprocessor(
        CHASE_NUMERIC_FEATURES_XGB, CHASE_CATEGORICAL_FEATURES_XGB
    ),
    feature_cols_xgb=CHASE_FEATURE_COLS_XGB,
    numeric_features_xgb=CHASE_NUMERIC_FEATURES_XGB,
    categorical_features_xgb=CHASE_CATEGORICAL_FEATURES_XGB,
    scenario_input_cols_xgb=CHASE_SCENARIO_INPUT_COLS_XGB,
    predict_fn=predict_chase_win_prob,
)


def _fit_lgb_with_early_stop(
    params: dict[str, Any],
    X_fit,
    y_fit,
    w_fit,
    X_val,
    y_val,
    w_val,
    n_estimators: int = 800,
    early_stopping_rounds: int = 40,
) -> tuple[lgb.LGBMClassifier, int]:
    model = lgb.LGBMClassifier(
        **params,
        n_estimators=n_estimators,
        objective="binary",
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(
        X_fit,
        y_fit,
        sample_weight=w_fit,
        eval_set=[(X_val, y_val)],
        eval_sample_weight=[w_val],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )
    best_iter = int(getattr(model, "best_iteration_", n_estimators - 1)) + 1
    return model, best_iter


def tune_lgb_classifier(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    config: InningsConfig,
    param_grid: list[dict[str, Any]] | None = None,
    top_n_venues: int = 25,
) -> tuple[lgb.LGBMClassifier, ColumnTransformer, dict[str, Any], pd.DataFrame]:
    tr = add_venue_group(train_df, train_df, top_n=top_n_venues)
    va = add_venue_group(val_df, train_df, top_n=top_n_venues)

    prep = config.build_preprocessor()
    X_fit = prep.fit_transform(tr[config.feature_cols_xgb])
    X_val = prep.transform(va[config.feature_cols_xgb])
    y_fit, y_val = tr[TARGET_COL], va[TARGET_COL]
    w_fit, w_val = tr[WEIGHT_COL], va[WEIGHT_COL]

    rows: list[dict[str, Any]] = []
    best_model: lgb.LGBMClassifier | None = None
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
    config: InningsConfig,
    params: dict[str, Any],
    n_estimators: int,
    top_n_venues: int = 25,
) -> tuple[lgb.LGBMClassifier, ColumnTransformer]:
    tr = add_venue_group(train_df, train_df, top_n=top_n_venues)
    prep = config.build_preprocessor()
    X = prep.fit_transform(tr[config.feature_cols_xgb])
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


def train_lgb_for_innings(
    config: InningsConfig,
    data_csv: Path,
    model_dir: Path,
    test_fraction: float = 0.2,
    val_fraction: float = 0.15,
    top_n_venues: int = 25,
) -> dict[str, Any]:
    """Tune, refit, evaluate, and save a LightGBM model for one innings type."""
    df = config.load_data(data_csv)
    train_df, test_df = time_split_by_match(df, test_fraction=test_fraction)
    train_core_df, val_df = train_val_split_by_match(train_df, val_fraction=val_fraction)

    y_test = test_df[TARGET_COL]

    _, _, best_cfg, tune_results = tune_lgb_classifier(
        train_core_df, val_df, config, top_n_venues=top_n_venues
    )
    best_params = best_cfg["params"]
    best_iter = best_cfg["best_iteration"]

    lgb_model, lgb_prep = refit_lgb_on_full_train(
        train_df,
        config,
        params=best_params,
        n_estimators=best_iter,
        top_n_venues=top_n_venues,
    )

    lgb_prob = config.predict_fn(
        lgb_model, lgb_prep, test_df, train_df, top_n_venues=top_n_venues
    )
    lgb_metrics = evaluate_predictions(y_test, lgb_prob)

    model_path = model_dir / f"{config.model_basename}_lgb.txt"
    prep_path = model_dir / f"{config.model_basename}_lgb_preprocessor.joblib"
    metrics_path = model_dir / f"{config.model_basename}_lgb_metrics.json"

    lgb_model.booster_.save_model(str(model_path))
    joblib.dump(lgb_prep, prep_path)

    top_venues = train_df["venue"].value_counts().head(top_n_venues).index.tolist()
    metrics_out = {
        "lightgbm_tuned": lgb_metrics,
        "lgb_best_params": best_params,
        "lgb_best_iteration": best_iter,
        "lgb_tune_results": tune_results.round(4).to_dict(orient="records"),
        "top_n_venues": top_n_venues,
        "top_venues": top_venues,
        "train_matches": int(train_df["match_id"].nunique()),
        "test_matches": int(test_df["match_id"].nunique()),
        "feature_count": len(config.feature_cols_xgb),
        "features": config.feature_cols_xgb,
    }
    metrics_path.write_text(json.dumps(metrics_out, indent=2))

    return {
        "config": config,
        "lgb_metrics": lgb_metrics,
        "best_params": best_params,
        "best_iteration": best_iter,
        "tune_results": tune_results,
        "model_path": model_path,
        "prep_path": prep_path,
        "metrics_path": metrics_path,
    }


def load_xgb_metrics(model_dir: Path, model_basename: str) -> dict[str, float]:
    metrics_path = model_dir / f"{model_basename}_metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"XGBoost metrics not found at {metrics_path}. "
            "Run the XGBoost training notebooks first."
        )
    payload = json.loads(metrics_path.read_text())
    return payload["xgboost_tuned"]


def format_comparison_table(
    innings_name: str,
    xgb_metrics: dict[str, float],
    lgb_metrics: dict[str, float],
) -> str:
    lines = [
        f"\n{'=' * 72}",
        f"  {innings_name}: XGBoost vs LightGBM (held-out test set)",
        f"{'=' * 72}",
        f"{'Metric':<28} {'XGBoost':>12} {'LightGBM':>12} {'Δ (LGB-XGB)':>14}",
        f"{'-' * 72}",
    ]
    for key in METRIC_KEYS:
        xgb_val = xgb_metrics[key]
        lgb_val = lgb_metrics[key]
        delta = lgb_val - xgb_val
        lower_better = key in ("log_loss", "brier_score")
        winner = ""
        if abs(delta) > 1e-6:
            lgb_wins = delta < 0 if lower_better else delta > 0
            winner = "  ← LGB" if lgb_wins else "  ← XGB"
        lines.append(
            f"{key:<28} {xgb_val:>12.4f} {lgb_val:>12.4f} {delta:>+14.4f}{winner}"
        )
    lines.append(f"{'-' * 72}")
    return "\n".join(lines)


def run_comparison(
    project_dir: Path | None = None,
    test_fraction: float = 0.2,
    val_fraction: float = 0.15,
    top_n_venues: int = 25,
) -> None:
    project_dir = project_dir or Path(__file__).resolve().parent.parent
    data_csv = project_dir / "data" / "processed" / "t20_processed_standardized.csv"
    model_dir = project_dir / "models"
    model_dir.mkdir(exist_ok=True)

    print(f"Project : {project_dir}")
    print(f"Data    : {data_csv}")
    print(f"LightGBM version: {lgb.__version__}")
    print()

    all_results: list[tuple[str, dict[str, float], dict[str, float]]] = []

    for config in (BAT_CONFIG, CHASE_CONFIG):
        print(f"\nTraining LightGBM — {config.name}")
        print("-" * 50)

        result = train_lgb_for_innings(
            config,
            data_csv=data_csv,
            model_dir=model_dir,
            test_fraction=test_fraction,
            val_fraction=val_fraction,
            top_n_venues=top_n_venues,
        )

        print(f"Best val log loss : {result['best_params']}")
        print(f"Trees (best_iter) : {result['best_iteration']}")
        print(f"Saved model       : {result['model_path']}")
        print(f"Saved metrics     : {result['metrics_path']}")

        xgb_metrics = load_xgb_metrics(model_dir, config.model_basename)
        lgb_metrics = result["lgb_metrics"]
        all_results.append((config.name, xgb_metrics, lgb_metrics))

    for innings_name, xgb_metrics, lgb_metrics in all_results:
        print(format_comparison_table(innings_name, xgb_metrics, lgb_metrics))

    print("\nSummary")
    print("-" * 50)
    for innings_name, xgb_metrics, lgb_metrics in all_results:
        xgb_ll = xgb_metrics["log_loss"]
        lgb_ll = lgb_metrics["log_loss"]
        winner = "LightGBM" if lgb_ll < xgb_ll else "XGBoost"
        print(
            f"  {innings_name}: {winner} wins on log loss "
            f"(XGB {xgb_ll:.4f} vs LGB {lgb_ll:.4f})"
        )


if __name__ == "__main__":
    run_comparison()
