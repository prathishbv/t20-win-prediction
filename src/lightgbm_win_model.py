"""Shared LightGBM training utilities and XGBoost vs LightGBM comparison helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb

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

METRIC_KEYS = ("auc", "log_loss", "brier_score", "accuracy_at_50pct")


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


def load_xgb_metrics(model_dir: Path | str, model_basename: str) -> dict[str, float]:
    metrics_path = Path(model_dir) / f"{model_basename}_metrics.json"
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
        winner = ""
        if abs(delta) > 1e-6:
            lower_better = key in ("log_loss", "brier_score")
            lgb_wins = delta < 0 if lower_better else delta > 0
            winner = "  ← LGB" if lgb_wins else "  ← XGB"
        lines.append(
            f"{key:<28} {xgb_val:>12.4f} {lgb_val:>12.4f} {delta:>+14.4f}{winner}"
        )
    lines.append(f"{'-' * 72}")
    return "\n".join(lines)


def compare_with_xgb(
    model_dir: Path | str,
    model_basename: str,
    lgb_metrics: dict[str, float],
    innings_name: str,
) -> str:
    xgb_metrics = load_xgb_metrics(model_dir, model_basename)
    return format_comparison_table(innings_name, xgb_metrics, lgb_metrics)
