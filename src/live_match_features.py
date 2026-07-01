from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from venue_groupings import (
    add_par_pace_features,
    apply_venue_reference,
    build_venue_mapping_from_venues,
    canonicalize_venue,
    phase_from_over,
)

DEFAULT_MAX_OVERS = 20
DEFAULT_BALLS_PER_OVER = 6

LIVE_METRIC_COLS = [
    "innings",
    "over",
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
    "venue",
    "toss_decision",
    "max_overs",
    "balls_per_over",
    "team_batting",
    "team_bowling",
    "target",
    "is_last_over",
]

VENUE_STAT_COLS = [
    "venue_avg_1st",
    "venue_avg_2nd",
    "venue_n_1st",
    "venue_n_2nd",
    "par_first_innings",
    "above_par_first_innings",
]

VENUE_PAR_COLS = VENUE_STAT_COLS + [
    "venue_avg",
    "par_at_over",
    "score_vs_par_pace",
    "venue_par_at_over",
    "score_vs_venue_avg_pace",
    "target_vs_above_par",
    "chase_pressure",
]

DERIVED_LIVE_COLS = [
    "balls_left",
    "overs_left",
    "wickets_left",
    "CRR",
    "RRR",
    "rr_diff",
    "runs_required",
    "wickets_cat",
    "phase_bucket",
]

VALIDATION_COLS = sorted(
    {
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
        "par_at_over",
        "score_vs_par_pace",
        "venue_par_at_over",
        "score_vs_venue_avg_pace",
        "target_vs_above_par",
        "wickets_cat",
        "phase_bucket",
        "toss_decision",
        "venue",
    }
)

FLOAT_RTOL = 1e-4
FLOAT_ATOL = 1e-3

PHASE_END_OVERS = (6, 10, 15)


def _closest_over_value(innings_dict: dict[int, tuple[int, int]], over_key: int) -> tuple[int, int]:
    if over_key in innings_dict:
        return innings_dict[over_key]
    keys = [k for k in innings_dict if k <= over_key]
    if not keys:
        return (0, 0)
    return innings_dict[max(keys)]


def phase_splits_at_over(
    over: int,
    cum_runs: int,
    cum_wkts: int,
    innings_dict: dict[int, tuple[int, int]],
) -> dict[str, int]:
    """Phase run/wicket splits consistent with training ETL logic."""
    phase_start: dict[str, tuple[int, int]] = {}
    for p, (start, _end) in venue_groupings_phases().items():
        phase_start[p] = _closest_over_value(innings_dict, start - 1) if start > 1 else (0, 0)

    out: dict[str, int] = {}
    for p, (start, end) in venue_groupings_phases().items():
        start_runs, start_wkts = phase_start[p]
        if over < start:
            out[f"phase_{p}_runs_so_far"] = 0
            out[f"phase_{p}_wkts_so_far"] = 0
        elif start <= over <= end:
            out[f"phase_{p}_runs_so_far"] = cum_runs - start_runs
            out[f"phase_{p}_wkts_so_far"] = cum_wkts - start_wkts
        else:
            end_runs, end_wkts = _closest_over_value(innings_dict, end)
            out[f"phase_{p}_runs_so_far"] = end_runs - start_runs
            out[f"phase_{p}_wkts_so_far"] = end_wkts - start_wkts
    return out


def venue_groupings_phases() -> dict[str, tuple[int, int]]:
    from venue_groupings import PHASES

    return PHASES


def score_at_end_of_over(
    over: int,
    fow: list[tuple[int, float]],
    *,
    pp_runs: int | None,
    final_runs: int,
    final_wkts: int,
    max_overs: int,
) -> tuple[int, int]:
    """Interpolate cumulative score at the end of `over` from Cricbuzz FOW + PP."""
    wkts = sum(1 for _score, ov in fow if ov <= over + 0.001)
    if over == 6 and pp_runs is not None:
        return int(pp_runs), int(wkts)

    knots: list[tuple[float, int]] = [(0.0, 0)]
    knots.extend((float(ov), int(score)) for score, ov in sorted(fow, key=lambda x: x[1]))
    knots.append((float(max_overs), int(final_runs)))
    knots = sorted({ov: sc for ov, sc in knots}.items())

    if over <= knots[0][0]:
        return 0, 0

    for (o0, s0), (o1, s1) in zip(knots, knots[1:]):
        if o0 <= over <= o1:
            if o1 == o0:
                runs = s1
            else:
                runs = s0 + (over - o0) / (o1 - o0) * (s1 - s0)
            return int(round(runs)), int(wkts)

    return int(final_runs), int(final_wkts)


def build_innings_dict_to_over(
    over: int,
    fow: list[tuple[int, float]],
    *,
    pp_runs: int | None,
    final_runs: int,
    final_wkts: int,
    max_overs: int,
) -> dict[int, tuple[int, int]]:
    innings_dict: dict[int, tuple[int, int]] = {}
    for ov in range(1, over + 1):
        innings_dict[ov] = score_at_end_of_over(
            ov, fow, pp_runs=pp_runs, final_runs=final_runs, final_wkts=final_wkts, max_overs=max_overs
        )
    return innings_dict


def live_case_from_cricbuzz(
    *,
    label: str,
    cricbuzz_id: str,
    source_url: str,
    innings: int,
    over: int,
    fow: list[tuple[int, float]],
    pp_runs: int | None,
    final_runs: int,
    final_wkts: int,
    venue: str,
    toss_decision: str,
    team_batting: str,
    team_bowling: str,
    max_overs: int = DEFAULT_MAX_OVERS,
    target: int | None = None,
    cum_runs: int | None = None,
    cum_wkts: int | None = None,
) -> dict[str, Any]:
    """Build one live JSON case from Cricbuzz scorecard FOW rows."""
    innings_dict = build_innings_dict_to_over(
        over, fow, pp_runs=pp_runs, final_runs=final_runs, final_wkts=final_wkts, max_overs=max_overs
    )
    if cum_runs is None or cum_wkts is None:
        cum_runs, cum_wkts = innings_dict[over]
    else:
        innings_dict[over] = (int(cum_runs), int(cum_wkts))
    case: dict[str, Any] = {
        "label": label,
        "cricbuzz_id": cricbuzz_id,
        "source_url": source_url,
        "innings": innings,
        "over": over,
        "cum_runs": cum_runs,
        "cum_wkts": cum_wkts,
        "venue": venue,
        "toss_decision": toss_decision,
        "max_overs": max_overs,
        "balls_per_over": DEFAULT_BALLS_PER_OVER,
        "team_batting": team_batting,
        "team_bowling": team_bowling,
        "is_last_over": 0,
        "outside_training_data": True,
    }
    case.update(phase_splits_at_over(over, cum_runs, cum_wkts, innings_dict))
    if innings == 2:
        if target is None:
            raise ValueError("chase cases require target")
        case["target"] = int(target)
    return case


def load_fixture(path: Path | str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _default_paths(project_dir: Path) -> tuple[Path, Path]:
    processed = project_dir / "data" / "processed" / "t20_processed_standardized.csv"
    venue_ref = project_dir / "data" / "processed" / "venue_reference.csv"
    return processed, venue_ref


def _normalize_live_case(case: dict[str, Any]) -> dict[str, Any]:
    row = dict(case)
    row.pop("label", None)
    row["innings"] = int(row["innings"])
    row["over"] = int(row["over"])
    row["cum_runs"] = int(row["cum_runs"])
    row["cum_wkts"] = int(row["cum_wkts"])
    row["max_overs"] = int(row.get("max_overs", DEFAULT_MAX_OVERS))
    row["balls_per_over"] = int(row.get("balls_per_over", DEFAULT_BALLS_PER_OVER))

    for p in range(1, 5):
        row[f"phase_{p}_runs_so_far"] = int(row.get(f"phase_{p}_runs_so_far", 0))
        row[f"phase_{p}_wkts_so_far"] = int(row.get(f"phase_{p}_wkts_so_far", 0))

    if row["innings"] == 2:
        if "target" not in row:
            raise ValueError("innings=2 live JSON must include target")
        row["target"] = int(row["target"])
    else:
        row["target"] = 0

    if "is_last_over" in row and row["is_last_over"] is not None:
        row["is_last_over"] = int(row["is_last_over"])
    return row


def _compute_scoreboard_derived(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    mo = int(out["max_overs"].iloc[0])
    bpo = int(out["balls_per_over"].iloc[0])

    out["balls_left"] = (mo - out["over"]) * bpo
    out["overs_left"] = out["balls_left"] / bpo
    out["wickets_left"] = 10 - out["cum_wkts"]
    out["CRR"] = (
        out["cum_runs"] / out["over"].replace(0, np.nan)
    ).replace([np.inf, -np.inf], 0).fillna(0)

    if "is_last_over" not in out.columns:
        out["is_last_over"] = 0
    out["is_last_over"] = out["is_last_over"].fillna(0).astype(int)

    inn1 = out["innings"] == 1
    out.loc[inn1, "target"] = 0
    out.loc[inn1, "runs_required"] = 0.0
    out.loc[inn1, "RRR"] = 0.0

    mask2 = out["innings"] == 2
    out.loc[mask2, "runs_required"] = out.loc[mask2, "target"] - out.loc[mask2, "cum_runs"]
    out.loc[mask2, "RRR"] = (
        out.loc[mask2, "runs_required"]
        / (out.loc[mask2, "balls_left"] / out.loc[mask2, "balls_per_over"])
    ).replace([np.inf, -np.inf], 0)

    loss = mask2 & (out["balls_left"] == 0) & (out["runs_required"] > 0)
    bowled_out = mask2 & (out["wickets_left"] == 0) & (out["runs_required"] > 0)
    won = mask2 & (out["runs_required"] <= 0)
    out.loc[loss | bowled_out, "RRR"] = 999
    out.loc[won, "RRR"] = 0.0
    out.loc[mask2, "RRR"] = out.loc[mask2, "RRR"].fillna(0.0)

    out["rr_diff"] = out["RRR"] - out["CRR"]
    out.loc[out["innings"] == 1, "rr_diff"] = 0
    out.loc[out["innings"] == 2, "rr_diff"] = out.loc[out["innings"] == 2, "rr_diff"].fillna(0.0)

    out["wickets_cat"] = pd.cut(
        out["wickets_left"],
        bins=[-0.1, 3, 6, 10],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    )
    out["phase_bucket"] = out["over"].map(phase_from_over)
    return out


def _attach_venue_stats_from_match(df: pd.DataFrame, processed_df: pd.DataFrame, match_id: str) -> pd.DataFrame:
    mid = str(match_id)
    match_rows = processed_df[processed_df["match_id"].astype(str) == mid]
    if match_rows.empty:
        raise ValueError(f"match_id {match_id} not found in processed CSV")
    mrow = match_rows.iloc[0]
    out = df.copy()
    for col in VENUE_STAT_COLS:
        out[col] = mrow[col]
    if "venue" in mrow and pd.notna(mrow["venue"]):
        out["venue"] = mrow["venue"]
    if "toss_decision" in mrow and pd.notna(mrow["toss_decision"]):
        out["toss_decision"] = mrow["toss_decision"]
    return out


def _lookup_csv_row(processed_df: pd.DataFrame, match_id: str, innings: int, over: int) -> pd.Series:
    mid = str(match_id)
    rows = processed_df[
        (processed_df["match_id"].astype(str) == mid)
        & (processed_df["innings"] == innings)
        & (processed_df["over"] == over)
    ]
    if rows.empty:
        raise ValueError(f"No CSV row for match_id={match_id} innings={innings} over={over}")
    return rows.iloc[0]


def enrich_match_snapshots(
    cases: list[dict[str, Any]],
    *,
    project_dir: Path | str | None = None,
    processed_csv: Path | str | None = None,
    venue_reference_csv: Path | str | None = None,
) -> pd.DataFrame:
    """Turn minimal live JSON cases into model-ready feature rows."""
    project = Path(project_dir) if project_dir else Path(__file__).resolve().parents[1]
    proc_path = Path(processed_csv) if processed_csv else _default_paths(project)[0]
    venue_ref_path = Path(venue_reference_csv) if venue_reference_csv else _default_paths(project)[1]

    processed_df = pd.read_csv(proc_path, low_memory=False)
    venue_ref = pd.read_csv(venue_ref_path)
    venue_mapping = build_venue_mapping_from_venues(processed_df["venue"].dropna().unique())

    enriched_rows: list[dict[str, Any]] = []
    for case in cases:
        label = case.get("label")
        row = _normalize_live_case(case)
        match_id = row.get("match_id")

        df = pd.DataFrame([row])
        if venue_mapping:
            df["venue"] = df["venue"].apply(lambda v: canonicalize_venue(v, venue_mapping))

        df = _compute_scoreboard_derived(df)

        if match_id:
            df = _attach_venue_stats_from_match(df, processed_df, str(match_id))
            csv_row = _lookup_csv_row(
                processed_df, str(match_id), int(row["innings"]), int(row["over"])
            )
            df["batting_team_won"] = int(csv_row["batting_team_won"])
            if "team_batting" not in row or not row.get("team_batting"):
                df["team_batting"] = csv_row["team_batting"]
            if "team_bowling" not in row or not row.get("team_bowling"):
                df["team_bowling"] = csv_row["team_bowling"]
            df = add_par_pace_features(df)
        else:
            df = apply_venue_reference(df, venue_ref)

        out = df.iloc[0].to_dict()
        if label:
            out["label"] = label
        if match_id:
            out["match_id"] = str(match_id)
        enriched_rows.append(out)

    return pd.DataFrame(enriched_rows)


def validate_against_processed_csv(
    enriched: pd.DataFrame,
    processed_csv: Path | str,
    *,
    cols: list[str] | None = None,
) -> pd.DataFrame:
    """Return rows where enriched features differ from the training CSV."""
    processed_df = pd.read_csv(processed_csv, low_memory=False)
    compare_cols = cols or [c for c in VALIDATION_COLS if c in enriched.columns]
    failures: list[dict[str, Any]] = []

    for idx, row in enriched.iterrows():
        if "match_id" not in row or pd.isna(row["match_id"]):
            continue
        csv_row = _lookup_csv_row(
            processed_df,
            str(row["match_id"]),
            int(row["innings"]),
            int(row["over"]),
        )
        for col in compare_cols:
            if col not in csv_row.index:
                continue
            got = row[col]
            expected = csv_row[col]
            if pd.isna(got) and pd.isna(expected):
                continue
            if col == "wickets_cat":
                if str(got) != str(expected):
                    failures.append(
                        {
                            "label": row.get("label"),
                            "match_id": row["match_id"],
                            "col": col,
                            "enriched": got,
                            "csv": expected,
                        }
                    )
                continue
            if isinstance(expected, (int, np.integer)) and not isinstance(expected, bool):
                if int(got) != int(expected):
                    failures.append(
                        {
                            "label": row.get("label"),
                            "match_id": row["match_id"],
                            "col": col,
                            "enriched": got,
                            "csv": expected,
                        }
                    )
                continue
            if isinstance(expected, (float, np.floating)):
                if not np.isclose(float(got), float(expected), rtol=FLOAT_RTOL, atol=FLOAT_ATOL):
                    failures.append(
                        {
                            "label": row.get("label"),
                            "match_id": row["match_id"],
                            "col": col,
                            "enriched": got,
                            "csv": expected,
                        }
                    )
                continue
            if str(got) != str(expected):
                failures.append(
                    {
                        "label": row.get("label"),
                        "match_id": row["match_id"],
                        "col": col,
                        "enriched": got,
                        "csv": expected,
                    }
                )

    return pd.DataFrame(failures)


def _live_subset(row: dict[str, Any] | pd.Series) -> dict[str, Any]:
    if isinstance(row, pd.Series):
        row = row.to_dict()
    keys = [c for c in LIVE_METRIC_COLS if c in row and pd.notna(row[c])]
    for meta in ("cricbuzz_id", "source_url", "outside_training_data"):
        if meta in row and pd.notna(row[meta]):
            keys = [meta] + keys
    if "match_id" in row and pd.notna(row["match_id"]):
        keys = ["match_id"] + keys
    return {k: row[k] for k in keys}


def _venue_par_subset(row: dict[str, Any] | pd.Series) -> dict[str, Any]:
    if isinstance(row, pd.Series):
        row = row.to_dict()
    out: dict[str, Any] = {}
    for col in VENUE_PAR_COLS + DERIVED_LIVE_COLS:
        if col in row and pd.notna(row[col]):
            out[col] = row[col]
    return out


def build_live_json_export(enriched: pd.DataFrame) -> list[dict[str, Any]]:
    """Split enriched rows into live input vs venue/derived fields."""
    exports: list[dict[str, Any]] = []
    for _, row in enriched.iterrows():
        item: dict[str, Any] = {
            "live": _live_subset(row),
            "venue_par": _venue_par_subset(row),
        }
        if "label" in row and pd.notna(row["label"]):
            item["label"] = row["label"]
        exports.append(item)
    return exports


def predict_from_live(
    live_json: dict[str, Any],
    *,
    innings: int,
    project_dir: Path | str | None = None,
    model_dir: Path | str | None = None,
    processed_csv: Path | str | None = None,
) -> dict[str, Any]:
    """Enrich live JSON and return full features plus win probability."""
    project = Path(project_dir) if project_dir else Path(__file__).resolve().parents[1]
    proc = Path(processed_csv) if processed_csv else _default_paths(project)[0]
    models = Path(model_dir) if model_dir else project / "models"

    live = dict(live_json)
    live["innings"] = int(innings)
    enriched = enrich_match_snapshots([live], project_dir=project, processed_csv=proc)
    export = build_live_json_export(enriched)[0]

    if innings == 1:
        from bat_first_win_model import load_xgb_artifacts, predict_bat_first_win_prob

        model, prep, venue_reference, metrics = load_xgb_artifacts(models, data_csv=proc)
        top_n = int(metrics.get("top_n_venues", 25))
        win_prob = float(
            predict_bat_first_win_prob(
                model, prep, enriched, venue_reference, top_n_venues=top_n
            )[0]
        )
    elif innings == 2:
        from chase_win_model import load_xgb_artifacts, predict_chase_win_prob

        model, prep, venue_reference, metrics = load_xgb_artifacts(models, data_csv=proc)
        top_n = int(metrics.get("top_n_venues", 25))
        win_prob = float(
            predict_chase_win_prob(
                model, prep, enriched, venue_reference, top_n_venues=top_n
            )[0]
        )
    else:
        raise ValueError("innings must be 1 or 2")

    full_features = enriched.iloc[0].to_dict()
    return {
        "label": live_json.get("label"),
        "live": export["live"],
        "venue_par": export["venue_par"],
        "full_features": full_features,
        "win_prob": win_prob,
        "win_pct": round(win_prob * 100, 1),
    }
