from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

PAR_MARGIN = 13
ABOVE_PAR_MARGIN = 20

VENUE_SHRINK_K = 10
DEFAULT_AVG_1ST = 155.0
DEFAULT_AVG_2ND = 145.0

RECENCY_HALFLIFE_YEARS = 3.0

EXPORT_COLS = [
    "match_id",
    "innings",
    "over",
    "is_last_over",
    "team_batting",
    "team_bowling",
    "is_chasing_team",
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
    "series_name",
    "season",
    "event_match_number",
    "teams",
    "city",
    "venue",
    "venue_raw",
    "date",
    "toss_winner",
    "toss_decision",
    "match_type",
    "match_result",
    "gender",
    "max_overs",
    "balls_per_over",
    "wickets_cat",
    "phase_bucket",
    "venue_avg_1st",
    "venue_avg_2nd",
    "venue_avg",
    "venue_n_1st",
    "venue_n_2nd",
    "par_first_innings",
    "above_par_first_innings",
    "par_at_over",
    "score_vs_par_pace",
    "target_vs_above_par",
    "venue_par_at_over",
    "score_vs_venue_avg_pace",
    "chase_pressure",
    "batting_team_won",
    "years_ago",
    "sample_weight",
]

# Match-outcome targets — use as y during training, never as model features.
TARGET_COLS = ["batting_team_won"]


def standardize_venue_name(name: str) -> str:
    if not name or (isinstance(name, float) and pd.isna(name)):
        return ""

    name = str(name).lower()
    name = re.sub(r"(,.*|\(.*\))", "", name).strip()

    name = name.replace("the", "")
    name = name.replace("stadium", "")
    name = name.replace("ground", "")
    name = name.replace("cricket club", "")
    name = name.replace("cricket", "")
    name = name.replace("park", "")

    name = name.replace("shere bangla national", "mirpur")
    name = name.replace("national", "")
    name = name.replace("w.a.c.a.", "waca")
    name = name.replace("western australia association", "waca")
    name = name.replace("m.chinnaswamy", "chinnaswamy")
    name = name.replace("feroz shah kotla", "arun jaitley")
    name = name.replace("jawaharlal nehru", "ma chidambaram")

    return re.sub(r"\s+", " ", name).strip()


def pick_canonical(variants: Iterable[str]) -> str:
    variants = list(variants)
    if not variants:
        return ""
    return max(variants, key=len)


def build_groupings_from_venues(venues: Iterable[str]) -> Dict[str, List[str]]:
    grouped: Dict[str, List[str]] = defaultdict(list)

    for original in venues:
        if not original or (isinstance(original, float) and pd.isna(original)):
            continue
        original = str(original).strip()
        key = standardize_venue_name(original)
        if not key:
            key = original.lower()
        if original not in grouped[key]:
            grouped[key].append(original)

    return {k: sorted(v, key=len) for k, v in grouped.items()}


def build_venue_mapping(groupings: Dict[str, List[str]]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for variants in groupings.values():
        canonical = pick_canonical(variants)
        for v in variants:
            mapping[v] = canonical
    return mapping


def canonicalize_venue(name: str, mapping: Dict[str, str]) -> str:
    if not name or (isinstance(name, float) and pd.isna(name)):
        return name
    return mapping.get(str(name), name)


def extract_venues_from_json_glob(json_glob: str) -> pd.DataFrame:
    from glob import glob

    rows = []
    for path in glob(json_glob):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            info = data.get("info", {}) or {}
            venue = info.get("venue")
            if venue:
                rows.append(
                    {
                        "venue": venue,
                        "match_id": Path(path).stem,
                        "city": info.get("city"),
                        "match_type": info.get("match_type"),
                    }
                )
        except Exception:
            continue
    return pd.DataFrame(rows)


def save_groupings(
    groupings: Dict[str, List[str]],
    out_json: Path,
    out_aliases_csv: Path,
    out_review_csv: Path,
) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(groupings, f, indent=2, ensure_ascii=False)

    alias_rows = []
    for key, variants in groupings.items():
        canonical = pick_canonical(variants)
        for v in variants:
            alias_rows.append({"group_key": key, "variant": v, "canonical": canonical})
    pd.DataFrame(alias_rows).to_csv(out_aliases_csv, index=False)

    multi = {k: v for k, v in groupings.items() if len(v) > 1}
    review_rows = []
    for key, variants in sorted(multi.items(), key=lambda x: -len(x[1])):
        review_rows.append(
            {
                "group_key": key,
                "canonical": pick_canonical(variants),
                "variant_count": len(variants),
                "variants": " | ".join(variants),
            }
        )
    pd.DataFrame(review_rows).to_csv(out_review_csv, index=False)


def groupings_from_aliases_csv(csv_path: Path) -> Dict[str, List[str]]:
    df = pd.read_csv(csv_path)
    grouped: Dict[str, List[str]] = defaultdict(list)
    for _, row in df.iterrows():
        key = row.get("group_key")
        if pd.isna(key) or key == "":
            key = standardize_venue_name(str(row["variant"]))
        variant = str(row["variant"])
        if variant not in grouped[key]:
            grouped[key].append(variant)
    return {k: sorted(v, key=len) for k, v in grouped.items()}


def _exp_weighted_mean(
    values: list,
    dates: list,
    ref_date,
    halflife_years: float = RECENCY_HALFLIFE_YEARS,
) -> float:
    if not values:
        return np.nan
    ref = pd.Timestamp(ref_date)
    dts = pd.to_datetime(dates)
    years_ago = (ref - dts).days / 365.25
    weights = np.exp(-np.log(2) * years_ago / halflife_years)
    return float(np.average(values, weights=weights))


def _shrunk(stat: float, n: int, global_stat: float, k: int = VENUE_SHRINK_K) -> float:
    if pd.isna(global_stat):
        global_stat = stat
    if n == 0 or pd.isna(stat):
        return global_stat
    return (n * stat + k * global_stat) / (n + k)


def compute_expanding_venue_stats(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    final = (
        df.sort_values(["date", "match_id", "innings", "over"])
        .groupby(["match_id", "innings"], as_index=False)
        .tail(1)[["match_id", "innings", "venue", "date", "cum_runs"]]
    )
    inn1 = final.loc[final["innings"] == 1, ["match_id", "venue", "date", "cum_runs"]].rename(
        columns={"cum_runs": "score_1st"}
    )
    inn2 = final.loc[final["innings"] == 2, ["match_id", "cum_runs"]].rename(
        columns={"cum_runs": "score_2nd"}
    )
    matches = inn1.merge(inn2, on="match_id", how="left").sort_values(["date", "match_id"])

    venue_hist: Dict[str, list] = {}
    global_1st_hist: list = []
    global_2nd_hist: list = []
    records = []

    for _, row in matches.iterrows():
        venue = row["venue"]
        ref_date = row["date"]
        hist = venue_hist.get(venue, [])

        g1_scores = [h["score_1st"] for h in hist if h.get("score_1st") is not None]
        g1_dates = [h["date"] for h in hist if h.get("score_1st") is not None]
        g2_scores = [h["score_2nd"] for h in hist if h.get("score_2nd") is not None]
        g2_dates = [h["date"] for h in hist if h.get("score_2nd") is not None]

        glob_1st_dates = [h[0] for h in global_1st_hist]
        glob_1st_scores = [h[1] for h in global_1st_hist]
        glob_2nd_dates = [h[0] for h in global_2nd_hist]
        glob_2nd_scores = [h[1] for h in global_2nd_hist]

        raw_v1 = _exp_weighted_mean(g1_scores, g1_dates, ref_date)
        raw_v2 = _exp_weighted_mean(g2_scores, g2_dates, ref_date)
        raw_g1 = _exp_weighted_mean(glob_1st_scores, glob_1st_dates, ref_date)
        raw_g2 = _exp_weighted_mean(glob_2nd_scores, glob_2nd_dates, ref_date)

        glob_1st = raw_g1 if not pd.isna(raw_g1) else DEFAULT_AVG_1ST
        glob_2nd = raw_g2 if not pd.isna(raw_g2) else DEFAULT_AVG_2ND

        venue_avg_1st = _shrunk(raw_v1, len(g1_scores), glob_1st)
        venue_avg_2nd = _shrunk(raw_v2, len(g2_scores), glob_2nd)

        records.append(
            {
                "match_id": row["match_id"],
                "venue_avg_1st": venue_avg_1st,
                "venue_avg_2nd": venue_avg_2nd,
                "venue_n_1st": len(g1_scores),
                "venue_n_2nd": len(g2_scores),
                "par_first_innings": venue_avg_2nd + PAR_MARGIN,
                "above_par_first_innings": venue_avg_2nd + ABOVE_PAR_MARGIN,
            }
        )

        venue_hist.setdefault(venue, []).append(
            {
                "date": ref_date,
                "score_1st": row["score_1st"],
                "score_2nd": row["score_2nd"] if pd.notna(row["score_2nd"]) else None,
            }
        )
        global_1st_hist.append((ref_date, row["score_1st"]))
        if pd.notna(row["score_2nd"]):
            global_2nd_hist.append((ref_date, row["score_2nd"]))

    match_stats = pd.DataFrame(records)
    latest_stats = (
        match_stats.merge(matches[["match_id", "venue", "date"]], on="match_id")
        .sort_values(["venue", "date"])
        .groupby("venue", as_index=False)
        .tail(1)[
            [
                "venue",
                "venue_avg_1st",
                "venue_avg_2nd",
                "venue_n_1st",
                "venue_n_2nd",
                "par_first_innings",
                "above_par_first_innings",
            ]
        ]
    )
    venue_ref = (
        matches.groupby("venue", as_index=False)
        .agg(venue_matches=("match_id", "count"), latest_match_date=("date", "max"))
        .merge(latest_stats, on="venue", how="left")
    )
    return match_stats, venue_ref


def add_par_pace_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["venue_avg"] = np.where(out["innings"] == 1, out["venue_avg_1st"], out["venue_avg_2nd"])

    out["par_at_over"] = np.where(
        out["innings"] == 1,
        out["par_first_innings"] * out["over"] / out["max_overs"],
        0.0,
    )
    out["score_vs_par_pace"] = np.where(
        out["innings"] == 1,
        out["cum_runs"] - out["par_at_over"],
        0.0,
    )
    out["target_vs_above_par"] = np.where(
        out["innings"] == 2,
        out["target"] - out["above_par_first_innings"],
        0.0,
    )
    out["venue_par_at_over"] = np.where(
        out["innings"] == 1,
        out["venue_avg_1st"] * out["over"] / out["max_overs"],
        0.0,
    )
    out["score_vs_venue_avg_pace"] = np.where(
        out["innings"] == 1,
        out["cum_runs"] - out["venue_par_at_over"],
        0.0,
    )
    
    mask2 = out["innings"] == 2
    if "rr_diff" not in out.columns:
        out["rr_diff"] = np.where(mask2, out["RRR"] - out["CRR"], 0.0)

    wickets_safe = out["wickets_left"].clip(lower=1)
    rate_pressure = out["rr_diff"] * out["overs_left"] / wickets_safe

    chase_won = mask2 & (out["runs_required"] <= 0)
    chase_lost = mask2 & (out["runs_required"] > 0) & (
        (out["wickets_left"] == 0) | (out["balls_left"] == 0)
    )
    active_chase = mask2 & ~chase_won & ~chase_lost

    out["chase_pressure"] = 0.0
    out.loc[active_chase, "chase_pressure"] = rate_pressure[active_chase]
    out.loc[chase_lost, "chase_pressure"] = out.loc[chase_lost, "runs_required"]
    return out


def select_export_columns(df: pd.DataFrame) -> pd.DataFrame:
    leak_cols = {
        "final_innings_score",
        "phase",
        "winner",
        "chase_result",
    }
    cols = [c for c in EXPORT_COLS if c in df.columns]
    extra = [c for c in df.columns if c not in cols and c not in leak_cols]
    return df[cols + extra].copy()
