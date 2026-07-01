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

PHASES = {
    "1": (1, 6),
    "2": (7, 10),
    "3": (11, 15),
    "4": (16, 20),
}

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

VENUE_SUBSTRING_ALIASES: list[tuple[str, str]] = sorted(
    [
        ("punjab cricket association is bindra", "punjab mohali"),
        ("punjab cricket association stadium", "punjab mohali"),
        ("punjab cricket association", "punjab mohali"),
        ("rajiv gandhi international", "rajiv gandhi hyderabad"),
        ("maharashtra cricket association", "maharashtra pune"),
        ("himachal pradesh cricket association", "himachal dharamsala"),
        ("dr. y.s. rajasekhara reddy aca-vdca", "aca vdca visakhapatnam"),
        ("dr y.s. rajasekhara reddy aca-vdca", "aca vdca visakhapatnam"),
        ("rajasekhara reddy aca-vdca", "aca vdca visakhapatnam"),
        ("maharaja yadavindra singh international", "yadavindra chandigarh"),
        ("shaheed veer narayan singh international", "shaheed veer raipur"),
        ("sawai mansingh stadium", "sawai mansingh jaipur"),
        ("narendra modi stadium", "narendra modi ahmedabad"),
        ("sardar patel stadium", "narendra modi ahmedabad"),
        ("gahanga international cricket", "gahanga rwanda"),
        ("shere bangla national", "shere bangla mirpur"),
        ("m.chinnaswamy", "chinnaswamy"),
        ("m chinnaswamy", "chinnaswamy"),
        ("ma chidambaram", "ma chidambaram"),
        ("feroz shah kotla", "arun jaitley"),
        ("arun jaitley", "arun jaitley"),
        ("dr dy patil", "dy patil mumbai"),
        ("brabourne", "brabourne mumbai"),
        ("holkar cricket", "holkar indore"),
        ("holkar", "holkar indore"),
        ("supersport park", "supersport centurion"),
        ("sylhet international", "sylhet"),
        ("sylhet stadium", "sylhet"),
        ("wankhede", "wankhede mumbai"),
        ("eden gardens", "eden gardens kolkata"),
        ("motera", "narendra modi ahmedabad"),
        ("chepauk", "ma chidambaram"),
        ("vidarbha cricket association", "vidarbha nagpur"),
        ("saurashtra cricket association", "saurashtra rajkot"),
        ("western australia cricket association", "waca"),
        ("w.a.c.a.", "waca"),
    ],
    key=lambda item: len(item[0]),
    reverse=True,
)

_NOISE_TOKENS = (
    "the",
    "international",
    "cricket club",
    "cricket",
    "stadium",
    "ground",
    "oval",
    "park",
    "field",
    "sports",
    "association",
    "national",
    "complex",
)


def standardize_venue_name(name: str) -> str:
    if not name or (isinstance(name, float) and pd.isna(name)):
        return ""

    raw = str(name).strip()
    lower = raw.lower()
    lower = re.sub(r"\.\s+", ", ", lower)

    for needle, canonical in VENUE_SUBSTRING_ALIASES:
        if needle in lower:
            return canonical

    name = lower
    name = re.sub(r"(,.*|\(.*\))", "", name).strip()
    name = name.replace(".", " ")

    for token in _NOISE_TOKENS:
        name = re.sub(rf"\b{re.escape(token)}\b", " ", name)

    name = re.sub(r"\s+", " ", name).strip()
    return name or lower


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


def merge_groupings(*sources: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Union grouping dicts so shared variants end up in one bucket."""
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for groupings in sources:
        for variants in groupings.values():
            if not variants:
                continue
            anchor = variants[0]
            for variant in variants[1:]:
                union(anchor, variant)

    merged: Dict[str, List[str]] = defaultdict(list)
    seen_variant: set[str] = set()
    for groupings in sources:
        for variants in groupings.values():
            for variant in variants:
                if variant in seen_variant:
                    continue
                seen_variant.add(variant)
                merged[find(variant)].append(variant)

    return {k: sorted(v, key=len) for k, v in merged.items() if v}


def build_venue_mapping_from_venues(venues: Iterable[str]) -> Dict[str, str]:
    return build_venue_mapping(build_groupings_from_venues(venues))


def build_venue_mapping_for_venues(
    venues: Iterable[str],
    static_groupings: Dict[str, List[str]] | None = None,
) -> Dict[str, str]:
    """Build variant -> canonical map from data venues, optionally merged with JSON groupings."""
    auto = build_groupings_from_venues(venues)
    groupings = merge_groupings(auto, static_groupings) if static_groupings else auto
    return build_venue_mapping(groupings)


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


def _canonicalize_venues_in_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Map venue name variants to one canonical string before venue stats."""
    out = df.copy()
    venues = out["venue"].dropna().unique()
    mapping = build_venue_mapping_from_venues(venues)
    out["venue"] = out["venue"].apply(lambda v: canonicalize_venue(v, mapping))
    return out


def _consolidate_venue_reference(venue_ref: pd.DataFrame) -> pd.DataFrame:
    """Collapse any remaining alias rows into one row per real venue."""
    if venue_ref.empty:
        return venue_ref

    stat_cols = [
        "venue_avg_1st",
        "venue_avg_2nd",
        "venue_n_1st",
        "venue_n_2nd",
        "par_first_innings",
        "above_par_first_innings",
    ]
    venue_ref = venue_ref.copy()
    venue_ref["_venue_key"] = venue_ref["venue"].map(standardize_venue_name)

    rows = []
    for _, grp in venue_ref.groupby("_venue_key", sort=True):
        grp = grp.sort_values("latest_match_date")
        canonical = pick_canonical(grp["venue"].tolist())
        latest = grp.iloc[-1]
        rows.append(
            {
                "venue": canonical,
                "venue_matches": int(grp["venue_matches"].sum()),
                "latest_match_date": grp["latest_match_date"].max(),
                **{col: latest[col] for col in stat_cols},
            }
        )

    return pd.DataFrame(rows).sort_values("venue").reset_index(drop=True)


def compute_expanding_venue_stats(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    work = _canonicalize_venues_in_frame(df)
    final = (
        work.sort_values(["date", "match_id", "innings", "over"])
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
    venue_ref = _consolidate_venue_reference(venue_ref)
    return match_stats, venue_ref


def phase_from_over(over: int) -> str:
    if over <= PHASES["1"][1]:
        return "Powerplay"
    if over <= PHASES["2"][1]:
        return "Middle1"
    if over <= PHASES["3"][1]:
        return "Middle2"
    return "Death"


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


def apply_venue_reference(df: pd.DataFrame, venue_ref: pd.DataFrame) -> pd.DataFrame:
    """Attach venue par stats from venue_reference.csv (live inference for new matches)."""
    stat_cols = [
        "venue_avg_1st",
        "venue_avg_2nd",
        "venue_n_1st",
        "venue_n_2nd",
        "par_first_innings",
        "above_par_first_innings",
    ]
    lookup = venue_ref.set_index("venue")[stat_cols]
    out = df.copy()
    for col in stat_cols:
        out[col] = out["venue"].map(lookup[col])

    out["venue_avg_1st"] = out["venue_avg_1st"].fillna(DEFAULT_AVG_1ST)
    out["venue_avg_2nd"] = out["venue_avg_2nd"].fillna(DEFAULT_AVG_2ND)
    out["venue_n_1st"] = out["venue_n_1st"].fillna(0).astype(int)
    out["venue_n_2nd"] = out["venue_n_2nd"].fillna(0).astype(int)
    out["par_first_innings"] = out["par_first_innings"].fillna(out["venue_avg_2nd"] + PAR_MARGIN)
    out["above_par_first_innings"] = out["above_par_first_innings"].fillna(
        out["venue_avg_2nd"] + ABOVE_PAR_MARGIN
    )
    return add_par_pace_features(out)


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
