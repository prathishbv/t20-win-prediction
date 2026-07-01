"""Build live test fixtures from Cricbuzz scorecard FOW data (outside training set)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))

from live_match_features import live_case_from_cricbuzz

# FOW tuples: (score_at_fall, over_decimal) from Cricbuzz scorecards.

IRE_IND = {
    "cricbuzz_id": "150986",
    "url": "https://www.cricbuzz.com/live-cricket-scores/150986/ire-vs-ind-2nd-t20i-india-tour-of-ireland-2026",
    "venue": "Civil Service Cricket Club, Stormont, Belfast",
    "toss_decision": "field",
    "ire_fow": [(17, 1.5), (21, 2.2), (48, 7.3), (113, 14.4), (113, 14.5), (144, 18.3), (153, 19.4), (154, 19.6)],
    "ire_pp": 44,
    "ire_final": (154, 8),
    "ind_fow": [(0, 0.1), (1, 0.4), (19, 2.4), (35, 4.5), (74, 11.3), (109, 16.1), (117, 17.2), (121, 17.5), (147, 19.5)],
    "ind_pp": 41,
    "ind_final": (153, 9),
    "target": 155,
}

MLC_SOR_TSK = {
    "cricbuzz_id": "150623",
    "url": "https://www.cricbuzz.com/live-cricket-scores/150623/sor-vs-tsk-1st-match-major-league-cricket-2026",
    "venue": "Grand Prairie Stadium, Dallas",
    "toss_decision": "field",
    "sor_fow": [(191, 17.2), (206, 19.2)],
    "sor_pp": 57,
    "sor_final": (220, 2),
    "tsk_fow": [(1, 0.2), (96, 6.3), (126, 10.4), (165, 14.1)],
    "tsk_pp": 89,
    "tsk_final": (221, 4),
    "target": 221,
}

MLC_SFU_LAKR = {
    "cricbuzz_id": "150630",
    "url": "https://www.cricbuzz.com/live-cricket-scores/150630/sfu-vs-lakr-2nd-match-major-league-cricket-2026",
    "venue": "Grand Prairie Stadium, Dallas",
    "toss_decision": "field",
    "max_overs": 14,
    "sfu_fow": [(70, 5.4), (92, 7.3), (122, 9.4), (127, 10.6), (136, 12.4), (143, 13.3), (143, 13.4)],
    "sfu_pp": 48,
    "sfu_final": (150, 7),
    "lakr_fow": [(70, 5.6), (99, 9.4), (146, 12.5)],
    "lakr_pp": 54,
    "lakr_final": (154, 3),
    "target": 151,
}

KENT_MDX = {
    "cricbuzz_id": "145718",
    "url": "https://www.cricbuzz.com/live-cricket-scores/145718/kent-vs-mdx-3rd-match-t20-blast-2026",
    "venue": "Lord's, London",
    "toss_decision": "bat",
    "kent_fow": [(40, 3.4), (91, 8.2), (133, 13.1), (133, 13.3), (150, 14.6)],
    "kent_pp": 70,
    "kent_final": (208, 6),
    "mdx_fow": [(61, 5.3), (89, 7.6), (125, 12.4), (125, 12.6), (141, 15.3), (141, 15.6), (158, 17.3), (172, 19.3)],
    "mdx_pp": 65,
    "mdx_final": (181, 8),
    "target": 209,
}

WORCS_LEIC = {
    "cricbuzz_id": "145740",
    "url": "https://www.cricbuzz.com/live-cricket-scores/145740/worcs-vs-leic-9th-match-t20-blast-2026",
    "venue": "Grace Road, Leicester",
    "toss_decision": "field",
    "worcs_fow": [(43, 3.5), (60, 5.6), (100, 10.5), (110, 11.2), (150, 15.1), (151, 15.4), (164, 16.5), (173, 17.4), (185, 19.3)],
    "worcs_pp": 60,
    "worcs_final": (188, 9),
    "leic_fow": [(27, 4.2), (31, 5.2), (32, 5.5), (81, 10.5)],
    "leic_pp": 37,
    "leic_final": (170, 4),
    "target": 189,
}

GLAM_GLOUCS = {
    "cricbuzz_id": "145860",
    "url": "https://www.cricbuzz.com/live-cricket-scores/145860/glam-vs-gloucs-10th-match-t20-blast-2026",
    "venue": "Sophia Gardens, Cardiff",
    "toss_decision": "bat",
    "glam_fow": [(2, 0.3), (15, 2.6), (26, 4.1), (44, 8.2), (45, 8.5), (90, 13.4), (147, 18.3), (156, 19.5)],
    "glam_pp": 35,
    "glam_final": (157, 8),
    "gloucs_fow": [(6, 0.5), (6, 0.6), (7, 1.5), (78, 8.6), (84, 10.2), (109, 13.1), (115, 15.2), (121, 16.5)],
    "gloucs_pp": 47,
    "gloucs_final": (158, 8),
    "target": 158,
}


def _bat_cases() -> list[dict]:
    m = IRE_IND
    mo = 20
    cases = [
        live_case_from_cricbuzz(
            label="IRE vs IND — Ireland over 6 (PP end 44/2)",
            cricbuzz_id=m["cricbuzz_id"],
            source_url=m["url"],
            innings=1,
            over=6,
            fow=m["ire_fow"],
            pp_runs=m["ire_pp"],
            final_runs=m["ire_final"][0],
            final_wkts=m["ire_final"][1],
            venue=m["venue"],
            toss_decision=m["toss_decision"],
            team_batting="Ireland",
            team_bowling="India",
            max_overs=mo,
        ),
        live_case_from_cricbuzz(
            label="MLC — Seattle Orcas over 12 (133/1)",
            cricbuzz_id=MLC_SOR_TSK["cricbuzz_id"],
            source_url=MLC_SOR_TSK["url"],
            innings=1,
            over=12,
            fow=MLC_SOR_TSK["sor_fow"],
            pp_runs=MLC_SOR_TSK["sor_pp"],
            final_runs=MLC_SOR_TSK["sor_final"][0],
            final_wkts=MLC_SOR_TSK["sor_final"][1],
            venue=MLC_SOR_TSK["venue"],
            toss_decision=MLC_SOR_TSK["toss_decision"],
            team_batting="Seattle Orcas",
            team_bowling="Texas Super Kings",
            cum_runs=133,
            cum_wkts=1,
        ),
        live_case_from_cricbuzz(
            label="MLC — SFU over 8 (rain 14-over game)",
            cricbuzz_id=MLC_SFU_LAKR["cricbuzz_id"],
            source_url=MLC_SFU_LAKR["url"],
            innings=1,
            over=8,
            fow=MLC_SFU_LAKR["sfu_fow"],
            pp_runs=MLC_SFU_LAKR["sfu_pp"],
            final_runs=MLC_SFU_LAKR["sfu_final"][0],
            final_wkts=MLC_SFU_LAKR["sfu_final"][1],
            venue=MLC_SFU_LAKR["venue"],
            toss_decision=MLC_SFU_LAKR["toss_decision"],
            team_batting="San Francisco Unicorns",
            team_bowling="Los Angeles Knight Riders",
            max_overs=MLC_SFU_LAKR["max_overs"],
        ),
        live_case_from_cricbuzz(
            label="T20 Blast — Kent over 10 at Lord's",
            cricbuzz_id=KENT_MDX["cricbuzz_id"],
            source_url=KENT_MDX["url"],
            innings=1,
            over=10,
            fow=KENT_MDX["kent_fow"],
            pp_runs=KENT_MDX["kent_pp"],
            final_runs=KENT_MDX["kent_final"][0],
            final_wkts=KENT_MDX["kent_final"][1],
            venue=KENT_MDX["venue"],
            toss_decision=KENT_MDX["toss_decision"],
            team_batting="Kent",
            team_bowling="Middlesex",
        ),
        live_case_from_cricbuzz(
            label="T20 Blast — Worcestershire over 12",
            cricbuzz_id=WORCS_LEIC["cricbuzz_id"],
            source_url=WORCS_LEIC["url"],
            innings=1,
            over=12,
            fow=WORCS_LEIC["worcs_fow"],
            pp_runs=WORCS_LEIC["worcs_pp"],
            final_runs=WORCS_LEIC["worcs_final"][0],
            final_wkts=WORCS_LEIC["worcs_final"][1],
            venue=WORCS_LEIC["venue"],
            toss_decision=WORCS_LEIC["toss_decision"],
            team_batting="Worcestershire",
            team_bowling="Leicestershire",
        ),
        live_case_from_cricbuzz(
            label="T20 Blast — Glamorgan over 13 (90/6)",
            cricbuzz_id=GLAM_GLOUCS["cricbuzz_id"],
            source_url=GLAM_GLOUCS["url"],
            innings=1,
            over=13,
            fow=GLAM_GLOUCS["glam_fow"],
            pp_runs=GLAM_GLOUCS["glam_pp"],
            final_runs=GLAM_GLOUCS["glam_final"][0],
            final_wkts=GLAM_GLOUCS["glam_final"][1],
            venue=GLAM_GLOUCS["venue"],
            toss_decision=GLAM_GLOUCS["toss_decision"],
            team_batting="Glamorgan",
            team_bowling="Gloucestershire",
            cum_runs=90,
            cum_wkts=6,
        ),
    ]
    return cases


def _chase_cases() -> list[dict]:
    cases = [
        live_case_from_cricbuzz(
            label="IRE vs IND — India over 16 (109/6, need 46)",
            cricbuzz_id=IRE_IND["cricbuzz_id"],
            source_url=IRE_IND["url"],
            innings=2,
            over=16,
            fow=IRE_IND["ind_fow"],
            pp_runs=IRE_IND["ind_pp"],
            final_runs=IRE_IND["ind_final"][0],
            final_wkts=IRE_IND["ind_final"][1],
            venue=IRE_IND["venue"],
            toss_decision=IRE_IND["toss_decision"],
            team_batting="India",
            team_bowling="Ireland",
            target=IRE_IND["target"],
            cum_runs=109,
            cum_wkts=6,
        ),
        live_case_from_cricbuzz(
            label="T20 Blast — Leicestershire over 18 (144/4, need 45)",
            cricbuzz_id=WORCS_LEIC["cricbuzz_id"],
            source_url=WORCS_LEIC["url"],
            innings=2,
            over=18,
            fow=WORCS_LEIC["leic_fow"],
            pp_runs=WORCS_LEIC["leic_pp"],
            final_runs=WORCS_LEIC["leic_final"][0],
            final_wkts=WORCS_LEIC["leic_final"][1],
            venue=WORCS_LEIC["venue"],
            toss_decision=WORCS_LEIC["toss_decision"],
            team_batting="Leicestershire",
            team_bowling="Worcestershire",
            target=WORCS_LEIC["target"],
            cum_runs=144,
            cum_wkts=4,
        ),
        live_case_from_cricbuzz(
            label="MLC — TSK chase over 14 (165/4, need 56)",
            cricbuzz_id=MLC_SOR_TSK["cricbuzz_id"],
            source_url=MLC_SOR_TSK["url"],
            innings=2,
            over=14,
            fow=MLC_SOR_TSK["tsk_fow"],
            pp_runs=MLC_SOR_TSK["tsk_pp"],
            final_runs=MLC_SOR_TSK["tsk_final"][0],
            final_wkts=MLC_SOR_TSK["tsk_final"][1],
            venue=MLC_SOR_TSK["venue"],
            toss_decision=MLC_SOR_TSK["toss_decision"],
            team_batting="Texas Super Kings",
            team_bowling="Seattle Orcas",
            target=MLC_SOR_TSK["target"],
            cum_runs=165,
            cum_wkts=4,
        ),
        live_case_from_cricbuzz(
            label="MLC — LAKR over 12 (147/3, need 4) rain game",
            cricbuzz_id=MLC_SFU_LAKR["cricbuzz_id"],
            source_url=MLC_SFU_LAKR["url"],
            innings=2,
            over=12,
            fow=MLC_SFU_LAKR["lakr_fow"],
            pp_runs=MLC_SFU_LAKR["lakr_pp"],
            final_runs=MLC_SFU_LAKR["lakr_final"][0],
            final_wkts=MLC_SFU_LAKR["lakr_final"][1],
            venue=MLC_SFU_LAKR["venue"],
            toss_decision=MLC_SFU_LAKR["toss_decision"],
            team_batting="Los Angeles Knight Riders",
            team_bowling="San Francisco Unicorns",
            max_overs=MLC_SFU_LAKR["max_overs"],
            target=MLC_SFU_LAKR["target"],
            cum_runs=147,
            cum_wkts=3,
        ),
        live_case_from_cricbuzz(
            label="T20 Blast — Middlesex over 17 (158/7, need 51)",
            cricbuzz_id=KENT_MDX["cricbuzz_id"],
            source_url=KENT_MDX["url"],
            innings=2,
            over=17,
            fow=KENT_MDX["mdx_fow"],
            pp_runs=KENT_MDX["mdx_pp"],
            final_runs=KENT_MDX["mdx_final"][0],
            final_wkts=KENT_MDX["mdx_final"][1],
            venue=KENT_MDX["venue"],
            toss_decision="field",
            team_batting="Middlesex",
            team_bowling="Kent",
            target=KENT_MDX["target"],
            cum_runs=158,
            cum_wkts=7,
        ),
        live_case_from_cricbuzz(
            label="T20 Blast — Gloucestershire over 18 (143/8, need 15)",
            cricbuzz_id=GLAM_GLOUCS["cricbuzz_id"],
            source_url=GLAM_GLOUCS["url"],
            innings=2,
            over=18,
            fow=GLAM_GLOUCS["gloucs_fow"],
            pp_runs=GLAM_GLOUCS["gloucs_pp"],
            final_runs=GLAM_GLOUCS["gloucs_final"][0],
            final_wkts=GLAM_GLOUCS["gloucs_final"][1],
            venue=GLAM_GLOUCS["venue"],
            toss_decision="field",
            team_batting="Gloucestershire",
            team_bowling="Glamorgan",
            target=GLAM_GLOUCS["target"],
            cum_runs=143,
            cum_wkts=8,
        ),
    ]
    return cases


def main() -> None:
    out_dir = Path(__file__).parent
    bat = {
        "description": (
            "Six in-progress 1st-innings snapshots from 2026 Cricbuzz matches NOT in "
            "data/raw/t20s_male_json. Venue/par from venue_reference.csv."
        ),
        "cases": _bat_cases(),
    }
    chase = {
        "description": (
            "Six in-progress chase snapshots from the same Cricbuzz matches (outside training set)."
        ),
        "cases": _chase_cases(),
    }
    for name, payload in [("bat_first_live_cases.json", bat), ("chase_live_cases.json", chase)]:
        path = out_dir / name
        path.write_text(json.dumps(payload, indent=2))
        print("wrote", path, len(payload["cases"]), "cases")
        for c in payload["cases"]:
            need = c["target"] - c["cum_runs"] if c["innings"] == 2 else None
            extra = f", need {need}" if need is not None else ""
            print(f"  {c['label']}: {c['cum_runs']}/{c['cum_wkts']} over {c['over']}{extra}")


if __name__ == "__main__":
    main()
