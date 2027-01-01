"""Data loader and cleaner for Betfair Exchange A-League Women historical CSVs.

Downloads (if missing) and parses all seasons (2020-21 through 2026-27) of
Betfair Australia's free A-League Women Exchange CSV files.

Key design choice:
- Uses `IS_WINNER` directly as the ground truth target for every market rather
  than filtering on `HOME_SCORE.notna()`, because Betfair's score parser
  drops ~25 high-scoring matches (4-8 goals) where `TOTAL_GOALS` and
  `IS_WINNER` are valid. Filtering on `HOME_SCORE` introduces severe
  survivorship bias in favor of Under bets.
"""

from __future__ import annotations

import glob
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


def power_devig_2way(odds_a: float, odds_b: float) -> float:
    """Return Power-devigged fair probability for outcome A in a 2-way market.

    Solves (1/odds_a)^k + (1/odds_b)^k = 1 to account for favorite-longshot bias.
    """
    q1, q2 = 1.0 / odds_a, 1.0 / odds_b
    if q1 + q2 <= 1.0001:
        return q1 / (q1 + q2)
    res = minimize_scalar(
        lambda k: (q1 ** k + q2 ** k - 1.0) ** 2,
        bounds=(0.5, 3.0),
        method="bounded",
    )
    return float(q1 ** float(res.x))


def power_devig_3way(odds_h: float, odds_d: float, odds_a: float) -> np.ndarray:
    """Return Power-devigged fair probabilities [p_H, p_D, p_A] for a 3-way market."""
    qs = np.array([1.0 / odds_h, 1.0 / odds_d, 1.0 / odds_a], dtype=float)
    if qs.sum() <= 1.0001:
        return qs / qs.sum()
    res = minimize_scalar(
        lambda k: float((np.sum(qs ** k) - 1.0) ** 2),
        bounds=(0.5, 3.0),
        method="bounded",
    )
    return qs ** float(res.x)


SEASONS: List[str] = [
    "2020-2021",
    "2021-2022",
    "2022-2023",
    "2023-2024",
    "2024-2025",
    "2025-2026",
    "2026-2027",
]

BETFAIR_URL_TEMPLATE = (
    "https://betfair-datascientists.github.io/data/assets/"
    "A-League_Womens_{season}_All_Markets.csv"
)

BLANK_MARKET_NAME_MAP: Dict[str, str] = {
    "Match Odds": "MATCH_ODDS",
    "Over/Under 0.5 Goals": "OVER_UNDER_05",
    "Over/Under 1.5 Goals": "OVER_UNDER_15",
    "Over/Under 2.5 Goals": "OVER_UNDER_25",
    "Over/Under 3.5 Goals": "OVER_UNDER_35",
    "Over/Under 4.5 Goals": "OVER_UNDER_45",
    "Over/Under 5.5 Goals": "OVER_UNDER_55",
    "Both teams to Score?": "BOTH_TEAMS_TO_SCORE",
    "Asian Handicap": "ASIAN_HANDICAP",
}

TEAM_ALIASES: Dict[str, str] = {
    "western sydney wanderers fc": "Western Sydney Wanderers",
    "western sydney wanderers": "Western Sydney Wanderers",
    "western sydney wander": "Western Sydney Wanderers",
    "western sydney wan.": "Western Sydney Wanderers",
    "western sydney wan": "Western Sydney Wanderers",
    "western sydney": "Western Sydney Wanderers",
    "ws wanderers": "Western Sydney Wanderers",
    "melbourne victory fc": "Melbourne Victory",
    "melbourne victory": "Melbourne Victory",
    "melbourne city fc": "Melbourne City",
    "melbourne city": "Melbourne City",
    "sydney fc": "Sydney FC",
    "sydney": "Sydney FC",
    "brisbane roar fc": "Brisbane Roar",
    "brisbane roar": "Brisbane Roar",
    "brisbane": "Brisbane Roar",
    "perth glory fc": "Perth Glory",
    "perth glory": "Perth Glory",
    "adelaide united fc": "Adelaide United",
    "adelaide united": "Adelaide United",
    "canberra united fc": "Canberra United",
    "canberra united": "Canberra United",
    "newcastle jets fc": "Newcastle Jets",
    "newcastle united jets": "Newcastle Jets",
    "newcastle jets": "Newcastle Jets",
    "central coast mariners fc": "Central Coast Mariners",
    "central coast mariners": "Central Coast Mariners",
    "central coast marin": "Central Coast Mariners",
    "central coast": "Central Coast Mariners",
    "wellington phoenix fc": "Wellington Phoenix",
    "wellington phoenix": "Wellington Phoenix",
    "wellington": "Wellington Phoenix",
    "western united fc": "Western United",
    "western united": "Western United",
}


def clean_team(name: object) -> str:
    """Normalize A-League Women team names across Betfair seasons."""
    if pd.isna(name):
        return ""
    s = str(name).strip()
    s = re.sub(r"^v\s+", "", s, flags=re.IGNORECASE)
    # Strip complete or truncated Betfair "(W)" / "(" / "Women" / "W" suffixes
    s = re.sub(r"\s*\(W\)?\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*\(\s*$", "", s)
    s = re.sub(r"\s+Women\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+W$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return TEAM_ALIASES.get(s.lower(), s)


def parse_match_teams_from_path(path: object) -> Tuple[str, str]:
    """Extract normalized (home_team, away_team) from Betfair EVENT PATH."""
    if pd.isna(path):
        return ("", "")
    match_str = str(path).split("/")[-1].strip()
    parts = match_str.split(" v ")
    if len(parts) != 2:
        return ("", "")
    return (clean_team(parts[0]), clean_team(parts[1]))


def parse_event_date(series: pd.Series) -> pd.Series:
    """Parse mixed ISO/Betfair date formats into timezone-naive UTC timestamps."""
    return pd.to_datetime(series, format="mixed", errors="coerce", utc=True).dt.tz_localize(None)


def load_raw_betfair(raw_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Load and concatenate all downloaded A-League Women Betfair CSV files."""
    raw_dir = Path(raw_dir)
    files = sorted(glob.glob(str(raw_dir / "A-League_Womens_*_All_Markets.csv")))
    if not files:
        raise FileNotFoundError(
            f"No Betfair CSV files found in {raw_dir}. Run scripts/download_data.py first."
        )

    dfs = []
    for f in files:
        season = (
            os.path.basename(f)
            .replace("A-League_Womens_", "")
            .replace("_All_Markets.csv", "")
        )
        df = pd.read_csv(f, low_memory=False)
        df["SEASON"] = season
        dfs.append(df)

    raw = pd.concat(dfs, ignore_index=True)

    # Backfill blank MARKET_TYPE values present in older seasons (2020-21, 2021-22)
    mask_blank = raw["MARKET_TYPE"].isna() | (raw["MARKET_TYPE"].astype(str).str.strip() == "")
    raw.loc[mask_blank, "MARKET_TYPE"] = (
        raw.loc[mask_blank, "MARKET_NAME"]
        .map(BLANK_MARKET_NAME_MAP)
        .fillna(raw.loc[mask_blank, "MARKET_TYPE"])
    )

    raw["EVENT_DT"] = parse_event_date(raw["EVENT_DATE"])
    return raw


def build_totals_market_table(
    raw: pd.DataFrame,
    market_type: str = "OVER_UNDER_25",
    snapshot: str = "1_MIN_PRIOR",
    devig: str = "power",
) -> pd.DataFrame:
    """Build one-row-per-match table for a binary Over/Under goals market.

    Parameters
    ----------
    raw : DataFrame returned by `load_raw_betfair`.
    market_type : One of OVER_UNDER_15, OVER_UNDER_25, OVER_UNDER_35, OVER_UNDER_45.
    snapshot : One of "60_MIN_PRIOR", "30_MIN_PRIOR", "1_MIN_PRIOR".
    devig : "power" (default, favorite-longshot aware) or "mid" (mid-price proportional).
    """
    col_back = f"BEST_BACK_PRICE_{snapshot}"
    col_lay = f"BEST_LAY_PRICE_{snapshot}"
    col_vol = f"MATCHED_VOLUME_{snapshot}"

    sub = raw[raw["MARKET_TYPE"] == market_type].dropna(subset=["IS_WINNER"]).copy()
    sub["is_over"] = sub["RUNNER_NAME"].astype(str).str.contains("Over", case=False)

    rows = []
    for eid, g in sub.groupby("EVENT_ID"):
        if len(g) != 2:
            continue
        ov_df = g[g["is_over"]]
        un_df = g[~g["is_over"]]
        if len(ov_df) != 1 or len(un_df) != 1:
            continue
        ov, un = ov_df.iloc[0], un_df.iloc[0]

        y_ov, y_un = int(ov["IS_WINNER"]), int(un["IS_WINNER"])
        if y_ov + y_un != 1:
            continue

        ob = float(ov[col_back]) if pd.notna(ov[col_back]) else np.nan
        ub = float(un[col_back]) if pd.notna(un[col_back]) else np.nan
        ol = float(ov[col_lay]) if pd.notna(ov[col_lay]) else np.nan
        ul = float(un[col_lay]) if pd.notna(un[col_lay]) else np.nan

        if not (np.isfinite(ob) and np.isfinite(ub) and ob > 1.01 and ub > 1.01):
            continue

        # Proportional devig from best back prices
        ip_o, ip_u = 1.0 / ob, 1.0 / ub
        s_back = ip_o + ip_u
        if s_back < 0.95 or s_back > 1.25:
            continue
        p_over_back = ip_o / s_back

        # Mid-price devig when both back & lay are available
        if np.isfinite(ol) and np.isfinite(ul) and ol > 1.01 and ul > 1.01:
            mid_o = 0.5 * (1.0 / ob + 1.0 / ol)
            mid_u = 0.5 * (1.0 / ub + 1.0 / ul)
            p_over_mid = mid_o / (mid_o + mid_u)
            lay_overround = 1.0 / ol + 1.0 / ul - 1.0
        else:
            p_over_mid = p_over_back
            lay_overround = np.nan

        p_over_mkt = power_devig_2way(ob, ub) if devig == "power" else p_over_mid

        home_team, away_team = parse_match_teams_from_path(ov["PATH"])
        if not home_team:
            home_team = clean_team(ov["HOME_TEAM"])
        if not away_team:
            away_team = clean_team(ov["AWAY_TEAM"])

        vol_snap = (
            (float(ov[col_vol]) if pd.notna(ov[col_vol]) else 0.0)
            + (float(un[col_vol]) if pd.notna(un[col_vol]) else 0.0)
        )
        vol_total = (
            (float(ov["TOTAL_MATCHED_VOLUME"]) if pd.notna(ov["TOTAL_MATCHED_VOLUME"]) else 0.0)
            + (float(un["TOTAL_MATCHED_VOLUME"]) if pd.notna(un["TOTAL_MATCHED_VOLUME"]) else 0.0)
        )

        total_goals = float(ov["TOTAL_GOALS"]) if pd.notna(ov["TOTAL_GOALS"]) else np.nan
        home_score = float(ov["HOME_SCORE"]) if pd.notna(ov["HOME_SCORE"]) else np.nan
        away_score = float(ov["AWAY_SCORE"]) if pd.notna(ov["AWAY_SCORE"]) else np.nan

        rows.append(
            {
                "event_id": int(eid),
                "event_date": ov["EVENT_DT"],
                "season": ov["SEASON"],
                "market_type": market_type,
                "home_team": home_team,
                "away_team": away_team,
                "total_goals": total_goals,
                "home_score": home_score,
                "away_score": away_score,
                "y_over": y_ov,
                "over_back": ob,
                "over_lay": ol,
                "under_back": ub,
                "under_lay": ul,
                "overround_back": s_back - 1.0,
                "overround_lay": lay_overround,
                "p_over_mkt": p_over_mkt,
                "p_over_mid": p_over_mid,
                "p_over_back": p_over_back,
                "vol_snapshot": vol_snap,
                "vol_total": vol_total,
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["event_date", "event_id"]).reset_index(drop=True)
    return out


def build_all_totals_panel(
    raw: pd.DataFrame,
    snapshot: str = "1_MIN_PRIOR",
    devig: str = "power",
) -> pd.DataFrame:
    """Build combined panel across O/U 1.5, 2.5, 3.5, and 4.5 markets."""
    market_lines = {
        "OVER_UNDER_15": 1.5,
        "OVER_UNDER_25": 2.5,
        "OVER_UNDER_35": 3.5,
        "OVER_UNDER_45": 4.5,
    }
    frames = []
    for mt, line in market_lines.items():
        df = build_totals_market_table(raw, market_type=mt, snapshot=snapshot, devig=devig)
        if not df.empty:
            df["line"] = line
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(
        ["event_date", "event_id", "line"]
    ).reset_index(drop=True)


def build_match_results(raw: pd.DataFrame) -> pd.DataFrame:
    """Extract unique match results table (for team attack/defense ratings)."""
    # Prefer rows with valid TOTAL_GOALS and HOME_SCORE/AWAY_SCORE
    scored = raw.dropna(subset=["HOME_SCORE", "AWAY_SCORE"]).drop_duplicates("EVENT_ID").copy()
    rows = []
    for _, r in scored.iterrows():
        ht, at = parse_match_teams_from_path(r["PATH"])
        if not ht:
            ht = clean_team(r["HOME_TEAM"])
        if not at:
            at = clean_team(r["AWAY_TEAM"])
        hs, as_ = float(r["HOME_SCORE"]), float(r["AWAY_SCORE"])
        if not (ht and at and hs >= 0 and as_ >= 0):
            continue
        rows.append(
            {
                "event_id": int(r["EVENT_ID"]),
                "event_date": r["EVENT_DT"],
                "season": r["SEASON"],
                "home_team": ht,
                "away_team": at,
                "home_score": hs,
                "away_score": as_,
                "total_goals": hs + as_,
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["event_date", "event_id"]).reset_index(drop=True)
    return out
