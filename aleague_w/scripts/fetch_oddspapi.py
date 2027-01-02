"""Fetch upcoming A-League Women main-line odds from OddsPapi v4 (1 API call!).

Uses GET /v4/odds-by-tournaments?tournamentIds=1894&bookmaker=pinnacle so that
fetching EVERY upcoming A-League Women fixture + 1X2 moneyline + main O/U goals
line costs just **1 single request** (well inside the 250/month free tier).

Reads ODDSPAPI_API_KEY from the environment (GitHub Actions secret). Never
prints or writes the API key. Writes clean public odds JSON to data/live_odds.json.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.data_loader import clean_team

TOURNAMENT_ID = 1894  # Australia - A-League, Women
DEFAULT_BOOKMAKER = "pinnacle"
API_BASE = "https://api.oddspapi.io/v4"

# Cached from GET /v4/markets?sportId=10 (saves quota — never re-fetched)
TOTALS_MARKET_MAP: Dict[str, Dict[str, object]] = {
    "106": {"line": 0.5, "over_id": "106", "under_id": "107"},
    "10160": {"line": 0.75, "over_id": "10160", "under_id": "10161"},
    "10162": {"line": 1.0, "over_id": "10162", "under_id": "10163"},
    "10164": {"line": 1.25, "over_id": "10164", "under_id": "10165"},
    "108": {"line": 1.5, "over_id": "108", "under_id": "109"},
    "10166": {"line": 1.75, "over_id": "10166", "under_id": "10167"},
    "10168": {"line": 2.0, "over_id": "10168", "under_id": "10169"},
    "10170": {"line": 2.25, "over_id": "10170", "under_id": "10171"},
    "1010": {"line": 2.5, "over_id": "1010", "under_id": "1011"},
    "10172": {"line": 2.75, "over_id": "10172", "under_id": "10173"},
    "10174": {"line": 3.0, "over_id": "10174", "under_id": "10175"},
    "10176": {"line": 3.25, "over_id": "10176", "under_id": "10177"},
    "1012": {"line": 3.5, "over_id": "1012", "under_id": "1013"},
    "10178": {"line": 3.75, "over_id": "10178", "under_id": "10179"},
    "10180": {"line": 4.0, "over_id": "10180", "under_id": "10181"},
    "10182": {"line": 4.25, "over_id": "10182", "under_id": "10183"},
    "1014": {"line": 4.5, "over_id": "1014", "under_id": "1015"},
    "10184": {"line": 4.75, "over_id": "10184", "under_id": "10185"},
    "10186": {"line": 5.0, "over_id": "10186", "under_id": "10187"},
    "10188": {"line": 5.25, "over_id": "10188", "under_id": "10189"},
    "1016": {"line": 5.5, "over_id": "1016", "under_id": "1017"},
    "10190": {"line": 5.75, "over_id": "10190", "under_id": "10191"},
    "10192": {"line": 6.0, "over_id": "10192", "under_id": "10193"},
    "10194": {"line": 6.25, "over_id": "10194", "under_id": "10195"},
    "1018": {"line": 6.5, "over_id": "1018", "under_id": "1019"},
}


def _extract_outcome_price(outcomes: Dict, outcome_id: str) -> Tuple[Optional[float], bool]:
    """Return (decimal_price, is_main_line) for an outcomeId, or (None, False)."""
    odata = outcomes.get(outcome_id)
    if not isinstance(odata, dict):
        return None, False
    players = odata.get("players") or {}
    if not isinstance(players, dict):
        return None, False
    entry = players.get("0") or next(iter(players.values()), None)
    if not isinstance(entry, dict) or not entry.get("active", True):
        return None, False
    price = entry.get("price")
    try:
        p = float(price)
        if p <= 1.01:
            return None, False
        return round(p, 3), bool(entry.get("mainLine", False))
    except (TypeError, ValueError):
        return None, False


def _extract_fixture_odds(fixture: Dict, bookmaker: str) -> Optional[Dict]:
    bk_map = fixture.get("bookmakerOdds") or {}
    bk = bk_map.get(bookmaker)
    if not isinstance(bk, dict):
        return None
    markets = bk.get("markets") or {}
    if not isinstance(markets, dict):
        return None

    # 1. Full Time Result (1X2) — marketId "101": 101=Home, 102=Draw, 103=Away
    m101 = markets.get("101")
    moneyline = None
    if isinstance(m101, dict) and m101.get("marketActive", True):
        outs = m101.get("outcomes") or {}
        ph, _ = _extract_outcome_price(outs, "101")
        pd_, _ = _extract_outcome_price(outs, "102")
        pa, _ = _extract_outcome_price(outs, "103")
        if ph and pd_ and pa:
            moneyline = {"H": ph, "D": pd_, "A": pa}

    # 2. Main Full-Time Over/Under Goals line ONLY (mainLine=True, fallback closest to even money)
    ou_candidates: List[Tuple[bool, float, Dict]] = []
    for mid, meta in TOTALS_MARKET_MAP.items():
        mdata = markets.get(mid)
        if not isinstance(mdata, dict) or not mdata.get("marketActive", True):
            continue
        outs = mdata.get("outcomes") or {}
        po, o_main = _extract_outcome_price(outs, str(meta["over_id"]))
        pu, u_main = _extract_outcome_price(outs, str(meta["under_id"]))
        if po and pu:
            is_main = o_main or u_main
            balance_diff = abs(po - pu)
            ou_candidates.append(
                (
                    is_main,
                    balance_diff,
                    {
                        "line": float(meta["line"]),
                        "over": po,
                        "under": pu,
                        "is_main_flag": is_main,
                    },
                )
            )

    main_total = None
    if ou_candidates:
        # Prefer explicit mainLine=True; among ties pick most balanced (closest to even money)
        ou_candidates.sort(key=lambda x: (not x[0], x[1]))
        main_total = ou_candidates[0][2]

    if not moneyline and not main_total:
        return None

    start_iso = str(fixture.get("startTime", ""))
    date_str = start_iso[:10] if len(start_iso) >= 10 else ""

    return {
        "fixture_id": str(fixture.get("fixtureId", "")),
        "start_time_utc": start_iso,
        "date": date_str,
        "home_team": clean_team(fixture.get("participant1Name", "")),
        "away_team": clean_team(fixture.get("participant2Name", "")),
        "bookmaker": bookmaker,
        "moneyline_1x2": moneyline,
        "main_total": main_total,
        "updated_at": bk.get("updatedAt") or fixture.get("updatedAt") or "",
    }


import time


def _get_json(endpoint: str, params: Dict[str, str]):
    qs = urllib.parse.urlencode(params)
    url = f"{API_BASE}{endpoint}?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "A-league-W-model/1.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_tournament_odds(api_key: str, bookmaker: str = DEFAULT_BOOKMAKER) -> List[Dict]:
    # Call 1: fixture list with team names (only fixtures that actually have odds)
    fixtures = _get_json(
        "/fixtures",
        {"tournamentId": str(TOURNAMENT_ID), "hasOdds": "true", "apiKey": api_key},
    )
    name_map: Dict[str, Tuple[str, str]] = {}
    if isinstance(fixtures, list):
        for fx in fixtures:
            fid = str(fx.get("fixtureId", ""))
            if fid:
                name_map[fid] = (
                    clean_team(fx.get("participant1Name", "")),
                    clean_team(fx.get("participant2Name", "")),
                )

    time.sleep(0.6)  # OddsPapi rate limit: >=0.5s between calls

    # Call 2: all upcoming main-line odds for the tournament from one sharp bookmaker
    data = _get_json(
        "/odds-by-tournaments",
        {
            "tournamentIds": str(TOURNAMENT_ID),
            "bookmaker": bookmaker,
            "apiKey": api_key,
        },
    )
    if not isinstance(data, list):
        return []

    items = []
    for fx in data:
        if fx.get("statusId") not in (0, None):  # Upcoming only
            continue
        parsed = _extract_fixture_odds(fx, bookmaker)
        if not parsed:
            continue
        fid = parsed["fixture_id"]
        if (not parsed["home_team"] or not parsed["away_team"]) and fid in name_map:
            parsed["home_team"], parsed["away_team"] = name_map[fid]
        if parsed["home_team"] and parsed["away_team"]:
            items.append(parsed)
    items.sort(key=lambda x: x["start_time_utc"])
    return items


def main() -> None:
    api_key = os.environ.get("ODDSPAPI_API_KEY", "").strip()
    if not api_key:
        print("ODDSPAPI_API_KEY not set — skipping live odds fetch.")
        sys.exit(0)

    bookmaker = os.environ.get("ODDSPAPI_BOOKMAKER", DEFAULT_BOOKMAKER).strip() or DEFAULT_BOOKMAKER
    out_path = Path("data/live_odds.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        matches = fetch_tournament_odds(api_key, bookmaker=bookmaker)
    except Exception as exc:
        print(f"Warning: OddsPapi fetch failed ({exc}). Keeping existing data/live_odds.json if present.")
        sys.exit(0)

    payload = {
        "source": "oddspapi",
        "tournament_id": TOURNAMENT_ID,
        "bookmaker": bookmaker,
        "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "api_calls_used": 2,
        "matches": matches,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Fetched {len(matches)} A-League Women fixtures with main lines from OddsPapi ({bookmaker}, 2 API calls).")
    for m in matches:
        ml = m["moneyline_1x2"]
        mt = m["main_total"]
        ml_str = f"1X2={ml['H']}/{ml['D']}/{ml['A']}" if ml else "1X2=n/a"
        mt_str = f"OU{mt['line']}={mt['over']}/{mt['under']}" if mt else "OU=n/a"
        print(f"  {m['date']} {m['home_team']} vs {m['away_team']} | {ml_str} | {mt_str}")


if __name__ == "__main__":
    main()
