"""
engine/v2/market.py

What the bookmakers collectively think, for the page's "model vs market" view.

Source: The Odds API (https://the-odds-api.com), free tier, needs a key in the
ODDS_API_KEY environment variable (a GitHub Actions secret). With no key the
whole layer switches off and the page says so; nothing is invented.

For each upcoming game we take every bookmaker's 1X2 and over/under 2.5 prices,
strip each bookmaker's margin (proportional method), and average the resulting
probabilities across bookmakers. That consensus is the "market chance".

Free-tier cost: one request per league per day, 2 credits each (h2h + totals,
one region) = about 12 credits a day, ~360 a month against the 500 allowance.
"""

import json
import logging
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import requests

from engine.data.teams import TeamResolver

log = logging.getLogger("engine.v2.market")

API = "https://api.the-odds-api.com/v4/sports/{sport}/odds"
SPORTS = {
    "epl": "soccer_epl", "la_liga": "soccer_spain_la_liga",
    "bundesliga": "soccer_germany_bundesliga", "serie_a": "soccer_italy_serie_a",
    "ligue_1": "soccer_france_ligue_one", "saudi": "soccer_saudi_arabia_pro_league",
}
REGIONS = "eu"                    # includes Pinnacle, the sharpest line; 1 region keeps credits low
CACHE = "data/odds/upcoming.json"
MIN_BOOKS = 3                     # fewer bookmakers than this and we do not trust the consensus


def _devig(prices: List[float]) -> Optional[List[float]]:
    """Decimal prices -> probabilities with the margin removed proportionally."""
    if not prices or any(p is None or p <= 1.0 for p in prices):
        return None
    raw = [1.0 / p for p in prices]
    s = sum(raw)
    return [r / s for r in raw]


def consensus(event: dict) -> Optional[dict]:
    """One API event -> {'H','D','A','over25','under25','books'} (None if too thin)."""
    home, away = event.get("home_team"), event.get("away_team")
    h2h, tot = [], []
    for bk in event.get("bookmakers", []):
        for mk in bk.get("markets", []):
            outs = mk.get("outcomes", [])
            if mk.get("key") == "h2h":
                by = {o.get("name"): o.get("price") for o in outs}
                p = _devig([by.get(home), by.get("Draw"), by.get(away)])
                if p:
                    h2h.append(p)
            elif mk.get("key") == "totals":
                by = {(o.get("name"), o.get("point")): o.get("price") for o in outs}
                p = _devig([by.get(("Over", 2.5)), by.get(("Under", 2.5))])
                if p:
                    tot.append(p)
    if len(h2h) < MIN_BOOKS:
        return None
    n = len(h2h)
    out = {"H": sum(p[0] for p in h2h) / n, "D": sum(p[1] for p in h2h) / n,
           "A": sum(p[2] for p in h2h) / n, "books": n}
    if len(tot) >= MIN_BOOKS:
        out["over25"] = sum(p[0] for p in tot) / len(tot)
        out["under25"] = sum(p[1] for p in tot) / len(tot)
    return out


def fetch(book, leagues, key: str, session=None) -> Tuple[Dict[str, dict], List[str]]:
    """Fetch every league. Returns ({'league|home|away': consensus}, warnings)."""
    session = session or requests.Session()
    out, warnings = {}, []
    for lg in leagues:
        sport = SPORTS.get(lg)
        if not sport:
            continue
        try:
            r = session.get(API.format(sport=sport), timeout=30, params={
                "apiKey": key, "regions": REGIONS, "markets": "h2h,totals",
                "oddsFormat": "decimal"})
            if r.status_code != 200:
                warnings.append(f"Odds API {lg}: HTTP {r.status_code}")
                continue
            events = r.json()
        except (requests.RequestException, ValueError) as e:
            warnings.append(f"Odds API {lg}: {type(e).__name__}")
            continue
        resolver = TeamResolver(lg, book.teams(lg))
        for ev in events:
            h, a = resolver.resolve(ev.get("home_team", "")), resolver.resolve(ev.get("away_team", ""))
            if not h or not a:
                warnings.append(f"Odds API {lg}: could not match {ev.get('home_team')} v {ev.get('away_team')}")
                continue
            c = consensus(ev)
            if c:
                out[f"{lg}|{h}|{a}"] = c
    return out, warnings


def save(data: Dict[str, dict], path: Optional[str] = None) -> None:
    path = path or CACHE
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"fetched_at": datetime.now(timezone.utc).isoformat(), "games": data}, f, indent=1)


def load(path: Optional[str] = None) -> Dict[str, dict]:
    path = path or CACHE
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("games", {})
    except (OSError, ValueError):
        return {}


def refresh(book, leagues) -> Tuple[Dict[str, dict], List[str]]:
    """Fetch with the env key if there is one, else fall back to the last saved file."""
    key = os.environ.get("ODDS_API_KEY", "").strip()
    if not key:
        return load(), ["No ODDS_API_KEY set: model-vs-market view is off (add a free key from the-odds-api.com)."]
    data, warnings = fetch(book, leagues, key)
    if data:
        save(data)
        return data, warnings
    return load(), warnings + ["Odds API returned nothing; using the last saved odds if any."]


def key_for(card: dict) -> str:
    return f"{card['league']}|{card['home']}|{card['away']}"


# ---- model vs market ------------------------------------------------------

def compare(card: dict, mkt: dict) -> List[dict]:
    """Model-minus-market gaps for the markets the market also prices."""
    r = card["pred"].result()
    pairs = [(f"{card['home_name']} win", r["H"], mkt["H"]),
             ("Draw", r["D"], mkt["D"]),
             (f"{card['away_name']} win", r["A"], mkt["A"])]
    if "over25" in mkt:
        o = card["pred"].total_over(2.5)
        pairs += [("Over 2.5 goals", o, mkt["over25"]), ("Under 2.5 goals", 1 - o, mkt["under25"])]
    return [{"label": l, "model": m, "market": k, "gap": m - k} for l, m, k in pairs]


def under_the_radar(cards: List[dict], min_gap: float = 0.06, limit: int = 8) -> List[dict]:
    """Biggest places the model rates an outcome higher than the bookmakers do."""
    rows = []
    for c in cards:
        mk = c.get("market")
        if not mk:
            continue
        for g in compare(c, mk):
            if g["gap"] >= min_gap:       # only where the model likes it MORE than the market (the other side is the mirror image)
                rows.append({"match": f"{c['home_name']} v {c['away_name']}", "league": c["league"],
                             "kickoff": c["kickoff"], "date": c.get("date_label", c["date"]), **g})
    rows.sort(key=lambda r: -abs(r["gap"]))
    return rows[:limit]
