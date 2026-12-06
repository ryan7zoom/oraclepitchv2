"""
engine/v2/absences.py

Automatic absences for the leagues the FPL feed does not cover (La Liga,
Bundesliga, Serie A, Ligue 1, Saudi). No typing: the daily workflow runs it.

Source: API-Football (api-football.com), free plan, 100 requests a day.
Needs a free key in the API_FOOTBALL_KEY environment variable (a GitHub
secret). With no key it does nothing and the model stays neutral for those
leagues. The Premier League keeps using the FPL feed (it has player value).

Cost: one request per league per day-ahead = 5 leagues x 3 days = 15 requests.

API-Football lists a player as "Missing Fixture" (out) or "Questionable"
(doubtful) but gives no player value, so each absence gets a flat importance:
out 0.30, doubtful 0.15. At 6% per importance unit that is about 1.8% of a
team's expected goals per absentee: deliberately small, because a flat guess
cannot tell a star from a reserve.
"""

import csv
import logging
import os
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Tuple

import requests

from engine.data.teams import TeamResolver
from engine.v2.features import TeamBook
from engine.v2.injuries import PATH
from engine.v2.injuries_fpl import FIELDS

log = logging.getLogger("engine.v2.absences")

API = "https://v3.football.api-sports.io/injuries"
LEAGUE_IDS = {"la_liga": 140, "bundesliga": 78, "serie_a": 135, "ligue_1": 61, "saudi": 307}
OUT_IMPORTANCE, DOUBT_IMPORTANCE = 0.30, 0.15


def season_for(d: date) -> int:
    """European seasons are named for the year they start (Aug-Jul)."""
    return d.year if d.month >= 7 else d.year - 1


def parse(items: List[dict], resolver: TeamResolver, league: str, today: date) -> Tuple[List[dict], List[str]]:
    rows, missed = [], []
    seen = set()
    for it in items or []:
        pl, tm = it.get("player") or {}, it.get("team") or {}
        team = resolver.resolve(tm.get("name", ""))
        if not team:
            missed.append(tm.get("name", "?"))
            continue
        kind = (pl.get("type") or "").lower()
        status = "out" if "missing" in kind else "doubtful" if "question" in kind else None
        if status is None or not pl.get("name"):
            continue
        key = (team, pl["name"])
        if key in seen:
            continue
        seen.add(key)
        rows.append({"date": today.isoformat(), "league": league, "team": team, "player": pl["name"],
                     "status": status,
                     "importance": OUT_IMPORTANCE if status == "out" else DOUBT_IMPORTANCE})
    return rows, missed


def fetch(book: TeamBook, key: str, today: date, days: int = 3, session=None) -> Tuple[List[dict], List[str]]:
    session = session or requests.Session()
    rows, warnings = [], []
    for lg, lid in LEAGUE_IDS.items():
        resolver = TeamResolver(lg, book.teams(lg))
        got: Dict[Tuple[str, str], dict] = {}
        for k in range(days):
            d = today + timedelta(days=k)
            try:
                r = session.get(API, headers={"x-apisports-key": key}, timeout=30,
                                params={"league": lid, "season": season_for(d), "date": d.isoformat()})
                if r.status_code != 200:
                    warnings.append(f"API-Football {lg} {d}: HTTP {r.status_code}")
                    continue
                body = r.json()
                if body.get("errors"):
                    warnings.append(f"API-Football {lg}: {str(body['errors'])[:120]}")
                    break
            except (requests.RequestException, ValueError) as e:
                warnings.append(f"API-Football {lg}: {type(e).__name__}")
                continue
            new, missed = parse(body.get("response"), resolver, lg, today)
            for row in new:
                got[(row["team"], row["player"])] = row
            if missed:
                warnings.append(f"API-Football {lg}: unmatched teams {sorted(set(missed))[:4]}")
        rows.extend(got.values())
    return rows, warnings


def update(book: TeamBook, today: date = None, path: str = PATH, session=None) -> int:
    key = os.environ.get("API_FOOTBALL_KEY", "").strip()
    if not key:
        log.warning("No API_FOOTBALL_KEY set: absences for non-EPL leagues stay neutral.")
        return 0
    today = today or datetime.now(timezone.utc).date()
    rows, warnings = fetch(book, key, today, session=session)
    for w in warnings:
        log.warning(w)
    if not rows:
        return 0
    old = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f)
                   if not (r.get("league") in LEAGUE_IDS and r.get("date") == today.isoformat())]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in sorted(old + rows, key=lambda r: (r["date"], r["league"], r["team"], r["player"])):
            w.writerow({k: r.get(k, "") for k in FIELDS})
    return len(rows)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    n = update(TeamBook.from_dir("data/matches"))
    print(f"{n} absences written")


if __name__ == "__main__":
    main()
