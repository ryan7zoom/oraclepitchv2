"""
engine/v2/trends.py

Two things for the page:

1. "Best trends": streaks a team keeps hitting (scored in 19 of the last 20 home
   games, 4+ shots on target in 20 of the last 21 ...). Ranked by the lower
   confidence bound of the hit rate, so 19/20 beats 9/10.
   * The line is never far below the team's own average: the threshold must be
     at least round(average) - 2, and at least a floor that bookmakers offer
     (a "1+ shot on target" trend is useless).
   * The longest window that still holds, between MIN_WINDOW and MAX_WINDOW.
   * Each trend carries the opponent-adjusted chance for THIS match from the
     simulation, so a streak against a very strong defence is flagged.

2. Last 5 games of a team, with scoreline and xG, for the match card.
"""

import math
from datetime import date
from typing import Dict, List, Optional

from engine.v2.features import TeamBook

MIN_WINDOW, MAX_WINDOW = 10, 40
MIN_RATE = 0.90
Z = 1.645
BELOW_AVERAGE = 2
FLOORS = {"scored": 1, "sot": 2, "shots": 6, "corners": 3}
WORDS = {"sot": "shots on target", "shots": "shots", "corners": "corners"}
COLS = {"sot": ("sot_h", "sot_a"), "shots": ("sh_h", "sh_a"), "corners": ("co_h", "co_a")}
SIM_COLS = {"scored": ("g_h", "g_a"), "sot": ("t_h", "t_a"),
            "shots": ("s_h", "s_a"), "corners": ("c_h", "c_a")}


def wilson_lower(hits: int, n: int, z: float = Z) -> float:
    if n <= 0:
        return 0.0
    p = hits / n
    d = 1 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - spread) / d


def _records(book: TeamBook, league: str, team: str, as_of: date) -> List[dict]:
    """Finished games, most recent first."""
    out = []
    for m in reversed(book._games(league, team, as_of)):
        if not m.finished:
            continue
        home = m.home == team
        r = {"venue": "home" if home else "away",
             "gf": m.ft_h if home else m.ft_a, "ga": m.ft_a if home else m.ft_h}
        for k, (fh, fa) in COLS.items():
            v = getattr(m, fh if home else fa)
            r[k] = v
        out.append(r)
    return out


def _best_window(values: List[Optional[float]], family: str):
    """values most-recent-first (None = missing). Returns (hits, window, threshold)."""
    vals = [v for v in values if v is not None]
    best = None
    for w in range(MIN_WINDOW, min(MAX_WINDOW, len(vals)) + 1):
        win = vals[:w]
        if family == "unbeaten":
            hits, thr = sum(1 for v in win if v), None
            if hits / w < MIN_RATE:
                continue
        else:
            avg = sum(win) / w
            floor = max(FLOORS[family], int(round(avg)) - BELOW_AVERAGE)
            thr = None
            for t in range(int(max(win)), floor - 1, -1):          # highest line that holds
                hits = sum(1 for v in win if v >= t)
                if hits / w >= MIN_RATE:
                    thr = t
                    break
            if thr is None:
                continue
        score = wilson_lower(hits, w)
        if best is None or score > best[0]:
            best = (score, hits, w, thr)
    return best


def _model_prob(sim, family: str, thr, team_home: bool) -> Optional[float]:
    if sim is None:
        return None
    gh, ga = sim.column("g_h"), sim.column("g_a")
    if family == "unbeaten":
        mask = (gh >= ga) if team_home else (ga >= gh)
    else:
        col = SIM_COLS[family][0 if team_home else 1]
        mask = sim.column(col) >= thr
    return float(sim.probability(mask))


def _text(team: str, family: str, thr, hits: int, w: int, scope: str) -> str:
    games = {"all": "games", "home": "home games", "away": "away games"}[scope]
    tail = (f"in all of their last {w} {games}" if hits == w
            else f"in {hits} of their last {w} {games}")
    if family == "unbeaten":
        return f"{team} did not lose {tail}"
    if family == "scored":
        return (f"{team} scored {tail}" if thr == 1
                else f"{team} scored {thr}+ goals {tail}")
    return f"{team} had {thr}+ {WORDS[family]} {tail}"


def team_trends(book: TeamBook, league: str, team: str, name: str, as_of: date,
                team_home: bool, sim=None) -> List[dict]:
    recs = _records(book, league, team, as_of)
    today_venue = "home" if team_home else "away"
    out = []
    for scope in ("all", today_venue):
        rs = [r for r in recs if scope == "all" or r["venue"] == scope]
        for family in ("scored", "unbeaten", "sot", "shots", "corners"):
            if family == "scored":
                vals = [r["gf"] for r in rs]
            elif family == "unbeaten":
                vals = [r["gf"] >= r["ga"] for r in rs]
            else:
                vals = [r[family] for r in rs]
            best = _best_window(vals, family)
            if not best:
                continue
            score, hits, w, thr = best
            out.append({"team": name, "family": family, "scope": scope, "line": thr,
                        "hits": hits, "window": w, "rate": round(hits / w, 3),
                        "score": round(score, 4), "text": _text(name, family, thr, hits, w, scope),
                        "model": _model_prob(sim, family, thr, team_home)})
    # the same fact at two scopes: keep the stronger one
    best_by = {}
    for t in out:
        k = (t["family"], t["line"])
        if k not in best_by or t["score"] > best_by[k]["score"]:
            best_by[k] = t
    return sorted(best_by.values(), key=lambda t: -t["score"])


def last_games(book: TeamBook, league: str, team: str, as_of: date, n: int = 5) -> List[dict]:
    """Last n finished games, most recent first, with scoreline and xG."""
    out = []
    for m in reversed(book._games(league, team, as_of)):
        if not m.finished:
            continue
        out.append({
            "date": m.date.strftime("%d %b"),
            "home": m.home, "away": m.away,
            "gh": m.ft_h, "ga": m.ft_a, "xh": m.xg_h, "xa": m.xg_a,
            "own_home": m.home == team,
            "result": ("W" if (m.ft_h > m.ft_a) == (m.home == team) and m.ft_h != m.ft_a
                       else "D" if m.ft_h == m.ft_a else "L"),
        })
        if len(out) >= n:
            break
    return out


def pick_best(items: List[dict], per_team: int = 3, total: int = 15) -> List[dict]:
    """Best trends across the day: strongest first, at most per_team per team."""
    shown, count = [], {}
    for t in sorted(items, key=lambda t: -t["score"]):
        if t["model"] is not None and t["model"] < 0.50:
            continue
        if count.get(t["team"], 0) >= per_team:
            continue
        count[t["team"]] = count.get(t["team"], 0) + 1
        shown.append(t)
        if len(shown) >= total:
            break
    return shown
