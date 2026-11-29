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

MIN_WINDOW, MAX_WINDOW = 10, 21
RATE_TIERS = (0.85, 0.80, 0.75, 0.70)   # relaxed step by step until a match has 2 trends
Z = 1.645
BELOW = 2                 # the line sits at most this far below the team's own average
CHALK_CAP = 0.85          # the model's chance for THIS match; above it the bet is chalk
MIN_PER_MATCH, MAX_PER_MATCH = 2, 5
FLOORS = {"scored": 1, "sot": 2, "shots": 6, "corners": 3, "total": 2}
WORDS = {"sot": "shots on target", "shots": "shots", "corners": "corners"}
COLS = {"sot": ("sot_h", "sot_a"), "shots": ("sh_h", "sh_a"), "corners": ("co_h", "co_a")}
SIM_COLS = {"scored": ("g_h", "g_a"), "sot": ("t_h", "t_a"),
            "shots": ("s_h", "s_a"), "corners": ("c_h", "c_a")}
FAMILIES = ("sot", "shots", "corners", "scored", "total", "win", "unbeaten")
LABELS = {"sot": "Shots on target", "shots": "Shots", "corners": "Corners",
          "scored": "Team goals", "total": "Match goals", "win": "Wins",
          "unbeaten": "Double chance"}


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
        r["total"] = m.ft_h + m.ft_a
        for k, (fh, fa) in COLS.items():
            r[k] = getattr(m, fh if home else fa)
        out.append(r)
    return out


def _band(avg: float, family: str):
    """Allowed 'over' thresholds: from (average - BELOW) up to the average."""
    r = int(round(avg))
    lo = max(FLOORS[family], r - BELOW)
    return lo, max(lo, r)


def _best_window(values, family: str, min_rate: float):
    """values most-recent-first (None = missing).
    Returns (score, hits, window, direction, threshold) for the most reliable window."""
    vals = [v for v in values if v is not None]
    best = None
    for w in range(MIN_WINDOW, min(MAX_WINDOW, len(vals)) + 1):
        win = vals[:w]
        cands = []
        if family in ("win", "unbeaten"):
            hits = sum(1 for v in win if v)
            if hits / w >= min_rate:
                cands.append((hits, "bool", None))
        else:
            avg = sum(win) / w
            fam = "scored" if family == "scored" else family
            lo, hi = _band(avg, fam)
            for t in range(hi, lo - 1, -1):              # highest line that holds
                hits = sum(1 for v in win if v >= t)
                if hits / w >= min_rate:
                    cands.append((hits, "over", t))
                    break
            if family == "total":
                r = int(round(avg))
                for u in range(r, r + BELOW + 1):          # lowest cap that holds
                    hits = sum(1 for v in win if v <= u)
                    if hits / w >= min_rate:
                        cands.append((hits, "under", u))
                        break
        for hits, d, t in cands:
            sc = wilson_lower(hits, w)
            if best is None or sc > best[0]:
                best = (sc, hits, w, d, t)
    return best


def _model_prob(sim, family: str, d: str, thr, team_home: bool) -> Optional[float]:
    if sim is None:
        return None
    gh, ga = sim.column("g_h"), sim.column("g_a")
    if family == "unbeaten":
        mask = (gh >= ga) if team_home else (ga >= gh)
    elif family == "win":
        mask = (gh > ga) if team_home else (ga > gh)
    elif family == "total":
        mask = (gh + ga >= thr) if d == "over" else (gh + ga <= thr)
    else:
        mask = sim.column(SIM_COLS[family][0 if team_home else 1]) >= thr
    return float(sim.probability(mask))


def _text(team: str, family: str, d: str, thr, hits: int, w: int, scope: str) -> str:
    games = {"all": "games", "home": "home games", "away": "away games"}[scope]
    tail = (f"in all of their last {w} {games}" if hits == w
            else f"in {hits} of their last {w} {games}")
    if family == "unbeaten":
        return f"{team} did not lose {tail}"
    if family == "win":
        return f"{team} won {tail}"
    if family == "scored":
        return f"{team} scored {tail}" if thr == 1 else f"{team} scored {thr}+ goals {tail}"
    if family == "total":
        line = f"over {thr - 0.5:g}" if d == "over" else f"under {thr + 0.5:g}"
        return f"{team} matches had {line} goals {tail}"
    return f"{team} had {thr}+ {WORDS[family]} {tail}"


def team_trends(book: TeamBook, league: str, team: str, name: str, as_of: date,
                team_home: bool, sim=None, min_rate: float = RATE_TIERS[0]) -> List[dict]:
    recs = _records(book, league, team, as_of)
    today_venue = "home" if team_home else "away"
    found = {}
    for scope in ("all", today_venue):
        rs = [r for r in recs if scope == "all" or r["venue"] == scope]
        for family in FAMILIES:
            if family == "scored":
                vals = [r["gf"] for r in rs]
            elif family == "total":
                vals = [r["total"] for r in rs]
            elif family == "unbeaten":
                vals = [r["gf"] >= r["ga"] for r in rs]
            elif family == "win":
                vals = [r["gf"] > r["ga"] for r in rs]
            else:
                vals = [r[family] for r in rs]
            best = _best_window(vals, family, min_rate)
            if not best:
                continue
            score, hits, w, d, thr = best
            model = _model_prob(sim, family, d, thr, team_home)
            if model is not None and (model > CHALK_CAP or model < 0.50):
                continue                  # chalk, or the opponent makes it a long shot
            t = {"team": name, "family": family, "label": LABELS[family], "scope": scope,
                 "direction": d, "line": thr, "hits": hits, "window": w,
                 "rate": round(hits / w, 3), "score": round(score, 4), "model": model,
                 "text": _text(name, family, d, thr, hits, w, scope)}
            if family not in found or t["score"] > found[family]["score"]:
                found[family] = t
    return sorted(found.values(), key=lambda t: -t["score"])


def match_trends(book, league, home, away, home_name, away_name, as_of, sim) -> List[dict]:
    """At least MIN_PER_MATCH trends when the data allows: relax the hit rate step by step."""
    sel: List[dict] = []
    for tier in RATE_TIERS:
        items = (team_trends(book, league, home, home_name, as_of, True, sim, tier)
                 + team_trends(book, league, away, away_name, as_of, False, sim, tier))
        sel = sorted(items, key=lambda t: -t["score"])[:MAX_PER_MATCH]
        if len(sel) >= MIN_PER_MATCH:
            break
    return sel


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
