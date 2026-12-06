"""
engine/v2/trends.py

Two things for the page:

1. "Best trends": team average against what the opponent allows.
   A line is offered only when
   * the team's own average over its recent games is at or above the line,
   * the opponent's average ALLOWED (what it concedes) is at or above the line,
   * the team, and the opponent's games, actually cleared it in most games, and
   * the opponent-adjusted simulation does not call it chalk or a long shot.
   The line is the half-line directly under the lower of the two averages (over), or
   over the higher of them (under goals). There are no fixed
   floors or caps: nothing is invented, the data picks the line.
   Markets: shots on target, shots, corners and cards, for the team and for the
   whole match, plus team goals and match goals.

2. Last 5 games of a team, with scoreline and xG, for the match card.
"""

import math
from datetime import date
from typing import Dict, List, Optional

from engine.v2.features import TeamBook

MIN_WINDOW, MAX_WINDOW = 10, 21
MIN_HIT_RATE = 0.60       # the line was cleared in most games, by the team and by the opponent's games
Z = 1.645
MODEL_MIN, CHALK_CAP = 0.55, 0.78       # the model's chance for THIS match
SCORED_CAP = 0.92                       # "team to score" is naturally short-priced; the model is well calibrated there
MIN_OPP_GAMES = 8
MAX_PER_MATCH = 5
STATS = ("sot", "shots", "corners")      # cards deliberately excluded: too high-variance
WORDS = {"sot": "shots on target", "shots": "shots", "corners": "corners", "cards": "cards"}
COLS = {"sot": ("sot_h", "sot_a"), "shots": ("sh_h", "sh_a"),
        "corners": ("co_h", "co_a"), "cards": ("yc_h", "yc_a")}
SIM_COLS = {"scored": ("g_h", "g_a"), "sot": ("t_h", "t_a"), "shots": ("s_h", "s_a"),
            "corners": ("c_h", "c_a"), "cards": ("yc_h", "yc_a")}
FAMILIES = tuple(STATS) + tuple(s + "_m" for s in STATS) + ("scored", "total")
LABELS = {"sot": "Shots on target", "shots": "Shots", "corners": "Corners", "cards": "Cards",
          "sot_m": "Match shots on target", "shots_m": "Match shots",
          "corners_m": "Match corners", "cards_m": "Match cards",
          "scored": "Team goals", "total": "Match goals"}


def wilson_lower(hits: int, n: int, z: float = Z) -> float:
    if n <= 0:
        return 0.0
    p = hits / n
    d = 1 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - spread) / d


def _records(book: TeamBook, league: str, team: str, as_of: date) -> List[dict]:
    """Finished games, most recent first. For each stat: own value, value allowed, match total."""
    out = []
    for m in reversed(book._games(league, team, as_of)):
        if not m.finished:
            continue
        home = m.home == team
        r = {"venue": "home" if home else "away",
             "gf": m.ft_h if home else m.ft_a, "ga": m.ft_a if home else m.ft_h}
        r["total"] = m.ft_h + m.ft_a
        for k, (fh, fa) in COLS.items():
            h, a = getattr(m, fh), getattr(m, fa)
            r[k] = h if home else a
            r[k + "_ag"] = a if home else h
            r[k + "_m"] = (h + a) if (h is not None and a is not None) else None
        out.append(r)
    return out


def _best_window(team_vals, opp_vals, family: str, model_ok):
    """Both lists most-recent-first (None = missing). model_ok(direction, line) -> bool.
    The line comes from the two averages: the highest line both clear (over), or the
    lowest cap both stay under (under). Returns the best window as a dict, or None."""
    tv = [v for v in team_vals if v is not None]
    ov = [v for v in opp_vals if v is not None][:MAX_WINDOW]
    if len(ov) < MIN_OPP_GAMES:
        return None
    opp_avg = sum(ov) / len(ov)
    best = None
    for w in range(MIN_WINDOW, min(MAX_WINDOW, len(tv)) + 1):
        win = tv[:w]
        avg = sum(win) / w
        cands = []
        # The line is the half-line directly under the LOWER of the two averages
        # (avg 1.9 and 2.5 -> over 1.5, "2+"). One line only: if it fails, there is no trend;
        # we never fall back to an easier, lower line.
        t = math.floor(min(avg, opp_avg) + 0.5)
        if t >= 1:
            th = sum(1 for v in win if v >= t)
            oh = sum(1 for v in ov if v >= t)
            if th / w >= MIN_HIT_RATE and oh / len(ov) >= MIN_HIT_RATE and model_ok("over", t):
                cands.append((th, oh, "over", t))
        if family == "total":
            u = math.ceil(max(avg, opp_avg) - 0.5)          # half-line directly over the HIGHER average
            th = sum(1 for v in win if v <= u)
            oh = sum(1 for v in ov if v <= u)
            if th / w >= MIN_HIT_RATE and oh / len(ov) >= MIN_HIT_RATE and model_ok("under", u):
                cands.append((th, oh, "under", u))
        for th, oh, d, t in cands:
            sc = 0.6 * wilson_lower(th, w) + 0.4 * wilson_lower(oh, len(ov))
            if best is None or sc > best["score"]:
                best = {"score": sc, "hits": th, "window": w, "direction": d, "line": t,
                        "avg": avg, "opp_avg": opp_avg, "opp_hits": oh, "opp_n": len(ov)}
    return best


def _model_prob(sim, family: str, d: str, thr, team_home: bool) -> Optional[float]:
    if sim is None:
        return None
    if family == "total":
        tot = sim.column("g_h") + sim.column("g_a")
        mask = (tot >= thr) if d == "over" else (tot <= thr)
    elif family.endswith("_m"):
        a, b = SIM_COLS[family[:-2]]
        mask = (sim.column(a) + sim.column(b)) >= thr
    else:
        mask = sim.column(SIM_COLS[family][0 if team_home else 1]) >= thr
    return float(sim.probability(mask))


def _text(team: str, family: str, d: str, thr, hits: int, w: int, scope: str) -> str:
    games = {"all": "games", "home": "home games", "away": "away games"}[scope]
    tail = (f"in all of their last {w} {games}" if hits == w
            else f"in {hits} of their last {w} {games}")
    if family == "scored":
        return f"{team} scored {thr}+ goals {tail}"
    if family == "total":
        line = f"over {thr - 0.5:g}" if d == "over" else f"under {thr + 0.5:g}"
        return f"{team} matches had {line} goals {tail}"
    if family.endswith("_m"):
        return f"{team} matches had over {thr - 0.5:g} {WORDS[family[:-2]]} {tail}"
    return f"{team} had {thr}+ {WORDS[family]} {tail}"


def _support(family: str, b: dict, name: str, opp_name: str) -> str:
    if family in ("total",) or family.endswith("_m"):
        return (f"{name} matches avg {b['avg']:.1f} \u00b7 {opp_name} matches avg {b['opp_avg']:.1f} "
                f"({b['opp_hits']}/{b['opp_n']} clear it)")
    return (f"{name} avg {b['avg']:.1f} \u00b7 {opp_name} allow {b['opp_avg']:.1f} "
            f"({b['opp_hits']}/{b['opp_n']} clear it)")


def team_trends(book: TeamBook, league: str, team: str, name: str, as_of: date,
                team_home: bool, sim=None, opp: Optional[str] = None, opp_name: str = "") -> List[dict]:
    if opp is None:
        return []                       # a trend is only meaningful against a named opponent
    recs = _records(book, league, team, as_of)
    orecs = _records(book, league, opp, as_of)
    today_venue = "home" if team_home else "away"
    opp_venue = "away" if team_home else "home"
    found = {}
    for scope in ("all", today_venue):
        rs = [r for r in recs if scope == "all" or r["venue"] == scope]
        orr = [r for r in orecs if scope == "all" or r["venue"] == opp_venue]
        if len(orr) < MIN_OPP_GAMES:
            orr = orecs                  # too few venue games for the opponent: use all of them
        for family in FAMILIES:
            if family == "scored":
                tv, ov = [r["gf"] for r in rs], [r["ga"] for r in orr]
            elif family == "total":
                tv, ov = [r["total"] for r in rs], [r["total"] for r in orr]
            elif family.endswith("_m"):
                tv, ov = [r[family] for r in rs], [r[family] for r in orr]
            else:
                tv, ov = [r[family] for r in rs], [r[family + "_ag"] for r in orr]

            def model_ok(d, line, family=family):
                m = _model_prob(sim, family, d, line, team_home)
                cap = SCORED_CAP if family == "scored" else CHALK_CAP
                return m is None or MODEL_MIN <= m <= cap

            best = _best_window(tv, ov, family, model_ok)
            if not best:
                continue
            model = _model_prob(sim, family, best["direction"], best["line"], team_home)
            t = {"team": name, "family": family, "label": LABELS[family], "scope": scope,
                 "direction": best["direction"], "line": best["line"],
                 "hits": best["hits"], "window": best["window"],
                 "rate": round(best["hits"] / best["window"], 3),
                 "avg": round(best["avg"], 2), "opp_avg": round(best["opp_avg"], 2),
                 "opp_rate": round(best["opp_hits"] / best["opp_n"], 3),
                 "score": round(best["score"], 4), "model": model,
                 "support": _support(family, best, name, opp_name or opp),
                 "text": _text(name, family, best["direction"], best["line"],
                               best["hits"], best["window"], scope)}
            if family not in found or t["score"] > found[family]["score"]:
                found[family] = t
    return sorted(found.values(), key=lambda t: -t["score"])


def match_trends(book, league, home, away, home_name, away_name, as_of, sim) -> List[dict]:
    items = (team_trends(book, league, home, home_name, as_of, True, sim, away, away_name)
             + team_trends(book, league, away, away_name, as_of, False, sim, home, home_name))
    items.sort(key=lambda t: -t["score"])
    seen, sel = set(), []
    for t in items:                       # a match-level line is the same bet from either side
        if t["family"].endswith("_m") or t["family"] == "total":
            if t["family"] in seen:
                continue
            seen.add(t["family"])
        sel.append(t)
    return sel[:MAX_PER_MATCH]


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
