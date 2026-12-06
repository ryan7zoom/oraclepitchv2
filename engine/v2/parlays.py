"""
engine/v2/parlays.py

"Best parlays today": the highest-chance parlays that obey the user's rules.

Rules
  * 2 or 3 games per parlay.
  * Every game contributes at least 2 legs (up to 5, same slots as shapes.py,
    never two legs from the same slot, so nothing can conflict).
  * The combined fair price of the whole parlay is at least MIN_FAIR (3.00), and no single leg above MAX_LEG (0.80).
    No upper cap.
  * Best = highest combined chance; ties (within TIE) go to the parlay that leans
    on fewer form-based legs, then fewer legs, then fewer games.

How the chance is measured
  Inside one game the chance comes from the correlated simulation of that game
  (never multiplied from the legs). Different games are independent, so the
  parlay chance is the product of the per-game chances.

Guards against padding
  * Inside a game every leg must matter (shapes.MATTER), as in the single builder.
  * Every game must matter: dropping it must raise the parlay chance by at least
    GAME_MATTER, so a near-certain extra game cannot be tacked on for show.
  * A match appears in at most MAX_SHARED of the parlays shown, so one failing
    game cannot sink the whole list.
"""

from itertools import combinations, product
from typing import Dict, List, Optional

import numpy as np

from engine.v2 import shapes

MIN_GAMES, MAX_GAMES = 2, 3
MIN_LEGS_PER_GAME, MAX_LEGS_PER_GAME = 2, 5
MIN_FAIR = 3.00
MAX_JOINT = 1.0 / MIN_FAIR
GAME_MATTER = 0.05
MAX_LEG = 0.80
TIE = 0.005
SHOW = 8
MAX_SHARED = 3
THIN = 60          # options per game in the fast search over all game sets
FINE = 110         # options per game when the best game sets are re-searched
REFINE = 40        # how many of the best game sets get the fine search


def game_options(sim, slots) -> List[dict]:
    """Every legal 2-5 leg combination for one game with its simulated joint chance."""
    out = []
    for pick in product(*[[None] + opts for opts in slots]):
        legs = [x for x in pick if x is not None]
        if not (MIN_LEGS_PER_GAME <= len(legs) <= MAX_LEGS_PER_GAME) or shapes._redundant(legs):
            continue
        if any(l.prob > MAX_LEG for l in legs):       # no near-certain padding legs
            continue
        j = shapes._joint(sim, legs)
        if j <= 0 or not shapes._all_matter(sim, legs, j):
            continue
        out.append({"joint": j, "legs": legs,
                    "form": sum(1 for l in legs if l.source != "model")})
    out.sort(key=lambda o: o["joint"])
    return out


def _thin(opts: List[dict], keep: int, width: float = 0.004) -> List[int]:
    """Indices of at most `keep` options, spread over the chance range."""
    best: Dict[int, int] = {}
    for i, o in enumerate(opts):
        b = round(o["joint"] / width)
        k = (o["form"], len(o["legs"]))
        if b not in best or k < (opts[best[b]]["form"], len(opts[best[b]]["legs"])):
            best[b] = i
    idx = sorted(best.values())
    if len(idx) > keep:
        idx = [idx[int(round(x))] for x in np.linspace(0, len(idx) - 1, keep)]
    return idx


def _best_for_set(option_lists: List[List[dict]]) -> Optional[tuple]:
    """Best parlay for one fixed set of games. Returns (chance, [option index per game])."""
    joints = [np.array([o["joint"] for o in ol]) for ol in option_lists]
    grids = np.meshgrid(*[np.arange(len(j)) for j in joints], indexing="ij")
    prod = np.ones(grids[0].shape)
    for j, g in zip(joints, grids):
        prod = prod * j[g]
    ok = prod <= MAX_JOINT + 1e-12
    for j, g in zip(joints, grids):                    # every game must matter
        ok &= (prod / j[g]) - prod >= GAME_MATTER
    if not ok.any():
        return None
    cand = np.argwhere(ok)
    chances = prod[ok]
    top = chances.max()
    near = np.where(chances >= top - TIE)[0]

    def key(n):
        ix = cand[n]
        opts = [option_lists[g][ix[g]] for g in range(len(ix))]
        return (sum(o["form"] for o in opts), sum(len(o["legs"]) for o in opts), -chances[n])
    n = min(near, key=key)
    return float(chances[n]), [int(x) for x in cand[n]]


def build_day(games: List[dict]) -> List[dict]:
    """games: [{'label','league','kickoff','options'}] (options from game_options)."""
    games = [g for g in games if g["options"]]
    if len(games) < MIN_GAMES:
        return []
    thin = [[g["options"][i] for i in _thin(g["options"], THIN)] for g in games]
    fine = [[g["options"][i] for i in _thin(g["options"], FINE, 0.0005)] for g in games]

    scored = []
    for n in range(MIN_GAMES, MAX_GAMES + 1):
        for combo in combinations(range(len(games)), n):
            r = _best_for_set([thin[i] for i in combo])
            if r:
                scored.append((r[0], combo))
    scored.sort(key=lambda x: -x[0])

    refined = []
    for _, combo in scored[:REFINE]:
        r = _best_for_set([fine[i] for i in combo])
        if r:
            refined.append((r[0], combo, r[1]))

    def rank(item):
        ch, combo, ix = item
        opts = [fine[g][i] for g, i in zip(combo, ix)]
        return (-round(ch / TIE), sum(o["form"] for o in opts),
                sum(len(o["legs"]) for o in opts), len(combo))
    refined.sort(key=rank)

    shown, used = [], {}
    for ch, combo, ix in refined:
        if any(used.get(g, 0) >= MAX_SHARED for g in combo):
            continue
        for g in combo:
            used[g] = used.get(g, 0) + 1
        gl = []
        for g, i in zip(combo, ix):
            o = fine[g][i]
            gl.append({"label": games[g]["label"], "league_name": games[g]["league_name"],
                       "kickoff": games[g]["kickoff"], "joint": round(o["joint"], 4),
                       "fair": round(1 / o["joint"], 2),
                       "legs": [l.to_dict() for l in o["legs"]]})
        shown.append({"joint": round(ch, 4), "fair": round(1 / ch, 2), "games": gl,
                      "n_legs": sum(len(x["legs"]) for x in gl),
                      "form_legs": sum(1 for x in gl for l in x["legs"] if l["source"] != "model")})
        if len(shown) >= SHOW:
            break
    return shown
