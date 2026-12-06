"""
engine/v2/calibrate.py

"Can I trust a price gap?" Walk-forward over past matches (the same engine as
backtest.py) answering two questions with data:

  1. Are the model's chances calibrated? (team to score, over 2.5, BTTS)
  2. When the model rates an outcome ABOVE the bookmakers' closing consensus,
     who is right: the model or the market?

  python -m engine.v2.calibrate --from-season 2025

Writes data/v2/calibration.json, which the page shows in "Can I trust a price gap?".
"""

import argparse
import json
import math
from typing import Dict, List

import numpy as np

from engine.v2 import backtest
from engine.v2.features import LEAGUES, TeamBook

EDGES = {"score": (0, .5, .65, .75, .85, 1.01), "over": (0, .45, .55, .65, 1.01), "btts": (0, .5, .6, 1.01)}


def _bucket(pairs, edges) -> List[dict]:
    p = np.array([x[0] for x in pairs], float)
    y = np.array([x[1] for x in pairs], float)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum() >= 30:
            out.append({"lo": lo, "hi": min(hi, 1.0), "n": int(m.sum()),
                        "model": float(p[m].mean()), "actual": float(y[m].mean())})
    return out


def analyse(rows: List[dict]) -> dict:
    score, over, btts = [], [], []
    for r in rows:
        score += [(r["h05"], r["ah"] > 0), (r["a05"], r["aa"] > 0)]
        over.append((r["over"], r["aover"]))
        btts.append((r["btts"], r["abtts"]))
    mk = [r for r in rows if r["mkt"]]
    gaps = np.array([(r["model"][k] - r["mkt"][k], r["mkt"][k], r["model"][k], 1.0 if r["out"] == k else 0.0)
                     for r in mk for k in "HDA"]) if mk else np.zeros((0, 4))
    bands = []
    for lo, hi in ((0.03, 0.06), (0.06, 0.10), (0.10, 1.0)):
        m = (gaps[:, 0] >= lo) & (gaps[:, 0] < hi) if len(gaps) else np.array([], bool)
        if m.sum() >= 30:
            bands.append({"lo": lo, "hi": hi, "n": int(m.sum()), "model": float(gaps[m, 2].mean()),
                          "market": float(gaps[m, 1].mean()), "actual": float(gaps[m, 3].mean())})

    def ll(ps):
        return float(-np.mean([math.log(max(1e-9, p)) for p in ps]))
    blend = [{"w": w, "logloss": ll([w * r["model"][r["out"]] + (1 - w) * r["mkt"][r["out"]] for r in mk])}
             for w in (0.0, 0.25, 0.5, 0.75, 1.0)] if mk else []
    return {"n": len(rows), "n_market": len(mk),
            "team_to_score": _bucket(score, EDGES["score"]), "over25": _bucket(over, EDGES["over"]),
            "btts": _bucket(btts, EDGES["btts"]), "gap_bands": bands, "blend": blend}


def collect(data_dir: str, from_season: int) -> List[dict]:
    book = TeamBook.from_dir(data_dir)
    idx = {(lg, m.date, m.home, m.away): m for lg in LEAGUES for m in book.raw[lg]}
    out = []
    for r in backtest.run(data_dir, from_season):
        p, m = r["pred"], idx[(r["league"], r["date"], r["home"], r["away"])]
        out.append({"model": r["model"], "out": r["out"], "mkt": r["mkt"], "over": r["over_prob"],
                    "aover": r["actual_over"], "btts": r["btts_prob"], "abtts": r["actual_btts"],
                    "h05": p.team_over("home", 0.5), "a05": p.team_over("away", 0.5),
                    "ah": m.ft_h, "aa": m.ft_a})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/matches")
    ap.add_argument("--from-season", type=int, default=backtest.SEASON_FROM)
    ap.add_argument("--out", default="data/v2/calibration.json")
    a = ap.parse_args()
    res = analyse(collect(a.data_dir, a.from_season))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(f"{res['n']} matches ({res['n_market']} with market odds) -> {a.out}")


if __name__ == "__main__":
    main()
