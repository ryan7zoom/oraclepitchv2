"""
engine/v2/shots_ledger.py

Lightweight live ledger for Team Shots (Over) and Team SOT (Over) picks.

Records each flagged Strong Over candidate before kickoff into
`data/v2/shots_ledger.csv`, grades it automatically once the match finishes
(matching within +/- 1 day to avoid timezone mismatches), and lets you paste
your real Sportsbet.io decimal price into `book_odds` to track true ROI.
"""

import csv
import math
import os
from datetime import date, datetime
from typing import Dict, List

PATH = "data/v2/shots_ledger.csv"
FIELDS = [
    "date", "league", "home", "away", "side", "team", "stat", "line",
    "model_prob", "fair_odds", "book_odds", "made_on",
    "actual", "hit", "graded", "pnl",
]


def read(path: str = PATH) -> List[dict]:
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path: str, rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x["date"], x["league"], x["home"], x["stat"], float(x["line"] or 0))):
            w.writerow({k: r.get(k, "") for k in FIELDS})


def upsert_strong(rows: List[dict], payload: dict, now: datetime) -> int:
    """Upsert every flagged Strong Over row from shots_run payload without overwriting user book_odds."""
    idx = {(r["date"], r["league"], r["home"], r["away"], r["side"], r["stat"], r["line"]): r for r in rows}
    added = 0
    for fx in payload.get("fixtures", []):
        for stat in ("shots", "sot"):
            for side in ("home", "away"):
                sd = fx["markets"][stat][side]
                for row in sd["ladder"]:
                    if not row.get("strong"):
                        continue
                    ln = f"{row['line']:g}"
                    key = (fx["date"], fx["league"], fx["home"], fx["away"], side, stat, ln)
                    if key in idx:
                        r = idx[key]
                        if r.get("graded") == "1":
                            continue
                        r["model_prob"] = f"{row['prob']:.4f}"
                        r["fair_odds"] = f"{row['fair']:.2f}"
                        r["made_on"] = now.isoformat(timespec="seconds")
                    else:
                        r = {
                            "date": fx["date"],
                            "league": fx["league"],
                            "home": fx["home"],
                            "away": fx["away"],
                            "side": side,
                            "team": sd["team"],
                            "stat": stat,
                            "line": ln,
                            "model_prob": f"{row['prob']:.4f}",
                            "fair_odds": f"{row['fair']:.2f}",
                            "book_odds": "",
                            "made_on": now.isoformat(timespec="seconds"),
                            "actual": "",
                            "hit": "",
                            "graded": "0",
                            "pnl": "",
                        }
                        rows.append(r)
                        idx[key] = r
                        added += 1
    return added


def grade(rows: List[dict], matches_by_league: Dict[str, list]) -> int:
    """Grade ungraded picks using +/- 1 day matching to avoid GMT+8 vs UTC date drift."""
    by_team = {}
    for lg, ms in matches_by_league.items():
        for m in ms:
            if m.finished:
                by_team.setdefault((lg, m.home, m.away), []).append(m)

    n = 0
    for r in rows:
        if r.get("graded") == "1":
            continue
        cands = by_team.get((r["league"], r["home"], r["away"]))
        if not cands:
            continue
        try:
            rd = date.fromisoformat(r["date"])
            ln = float(r["line"])
        except (ValueError, TypeError):
            continue
        m, best_diff = None, 2
        for c in cands:
            diff = abs((c.date - rd).days)
            if diff < best_diff:
                best_diff, m = diff, c
        if m is None:
            continue
        stat = r["stat"]
        if stat == "shots":
            val = m.sh_h if r["side"] == "home" else m.sh_a
        elif stat == "sot":
            val = m.sot_h if r["side"] == "home" else m.sot_a
        else:
            continue
        if val is None:
            continue
        hit = 1 if val > ln else 0
        r["actual"] = str(int(val))
        r["hit"] = str(hit)
        r["graded"] = "1"
        try:
            bo = float(r.get("book_odds") or 0)
        except ValueError:
            bo = 0.0
        if bo > 1.0:
            r["pnl"] = f"{(bo - 1.0) if hit else -1.0:.4f}"
        n += 1
    return n


def summary(rows: List[dict]) -> dict:
    g = [r for r in rows if r.get("graded") == "1"]
    if not g:
        return {"n": 0}
    hits = sum(1 for r in g if r.get("hit") == "1")
    ll = sum(
        -math.log(max(1e-6, float(r["model_prob"]) if r["hit"] == "1" else 1.0 - float(r["model_prob"])))
        for r in g
    ) / len(g)
    priced = [r for r in g if r.get("pnl") not in ("", None)]
    roi = (sum(float(r["pnl"]) for r in priced) / len(priced)) if priced else None
    return {
        "n": len(g),
        "hit_rate": hits / len(g),
        "logloss": ll,
        "priced_n": len(priced),
        "roi": roi,
    }
