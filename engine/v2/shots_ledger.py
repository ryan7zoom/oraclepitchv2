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
from datetime import date, datetime, timezone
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
                    h_raw = fx.get("home_raw") or fx["home"]
                    a_raw = fx.get("away_raw") or fx["away"]
                    ln = f"{row['line']:g}"
                    key = (fx["date"], fx["league"], h_raw, a_raw, side, stat, ln)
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
                            "home": h_raw,
                            "away": a_raw,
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


def log_bet(path: str, *, match_date: str, league: str, home: str, away: str,
            side: str, stat: str, line: str, book_odds: str,
            model_prob: str = "", fair_odds: str = "",
            now: datetime = None) -> dict:
    """Upsert one user-logged bet with book_odds into the CSV ledger."""
    now = now or datetime.now(timezone.utc)
    try:
        bo = float(book_odds)
        if bo <= 1.0:
            raise ValueError("book_odds must be > 1.0")
        ln = f"{float(line):g}"
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid line or book_odds: {exc}") from exc

    rows = read(path)
    idx = {(r["date"], r["league"], r["home"], r["away"], r["side"], r["stat"], r["line"]): r for r in rows}
    key = (match_date, league, home, away, side, stat, ln)
    if key in idx:
        r = idx[key]
        r["book_odds"] = f"{bo:.2f}"
        if model_prob:
            r["model_prob"] = f"{float(model_prob):.4f}"
        if fair_odds:
            r["fair_odds"] = f"{float(fair_odds):.2f}"
        if r.get("graded") == "1" and r.get("hit") in ("0", "1"):
            hit = int(r["hit"])
            r["pnl"] = f"{(bo - 1.0) if hit else -1.0:.4f}"
        r["made_on"] = now.isoformat(timespec="seconds")
    else:
        team = home if side == "home" else away
        r = {
            "date": match_date,
            "league": league,
            "home": home,
            "away": away,
            "side": side,
            "team": team,
            "stat": stat,
            "line": ln,
            "model_prob": f"{float(model_prob):.4f}" if model_prob else "",
            "fair_odds": f"{float(fair_odds):.2f}" if fair_odds else "",
            "book_odds": f"{bo:.2f}",
            "made_on": now.isoformat(timespec="seconds"),
            "actual": "",
            "hit": "",
            "graded": "0",
            "pnl": "",
        }
        rows.append(r)
    write(path, rows)
    return r


def summary(rows: List[dict]) -> dict:
    g = [r for r in rows if r.get("graded") == "1"]
    if not g:
        return {"n": 0}
    hits = sum(1 for r in g if r.get("hit") == "1")
    ll = sum(
        -math.log(max(1e-6, float(r["model_prob"]) if r["hit"] == "1" else 1.0 - float(r["model_prob"])))
        for r in g if r.get("model_prob") not in ("", None)
    ) / max(1, sum(1 for r in g if r.get("model_prob") not in ("", None)))
    priced = [r for r in g if r.get("pnl") not in ("", None)]
    roi = (sum(float(r["pnl"]) for r in priced) / len(priced)) if priced else None
    return {
        "n": len(g),
        "hit_rate": hits / len(g),
        "logloss": ll,
        "priced_n": len(priced),
        "roi": roi,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Log a Shots/SOT bet into data/v2/shots_ledger.csv")
    ap.add_argument("--path", default=PATH)
    ap.add_argument("--date", required=True)
    ap.add_argument("--league", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--away", required=True)
    ap.add_argument("--side", required=True, choices=("home", "away"))
    ap.add_argument("--stat", required=True, choices=("shots", "sot"))
    ap.add_argument("--line", required=True)
    ap.add_argument("--book-odds", required=True)
    ap.add_argument("--model-prob", default="")
    ap.add_argument("--fair-odds", default="")
    a = ap.parse_args()
    r = log_bet(
        a.path,
        match_date=a.date, league=a.league, home=a.home, away=a.away,
        side=a.side, stat=a.stat, line=a.line, book_odds=a.book_odds,
        model_prob=a.model_prob, fair_odds=a.fair_odds,
    )
    print(f"logged {r['date']} {r['team']} {r['stat']} >{r['line']} @ {r['book_odds']}")


if __name__ == "__main__":
    main()
