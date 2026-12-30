"""
engine/v2/shots_run.py

Focused daily runner for Team Shots (Over) and Team Shots on Target (Over).
Outputs:
  * data/v2/shots_latest.json   (ladders, fair prices, recent hit rates)
  * docs/shots.html             (clean, mobile-first Over-only dashboard)

Usage:
  python -m engine.v2.shots_run --days 3
  python -m engine.v2.shots_run --backtest-only
"""

import argparse
import json
import os
from datetime import date, datetime, timedelta, timezone
from html import escape
from typing import Dict, List

import numpy as np

from engine.trends.names import display
from engine.v2 import shots_model
from engine.v2.features import LEAGUES, LEAGUE_NAMES, TeamBook
from engine.v2.fixtures import Fixture, fetch as fetch_fixtures, from_json

GMT8 = timezone(timedelta(hours=8))
DEFAULT_JSON = "data/v2/shots_latest.json"
DEFAULT_HTML = "docs/shots.html"
DEFAULT_BT = "data/v2/shots_backtest.json"


def _recent_hits(book: TeamBook, league: str, team: str, stat: str, line: float,
                 as_of: date, window: int = 10, role: str = "for") -> Dict[str, object]:
    """Recent hit rate for `team` taking (role='for') or allowing (role='against') > line."""
    fh, fa = shots_model.STATS[stat][0], shots_model.STATS[stat][1]
    vals = []
    for m in reversed(book._games(league, team, as_of)):
        if not m.finished:
            continue
        vh, va = getattr(m, fh), getattr(m, fa)
        if vh is None or va is None:
            continue
        home = m.home == team
        if role == "for":
            vals.append(float(vh if home else va))
        else:
            vals.append(float(va if home else vh))
        if len(vals) >= window:
            break
    if not vals:
        return {"hits": 0, "n": 0, "avg": None}
    hits = sum(1 for v in vals if v > line)
    return {"hits": hits, "n": len(vals), "avg": round(sum(vals) / len(vals), 1)}


def backtest(data_dir: str = "data/matches", from_season: int = 2025) -> dict:
    book = TeamBook.from_dir(data_dir)
    leagues = [lg for lg in LEAGUES if lg != "saudi"]
    summary = {}
    for stat, lines in (("shots", (9.5, 11.5, 13.5)), ("sot", (2.5, 3.5, 4.5, 5.5))):
        fh, fa = shots_model.STATS[stat][0], shots_model.STATS[stat][1]
        fits = {}
        for lg in leagues:
            for d in sorted({m.date for m in book.raw[lg] if m.season >= from_season and m.finished}):
                fits[(lg, d)] = shots_model.fit(book.raw[lg], lg, stat, d)
        rows = []
        for ln in lines:
            ps, ys = [], []
            for lg in leagues:
                for m in book.raw[lg]:
                    if m.season < from_season or not m.finished:
                        continue
                    yh, ya = getattr(m, fh), getattr(m, fa)
                    if yh is None or ya is None:
                        continue
                    f = fits[(lg, m.date)]
                    mh, ma = f.expected(m.home, m.away)
                    ps.append(f.p_over(mh, ln)); ys.append(1.0 if yh > ln else 0.0)
                    ps.append(f.p_over(ma, ln)); ys.append(1.0 if ya > ln else 0.0)
            p = np.asarray(ps, dtype=float)
            y = np.asarray(ys, dtype=float)
            ll = float(-np.mean(y * np.log(np.clip(p, 1e-6, 1 - 1e-6))
                                + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1 - 1e-6))))
            rows.append({
                "line": ln, "n": int(len(y)),
                "pred": round(float(p.mean()), 4),
                "actual": round(float(y.mean()), 4),
                "err": round(float(y.mean() - p.mean()), 4),
                "logloss": round(ll, 4),
            })
        summary[stat] = rows
    return {"generated_at": datetime.now(timezone.utc).isoformat(),
            "from_season": from_season, "leagues": leagues, "summary": summary}


def build_fixtures(fixtures: List[Fixture], data_dir: str = "data/matches",
                   now: datetime = None) -> dict:
    now = now or datetime.now(timezone.utc)
    book = TeamBook.from_dir(data_dir)
    fits: Dict[tuple, shots_model.ShotModelFit] = {}
    items = []
    for fx in fixtures:
        if fx.home not in book.teams(fx.league) or fx.away not in book.teams(fx.league):
            continue
        teams_out = {}
        for stat, pick_lines in (("shots", (9.5, 10.5, 11.5, 12.5, 13.5, 14.5)),
                                 ("sot", (2.5, 3.5, 4.5, 5.5))):
            k = (fx.league, fx.date, stat)
            if k not in fits:
                fits[k] = shots_model.fit(book.raw[fx.league], fx.league, stat, fx.date)
            f = fits[k]
            mu_h, mu_a = f.expected(fx.home, fx.away)
            sides = {}
            for side, team, opp, mu in (("home", fx.home, fx.away, mu_h),
                                        ("away", fx.away, fx.home, mu_a)):
                ladder = []
                for row in f.over_ladder(mu, pick_lines):
                    ln = row["line"]
                    t_rec = _recent_hits(book, fx.league, team, stat, ln, fx.date, 10, "for")
                    o_rec = _recent_hits(book, fx.league, opp, stat, ln, fx.date, 10, "against")
                    # Signal flag: model >= 65% AND both team/opp cleared line >= 6/10
                    strong = (row["prob"] >= 0.65 and t_rec["n"] >= 8 and o_rec["n"] >= 8
                              and t_rec["hits"] / t_rec["n"] >= 0.60
                              and o_rec["hits"] / o_rec["n"] >= 0.60)
                    ladder.append({**row, "team_rec": t_rec, "opp_rec": o_rec, "strong": strong})
                sides[side] = {"team": display(team), "expected": round(mu, 2), "ladder": ladder}
            teams_out[stat] = {"alpha": round(f.alpha, 4), **sides}
        items.append({
            "league": fx.league,
            "league_name": LEAGUE_NAMES.get(fx.league, fx.league),
            "date": fx.date.isoformat(),
            "date_label": fx.date.strftime("%a %d %b"),
            "kickoff": fx.kickoff.astimezone(GMT8).strftime("%H:%M") if fx.kickoff else "TBC",
            "home": display(fx.home), "away": display(fx.away),
            "markets": teams_out,
        })
    return {"generated_at": now.isoformat(), "fixtures": items}


def render_html(payload: dict, bt: dict = None) -> str:
    now_str = datetime.now(GMT8).strftime("%a %d %b, %H:%M GMT+8")
    cards = []
    # Collect top strong picks across all fixtures
    strong_rows = []
    for fx in payload.get("fixtures", []):
        for stat in ("shots", "sot"):
            label = "Shots" if stat == "shots" else "SOT"
            for side in ("home", "away"):
                sd = fx["markets"][stat][side]
                for row in sd["ladder"]:
                    if row.get("strong"):
                        strong_rows.append((row["prob"], fx["date_label"], fx["kickoff"],
                                            fx["league_name"], f"{fx['home']} v {fx['away']}",
                                            f"{sd['team']} {label} Over {row['line']:g}",
                                            row["prob"], row["fair"], row["team_rec"], row["opp_rec"]))
    strong_rows.sort(key=lambda x: -x[0])

    top_html = ""
    if strong_rows:
        trs = "".join(
            f"<tr><td><b>{escape(pick)}</b><br><small>{escape(match)} &middot; {escape(dt)} {escape(ko)}</small></td>"
            f"<td class='num'>{p*100:.0f}%</td><td class='num'>{fair:.2f}</td>"
            f"<td class='num'>{tr['hits']}/{tr['n']} &middot; {orr['hits']}/{orr['n']}</td></tr>"
            for _, dt, ko, _, match, pick, p, fair, tr, orr in strong_rows[:20]
        )
        top_html = (f"<section class='card'><h2>Strong Over Candidates</h2>"
                    f"<p class='sub'>Model &ge;65% AND both team/opponent &ge;60% in last 10. "
                    f"Always compare against your bookmaker price &mdash; skip if below Fair.</p>"
                    f"<table><tr><th>Pick</th><th class='num'>Prob</th><th class='num'>Fair</th>"
                    f"<th class='num'>For / Opp</th></tr>{trs}</table></section>")

    for fx in payload.get("fixtures", []):
        blocks = []
        for stat, title in (("shots", "Team Shots (Over)"), ("sot", "Team Shots on Target (Over)")):
            for side in ("home", "away"):
                sd = fx["markets"][stat][side]
                trs = "".join(
                    f"<tr class='{'strong' if r['strong'] else ''}'>"
                    f"<td>Over {r['line']:g}</td>"
                    f"<td class='num'>{r['prob']*100:.1f}%</td>"
                    f"<td class='num'><b>{r['fair']:.2f}</b></td>"
                    f"<td class='num'>{r['team_rec']['hits']}/{r['team_rec']['n']}</td>"
                    f"<td class='num'>{r['opp_rec']['hits']}/{r['opp_rec']['n']}</td></tr>"
                    for r in sd["ladder"]
                )
                blocks.append(
                    f"<div class='blk'><div class='blk-h'>{escape(sd['team'])} &middot; {title} "
                    f"<span>exp {sd['expected']:.1f}</span></div>"
                    f"<table><tr><th>Line</th><th class='num'>Prob</th><th class='num'>Fair</th>"
                    f"<th class='num'>For</th><th class='num'>Opp</th></tr>{trs}</table></div>"
                )
        cards.append(
            f"<section class='card'><h3>{escape(fx['home'])} v {escape(fx['away'])}</h3>"
            f"<p class='sub'>{escape(fx['league_name'])} &middot; {escape(fx['date_label'])} {escape(fx['kickoff'])} GMT+8</p>"
            f"<div class='grid'>{''.join(blocks)}</div></section>"
        )

    bt_html = ""
    if bt and bt.get("summary"):
        parts = []
        for stat, title in (("shots", "Team Shots Over"), ("sot", "Team SOT Over")):
            trs = "".join(
                f"<tr><td>Over {r['line']:g}</td><td class='num'>{r['n']:,}</td>"
                f"<td class='num'>{r['pred']*100:.1f}%</td><td class='num'>{r['actual']*100:.1f}%</td>"
                f"<td class='num'>{r['err']*100:+.1f}%</td><td class='num'>{r['logloss']:.4f}</td></tr>"
                for r in bt["summary"].get(stat, [])
            )
            parts.append(f"<h4>{title}</h4><table><tr><th>Line</th><th class='num'>N</th>"
                         f"<th class='num'>Pred</th><th class='num'>Actual</th>"
                         f"<th class='num'>Err</th><th class='num'>Log loss</th></tr>{trs}</table>")
        bt_html = f"<section class='card'><h2>Walk-forward Backtest (2025+, 5 Euro Leagues)</h2>{''.join(parts)}</section>"

    body = "".join(cards) if cards else "<section class='card'><p class='sub'>No upcoming fixtures loaded.</p></section>"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>OraclePitch — Shots & SOT Over</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;background:#0f1419;color:#e7eef5;margin:0;padding:16px}}
.wrap{{max-width:960px;margin:0 auto}}
h1{{margin:0 0 4px;font-size:24px}} h2,h3,h4{{margin:0 0 8px}}
.sub{{color:#8fa3b5;font-size:13px;margin:0 0 12px}}
.card{{background:#182028;border:1px solid #26323e;border-radius:12px;padding:16px;margin-bottom:14px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}}
.blk{{background:#12181f;border-radius:8px;padding:10px}}
.blk-h{{display:flex;justify-content:space-between;font-size:13px;font-weight:600;margin-bottom:6px}}
.blk-h span{{color:#38bdf8}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th,td{{padding:5px 6px;border-bottom:1px solid #222d38;text-align:left}}
th{{color:#8fa3b5;font-weight:500}} .num{{text-align:right;font-variant-numeric:tabular-nums}}
tr.strong td{{background:#132a1e;color:#86efac}}
small{{color:#8fa3b5}}
</style></head><body><div class="wrap">
<h1>OraclePitch &mdash; Shots &amp; SOT Over</h1>
<p class="sub">Opponent-adjusted Negative Binomial MLE &middot; Updated {escape(now_str)}</p>
{top_html}{bt_html}{body}
</div></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--fixtures", default=None)
    ap.add_argument("--data-dir", default="data/matches")
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--html", default=DEFAULT_HTML)
    ap.add_argument("--bt-out", default=DEFAULT_BT)
    ap.add_argument("--backtest-only", action="store_true")
    a = ap.parse_args()

    bt = backtest(a.data_dir)
    os.makedirs(os.path.dirname(a.bt_out) or ".", exist_ok=True)
    with open(a.bt_out, "w", encoding="utf-8") as f:
        json.dump(bt, f, indent=1)
    print(f"wrote {a.bt_out}")

    if a.backtest_only:
        payload = {"generated_at": datetime.now(timezone.utc).isoformat(), "fixtures": []}
    else:
        today = datetime.now(GMT8).date()
        if a.fixtures:
            fixtures = from_json(a.fixtures)
        else:
            book = TeamBook.from_dir(a.data_dir)
            fixtures, _ = fetch_fixtures(book, today, a.days)
        payload = build_fixtures(fixtures, a.data_dir)

    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    with open(a.json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    os.makedirs(os.path.dirname(a.html) or ".", exist_ok=True)
    with open(a.html, "w", encoding="utf-8") as f:
        f.write(render_html(payload, bt))
    print(f"wrote {a.json} and {a.html}: {len(payload['fixtures'])} fixtures")


if __name__ == "__main__":
    main()
