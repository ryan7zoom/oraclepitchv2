"""Render the A-League Women (A-League-W) model outputs in OraclePitch's style.

This module is presentation only.  It reads the existing dashboard payload
written by the unchanged A-League-W pipeline
(``aleague_w/docs/dashboard_data.json``) and renders its totals + 1X2 model
outputs and live scores24 (S24) odds using OraclePitch's card/table classes.
It performs no modeling, calibration, or edge calculations of its own; the
values shown are copied from the A-League-W payload.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any, Optional

from engine.v2.prediction_view import render_prediction_panel

DEFAULT_DASHBOARD = Path("aleague_w/docs/dashboard_data.json")


def load_dashboard(path: Optional[str | Path] = None) -> Optional[dict[str, Any]]:
    """Load the A-League-W dashboard payload, or None when not present yet."""
    target = Path(path) if path is not None else DEFAULT_DASHBOARD
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _pct(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.1f}%"
    except (TypeError, ValueError):
        return "—"


def _odds(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "—"


def _ev_pill(value: Any) -> str:
    if value is None:
        return "<span class='edge-flat'>—</span>"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "<span class='edge-flat'>—</span>"
    cls = "edge-pos" if number > 0 else ("edge-neg" if number < 0 else "edge-flat")
    return f"<span class='edge-pill {cls}'>{number:+.1f}%</span>"


def _line_sort_key(item: tuple[str, Any]) -> float:
    try:
        return float(item[0])
    except (TypeError, ValueError):
        return 1e9


def _render_1x2(item: dict[str, Any]) -> str:
    home = str(item.get("home_team") or "")
    away = str(item.get("away_team") or "")
    probs = item.get("p_1x2") or {}
    fair = item.get("fair_1x2") or {}
    live = item.get("live") or {}
    ml = live.get("moneyline") or {}
    odds = ml.get("odds") or {}
    ev = ml.get("ev") or {}
    rows = []
    for key, label in (("H", f"Home · {home}"), ("D", "Draw"), ("A", f"Away · {away}")):
        rows.append(
            "<tr>"
            f"<td>{escape(label)}</td>"
            f"<td class='num'>{_pct(probs.get(key))}</td>"
            f"<td class='num'>{_odds(fair.get(key))}</td>"
            f"<td class='num'>{_odds(odds.get(key))}</td>"
            f"<td class='num'>{_ev_pill(ev.get(key))}</td>"
            "</tr>"
        )
    return (
        "<div class='alw-panel'>"
        "<div class='alw-panel-title'>1X2 Moneyline</div>"
        "<div class='table-wrap'><table>"
        "<thead><tr><th>Outcome</th><th class='num'>Prob</th><th class='num'>Fair</th>"
        "<th class='num'>Live</th><th class='num'>EV</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div></div>"
    )


def _render_totals(item: dict[str, Any]) -> str:
    lines = item.get("lines") or {}
    rows = []
    for raw_line, row in sorted(lines.items(), key=_line_sort_key):
        if not isinstance(row, dict):
            continue
        # A whole-number line can push. Use the already-computed effective
        # percentages when present so the fair odds shown stay consistent.
        p_over = row.get("p_over_eff", row.get("p_over"))
        p_under = row.get("p_under_eff", row.get("p_under"))
        push = row.get("p_push")
        line_cell = escape(str(raw_line))
        if push is not None:
            line_cell += f"<span class='alw-push'>push {_pct(push)}</span>"
        rows.append(
            "<tr>"
            f"<td>{line_cell}</td>"
            f"<td class='num'>{_pct(p_over)}</td>"
            f"<td class='num'>{_odds(row.get('fair_over'))}</td>"
            f"<td class='num'>{_pct(p_under)}</td>"
            f"<td class='num'>{_odds(row.get('fair_under'))}</td>"
            "</tr>"
        )
    return (
        "<div class='alw-panel'>"
        "<div class='alw-panel-title'>Total Goals · O/U</div>"
        "<div class='table-wrap'><table>"
        "<thead><tr><th>Line</th><th class='num'>Over</th><th class='num'>Fair O</th>"
        "<th class='num'>Under</th><th class='num'>Fair U</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div></div>"
    )


def _render_live_total(item: dict[str, Any]) -> str:
    live = item.get("live") or {}
    main = live.get("main_total") or {}
    if not main:
        return ""
    bookmaker = str(live.get("bookmaker") or "live book")
    rows = (
        "<tr>"
        f"<td>{_odds(main.get('line'))}</td>"
        f"<td class='num'>{_odds(main.get('over'))}</td>"
        f"<td class='num'>{_odds(main.get('under'))}</td>"
        f"<td class='num'>{_pct(main.get('p_over'))}</td>"
        f"<td class='num'>{_pct(main.get('p_under'))}</td>"
        f"<td class='num'>{_odds(main.get('fair_over'))}</td>"
        f"<td class='num'>{_odds(main.get('fair_under'))}</td>"
        f"<td class='num'>{_ev_pill(main.get('ev_over'))}</td>"
        f"<td class='num'>{_ev_pill(main.get('ev_under'))}</td>"
        "</tr>"
    )
    return (
        "<div class='alw-panel alw-wide'>"
        f"<div class='alw-panel-title'>Live main total · {escape(bookmaker)}</div>"
        "<div class='table-wrap'><table>"
        "<thead><tr><th>Line</th><th class='num'>Over odds</th><th class='num'>Under odds</th>"
        "<th class='num'>Model O</th><th class='num'>Model U</th><th class='num'>Fair O</th>"
        "<th class='num'>Fair U</th><th class='num'>EV O</th><th class='num'>EV U</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div></div>"
    )


def _render_notes(item: dict[str, Any]) -> str:
    parts: list[str] = []
    lean = item.get("key_lean") or {}
    if lean:
        parts.append(
            "Model key lean: "
            f"{escape(str(lean.get('market') or ''))} — "
            f"{escape(str(lean.get('pick') or ''))} "
            f"({_pct(lean.get('prob'))}, fair {_odds(lean.get('fair'))})"
        )
    live = item.get("live") or {}
    best = live.get("best_bet") or {}
    if best:
        parts.append(
            "Live best EV: "
            f"{escape(str(best.get('pick') or ''))} @ {_odds(best.get('odds'))} "
            f"(fair {_odds(best.get('fair'))}, model {_pct(best.get('prob'))}, "
            f"EV {_ev_pill(best.get('ev'))})"
        )
    if not parts:
        return ""
    return "<div class='sub alw-note'>" + " &middot; ".join(parts) + "</div>"


def render_section(
    data: Optional[dict[str, Any]] = None,
    *,
    path: Optional[str | Path] = None,
    predictions: Optional[dict[str, Any]] = None,
) -> str:
    """Return the A-League Women section HTML (empty string before first run)."""
    if data is None:
        data = load_dashboard(path)
    if not data:
        return ""
    upcoming = data.get("upcoming") or []
    if not upcoming:
        return ""

    live_count = sum(1 for item in upcoming if item.get("live"))
    as_of = escape(str(data.get("as_of_date") or "—"))
    fetched = escape(str(data.get("live_fetched_utc") or "not fetched"))
    bookmaker = escape(str(data.get("live_bookmaker") or "—"))

    header = (
        "<div class='card alw-head' id='aleague-w'>"
        "<div>"
        "<h2>A-League Women</h2>"
        f"<div class='sub'>as of {as_of} &middot; odds {fetched} ({bookmaker})</div>"
        "</div>"
        "<div class='sum-right'>"
        f"<span class='edge-badge'>{len(upcoming)} fixtures &middot; {live_count} with live odds</span>"
        "<a class='alw-link' href='aleague-w/index.html'>Full A-League Women page</a>"
        "</div>"
        "</div>"
    )

    cards: list[str] = []
    pred_by_fixture: dict[str, Any] = {}
    if isinstance(predictions, dict):
        for key, pred in predictions.items():
            if isinstance(pred, dict):
                fixture_id = pred.get("fixture_id")
                if fixture_id is not None:
                    pred_by_fixture[str(fixture_id)] = pred
    for item in upcoming:
        if not isinstance(item, dict):
            continue
        home_raw = str(item.get("home_team") or "")
        away_raw = str(item.get("away_team") or "")
        home = escape(home_raw)
        away = escape(away_raw)
        date_txt = escape(str(item.get("date") or ""))
        time_txt = escape(str(item.get("time") or ""))
        round_txt = escape(str(item.get("round") or ""))
        lam = item.get("lam_proj")
        elo = item.get("elo_diff")
        meta = [f"A-League Women", date_txt, time_txt, round_txt]
        if lam is not None:
            try:
                meta.append(f"λ {float(lam):.2f}")
            except (TypeError, ValueError):
                pass
        if elo is not None:
            try:
                meta.append(f"Elo {float(elo):+.0f}")
            except (TypeError, ValueError):
                pass
        live_badge = (
            "<span class='alw-live'>LIVE ODDS</span>" if item.get("live") else ""
        )
        live = item.get("live") if isinstance(item.get("live"), dict) else {}
        fixture_id = live.get("fixture_id") if isinstance(live, dict) else None
        prediction_html = render_prediction_panel(
            pred_by_fixture.get(str(fixture_id)) if fixture_id is not None else None,
            home=home_raw,
            away=away_raw,
        )
        body = (
            "<div class='match-body'>"
            f"{prediction_html}"
            "<div class='alw-grid'>"
            f"{_render_1x2(item)}"
            f"{_render_totals(item)}"
            f"{_render_live_total(item)}"
            "</div>"
            f"{_render_notes(item)}"
            "</div>"
        )
        cards.append(
            "<details class='card match-card alw-match' "
            "data-match-league='aleague_w' "
            f"data-match-date='{escape(str(item.get('date') or ''))}' data-alw='1'>"
            "<summary>"
            f"<div class='sum-left'><h3>{home} vs {away}</h3>"
            f"<div class='sub'>{' &middot; '.join(meta)}</div></div>"
            f"<div class='sum-right'>{live_badge}"
            "<span class='chev' aria-hidden='true'>&#9662;</span></div>"
            "</summary>"
            f"{body}"
            "</details>"
        )

    return header + "".join(cards)
