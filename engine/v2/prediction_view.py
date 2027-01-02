"""Render editorial prediction panels for OraclePitch match cards.

Input is the normalised snapshot produced by ``engine.v2.scores24_predictions``.
All text is escaped here, so the dashboard never receives source HTML directly.
The native ``<details>`` element provides the collapsed-by-default behaviour.
"""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from typing import Any, Mapping


def _clean_pick_label(label: str, home: str, away: str) -> str:
    text = (label or "").strip()
    for prefix in ("match result: ", "double chance: "):
        if text.lower().startswith(prefix):
            text = text[len(prefix):]
    if home:
        text = text.replace("Team 1", home)
    if away:
        text = text.replace("Team 2", away)
    return text[:1].upper() + text[1:] if text else ""


def _date_text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        return ""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return ""
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    parsed = parsed.astimezone(timezone.utc)
    return parsed.strftime("%d %b %Y, %H:%M UTC")


def _author_name(author: Mapping[str, Any]) -> str:
    name = str(author.get("name") or "").strip()
    if "scores24" in name.lower():
        return "Editorial team"
    return name


def _author_line(author: Mapping[str, Any]) -> str:
    name = _author_name(author)
    description = str(author.get("description") or "").strip()
    if name and description:
        return f"{name} · {description}"
    return name or description


def _record_line(author: Mapping[str, Any]) -> str:
    stats = author.get("statistic")
    if not isinstance(stats, dict):
        return ""
    try:
        wins = int(stats.get("wins") or 0)
        losses = int(stats.get("loses") or 0)
        refunds = int(stats.get("refunds") or 0)
        count = int(stats.get("prediction_count") or 0)
    except (TypeError, ValueError):
        return ""
    if count <= 0:
        return ""
    return f"Editor record: {wins}W · {losses}L · {refunds} refunds ({count} predictions)"


def _paragraphs(text: Any) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    parts = [part.strip() for part in text.split("\n\n") if part.strip()]
    if not parts:
        return ""
    return "".join(f"<p>{escape(part)}</p>" for part in parts)


def _render_section(section: Mapping[str, Any]) -> str:
    label = str(section.get("label") or "").strip()
    subheading = str(section.get("subheading") or "").strip()
    body_parts: list[str] = []
    if subheading:
        body_parts.append(f"<div class='pred-subheading'>{escape(subheading)}</div>")
    text_html = _paragraphs(section.get("text"))
    if text_html:
        body_parts.append(text_html)
    for item in section.get("items") or []:
        if not isinstance(item, dict):
            continue
        item_label = str(item.get("label") or "").strip()
        item_sub = str(item.get("subheading") or "").strip()
        item_text = _paragraphs(item.get("text"))
        if not (item_label or item_sub or item_text):
            continue
        item_parts = []
        if item_label:
            item_parts.append(f"<div class='pred-item-title'>{escape(item_label)}</div>")
        if item_sub:
            item_parts.append(f"<div class='pred-subheading'>{escape(item_sub)}</div>")
        if item_text:
            item_parts.append(item_text)
        body_parts.append(f"<div class='pred-item'>{''.join(item_parts)}</div>")
    if not body_parts:
        return ""
    title = f"<h4>{escape(label)}</h4>" if label else ""
    return f"<section class='pred-section'>{title}{''.join(body_parts)}</section>"


def render_prediction_panel(
    prediction: Mapping[str, Any] | None,
    *,
    home: str = "",
    away: str = "",
) -> str:
    """Return one collapsed prediction panel for a match card."""
    data = prediction if isinstance(prediction, Mapping) else {}
    sections = data.get("sections") if isinstance(data.get("sections"), list) else []
    pick = data.get("editor_pick") if isinstance(data.get("editor_pick"), dict) else {}
    pick_label = _clean_pick_label(str(pick.get("label") or ""), home, away)
    pick_odds = pick.get("odds")
    if pick_odds is not None:
        try:
            pick_odds_text = f"{float(pick_odds):.2f}"
        except (TypeError, ValueError):
            pick_odds_text = ""
    else:
        pick_odds_text = ""

    author = data.get("author") if isinstance(data.get("author"), dict) else {}
    updated = _date_text(data.get("modified_date") or data.get("created_date"))
    fetched = _date_text(data.get("fetched_at"))
    author_line = _author_line(author)
    record_line = _record_line(author)

    if pick_label and pick_odds_text:
        summary_pick = f"{pick_label} · {pick_odds_text}"
    elif pick_label:
        summary_pick = pick_label
    elif sections:
        summary_pick = "Editorial analysis"
    else:
        summary_pick = "Not published yet"

    summary = (
        "<summary>"
        "<span class='pred-summary'><span class='pred-summary-title'>Prediction</span>"
        f"<span class='pred-summary-pick'>{escape(summary_pick)}</span></span>"
        "<span class='pred-chev' aria-hidden='true'>&#9662;</span>"
        "</summary>"
    )

    if not data or (not sections and not pick_label):
        body = (
            "<div class='prediction-body'>"
            "<p class='pred-empty'>No editorial prediction is published for this match yet.</p>"
            "</div>"
        )
        return (
            "<details class='prediction-panel prediction-empty'>"
            f"{summary}{body}</details>"
        )

    meta_bits = [bit for bit in (author_line, updated, fetched and f"Fetched {fetched}") if bit]
    meta = (
        f"<div class='pred-meta'>{' &middot; '.join(escape(bit) for bit in meta_bits)}</div>"
        if meta_bits else ""
    )
    record = f"<div class='pred-record'>{escape(record_line)}</div>" if record_line else ""

    pick_bits: list[str] = []
    if pick_label:
        pick_bits.append(f"<div class='pred-pick-label'>{escape(pick_label)}</div>")
        if pick_odds_text:
            pick_bits.append(f"<div class='pred-pick-odds'>Editorial odds {escape(pick_odds_text)}</div>")
    pick_box = (
        "<div class='pred-pick'>"
        "<div class='pred-pick-kicker'>Editor's pick</div>"
        f"{''.join(pick_bits)}"
        "</div>"
    ) if pick_bits else ""

    rendered_sections = "".join(
        _render_section(section) for section in sections if isinstance(section, dict)
    )
    note = (
        "<div class='pred-note'>Odds shown in editorial picks are indicative and may differ "
        "from live prices. This is external editorial analysis, not an OraclePitch model "
        "probability or edge calculation.</div>"
    )
    body = (
        "<div class='prediction-body'>"
        f"{meta}{record}{pick_box}{rendered_sections}{note}"
        "</div>"
    )
    return f"<details class='prediction-panel'>{summary}{body}</details>"
