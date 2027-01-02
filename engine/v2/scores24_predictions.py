"""Fetch scores24 editorial prediction pages for OraclePitch fixtures.

The daily scores24 trends feed covers the six main leagues.  The same site
also publishes an editorial prediction page per match:

    GET https://scores24.live/rapi/localized/matches/soccer/{slug}/prediction
        ?lang=en&audience=en

This module snapshots that content for the fixtures already present in the
daily snapshot plus any A-League Women fixtures with live odds.  It is a
separate, non-blocking step so a prediction-page failure never stops the
dashboard or the existing trend/odds/edge pipeline.

The output is deliberately normalised to plain text sections plus a small
amount of metadata.  The source HTML is never passed through to the dashboard.

Usage:
    python -m engine.v2.scores24_predictions \
        --trends data/scores24/trends_latest.json \
        --a-league-odds aleague_w/data/live_odds.json \
        --out data/scores24/predictions_latest.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from engine.v2.scores24 import (
    DEFAULT_BASE_URL,
    Scores24Client,
    Scores24Error,
    describe_prediction,
    utc_now_iso,
)

DEFAULT_TRENDS = "data/scores24/trends_latest.json"
DEFAULT_ALEAGUE_ODDS = "aleague_w/data/live_odds.json"
DEFAULT_ALEAGUE_MEN = "data/scores24/aleague_men_latest.json"
DEFAULT_OUT = "data/scores24/predictions_latest.json"

A_LEAGUE_W_LEAGUE = "aleague_w"
A_LEAGUE_W_NAME = "A-League Women"

_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z0-9_]+)\}")
_HEADING_RE = re.compile(r"^\s*<h[1-6][^>]*>.*?</h[1-6]>\s*", re.I | re.S)
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")

_SKIP_TAGS = {"script", "style", "noscript", "iframe", "svg", "math", "template"}
_VOID_TAGS = {"br", "hr", "img", "input", "meta", "link", "area", "base", "col", "embed", "source", "track", "wbr"}
_BLOCK_TAGS = {
    "p", "div", "section", "article", "main", "aside", "header", "footer",
    "h1", "h2", "h3", "h4", "h5", "h6", "li", "ul", "ol", "blockquote",
    "table", "thead", "tbody", "tr", "td", "th", "br", "hr", "pre",
}

# (section key, label).  Source-provided headings override these where present.
_TEXT_SECTIONS: tuple[tuple[str, str], ...] = (
    ("intro", "Introduction"),
    ("h2h", "Head-to-head"),
    ("statsFirstTime", "Prediction for the 1st half"),
    ("trend_block_lineups", "Predicted lineups"),
    ("trend_block_outcome", "Match result prediction"),
    ("trend_block_total", "Total goals prediction"),
    ("trend_block_corners", "Corners prediction"),
    ("trend_block_cards", "Yellow cards prediction"),
    ("trend_block_btts", "Both teams to score prediction"),
    ("trend_block_player_stats", "Player prop bet"),
    ("trend_block_handicap", "Handicap prediction"),
    ("trend_block_form", "Form"),
    ("trend_block_risky", "High-risk bet"),
    ("trend_block_reliable", "Safer bet"),
    ("trend_block_off_scenario", "Main risk to the prediction"),
    ("trend_block_exact_score", "Correct score prediction"),
    ("trend_block_custom", "Additional prediction"),
    ("prediction", "Editorial Prediction"),
    ("summary", "Full analysis summary"),
)

_HANDLED_KEYS = {key for key, _ in _TEXT_SECTIONS} | {
    "intro_text", "teams", "news", "headings", "has_summary",
}


class _TextExtractor(HTMLParser):
    """Convert small article HTML fragments into readable plain text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")
        if tag == "li":
            self.parts.append("- ")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if self.skip_depth or tag in _SKIP_TAGS:
            return
        if tag in _BLOCK_TAGS or tag in _VOID_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            if self.skip_depth:
                self.skip_depth -= 1
            return
        if self.skip_depth:
            return
        if tag in _BLOCK_TAGS and tag not in _VOID_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self.parts.append(data)


def html_to_text(value: Any) -> str:
    """Extract safe plain text with paragraph breaks from article HTML."""
    if not isinstance(value, str) or not value.strip():
        return ""
    parser = _TextExtractor()
    parser.feed(value)
    parser.close()
    text = "".join(parser.parts).replace("\xa0", " ")
    paragraphs: list[str] = []
    current: list[str] = []
    for raw_line in text.splitlines():
        line = _WHITESPACE_RE.sub(" ", raw_line).strip()
        if line:
            current.append(line)
        elif current:
            paragraphs.append(" ".join(current))
            current = []
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs)


def _strip_leading_heading(value: str) -> str:
    return _HEADING_RE.sub("", value, count=1)


def _plain_text(value: Any) -> str:
    """Normalise a value that may already be plain text or HTML."""
    if isinstance(value, str):
        return html_to_text(value)
    return ""


def _humanise_key(key: str) -> str:
    return key.replace("_", " ").strip().capitalize()


def _heading(headings: Mapping[str, Any], key: str) -> str | None:
    value = headings.get(key)
    if isinstance(value, str) and value.strip():
        text = html_to_text(_strip_leading_heading(value))
        return text or None
    return None


def _format_variable(key: str, value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)) and "date" in key.lower():
        try:
            # scores24 stores these as Unix timestamps.  The site displays the
            # date only; UTC is the canonical match date and is stable in data.
            return datetime.fromtimestamp(float(value), timezone.utc).strftime("%d %b %Y")
        except (OverflowError, OSError, ValueError):
            pass
    return str(value)


def _substitute(value: Any, variables: Mapping[str, Any], unresolved: set[str]) -> Any:
    if isinstance(value, str):
        def replace(match: re.Match[str]) -> str:
            key = match.group(1)
            if key in variables:
                return _format_variable(key, variables[key])
            unresolved.add(key)
            return ""

        return _PLACEHOLDER_RE.sub(replace, value)
    if isinstance(value, list):
        return [_substitute(item, variables, unresolved) for item in value]
    if isinstance(value, dict):
        return {key: _substitute(item, variables, unresolved) for key, item in value.items()}
    return value


def _section_text(
    sections: list[dict[str, Any]],
    *,
    key: str,
    label: str,
    value: Any,
    variables: Mapping[str, Any],
    unresolved: set[str],
    subheading: str | None = None,
    strip_heading: bool = False,
) -> None:
    if not isinstance(value, str) or not value.strip():
        return
    raw = _substitute(value, variables, unresolved)
    if strip_heading:
        raw = _strip_leading_heading(raw)
    text = html_to_text(raw)
    if not text:
        return
    section: dict[str, Any] = {"key": key, "label": label, "text": text}
    if subheading:
        section["subheading"] = subheading
    sections.append(section)


def _team_items(
    values: Any,
    headings: Any,
    home: str,
    away: str,
    variables: Mapping[str, Any],
    unresolved: set[str],
) -> list[dict[str, Any]]:
    if not isinstance(values, list):
        return []
    names = [home, away]
    items: list[dict[str, Any]] = []
    for index, value in enumerate(values[:2]):
        if not isinstance(value, str) or not value.strip():
            continue
        raw = _substitute(value, variables, unresolved)
        text = html_to_text(raw)
        if not text:
            continue
        team = names[index] if index < len(names) and names[index] else ("Home" if index == 0 else "Away")
        item: dict[str, Any] = {
            "label": f"{'Home' if index == 0 else 'Away'} — {team}",
            "text": text,
        }
        if isinstance(headings, list) and index < len(headings) and isinstance(headings[index], str):
            title = html_to_text(_strip_leading_heading(headings[index]))
            if title:
                item["subheading"] = title
        items.append(item)
    return items


def normalize_prediction_page(
    data: Mapping[str, Any],
    *,
    home: str,
    away: str,
    page_url: str | None = None,
    source_url: str | None = None,
    fetched_at: str | None = None,
) -> dict[str, Any]:
    """Turn a scores24 prediction-page payload into render-ready data."""
    text = data.get("text") if isinstance(data.get("text"), dict) else {}
    headings = text.get("headings") if isinstance(text.get("headings"), dict) else {}
    variables: dict[str, Any] = {}
    for item in data.get("prediction_vars") or []:
        if isinstance(item, dict) and item.get("key"):
            variables[str(item["key"])] = item.get("value")
    unresolved: set[str] = set()
    sections: list[dict[str, Any]] = []

    # Introduction and sections that are stored as scalar HTML/text.
    intro_value = text.get("intro") or text.get("intro_text") or ""
    intro_label = "Introduction"
    _section_text(
        sections, key="intro", label=intro_label, value=intro_value,
        variables=variables, unresolved=unresolved,
    )

    _section_text(
        sections, key="h2h", label="Head-to-head",
        value=text.get("h2h"), variables=variables, unresolved=unresolved,
        subheading=_heading(headings, "h2h"),
    )

    team_form = _team_items(
        text.get("teams"), headings.get("teams"), home, away, variables, unresolved,
    )
    if team_form:
        sections.append({"key": "teams", "label": "Current form", "items": team_form})

    team_news = _team_items(
        text.get("news"), None, home, away, variables, unresolved,
    )
    if team_news:
        sections.append({
            "key": "news",
            "label": "Latest news: injuries, suspensions & availability",
            "items": team_news,
        })

    for key, label in _TEXT_SECTIONS[2:]:
        if key == "prediction":
            # The editorial block carries its own source heading; drop it so
            # the panel does not show the heading twice.
            _section_text(
                sections, key=key, label=label, value=text.get(key),
                variables=variables, unresolved=unresolved, strip_heading=True,
            )
        elif key in ("trend_block_reliable", "trend_block_off_scenario"):
            dynamic = _heading(headings, key)
            _section_text(
                sections, key=key, label=dynamic or label, value=text.get(key),
                variables=variables, unresolved=unresolved,
            )
        else:
            _section_text(
                sections, key=key, label=label, value=text.get(key),
                variables=variables, unresolved=unresolved,
            )

    # Preserve any new scalar text section scores24 may add in future.  Lists
    # of objects and site-only metadata are intentionally not guessed at.
    for key, value in text.items():
        if key in _HANDLED_KEYS or not isinstance(value, str) or not value.strip():
            continue
        _section_text(
            sections, key=key, label=_humanise_key(key), value=value,
            variables=variables, unresolved=unresolved,
        )

    types = list(data.get("prediction") or [])
    pick_label = describe_prediction(types) if types else ""
    try:
        pick_odds = float(data.get("prediction_value")) if data.get("prediction_value") is not None else None
    except (TypeError, ValueError):
        pick_odds = None

    author_raw = data.get("author") if isinstance(data.get("author"), dict) else {}
    author_stats = author_raw.get("statistic") if isinstance(author_raw.get("statistic"), dict) else {}

    created = data.get("created_date")
    modified = data.get("modifiedDate") or created
    fetched = fetched_at or utc_now_iso()
    return {
        "available": True,
        "home": home,
        "away": away,
        "page_url": page_url,
        "source_url": source_url,
        "fetched_at": fetched,
        "created_date": created,
        "modified_date": modified,
        "handwritten": data.get("handwritten"),
        "editor_pick": {
            "type": types,
            "label": pick_label,
            "odds": pick_odds,
        },
        "author": {
            "name": author_raw.get("name"),
            "description": author_raw.get("description"),
            "statistic": author_stats,
        },
        "sections": sections,
        "warnings": (
            [f"Unresolved prediction placeholder(s): {', '.join(sorted(unresolved))}"]
            if unresolved else []
        ),
    }


def _load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} is not a JSON object")
    return payload


def fixtures_from_trends(path: str | Path) -> list[dict[str, Any]]:
    """Descriptors for the six-league fixtures in the trends snapshot."""
    payload = _load_json(path)
    fixtures: list[dict[str, Any]] = []
    for fixture in payload.get("fixtures") or []:
        if not isinstance(fixture, dict):
            continue
        slug = fixture.get("scores24_slug")
        if not slug:
            continue
        fixtures.append({
            "league": fixture.get("league") or "",
            "league_name": fixture.get("league_name") or fixture.get("league") or "",
            "fixture_id": fixture.get("match_id"),
            "scores24_slug": str(slug),
            "home": str(fixture.get("home") or ""),
            "away": str(fixture.get("away") or ""),
            "kickoff_utc": fixture.get("kickoff_utc"),
            "has_prediction": fixture.get("has_prediction"),
        })
    return fixtures


def fixtures_from_a_league_odds(path: str | Path) -> list[dict[str, Any]]:
    """Descriptors for A-League Women fixtures with live scores24 odds."""
    payload = _load_json(path)
    fixtures: list[dict[str, Any]] = []
    for match in payload.get("matches") or []:
        if not isinstance(match, dict):
            continue
        slug = match.get("scores24_slug")
        if not slug:
            continue
        fixtures.append({
            "league": A_LEAGUE_W_LEAGUE,
            "league_name": A_LEAGUE_W_NAME,
            "fixture_id": match.get("fixture_id"),
            "scores24_slug": str(slug),
            "home": str(match.get("home_team") or ""),
            "away": str(match.get("away_team") or ""),
            "kickoff_utc": match.get("start_time_utc"),
            "has_prediction": True,
        })
    return fixtures


def _page_url(base_url: str, slug: str) -> str:
    return f"{base_url}/en/soccer/m-{slug}-prediction"


def fetch_predictions(
    fixtures: Iterable[Mapping[str, Any]],
    *,
    client: Scores24Client | None = None,
    base_url: str = DEFAULT_BASE_URL,
    fetched_at: str | None = None,
) -> dict[str, Any]:
    """Fetch and normalise prediction pages for fixture descriptors."""
    client = client or Scores24Client()
    base = base_url.rstrip("/")
    stamp = fetched_at or utc_now_iso()
    predictions: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    seen: set[str] = set()

    for fixture in fixtures:
        slug = fixture.get("scores24_slug")
        if not slug:
            continue
        slug = str(slug)
        if slug in seen:
            continue
        seen.add(slug)
        if fixture.get("has_prediction") is False:
            errors.append({
                "league": fixture.get("league"),
                "slug": slug,
                "stage": "prediction",
                "error": "fixture reports no prediction",
            })
            continue
        try:
            data, source_url = client.prediction_raw(slug)
        except (Scores24Error, OSError, ValueError) as exc:
            errors.append({
                "league": fixture.get("league"),
                "slug": slug,
                "stage": "prediction",
                "error": str(exc),
            })
            continue

        page = normalize_prediction_page(
            data,
            home=str(fixture.get("home") or ""),
            away=str(fixture.get("away") or ""),
            page_url=_page_url(base, slug),
            source_url=source_url,
            fetched_at=stamp,
        )
        page.update({
            "league": fixture.get("league"),
            "league_name": fixture.get("league_name"),
            "fixture_id": fixture.get("fixture_id"),
            "scores24_slug": slug,
            "kickoff_utc": fixture.get("kickoff_utc"),
        })
        predictions[slug] = page

    counts = {
        "fixtures_considered": len(seen),
        "with_prediction": len(predictions),
        "by_league": dict(Counter(
            str(item.get("league") or "") for item in predictions.values()
        )),
        "errors": len(errors),
    }
    return {
        "generated_at_utc": stamp,
        "source": "scores24_editorial_prediction",
        "counts": counts,
        "errors": errors,
        "predictions": predictions,
    }


def _write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch scores24 editorial prediction pages for current fixtures."
    )
    parser.add_argument("--trends", default=DEFAULT_TRENDS, help=f"trends snapshot (default {DEFAULT_TRENDS})")
    parser.add_argument(
        "--a-league-odds", default=DEFAULT_ALEAGUE_ODDS,
        help=f"A-League Women live-odds file (default {DEFAULT_ALEAGUE_ODDS})",
    )
    parser.add_argument(
        "--a-league-men", default=DEFAULT_ALEAGUE_MEN,
        help=f"A-League Men raw snapshot (default {DEFAULT_ALEAGUE_MEN})",
    )
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"output JSON (default {DEFAULT_OUT})")
    parser.add_argument("--min-interval", type=float, default=0.2, help="seconds between requests")
    parser.add_argument("--timeout", type=float, default=30.0, help="per-request timeout")
    args = parser.parse_args(argv)

    fixtures: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    if Path(args.trends).exists():
        try:
            fixtures.extend(fixtures_from_trends(args.trends))
        except Exception as exc:
            errors.append({"stage": "trends", "path": args.trends, "error": str(exc)})
    else:
        errors.append({"stage": "trends", "path": args.trends, "error": "file not found"})

    if Path(args.a_league_odds).exists():
        try:
            fixtures.extend(fixtures_from_a_league_odds(args.a_league_odds))
        except Exception as exc:
            errors.append({"stage": "a_league_odds", "path": args.a_league_odds, "error": str(exc)})
    else:
        errors.append({"stage": "a_league_odds", "path": args.a_league_odds, "error": "file not found"})

    if Path(args.a_league_men).exists():
        try:
            fixtures.extend(fixtures_from_trends(args.a_league_men))
        except Exception as exc:
            errors.append({"stage": "a_league_men", "path": args.a_league_men, "error": str(exc)})
    else:
        errors.append({"stage": "a_league_men", "path": args.a_league_men, "error": "file not found"})

    client = Scores24Client(min_interval=args.min_interval, timeout=args.timeout)
    snapshot = fetch_predictions(fixtures, client=client)
    snapshot["errors"] = errors + snapshot.get("errors", [])
    snapshot["counts"]["errors"] = len(snapshot["errors"])
    _write_json(args.out, snapshot)

    print(json.dumps({
        "out": args.out,
        "fixtures": snapshot["counts"]["fixtures_considered"],
        "with_prediction": snapshot["counts"]["with_prediction"],
        "by_league": snapshot["counts"]["by_league"],
        "errors": len(snapshot["errors"]),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
