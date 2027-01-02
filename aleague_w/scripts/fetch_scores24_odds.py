"""Fetch A-League Women 1X2 + main-total odds from scores24.live.

This replaces the old OddsPapi fetch as the source of ``data/live_odds.json``.
It deliberately writes the *same schema* that A-League-W's unchanged
``scripts/build_dashboard.py`` already consumes, so the calibrated edge math
does not change; only the odds source does.

Data comes from scores24's public JSON endpoints (Python stdlib only, no API
key):

  GET /rapi/leagues/soccer/australia-w-league/matches?date_between[]=...&status=not_started
  GET /rapi/localized/matches/soccer/{slug}/lines?lang=en&audience=en

The ``one_x_two`` market supplies H/D/A and the ``total`` market supplies the
main Over/Under line.  Odds are decimal and labelled ``S24`` (the bookmaker tag
scores24 itself attaches to its prices).
"""

from __future__ import annotations

import json
import re
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

LEAGUE_SLUG = "australia-w-league"
BASE = "https://scores24.live"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
)
OUT_PATH = Path("data/live_odds.json")


def _get_json(url: str, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": UA,
            "Accept": "application/json",
            "Accept-Language": "en",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        body = response.read()
    if body.lstrip()[:1] != b"{":
        raise ValueError(f"non-JSON response from {url}: {body[:120]!r}")
    return json.loads(body.decode("utf-8"))


def _canonical_team(name: str) -> str:
    """Map scores24's names onto A-League-W's existing fixture names."""
    text = re.sub(r"\s*\(W\)\s*$", "", str(name or "")).strip()
    aliases = {
        "Sydney": "Sydney FC",
        "Sydney FC": "Sydney FC",
        "Melbourne City FC": "Melbourne City",
    }
    return aliases.get(text, text)


def _line_from_value(value) -> float:
    text = str(value).replace("_", ".")
    return float(text)


def _fetch_lines(slug: str) -> dict:
    url = (
        f"{BASE}/rapi/localized/matches/soccer/{slug}/lines"
        f"?{urllib.parse.urlencode({'lang': 'en', 'audience': 'en'})}"
    )
    payload = _get_json(url)
    data = payload.get("data") or {}
    markets = (data.get("lines") or {}).get("edges") or []
    moneyline: dict[str, float] = {}
    total: dict | None = None
    updated_at: str | None = None

    for edge in markets:
        node = edge.get("node") or {}
        market = node.get("market")
        rates = node.get("topRates") or []
        if market == "one_x_two" and rates:
            values = rates[0].get("values") or []
            mapping = {"w1": "H", "x": "D", "w2": "A"}
            for value in values:
                key = mapping.get(value.get("outcome"))
                price = value.get("value")
                if key and price is not None:
                    moneyline[key] = round(float(price), 3)
                    updated_at = updated_at or value.get("updated")
        elif market == "total" and rates and total is None:
            # Prefer the book's best/main total rate if several are listed.
            rate = next((r for r in rates if r.get("best")), rates[0])
            values = rate.get("values") or []
            over = under = None
            line = None
            for value in values:
                outcome = value.get("outcome")
                price = value.get("value")
                if outcome == "total_over":
                    over = round(float(price), 3) if price is not None else None
                    if value.get("outcome_value") is not None:
                        line = _line_from_value(value.get("outcome_value"))
                elif outcome == "total_under":
                    under = round(float(price), 3) if price is not None else None
                    if line is None and value.get("outcome_value") is not None:
                        line = _line_from_value(value.get("outcome_value"))
                updated_at = updated_at or value.get("updated")
            if line is None and rate.get("rate_slug"):
                match = re.search(r"(\d+(?:[_.]\d+)?)$", str(rate["rate_slug"]))
                if match:
                    line = _line_from_value(match.group(1))
            if line is not None and over is not None and under is not None:
                total = {
                    "line": line,
                    "over": over,
                    "under": under,
                    "is_main_flag": bool(rate.get("best", True)),
                }

    return {"moneyline_1x2": moneyline, "main_total": total, "updated_at": updated_at}


def main() -> None:
    now = datetime.now(timezone.utc)
    # Only fixtures near kickoff carry odds on scores24 today.  Seven days
    # matches the horizon of A-League-W's upcoming fixture list and keeps the
    # number of requests small.
    start = (now - timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
    end = (now + timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")
    qs = urllib.parse.urlencode(
        {
            "date_between[]": [start, end],
            "status": "not_started",
        },
        doseq=True,
    )
    try:
        payload = _get_json(f"{BASE}/rapi/leagues/soccer/{LEAGUE_SLUG}/matches?{qs}")
        nodes = [
            edge["node"]
            for edge in ((payload.get("data") or {}).get("edges") or [])
        ]
        matches = []
        api_calls = 1
        for node in nodes:
            if node.get("has_odds") is False:
                continue
            slug = node.get("slug")
            if not slug:
                continue
            teams = node.get("teams") or []
            if len(teams) < 2:
                continue
            try:
                markets = _fetch_lines(str(slug))
                api_calls += 1
            except Exception as exc:  # keep the other fixtures on a single failure
                print(f"warning: scores24 lines failed for {slug}: {exc}", file=sys.stderr)
                continue
            ml = markets["moneyline_1x2"]
            total = markets["main_total"]
            if not all(k in ml for k in ("H", "D", "A")) or not total:
                continue
            start_utc = str(node.get("match_date") or "")
            matches.append(
                {
                    "fixture_id": node.get("id"),
                    "scores24_slug": str(slug),
                    "start_time_utc": start_utc,
                    "date": start_utc[:10],
                    "home_team": _canonical_team(teams[0].get("name")),
                    "away_team": _canonical_team(teams[1].get("name")),
                    "bookmaker": "S24",
                    "moneyline_1x2": {k: ml[k] for k in ("H", "D", "A")},
                    "main_total": total,
                    "updated_at": markets.get("updated_at") or now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )
        if not matches:
            print(
                "Warning: scores24 returned no A-League Women odds; keeping existing "
                f"{OUT_PATH} if present.",
                file=sys.stderr,
            )
            return
        out = {
            "source": "scores24",
            "league_slug": LEAGUE_SLUG,
            "bookmaker": "S24",
            "fetched_utc": now.strftime("%Y-%m-%d %H:%M UTC"),
            "api_calls_used": api_calls,
            "matches": matches,
        }
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(
            f"Fetched {len(matches)} A-League Women fixtures with 1X2 + main O/U "
            f"from scores24 (S24). Wrote {OUT_PATH}"
        )
    except Exception as exc:
        print(
            f"Warning: scores24 odds fetch failed ({exc}). Keeping existing "
            f"{OUT_PATH} if present.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
