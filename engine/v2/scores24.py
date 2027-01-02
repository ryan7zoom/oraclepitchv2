"""Scores24 trend + odds feed for OraclePitch.

Fetches every trend prediction scores24.live publishes for the fixtures of our
six target leagues (the top five European leagues plus the Saudi Pro League)
that kick off in the next 24 hours.  The window is a rolling ``[now, now + 24h]``
computed at run time; times are written in UTC and in UTC+8 (China).

Data path
---------
Fixture discovery:
    GET https://scores24.live/rapi/leagues/soccer/{league}/matches
        ?date_between[]=YYYY-MM-DD HH:MM:SS&date_between[]=YYYY-MM-DD HH:MM:SS
        &status=not_started

Trends per fixture:
    GET https://scores24.live/rapi/localized/matches/soccer/{slug}/trends
        ?lang=en&audience=en

Always use each node's ``match_date`` (UTC); the slug's date can differ from
the UTC kickoff (e.g. Serie A).

Usage:
    python -m engine.v2.scores24 --out data/scores24/trends_latest.json
    python -m engine.v2.scores24 --sot-only --out data/scores24/sot_latest.json
    python -m engine.v2.scores24 --now 2027-01-02T06:11:00+08:00 --out snapshot.json

The module is standard-library only and makes no writes except the requested
output file.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib import error, parse, request

DEFAULT_BASE_URL = "https://scores24.live"
DEFAULT_OUT = "data/scores24/trends_latest.json"
DEFAULT_TIMEOUT = 30.0
DEFAULT_RETRIES = 2
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
)
CHINA_TZ = timezone(timedelta(hours=8))

# Target leagues: the repo's six league keys mapped to scores24's slugs.
# Saudi is shown by scores24 as "Professional League"; its slug is
# saudi-arabia-saudi-prof-league.  /rapi/top-leagues does not list Bundesliga
# or Saudi, so the mapping is kept here, not derived from that endpoint.
TARGET_LEAGUES: tuple[dict[str, str], ...] = (
    {"slug": "england-premier-league", "name": "Premier League", "repo": "epl"},
    {"slug": "spain-laliga", "name": "La Liga", "repo": "la_liga"},
    {"slug": "germany-bundesliga", "name": "Bundesliga", "repo": "bundesliga"},
    {"slug": "italy-serie-a", "name": "Serie A", "repo": "serie_a"},
    {"slug": "france-ligue-1-", "name": "Ligue 1", "repo": "ligue_1"},
    {
        "slug": "saudi-arabia-saudi-prof-league",
        "name": "Saudi Pro League",
        "repo": "saudi",
    },
)

GROUP_LABELS: dict[str, str] = {
    "results": "Match Result predictions",
    "doublechance": "Double Chance predictions",
    "totals": "Over/Under predictions",
    "handicaps": "Handicap predictions",
    "corners": "Corners predictions",
    "cards": "Cards predictions",
    "shots": "Shots predictions",
    "offsides": "Offsides predictions",
    "fouls": "Fouls predictions",
    "btts": "Both Teams To Score predictions",
    "correctscore": "Correct Score predictions",
}

_OUTCOME_LABELS = {"w1": "Team 1 win (W1)", "w2": "Team 2 win (W2)", "x": "Draw (X)"}
_DOUBLE_CHANCE_LABELS = {
    "x1": "Team 1 or draw (X1)",
    "x2": "Team 2 or draw (X2)",
    "w12": "Team 1 or Team 2 (W12)",
}
_MARKET_LABELS = {
    "total": "total goals",
    "corners_total": "corners total",
    "yellow_cards_total": "yellow cards total",
    "shots_on_target_total": "shots on target total",
    "offsides_total": "offsides total",
    "fouls_total": "fouls total",
}

_MATCH_PATH_RE = re.compile(
    r"^/(?P<lang>[A-Za-z]{2}(?:-[A-Za-z]{2})?)/(?P<sport>[A-Za-z0-9-]+)"
    r"/m-(?P<slug>[A-Za-z0-9-]+?)(?:-prediction)?/?$"
)
_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]*$")
_SPORT_RE = re.compile(r"^[A-Za-z0-9-]+$")
_LANG_RE = re.compile(r"^[A-Za-z]{2}(?:-[A-Za-z]{2})?$")


class Scores24Error(RuntimeError):
    """A scores24 request failed or returned something unusable."""


class CloudflareBlockedError(Scores24Error):
    """Cloudflare returned a bot challenge instead of JSON."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    return utc_now().isoformat(timespec="seconds").replace("+00:00", "Z")


def _parse_match_slug(value: str, *, sport: str = "soccer", lang: str = "en") -> tuple[str, str, str]:
    """Accept a match URL/path/slug and return (sport, slug, lang)."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("match must be a non-empty URL, path, or slug")
    text = value.strip()
    url_lang = url_sport = None
    slug: str | None = None
    if "://" in text:
        parts = parse.urlsplit(text)
        host = (parts.hostname or "").lower()
        if host != "scores24.live" and not host.endswith(".scores24.live"):
            raise ValueError(f"not a scores24.live URL: {value!r}")
        m = _MATCH_PATH_RE.match(parts.path)
        if not m:
            raise ValueError(f"not a scores24 match URL: {value!r}")
        url_lang, url_sport, slug = m.group("lang"), m.group("sport"), m.group("slug")
    elif text.startswith("/"):
        m = _MATCH_PATH_RE.match(text.split("?", 1)[0].split("#", 1)[0])
        if not m:
            raise ValueError(f"not a scores24 match path: {value!r}")
        url_lang, url_sport, slug = m.group("lang"), m.group("sport"), m.group("slug")
    else:
        slug = text
        if slug.startswith("m-"):
            slug = slug[2:]
        if slug.endswith("-prediction"):
            slug = slug[: -len("-prediction")]

    assert slug is not None
    if ".." in slug or slug.startswith(".") or not _SLUG_RE.match(slug):
        raise ValueError(f"invalid match slug: {slug!r}")
    final_sport = (sport or url_sport or "soccer").strip().lower()
    final_lang = (lang or url_lang or "en").strip()
    if not _SPORT_RE.match(final_sport):
        raise ValueError(f"invalid sport: {final_sport!r}")
    if not _LANG_RE.match(final_lang):
        raise ValueError(f"invalid language code: {final_lang!r}")
    return final_sport, slug, final_lang


def _format_line(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{value:g}"
    text = str(value)
    if re.fullmatch(r"-?\d+_\d+", text):
        return text.replace("_", ".")
    return text


def describe_prediction(types: Sequence[Any]) -> str:
    """Readable label for a scores24 prediction.type array.

    Team 1 is the home team, Team 2 the away team.  This is a convenience
    label; the canonical value is the raw ``prediction_type`` array.
    """
    parts = [str(p) for p in types]
    if not parts:
        return ""
    base = parts[0]
    line = parts[1] if len(parts) > 1 else None
    half = ""
    if base.endswith("_half1"):
        half, base = "1st half", base[: -len("_half1")]
    elif base.endswith("_half2"):
        half, base = "2nd half", base[: -len("_half2")]
    team: int | None = None
    m = re.match(r"^(.*)_t([12])_(over|under)$", base)
    if m:
        base = f"{m.group(1)}_{m.group(3)}"
        team = int(m.group(2))
    direction = None
    if base.endswith("_over"):
        direction, base = "Over", base[: -len("_over")]
    elif base.endswith("_under"):
        direction, base = "Under", base[: -len("_under")]
    prefix = f"{half}, " if half else ""
    line_text = _format_line(line) if line is not None else ""
    if base == "one_x_two":
        return f"{prefix}match result: {_OUTCOME_LABELS.get(str(line), line_text)}"
    if base == "double_chance":
        return f"{prefix}double chance: {_DOUBLE_CHANCE_LABELS.get(str(line), line_text)}"
    hm = re.fullmatch(r"handicap([12])", base)
    if hm:
        signed = line_text if line_text[:1] in "+-" else f"+{line_text}"
        return f"{prefix}Team {hm.group(1)} handicap {signed}"
    if base == "both_to_score":
        return f"{prefix}both teams to score: {line_text}"
    if base == "correct_score":
        return f"{prefix}correct score {line_text}"
    if direction and base in _MARKET_LABELS:
        team_part = f"Team {team} " if team else ""
        text = f"{prefix}{team_part}{_MARKET_LABELS[base]} {direction} {line_text}"
        return text[:1].upper() + text[1:]
    return "/".join(parts)


def target_market(code: str) -> str:
    """Classify a prediction code into the current target families + other."""
    base = code.split("/", 1)[0]
    if "save" in base or "keeper" in base:
        return "goalkeeper_saves"
    if "shots_on_target" in base or base.startswith("sot_"):
        return "shots_on_target"
    if "shots" in base or base.startswith("shots_"):
        return "shots"
    return "other"


def flatten_trends(
    groups: Iterable[dict[str, Any]],
    *,
    match: str | None = None,
    sport: str | None = None,
    lang: str | None = None,
    fetched_at: str | None = None,
    source_url: str | None = None,
) -> list[dict[str, Any]]:
    """One flat row per trend prediction, with decimal odds and facts."""
    stamp = fetched_at or utc_now_iso()
    rows: list[dict[str, Any]] = []
    for group in groups:
        group_name = str(group.get("name", ""))
        group_label = GROUP_LABELS.get(group_name) or (
            group_name.replace("_", " ").title() + " predictions"
        )
        for trend in group.get("trends") or []:
            prediction = trend.get("prediction") or {}
            types = list(prediction.get("type") or [])
            odds = prediction.get("value")
            grouped = trend.get("grouped_facts") or []
            titles: list[str] = []
            facts: list[str] = []
            for item in grouped:
                title = item.get("title")
                if title:
                    titles.append(str(title))
                for fact in item.get("facts") or []:
                    text = fact.get("text") or fact.get("fact")
                    if text:
                        facts.append(str(text))
            implied = None
            try:
                if odds is not None and float(odds) > 0:
                    implied = round(1.0 / float(odds), 6)
            except (TypeError, ValueError):
                implied = None
            code = "/".join(str(p) for p in types)
            rows.append(
                {
                    "match": match,
                    "sport": sport,
                    "lang": lang,
                    "group": group_name,
                    "group_label": group_label,
                    "trend_id": trend.get("id"),
                    "trend_type": trend.get("trend_type"),
                    "conflict_group": trend.get("conflict_group"),
                    "prediction_type": types,
                    "prediction_code": code,
                    "prediction_label": describe_prediction(types),
                    "odds": odds,
                    "implied_probability": implied,
                    "bookmaker": prediction.get("bookmaker_slug"),
                    "fact_titles": titles,
                    "facts": facts,
                    "group_min_odds": group.get("min_odd"),
                    "group_max_odds": group.get("max_odd"),
                    "target_market": target_market(code),
                    "fetched_at": stamp,
                    "source_url": source_url,
                }
            )
    return rows


class Scores24Client:
    """JSON client for scores24.live match + league endpoints."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        retries: int = DEFAULT_RETRIES,
        min_interval: float = 0.0,
        user_agent: str = USER_AGENT,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = max(0, int(retries))
        self.min_interval = max(0.0, float(min_interval))
        self.user_agent = user_agent
        self._last_request = 0.0

    def _get_json(self, url: str, *, accept: str = "application/json") -> Any:
        headers = {
            "User-Agent": self.user_agent,
            "Accept": accept,
            "Accept-Language": "en",
        }
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()
            req = request.Request(url, headers=headers, method="GET")
            try:
                with request.urlopen(req, timeout=self.timeout) as response:
                    body = response.read()
                    content_type = response.headers.get("Content-Type", "")
                if "json" not in content_type.lower() and body.lstrip()[:1] != b"{":
                    raise CloudflareBlockedError(
                        f"non-JSON response from {url}; Cloudflare/bot wall? "
                        f"body starts {body[:120]!r}"
                    )
                return json.loads(body.decode("utf-8"))
            except error.HTTPError as exc:
                body = b""
                try:
                    body = exc.read()
                except Exception:
                    pass
                if exc.code == 403 and self._looks_like_challenge(body):
                    raise CloudflareBlockedError(
                        f"Cloudflare blocked {url}; use a US egress or a browser "
                        f"session. Body starts {body[:120]!r}"
                    ) from exc
                last_error = Scores24Error(
                    f"HTTP {exc.code} from {url}: {body[:200].decode('utf-8', 'replace')}"
                )
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    try:
                        delay = float(retry_after) if retry_after else 0.5 * (2**attempt)
                    except ValueError:
                        delay = 0.5 * (2**attempt)
                    time.sleep(min(delay, 10.0))
                    continue
                raise last_error from exc
            except error.URLError as exc:
                last_error = Scores24Error(f"network error for {url}: {exc.reason}")
                if attempt < self.retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise last_error from exc
            except json.JSONDecodeError as exc:
                raise Scores24Error(f"invalid JSON from {url}: {exc}") from exc
        raise last_error or Scores24Error(f"request failed: {url}")

    @staticmethod
    def _looks_like_challenge(body: bytes) -> bool:
        snippet = body[:4000].lower()
        return any(
            marker in snippet
            for marker in (b"just a moment", b"cf-mitigated", b"challenge-platform", b"captcha")
        )

    def league_matches(
        self,
        league_slug: str,
        start: datetime,
        end: datetime,
        *,
        status: str = "not_started",
    ) -> list[dict[str, Any]]:
        """All match nodes in one league between two instants."""
        params = [
            ("date_between[]", start.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")),
            ("date_between[]", end.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")),
            ("status", status),
        ]
        base = f"{self.base_url}/rapi/leagues/soccer/{league_slug}/matches?"
        payload = self._get_json(base + parse.urlencode(params))
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            raise Scores24Error(f"unexpected matches response: {payload!r}")
        nodes = [edge["node"] for edge in data.get("edges") or []]
        page_info = data.get("pageInfo") or {}
        while page_info.get("hasNextPage") and page_info.get("endCursor"):
            page_payload = self._get_json(
                base + parse.urlencode(params + [("after", page_info["endCursor"])])
            )
            page_data = page_payload.get("data") or {}
            nodes.extend(edge["node"] for edge in page_data.get("edges") or [])
            page_info = page_data.get("pageInfo") or {}
        return nodes

    def trends_raw(
        self,
        slug: str,
        *,
        sport: str = "soccer",
        lang: str = "en",
    ) -> list[dict[str, Any]]:
        url = (
            f"{self.base_url}/rapi/localized/matches/{sport}/{slug}/trends"
            f"?{parse.urlencode({'lang': lang, 'audience': lang})}"
        )
        payload = self._get_json(url)
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            raise Scores24Error(f"unexpected trends response from {url}: {payload!r}")
        return data

    def prediction_raw(
        self,
        slug: str,
        *,
        sport: str = "soccer",
        lang: str = "en",
    ) -> tuple[dict[str, Any], str]:
        """Return the editorial prediction-page payload and its source URL."""
        url = (
            f"{self.base_url}/rapi/localized/matches/{sport}/{slug}/prediction"
            f"?{parse.urlencode({'lang': lang, 'audience': lang})}"
        )
        payload = self._get_json(url)
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            raise Scores24Error(f"unexpected prediction response from {url}: {payload!r}")
        return data, url

    def trends(
        self,
        slug: str,
        *,
        sport: str = "soccer",
        lang: str = "en",
    ) -> list[dict[str, Any]]:
        url = (
            f"{self.base_url}/rapi/localized/matches/{sport}/{slug}/trends"
            f"?{parse.urlencode({'lang': lang, 'audience': lang})}"
        )
        groups = self.trends_raw(slug, sport=sport, lang=lang)
        return flatten_trends(
            groups,
            match=slug,
            sport=sport,
            lang=lang,
            source_url=url,
        )


def discover_fixtures(
    client: Scores24Client,
    *,
    now: datetime | None = None,
    hours: float = 24.0,
    leagues: Iterable[dict[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Upcoming selected-league fixtures in the rolling [now, now + hours] window."""
    selected_leagues = tuple(leagues) if leagues is not None else TARGET_LEAGUES
    if now is None:
        now = utc_now()
    elif now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    start = now.astimezone(timezone.utc)
    end = start + timedelta(hours=hours)
    fixtures: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    by_league: dict[str, int] = {}
    for league in selected_leagues:
        try:
            nodes = client.league_matches(
                league["slug"],
                start - timedelta(days=1),
                end + timedelta(days=1),
            )
        except (Scores24Error, error.URLError) as exc:
            errors.append({"league": league["repo"], "stage": "fixtures", "error": str(exc)})
            by_league[league["repo"]] = 0
            continue
        kept = 0
        for node in nodes:
            try:
                match_date = datetime.fromisoformat(
                    str(node["match_date"]).replace("Z", "+00:00")
                ).astimezone(timezone.utc)
            except (KeyError, ValueError):
                continue
            if not (start <= match_date <= end):
                continue
            teams = node.get("teams") or []
            china = match_date.astimezone(CHINA_TZ)
            fixtures.append(
                {
                    "league": league["repo"],
                    "league_name": league["name"],
                    "league_slug": league["slug"],
                    "match_id": node.get("id"),
                    "scores24_slug": node.get("slug"),
                    "kickoff_utc": match_date.isoformat(),
                    "kickoff_china": china.isoformat(),
                    "date_china": china.strftime("%Y-%m-%d"),
                    "kickoff_china_hhmm": china.strftime("%H:%M"),
                    "home": teams[0].get("name") if teams else None,
                    "away": teams[1].get("name") if len(teams) > 1 else None,
                    "home_slug": teams[0].get("slug") if teams else None,
                    "away_slug": teams[1].get("slug") if len(teams) > 1 else None,
                    "has_odds": node.get("has_odds"),
                    "has_prediction": node.get("has_prediction"),
                    "status": (node.get("status") or {}).get("name"),
                }
            )
            kept += 1
        by_league[league["repo"]] = kept

    fixtures.sort(key=lambda f: (f["kickoff_utc"], f["league"], f["home"] or ""))
    meta = {
        "generated_at_utc": utc_now_iso(),
        "window_start_utc": start.isoformat(),
        "window_end_utc": end.isoformat(),
        "window_start_china": start.astimezone(CHINA_TZ).isoformat(),
        "window_end_china": end.astimezone(CHINA_TZ).isoformat(),
        "window_hours": hours,
        "leagues": [dict(league) for league in selected_leagues],
        "fixture_counts_by_league": by_league,
    }
    return fixtures, meta, errors


def fetch_snapshot(
    *,
    now: datetime | None = None,
    hours: float = 24.0,
    min_interval: float = 0.2,
    timeout: float = DEFAULT_TIMEOUT,
    leagues: Iterable[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Fetch fixtures + all trends for the window and return the snapshot dict."""
    client = Scores24Client(min_interval=min_interval, timeout=timeout)
    fixtures, meta, errors = discover_fixtures(
        client, now=now, hours=hours, leagues=leagues
    )
    all_rows: list[dict[str, Any]] = []
    for fixture in fixtures:
        slug = fixture["scores24_slug"]
        try:
            rows = client.trends(str(slug))
        except Scores24Error as exc:
            fixture["error"] = str(exc)
            fixture["trend_count"] = 0
            fixture["trends"] = []
            errors.append({"league": fixture["league"], "slug": slug, "stage": "trends", "error": str(exc)})
            continue
        fixture["trends"] = rows
        fixture["trend_count"] = len(rows)
        fixture["trend_groups"] = sorted({row["group"] for row in rows})
        fixture["target_market_counts"] = dict(
            Counter(row["target_market"] for row in rows if row["target_market"] != "other")
        )
        all_rows.extend(rows)

    team_sot_over_codes = {
        "shots_on_target_total_t1_over",
        "shots_on_target_total_t2_over",
    }
    meta["counts"] = {
        "fixtures": len(fixtures),
        "by_league": meta.pop("fixture_counts_by_league", {}),
        "trends_total": len(all_rows),
        "fixtures_with_any_trends": sum(1 for f in fixtures if f.get("trend_count")),
        "trends_by_target_market": dict(Counter(row["target_market"] for row in all_rows)),
        "fixtures_with_sot_trends": sum(
            1
            for f in fixtures
            if any(row["target_market"] == "shots_on_target" for row in f.get("trends", []))
        ),
        "fixtures_with_team_sot_over": sum(
            1
            for f in fixtures
            if any(
                row["prediction_code"].split("/", 1)[0] in team_sot_over_codes
                for row in f.get("trends", [])
            )
        ),
        "team_sot_over_trends_total": sum(
            1
            for row in all_rows
            if row["prediction_code"].split("/", 1)[0] in team_sot_over_codes
        ),
        "base_codes": dict(
            sorted(
                Counter(
                    row["prediction_code"].split("/", 1)[0] for row in all_rows
                ).items()
            )
        ),
    }
    meta["errors"] = errors
    return {**meta, "fixtures": fixtures}


def _write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch every scores24 trend + decimal odd for the six target leagues "
            "in the next 24 hours (rolling window, UTC+8 display)."
        )
    )
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"output JSON (default {DEFAULT_OUT})")
    parser.add_argument("--hours", type=float, default=24.0, help="window length (default 24)")
    parser.add_argument("--now", default=None, help="override window start (ISO 8601)")
    parser.add_argument("--min-interval", type=float, default=0.2, help="seconds between requests")
    parser.add_argument(
        "--sot-only",
        action="store_true",
        help="keep only shots-on-target rows in the output (counts still cover everything)",
    )
    args = parser.parse_args(argv)
    now = datetime.fromisoformat(args.now) if args.now else None
    try:
        snapshot = fetch_snapshot(now=now, hours=args.hours, min_interval=args.min_interval)
        if args.sot_only:
            for fixture in snapshot["fixtures"]:
                fixture["trends"] = [
                    row for row in fixture.get("trends", [])
                    if row["target_market"] == "shots_on_target"
                ]
            snapshot["sot_only"] = True
        else:
            snapshot["sot_only"] = False
        _write_json(args.out, snapshot)
    except Exception as exc:  # keep the workflow alive; the error is printed
        print(f"scores24 feed failed: {exc}", file=sys.stderr)
        return 1

    counts = snapshot["counts"]
    print(
        json.dumps(
            {
                "out": args.out,
                "fixtures": counts["fixtures"],
                "by_league": counts["by_league"],
                "trends_total": counts["trends_total"],
                "trends_by_target_market": counts["trends_by_target_market"],
                "errors": snapshot.get("errors", []),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
