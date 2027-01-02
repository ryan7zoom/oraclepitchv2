"""Raw scores24 selections + trends for the Australian Men's League.

This is deliberately a **raw-only** feed. It uses the same scores24 fixture and
trend endpoints as the six main leagues, but no probability model, fair odds,
edge, EV or value flag is computed for these fixtures.

It writes its own snapshot so the existing edge engine never sees these rows.
The dashboard renders them as ordinary match cards with the selection/trend
tables only.

Usage:
    python -m engine.v2.aleague_men --out data/scores24/aleague_men_latest.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from engine.v2.scores24 import fetch_snapshot

REPO_LEAGUE = "aleague_men"
LEAGUE_NAME = "A-League Men"
SOURCE_LEAGUE = "australia-a-league"
RAW_LEAGUES: tuple[dict[str, str], ...] = (
    {"slug": SOURCE_LEAGUE, "name": LEAGUE_NAME, "repo": REPO_LEAGUE},
)
DEFAULT_OUT = "data/scores24/aleague_men_latest.json"


def fetch_raw_snapshot(
    *,
    now: datetime | None = None,
    hours: float = 24.0,
    min_interval: float = 0.2,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Fetch A-League Men fixtures + raw trends, without any edge scoring."""
    snapshot = fetch_snapshot(
        now=now,
        hours=hours,
        min_interval=min_interval,
        timeout=timeout,
        leagues=RAW_LEAGUES,
    )
    snapshot["raw_only"] = True
    snapshot["raw_only_reason"] = (
        "Scraped selections and trends only; no OraclePitch model, fair odds, "
        "edge, EV or value calculation is applied."
    )
    return snapshot


def _write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch raw A-League Men selections + trends for the next 24h."
    )
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"output JSON (default {DEFAULT_OUT})")
    parser.add_argument("--hours", type=float, default=24.0, help="window length (default 24)")
    parser.add_argument("--now", default=None, help="override window start (ISO 8601)")
    parser.add_argument("--min-interval", type=float, default=0.2, help="seconds between requests")
    args = parser.parse_args(argv)

    now = datetime.fromisoformat(args.now) if args.now else None
    try:
        snapshot = fetch_raw_snapshot(
            now=now, hours=args.hours, min_interval=args.min_interval
        )
        _write_json(args.out, snapshot)
    except Exception as exc:  # keep the workflow alive; the error is printed
        print(f"A-League Men raw feed failed: {exc}")
        return 1

    counts = snapshot.get("counts") or {}
    print(
        json.dumps(
            {
                "out": args.out,
                "fixtures": counts.get("fixtures", 0),
                "trends_total": counts.get("trends_total", 0),
                "errors": len(snapshot.get("errors") or []),
                "raw_only": True,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
