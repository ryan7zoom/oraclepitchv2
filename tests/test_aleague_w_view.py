"""Offline tests for the A-League Women dashboard section renderer."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.v2.aleague_w_view import load_dashboard, render_section  # noqa: E402

DASH = ROOT / "aleague_w" / "docs" / "dashboard_data.json"


class ALeagueWViewTests(unittest.TestCase):
    def test_committed_dashboard_loads_and_renders_every_fixture(self) -> None:
        data = load_dashboard(DASH)
        self.assertIsNotNone(data)
        upcoming = data.get("upcoming") or []
        self.assertGreaterEqual(len(upcoming), 3)
        before = copy.deepcopy(data)
        html = render_section(data)
        self.assertIn("id='aleague-w'", html)
        self.assertIn("A-League Women", html)
        self.assertIn("1X2 Moneyline", html)
        self.assertIn("Total Goals", html)
        self.assertEqual(html.count("details class='card match-card alw-match'"), len(upcoming))
        self.assertIn("data-match-league='aleague_w'", html)
        self.assertIn("data-alw='1'", html)
        self.assertIn("Newcastle Jets", html)
        self.assertIn("Canberra United", html)
        # Rendering is presentation-only and must not mutate the source payload.
        self.assertEqual(data, before)

    def test_missing_dashboard_is_handled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nope.json"
            self.assertIsNone(load_dashboard(missing))
            self.assertEqual(render_section(path=missing), "")

    def test_live_odds_and_ev_are_shown(self) -> None:
        data = load_dashboard(DASH)
        live_items = [u for u in data["upcoming"] if u.get("live")]
        self.assertTrue(live_items)
        html = render_section({"upcoming": live_items[:1]})
        self.assertIn("LIVE ODDS", html)
        self.assertIn("Live main total", html)
        self.assertIn("Live best EV", html)

    def test_live_odds_source_is_scores24(self) -> None:
        live = json.loads((ROOT / "aleague_w" / "data" / "live_odds.json").read_text(encoding="utf-8"))
        self.assertEqual(live.get("source"), "scores24")
        self.assertEqual(live.get("bookmaker"), "S24")
        self.assertGreaterEqual(len(live.get("matches", [])), 1)
        for match in live["matches"]:
            self.assertEqual(set(match["moneyline_1x2"]), {"H", "D", "A"})
            self.assertTrue({"line", "over", "under"} <= set(match["main_total"]))
            self.assertTrue(match.get("scores24_slug"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
