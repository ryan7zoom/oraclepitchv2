"""Unit tests for engine.v2.count_model and engine.v2.scores24_edge."""

from __future__ import annotations

import json
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.data.model import Match
from engine.v2 import count_model, scores24_edge, shots_run


def _synthetic_matches(n: int = 80):
    base = date(2026, 1, 1)
    teams = ["Alpha", "Beta", "Gamma", "Delta"]
    out = []
    for k in range(n):
        h = teams[k % len(teams)]
        a = teams[(k + 1 + (k // len(teams))) % len(teams)]
        if h == a:
            a = teams[(k + 2) % len(teams)]
        out.append(
            Match(
                league="epl",
                season=2025,
                date=base + timedelta(days=k * 3),
                home=h,
                away=a,
                ft_h=(k % 3) + 1,
                ft_a=k % 2,
                ht_h=1 if k % 2 == 0 else 0,
                ht_a=0,
                sh_h=14 + (k % 5),
                sh_a=10 + (k % 4),
                sot_h=5 + (k % 3),
                sot_a=3 + (k % 3),
                co_h=5 + (k % 4),
                co_a=4 - (k % 2),
                yc_h=1 + (k % 3),
                yc_a=1 + (k % 3),
                rc_h=0,
                rc_a=0,
                of_h=2 + (k % 2),
                of_a=1 + (k % 2),
            )
        )
    return out


class NormalizeTests(unittest.TestCase):
    def test_parses_all_50_snapshot_codes(self):
        snap_path = ROOT / "data" / "scores24" / "trends_latest.json"
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        seen = set()
        for fx in snap["fixtures"]:
            for t in fx["trends"]:
                seen.add(t["prediction_code"].split("/", 1)[0])
                norm = scores24_edge.normalize_prediction(t["prediction_type"])
                self.assertNotEqual(
                    norm["market_family"],
                    "other",
                    f"Unexpected 'other' for {t['prediction_type']}",
                )
                self.assertNotEqual(
                    norm["selection_type"],
                    "unknown",
                    f"Unexpected 'unknown' for {t['prediction_type']}",
                )
        self.assertGreaterEqual(len(seen), 40)

    def test_parse_line(self):
        self.assertEqual(scores24_edge.parse_line("2_5"), 2.5)
        self.assertEqual(scores24_edge.parse_line("-1_5"), -1.5)
        self.assertEqual(scores24_edge.parse_line(0.5), 0.5)
        self.assertEqual(scores24_edge.parse_line(2), 2.0)
        self.assertIsNone(scores24_edge.parse_line("w1"))

    def test_parse_correct_score(self):
        self.assertEqual(scores24_edge.parse_correct_score("1:1"), (1, 1))
        self.assertEqual(scores24_edge.parse_correct_score("2-0"), (2, 0))
        self.assertIsNone(scores24_edge.parse_correct_score("bad"))


class CountModelTests(unittest.TestCase):
    def test_fit_and_probabilities(self):
        ms = _synthetic_matches(80)
        cf = count_model.fit(ms, "epl", "corners", date(2026, 12, 1))
        self.assertGreater(cf.n_matches, 50)
        mh, ma = cf.expected("Alpha", "Beta")
        self.assertGreater(mh, 0.0)
        self.assertGreater(ma, 0.0)
        p_o = cf.p_over(mh, 4.5)
        p_u = cf.p_under(mh, 4.5)
        self.assertAlmostEqual(p_o + p_u, 1.0, places=6)
        p_tot_o = cf.p_over(mh + ma, 9.5, total=True)
        p_tot_u = cf.p_under(mh + ma, 9.5, total=True)
        self.assertAlmostEqual(p_tot_o + p_tot_u, 1.0, places=6)

    def test_filters_zero_filled_missing_box_scores(self):
        ms = _synthetic_matches(40)
        # Add 10 corrupted 0/0 corner rows (like missing ESPN Saudi box scores)
        for k in range(10):
            ms.append(
                Match(
                    league="saudi",
                    season=2025,
                    date=date(2026, 5, 1) + timedelta(days=k),
                    home="Alpha",
                    away="Beta",
                    ft_h=2,
                    ft_a=1,
                    co_h=0,
                    co_a=0,
                )
            )
        cf = count_model.fit(ms, "saudi", "corners", date(2026, 12, 1))
        self.assertEqual(cf.n_matches, 40)


class SnapshotEdgeTests(unittest.TestCase):
    def test_committed_snapshot_resolves_all_teams_and_handles_fouls_honestly(self):
        snap_path = ROOT / "data" / "scores24" / "trends_latest.json"
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        res = scores24_edge.evaluate_snapshot(snap, data_dir=str(ROOT / "data" / "matches"))
        c = res["counts"]
        self.assertGreater(c["fixtures"], 0)
        self.assertGreater(c["trends_total"], 0)
        self.assertEqual(c["fixtures"], len(snap["fixtures"]))
        self.assertEqual(c["trends_total"], sum(len(f.get("trends", [])) for f in snap["fixtures"]))
        self.assertEqual(c["unresolved_teams"], 0)
        self.assertEqual(c["priced"] + c["no_odds"] + c["unmodeled"], c["trends_total"])
        self.assertEqual(res["odds_provenance"], "scores24_json_s24_decimal")

        fouls_rows = [r for r in res["rows"] if r["market_family"] == "fouls"]
        self.assertGreater(len(fouls_rows), 0)
        for r in fouls_rows:
            self.assertEqual(r["status"], "unmodeled")
            self.assertEqual(r["unmodeled_reason"], "no_historical_data")
            self.assertIsNone(r["model_prob"])
            self.assertIsNone(r["edge"])
            self.assertFalse(r["edge_qualified"])

        no_odds_rows = [r for r in res["rows"] if r["status"] == "no_odds"]
        self.assertEqual(len(no_odds_rows), c["no_odds"])
        for r in no_odds_rows:
            self.assertIsNone(r["odds"])
            self.assertFalse(r["edge_qualified"])

        for p in res["qualified_picks"]:
            self.assertEqual(p["status"], "priced")
            self.assertGreaterEqual(p["edge"], 0.03)
            self.assertGreaterEqual(p["ev"], 0.05)
            self.assertNotEqual(p["trend_type"], "conflict")
            self.assertIsNotNone(p["min_book_odds"])
            self.assertGreater(p["min_book_odds"], p["fair_odds"])

    def test_render_html_with_and_without_s24_edge(self):
        payload = {"generated_at": "2027-01-01T00:00:00Z", "fixtures": []}
        html_without = shots_run.render_html(payload)
        self.assertIn("No upcoming matches loaded.", html_without)
        self.assertNotIn("scores24", html_without.lower())
        edge_path = ROOT / "data" / "scores24" / "edge_latest.json"
        s24_edge = json.loads(edge_path.read_text(encoding="utf-8"))
        html_with = shots_run.render_html(payload, s24_edge=s24_edge)
        # scores24 edge rows must not be branded as scores24 in the main
        # OraclePitch section. The separate A-League Women section (added
        # later) legitimately labels its own odds source as S24.
        main_part = html_with.split("id='aleague-w'", 1)[0]
        self.assertNotIn("scores24", main_part.lower())
        self.assertNotIn("s24", main_part.lower())
        self.assertIn("id='aleague-w'", html_with)
        self.assertNotIn("GitHub Sync", html_with)
        self.assertNotIn("My Logged Bets", html_with)
        self.assertIn("<th>Trend</th>", html_with)
        self.assertIn("Odds</th>", html_with)
        self.assertIn("Fair</th>", html_with)
        self.assertIn("Signal</th>", html_with)
        self.assertIn("Value only", html_with)
        self.assertIn("VALUE", html_with)
        self.assertIn("trend-facts", html_with)
        self.assertIn("edgeOnlyBtn", html_with)
        self.assertIn("data-league='aleague_w'>A-League Women", html_with)

    def test_integer_line_push_probs(self):
        # Synthetic 3x3 score grid: P(0-0)=0.3, P(1-1)=0.4, P(2-0)=0.3
        import numpy as np
        grid = np.zeros((3, 3))
        grid[0, 0] = 0.30
        grid[1, 1] = 0.40
        grid[2, 0] = 0.30
        norm = scores24_edge.normalize_prediction(["total_over", "2"])
        p_w, p_p, p_l, reason = scores24_edge._grid_probs_wpl(grid, norm)
        self.assertIsNone(reason)
        self.assertAlmostEqual(p_w, 0.0, places=6)
        self.assertAlmostEqual(p_p, 0.70, places=6)
        self.assertAlmostEqual(p_l, 0.30, places=6)
        norm_ah = scores24_edge.normalize_prediction(["handicap1", "-1"])
        pw2, pp2, pl2, r2 = scores24_edge._grid_probs_wpl(grid, norm_ah)
        self.assertIsNone(r2)
        self.assertAlmostEqual(pw2, 0.30, places=6)
        self.assertAlmostEqual(pp2, 0.0, places=6)
        self.assertAlmostEqual(pl2, 0.70, places=6)


if __name__ == "__main__":
    unittest.main()
