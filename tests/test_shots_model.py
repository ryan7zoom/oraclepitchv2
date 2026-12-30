"""Unit tests for the dedicated Team Shots & SOT Over Negative Binomial model."""

import os
import sys
import unittest
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.data.model import Match
from engine.v2 import shots_model, shots_run


def _make_matches(n=40):
    ms = []
    d0 = date(2025, 1, 1)
    for i in range(n):
        d = d0 + timedelta(days=7 * i)
        ms.append(Match("epl", 2025, d, "Strong", "Weak", ft_h=2, ft_a=0,
                        sh_h=17, sh_a=8, sot_h=7, sot_a=2))
        ms.append(Match("epl", 2025, d + timedelta(days=1), "Weak", "Strong", ft_h=0, ft_a=2,
                        sh_h=9, sh_a=15, sot_h=3, sot_a=6))
    return ms


class TestShotsModel(unittest.TestCase):
    def test_nb_pmf_normalised(self):
        for alpha in (0.0, 0.02, 0.08, 0.20):
            p = shots_model.nb_pmf(12.5, alpha, 45)
            self.assertAlmostEqual(float(p.sum()), 1.0, places=5)
            self.assertTrue((p >= 0).all())

    def test_strong_team_higher_expected_shots_and_sot(self):
        ms = _make_matches()
        as_of = date(2026, 1, 1)
        for stat in ("shots", "sot"):
            fit = shots_model.fit(ms, "epl", stat, as_of)
            mu_s, mu_w = fit.expected("Strong", "Weak")
            self.assertGreater(mu_s, mu_w)
            self.assertGreaterEqual(fit.alpha, 0.0)
            self.assertLessEqual(fit.alpha, 0.35)

    def test_over_ladder_is_strictly_decreasing(self):
        ms = _make_matches()
        fit = shots_model.fit(ms, "epl", "shots", date(2026, 1, 1))
        mu_s, _ = fit.expected("Strong", "Weak")
        lad = fit.over_ladder(mu_s)
        probs = [r["prob"] for r in lad]
        self.assertEqual(probs, sorted(probs, reverse=True))
        for r in lad:
            self.assertGreaterEqual(r["prob"], 0.0)
            self.assertLessEqual(r["prob"], 1.0)
            self.assertGreater(r["fair"], 0.99)

    def test_render_html_contains_expected_sections(self):
        html = shots_run.render_html({"fixtures": []}, {"summary": {"shots": [], "sot": []}})
        self.assertIn("Shots &amp; SOT Over", html)
        self.assertIn("Walk-forward Backtest", html)

    def test_line_pickers_match_bookmaker_counts(self):
        self.assertEqual(shots_run._pick_shots_lines(14.0), (11.5, 12.5, 13.5, 14.5, 15.5))  # 12+..16+
        self.assertEqual(shots_run._pick_shots_lines(15.0), (12.5, 13.5, 14.5, 15.5, 16.5))  # 13+..17+
        self.assertEqual(shots_run._pick_shots_lines(16.0), (13.5, 14.5, 15.5, 16.5, 17.5))  # 14+..18+
        self.assertEqual(shots_run._pick_sot_lines(4.0), (1.5, 2.5, 3.5, 4.5, 5.5))          # 2+..6+
        self.assertEqual(shots_run._pick_sot_lines(5.0), (2.5, 3.5, 4.5, 5.5, 6.5))          # 3+..7+

    def test_shots_ledger_upsert_grade_and_roi(self):
        from datetime import datetime, timezone
        from engine.v2 import shots_ledger
        now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
        payload = {"fixtures": [{
            "league": "epl", "league_name": "Premier League",
            "date": "2026-12-30", "date_label": "Wed 30 Dec", "kickoff": "20:00",
            "home": "Coventry", "away": "Brentford",
            "last5": {
                "home": [{"date": "2026-12-27", "opp": "Chelsea", "shots": 11, "sot": 4}],
                "away": [{"date": "2026-12-26", "opp": "Ipswich", "shots": 13, "sot": 1}],
            },
            "markets": {
                "shots": {
                    "home": {"team": "Coventry", "expected": 13.8, "ladder": [
                        {"line": 11.5, "plus": "12+", "role": "alt", "prob": 0.70, "fair": 1.43,
                         "strong": True, "team_rec": {"hits": 7, "n": 10}, "opp_rec": {"hits": 7, "n": 10}},
                    ]},
                    "away": {"team": "Brentford", "expected": 15.9, "ladder": []},
                },
                "sot": {
                    "home": {"team": "Coventry", "expected": 4.0, "ladder": []},
                    "away": {"team": "Brentford", "expected": 5.0, "ladder": []},
                },
            },
        }]}
        html = shots_run.render_html(payload)
        self.assertIn("<details class='card match-card'", html)
        self.assertNotIn("Strong Over Candidates", html)
        self.assertIn("12+", html)
        self.assertIn("odds-in", html)
        self.assertIn("log-btn", html)
        self.assertIn("ghTokenIn", html)
        self.assertIn("loggedBetsBody", html)
        self.assertIn("Best 70%", html)
        self.assertIn("Last 1 Home", html)
        self.assertIn("Last 1 Away", html)
        self.assertIn("vs Chelsea", html)
        self.assertIn("vs Ipswich", html)
        rows = []
        self.assertEqual(shots_ledger.upsert_strong(rows, payload, now), 1)
        rows[0]["book_odds"] = "1.50"
        # Match date shifted -1 day to verify timezone-safe grading
        ms = {"epl": [Match("epl", 2026, date(2026, 12, 29), "Coventry", "Brentford",
                            ft_h=2, ft_a=1, sh_h=14, sh_a=12, sot_h=5, sot_a=4)]}
        self.assertEqual(shots_ledger.grade(rows, ms), 1)
        s = shots_ledger.summary(rows)
        self.assertEqual(s["n"], 1)
        self.assertAlmostEqual(s["hit_rate"], 1.0)
        self.assertAlmostEqual(s["roi"], 0.50, places=4)

    def test_log_bet_creates_and_updates_csv_row(self):
        import tempfile
        from engine.v2 import shots_ledger
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "shots_ledger.csv")
            shots_ledger.log_bet(
                p, match_date="2026-12-30", league="epl", home="Coventry", away="Brentford",
                side="home", stat="shots", line="11.5", book_odds="1.52",
                model_prob="0.70", fair_odds="1.43",
            )
            rows = shots_ledger.read(p)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["book_odds"], "1.52")
            shots_ledger.log_bet(
                p, match_date="2026-12-30", league="epl", home="Coventry", away="Brentford",
                side="home", stat="shots", line="11.5", book_odds="1.58",
            )
            rows2 = shots_ledger.read(p)
            self.assertEqual(len(rows2), 1)
            self.assertEqual(rows2[0]["book_odds"], "1.58")

    def test_saves_ou_ladder_and_render_order(self):
        self.assertEqual(shots_run._pick_saves_lines(3.0), (1.5, 2.5, 3.5))
        self.assertEqual(shots_run._pick_saves_lines(1.8), (0.5, 1.5, 2.5))
        lad = shots_model.saves_ou_ladder(3.0, (1.5, 2.5, 3.5))
        self.assertEqual(len(lad), 3)
        for row in lad:
            self.assertAlmostEqual(row["over_prob"] + row["under_prob"], 1.0, places=3)
            self.assertGreater(row["over_fair"], 1.0)
            self.assertGreater(row["under_fair"], 1.0)
        payload = {"fixtures": [{
            "league": "epl", "league_name": "Premier League",
            "date": "2026-12-30", "date_label": "Wed 30 Dec", "kickoff": "20:00",
            "home": "Coventry", "away": "Brentford",
            "last5": {"home": [], "away": []},
            "markets": {
                "saves": {
                    "home": {"team": "Coventry", "expected": 3.1, "ladder": [
                        {"line": 2.5, "role": "main", "over_prob": 0.56, "over_fair": 1.79,
                         "under_prob": 0.44, "under_fair": 2.27,
                         "rec": {"over_hits": 6, "under_hits": 4, "n": 10}},
                    ]},
                    "away": {"team": "Brentford", "expected": 2.8, "ladder": []},
                },
                "shots": {
                    "home": {"team": "Coventry", "expected": 13.8, "ladder": []},
                    "away": {"team": "Brentford", "expected": 15.9, "ladder": []},
                },
                "sot": {
                    "home": {"team": "Coventry", "expected": 4.0, "ladder": []},
                    "away": {"team": "Brentford", "expected": 5.0, "ladder": []},
                },
            },
        }]}
        html = shots_run.render_html(payload)
        i_sv_h = html.index("Coventry &middot; GK Saves")
        i_sv_a = html.index("Brentford &middot; GK Saves")
        i_sh_h = html.index("Coventry &middot; Shots")
        i_sh_a = html.index("Brentford &middot; Shots")
        i_sot_h = html.index("Coventry &middot; Shots on Target")
        i_sot_a = html.index("Brentford &middot; Shots on Target")
        self.assertLess(i_sv_h, i_sv_a)
        self.assertLess(i_sv_a, i_sh_h)
        self.assertLess(i_sh_h, i_sh_a)
        self.assertLess(i_sh_a, i_sot_h)
        self.assertLess(i_sot_h, i_sot_a)


if __name__ == "__main__":
    unittest.main()
