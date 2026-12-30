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


if __name__ == "__main__":
    unittest.main()
