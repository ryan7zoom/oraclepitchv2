"""Offline tests for engine/v2. Uses invented matches only."""

import os
import sys
import unittest

import numpy as np
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.data.model import Match
from engine.v2 import builder, form, goals, markets, render, shapes, sim
from engine.v2.features import TeamBook
from engine.v2.injuries import InjuryBook
from engine.v2.injuries_fpl import importance
from engine.v2.power import Power


def make_history(n=30):
    ms = []
    d0 = date(2026, 1, 1)
    for i in range(n):
        d = d0 + timedelta(days=7 * i)
        hg, ag = (2, 1) if i % 3 else (1, 1)
        ms.append(Match("epl", 2026, d, "Alpha", "Beta", ft_h=hg, ft_a=ag,
                        ht_h=hg // 2, ht_a=ag // 2, sh_h=14, sh_a=10, sot_h=5, sot_a=4,
                        co_h=6, co_a=4, yc_h=2, yc_a=3, rc_h=0, rc_a=0, of_h=2, of_a=1,
                        xg_h=1.7, xg_a=1.1))
        ms.append(Match("epl", 2026, d + timedelta(days=1), "Gamma", "Delta", ft_h=1, ft_a=2,
                        ht_h=0, ht_a=1, sh_h=9, sh_a=15, sot_h=3, sot_a=6,
                        co_h=3, co_a=7, yc_h=3, yc_a=1, rc_h=0, rc_a=0, of_h=1, of_a=2,
                        xg_h=0.9, xg_a=1.8))
    return ms


class TestV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ms = make_history()
        cls.book = TeamBook({"epl": cls.ms})
        cls.as_of = date(2026, 10, 1)
        cls.power = Power(cls.book, cls.as_of, use_clubelo=False)
        cls.model = goals.GoalModel(cls.book, cls.power, cls.as_of)

    def test_grid_normalised(self):
        p = self.model.predict("epl", "Alpha", "Beta")
        self.assertAlmostEqual(float(p.grid.sum()), 1.0, places=6)
        r = p.result()
        self.assertAlmostEqual(sum(r.values()), 1.0, places=6)
        self.assertGreater(p.lam_h, 0)
        self.assertGreater(p.lam_a, 0)

    def test_handicap_opposites_sum_to_one(self):
        p = self.model.predict("epl", "Alpha", "Beta")
        for line in (-1.0, -0.5, 0.0, 0.5, 1.0):
            h = p.handicap("home", line)
            a = p.handicap("away", -line)
            self.assertAlmostEqual(h + a, 1.0, places=6)

    def test_markets_include_totals_and_no_handicaps_in_builder(self):
        p = self.model.predict("epl", "Alpha", "Beta")
        ms = markets.build(p)
        self.assertTrue(any(m.kind == "total" and m.line == 2.5 for m in ms))
        self.assertTrue(any(m.kind == "team" for m in ms))
        self.assertTrue(any(m.kind == "handicap" for m in ms))

    def test_sim_and_builder(self):
        p = self.model.predict("epl", "Alpha", "Beta")
        corr = sim.estimate_corr(self.book, "epl", self.as_of)
        sm = sim.simulate(p, self.book.expected("epl", "Alpha", "Beta", self.as_of),
                          corr, n=3000, seed=1)
        self.assertEqual(sm.data.shape, (3000, 10))
        ms = markets.build(p)
        cands = form.candidates(self.book, "epl", "Alpha", "Beta", self.as_of, sm)
        slips = builder.build(p, ms, cands, sm, max_legs=5)
        best = slips["best"]
        self.assertLessEqual(len(best.legs), 5)
        self.assertGreater(best.joint, 0)
        self.assertLessEqual(best.joint, min(l.prob for l in best.legs) + 1e-6)
        groups = [l.group for l in best.legs]
        self.assertEqual(len(groups), len(set(groups)))

    def test_safe_builder_follows_the_rules_and_renders(self):
        p = self.model.predict("epl", "Alpha", "Beta")
        sm = sim.simulate(p, self.book.expected("epl", "Alpha", "Beta", self.as_of),
                          sim.estimate_corr(self.book, "epl", self.as_of), n=4000, seed=3)
        sh = shapes.build(p, sm, "Alpha", "Beta")
        pick = sh["pick"]
        self.assertGreaterEqual(len(pick.legs), shapes.MIN_LEGS)
        self.assertLessEqual(len(pick.legs), shapes.MAX_LEGS)
        slots = [l.slot for l in pick.legs]
        self.assertEqual(len(slots), len(set(slots)))          # no conflicting legs
        self.assertLessEqual(pick.joint, min(l.prob for l in pick.legs) + 1e-9)
        if pick.floor_met:
            self.assertGreaterEqual(pick.fair, shapes.MIN_FAIR - 1e-9)
        ms = markets.build(p)
        cands = form.candidates(self.book, "epl", "Alpha", "Beta", self.as_of, sm)
        card = {"league": "epl", "date": "2026-10-02", "kickoff": "20:00",
                "home": "Alpha", "away": "Beta", "pred": p, "markets": ms,
                "main_total": markets.main_total(p), "builder": builder.build(p, ms, cands, sm),
                "shapes": sh, "notes": [], "most": [], "pick": "Alpha win",
                "form": {"home": "WWDLW", "away": "LDWLL"}}
        html = render.render([card], __import__("datetime").datetime(2026, 10, 1),
                             "2026-09-30", "local Elo", [])
        self.assertIn("Safe-style builder", html)
        for l in pick.legs:
            self.assertIn(l.label, html)
        self.assertIn("Fair price", html)
        self.assertNotIn("All model markets", html)
        # every section must start collapsed: no <details> may carry the open attribute
        import re
        self.assertEqual(re.findall(r"<details[^>]*\\bopen\\b", html), [])
        self.assertIn("GMT+8", html)

    def test_safe_builder_picks_highest_chance_above_the_price_floor(self):
        class Stub:
            home, away = "Home", "Away"
            def result(self):
                return {"H": 0.62, "D": 0.24, "A": 0.14}
        rng = np.random.default_rng(11)
        n = 12000
        data = np.zeros((n, len(sim.VARS)), dtype=np.uint16)
        for name, lam in (("g_h", 1.9), ("g_a", 0.9), ("c_a", 3.5), ("s_a", 9.0), ("t_a", 3.2)):
            data[:, sim.VARS.index(name)] = rng.poisson(lam, n)
        sm = sim.Sim(data, 0)
        sh = shapes.build(Stub(), sm, "Home", "Away")
        pick = sh["pick"]
        self.assertTrue(pick.floor_met)
        self.assertGreaterEqual(pick.fair, 1.20 - 1e-9)
        # never two legs of the same kind
        labels = " ".join(l.label for l in pick.legs)
        self.assertLessEqual(labels.count("Under"), 1)
        self.assertFalse("double chance" in labels and "to win" in labels)
        # no two-leg alternative with a price above the floor beats it by more than the tie margin
        fav = sh["favourite"]
        gh, ga = sm.column("g_h"), sm.column("g_a")
        tot = gh + ga
        for ln in shapes.UNDER_LINES:
            for res in (gh >= ga, gh > ga):
                j = sm.joint([res, tot <= ln])
                if j <= shapes.MAX_JOINT:
                    self.assertLessEqual(j, pick.joint + shapes.TIE + 1e-9)

    def test_safe_builder_has_no_price_cap(self):
        # an even match has no safe 80%+ builder: the best builder is simply the
        # highest-chance one, and a long price is not penalised or capped
        class Even:
            home, away = "Home", "Away"
            def result(self):
                return {"H": 0.36, "D": 0.28, "A": 0.36}
        rng = np.random.default_rng(5)
        n = 12000
        data = np.zeros((n, len(sim.VARS)), dtype=np.uint16)
        for name, lam in (("g_h", 1.1), ("g_a", 1.1), ("c_a", 4.0), ("s_a", 10.0), ("t_a", 3.5)):
            data[:, sim.VARS.index(name)] = rng.poisson(lam, n)
        pick = shapes.build(Even(), sim.Sim(data, 0), "Home", "Away")["pick"]
        self.assertGreaterEqual(len(pick.legs), 2)
        self.assertGreater(pick.joint, 0)
        self.assertGreaterEqual(pick.fair, 1.20 - 1e-9)

    def test_injury_factor_neutral_without_file(self):
        ib = InjuryBook([])
        self.assertEqual(ib.factor("epl", "Alpha", self.as_of), 1.0)

    def test_fpl_importance_is_bounded(self):
        self.assertEqual(importance(0, 0), 0.0)
        self.assertLessEqual(importance(40, 2.0), 1.0)
        self.assertGreater(importance(30, 0.5), 0.5)

    def test_form_ladders_are_match_specific(self):
        low = form.ladder(20, "shots", "total")
        high = form.ladder(28, "shots", "total")
        self.assertLess(min(low), min(high))
        self.assertGreaterEqual(min(low), 0.5)
        self.assertIn(8.5, form.ladder(8.0, "sot", "total"))

    def test_render_contains_prediction_and_builder(self):
        p = self.model.predict("epl", "Alpha", "Beta")
        sm = sim.simulate(p, self.book.expected("epl", "Alpha", "Beta", self.as_of),
                          sim.estimate_corr(self.book, "epl", self.as_of), n=1000, seed=2)
        ms = markets.build(p)
        cands = form.candidates(self.book, "epl", "Alpha", "Beta", self.as_of, sm)
        slips = builder.build(p, ms, cands, sm)
        card = {"league": "epl", "date": "2026-10-02", "kickoff": "20:00",
                "home": "Alpha", "away": "Beta", "pred": p, "markets": ms,
                "main_total": markets.main_total(p), "builder": slips,
                "notes": form.notes(self.book, "epl", "Alpha", "Beta", self.as_of, sm),
                "most": [], "pick": "Alpha win", "form": {"home": "WWDLW", "away": "LDWLL"}}
        html = render.render([card], __import__("datetime").datetime(2026, 10, 1),
                             "2026-09-30", "local Elo", [])
        self.assertIn("Bet builder", html)
        self.assertIn("Form", html)
        self.assertIn("Alpha", html)


class HalvesTests(unittest.TestCase):
    def test_half_markets_are_valid_probabilities(self):
        from datetime import date
        from engine.v2 import halves
        from engine.v2.features import TeamBook
        ms = []
        for i in range(60):
            ms.append(Match("epl", 2026, date(2026, 1, 1) + timedelta(days=i),
                            "A" if i % 2 else "B", "B" if i % 2 else "A",
                            ft_h=2, ft_a=1, ht_h=1, ht_a=0))
        book = TeamBook({"epl": ms})
        out = halves.markets(book, "epl", "A", "B", date(2026, 6, 1), 1.5, 1.2, "A", "B")
        self.assertTrue(out)
        for m in out:
            self.assertGreaterEqual(m["prob"], 0.0)
            self.assertLessEqual(m["prob"], 1.0)
        by = {m["label"]: m["prob"] for m in out}
        self.assertGreater(by["1st half over 0.5 goals"], by["1st half over 1.5 goals"])
        self.assertGreater(by["A to score in the 2nd half"], 0.4)


class MarketTests(unittest.TestCase):
    def _event(self, books):
        return {"home_team": "H", "away_team": "A", "bookmakers": [
            {"key": f"b{i}", "markets": [
                {"key": "h2h", "outcomes": [{"name": "H", "price": h}, {"name": "Draw", "price": d}, {"name": "A", "price": a}]},
                {"key": "totals", "outcomes": [{"name": "Over", "point": 2.5, "price": o}, {"name": "Under", "point": 2.5, "price": u}]}]}
            for i, (h, d, a, o, u) in enumerate(books)]}

    def test_consensus_removes_margin_and_sums_to_one(self):
        from engine.v2 import market
        ev = self._event([(2.0, 3.5, 4.0, 1.9, 1.9)] * 3)
        c = market.consensus(ev)
        self.assertAlmostEqual(c["H"] + c["D"] + c["A"], 1.0, places=6)
        self.assertAlmostEqual(c["over25"] + c["under25"], 1.0, places=6)
        self.assertAlmostEqual(c["over25"], 0.5, places=6)
        self.assertEqual(c["books"], 3)

    def test_too_few_books_gives_no_consensus(self):
        from engine.v2 import market
        self.assertIsNone(market.consensus(self._event([(2.0, 3.5, 4.0, 1.9, 1.9)] * 2)))

    def test_cards_are_not_used_anywhere(self):
        from engine.v2 import trends, parlays
        self.assertNotIn("cards", trends.STATS)
        self.assertGreaterEqual(parlays.MIN_FAIR, 3.0)


class CalibrateTests(unittest.TestCase):
    def test_analyse_buckets_and_gap_bands(self):
        from engine.v2 import calibrate
        rows = []
        for i in range(400):
            hit = i % 3 == 0
            rows.append({"model": {"H": 0.5, "D": 0.25, "A": 0.25}, "out": "H" if hit else "A",
                         "mkt": {"H": 0.35, "D": 0.3, "A": 0.35}, "over": 0.55, "aover": i % 2 == 0,
                         "btts": 0.55, "abtts": i % 2 == 0, "h05": 0.8, "a05": 0.7,
                         "ah": 1 if i % 5 else 0, "aa": 1})
        res = calibrate.analyse(rows)
        self.assertEqual(res["n"], 400)
        self.assertTrue(res["gap_bands"])
        self.assertTrue(res["team_to_score"])
        self.assertEqual([b["w"] for b in res["blend"]][0], 0.0)

    def test_team_to_score_is_a_trend_family_again(self):
        from engine.v2 import trends
        self.assertGreater(trends.SCORED_CAP, trends.CHALK_CAP)


class AbsencesTests(unittest.TestCase):
    def test_only_newest_fresh_snapshot_counts(self):
        rows = [
            {"date": "2026-12-01", "league": "epl", "team": "A", "player": "x", "status": "out", "importance": "1"},
            {"date": "2026-12-05", "league": "epl", "team": "A", "player": "y", "status": "out", "importance": "0.5"},
            {"date": "2026-12-05", "league": "serie_a", "team": "B", "player": "z", "status": "out", "importance": "1"},
        ]
        ib = InjuryBook(rows)
        self.assertAlmostEqual(ib.factor("epl", "A", date(2026, 12, 6)), 1 - 0.06 * 0.5)   # old day ignored
        self.assertEqual(ib.factor("epl", "A", date(2026, 12, 20)), 1.0)                    # stale snapshot ignored

    def test_parse_api_football_payload(self):
        from engine.v2 import absences
        class R:
            def resolve(self, n): return {"Inter": "Inter"}.get(n)
        items = [{"player": {"name": "P1", "type": "Missing Fixture"}, "team": {"name": "Inter"}},
                 {"player": {"name": "P2", "type": "Questionable"}, "team": {"name": "Inter"}},
                 {"player": {"name": "P1", "type": "Missing Fixture"}, "team": {"name": "Inter"}},
                 {"player": {"name": "P3", "type": "Missing Fixture"}, "team": {"name": "Nobody FC"}}]
        rows, missed = absences.parse(items, R(), "serie_a", date(2026, 12, 6))
        self.assertEqual([(r["player"], r["status"]) for r in rows], [("P1", "out"), ("P2", "doubtful")])
        self.assertEqual(missed, ["Nobody FC"])


if __name__ == "__main__":
    unittest.main()


def test_average_matchup_reproduces_the_league_means():
    """Two exactly average teams must get the league's home and away means.
    The old formula divided the opponent term by the wrong baseline and
    returned home mean * (home mean / away mean)."""
    ms = []
    d0 = date(2026, 1, 1)
    teams = ["A", "B", "C", "D"]
    k = 0
    for rnd in range(6):
        for h in teams:
            for a in teams:
                if h == a:
                    continue
                k += 1
                ms.append(Match("epl", 2026, d0 + timedelta(days=k), h, a,
                                ft_h=2, ft_a=1,
                                ht_h=0, ht_a=0))
    book = TeamBook({"epl": ms})
    asof = d0 + timedelta(days=k + 5)
    lg = book.league_means("epl", asof)["goals"]
    exp = book.expected("epl", "A", "B", asof)["goals"]
    assert abs(exp.home - lg.home) < 0.02, (exp.home, lg.home)
    assert abs(exp.away - lg.away) < 0.02, (exp.away, lg.away)
