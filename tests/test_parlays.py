import numpy as np

from engine.v2 import parlays, shapes
from engine.v2.shapes import Shape


class FakeSim:
    def probability(self, mask):
        return float(mask.mean())

    def joint(self, masks):
        return float(np.logical_and.reduce(masks).mean()) if masks else 1.0


def _game(seed, label):
    rng = np.random.default_rng(seed)
    n = 4000
    base = rng.random(n)

    def leg(name, slot, p, src="model"):
        mask = (base + rng.random(n) * 0.35) / 1.35 < p      # correlated legs
        return Shape(name, float(mask.mean()), "favourite", src, slot, mask)

    slots = [[leg("dc", "result", 0.85), leg("win", "result", 0.6)],
             [leg("score", "score", 0.88)],
             [leg("u4.5", "total", 0.84), leg("u5.5", "total", 0.92), leg("u6.5", "total", 0.97)],
             [leg("sot", "sot", 0.8, "form")]]
    return {"label": label, "league_name": "L", "kickoff": "20:00",
            "options": parlays.game_options(FakeSim(), slots)}


def _day(n=6):
    return [_game(i, f"G{i}") for i in range(n)]


def test_every_parlay_obeys_the_rules():
    out = parlays.build_day(_day())
    assert out
    for p in out:
        assert 2 <= len(p["games"]) <= 3
        assert p["fair"] >= 1.75 - 0.011
        for g in p["games"]:
            assert 2 <= len(g["legs"]) <= 5
        prod = np.prod([g["joint"] for g in p["games"]])
        assert abs(prod - p["joint"]) < 0.002          # games are independent: product


def test_no_conflicting_legs_inside_a_game():
    for p in parlays.build_day(_day()):
        for g in p["games"]:
            labels = [l["label"] for l in g["legs"]]
            assert len(set(labels)) == len(labels)
            totals = [x for x in labels if x.startswith("u")]
            assert len(totals) <= 1
            assert not ("dc" in labels and "win" in labels)


def test_best_chance_first_and_game_limit():
    out = parlays.build_day(_day(8))
    chances = [p["joint"] for p in out]
    assert chances[0] >= max(chances) - parlays.TIE - 1e-9
    use = {}
    for p in out:
        for g in p["games"]:
            use[g["label"]] = use.get(g["label"], 0) + 1
    assert max(use.values()) <= parlays.MAX_SHARED


def test_nothing_when_fewer_than_two_games():
    assert parlays.build_day(_day(1)) == []
