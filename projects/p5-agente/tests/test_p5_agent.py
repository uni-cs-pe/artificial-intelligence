"""Pruebas públicas de P5. `respond` usa lo que escribieron en P1 y P2; las demás funciones de este archivo
se prueban con respuestas dadas."""

import os

import numpy as np
import pytest

from evaluation import Stop, baseline, evaluate, people_share
from mundo import Brigade, City, Incident, Scenario, generate_city, generate_scenario, load_pisco, shake
from yanapay.agent import mean_interval, respond, share_by_group, why_not

SEED = int(os.environ.get("YANAPAY_SEED", "0"))


def day(seed):
    return generate_scenario(generate_city(seed, 8, 8, damage=0.25, block=500.0), seed, incidents=12, brigades=3)


def test_respond_is_always_possible_and_reproducible():
    for seed in range(SEED * 100, SEED * 100 + 4):
        s = day(seed)
        response = respond(s, seed)
        evaluate(s, response)
        assert response == respond(s, seed)


def test_respond_in_pisco():
    s = generate_scenario(shake(load_pisco(), 100 + SEED), SEED, incidents=12, brigades=4)
    outcome = evaluate(s, respond(s, SEED))
    assert people_share(s, outcome) >= people_share(s, evaluate(s, baseline(s))) - 0.1


def test_respond_beats_the_baseline_on_average():
    gains = []
    for seed in range(SEED * 100, SEED * 100 + 10):
        s = day(seed)
        gains.append(people_share(s, evaluate(s, respond(s, seed))) - people_share(s, evaluate(s, baseline(s))))
    assert np.mean(gains) > 0


# 0 -> 1 -> 2; la 3 está suelta. Una brigada de rescate en 0 y una médica en 3.
LINE = City(positions=((0.0, 0.0), (900.0, 0.0), (1800.0, 0.0), (0.0, 900.0)), streets=({1: 100.0}, {2: 100.0}, {}, {}))
TOY = Scenario(LINE, (
    Incident(0, 1, "rescate", 2, 300.0, 900.0),
    Incident(1, 2, "rescate", 6, 300.0, 150.0),
    Incident(2, 2, "médica", 1, 300.0, 900.0),
    Incident(3, 2, "rescate", 1, 300.0, 200.0),
), (Brigade(0, 0, frozenset({"rescate"})), Brigade(1, 3, frozenset({"médica"}))))


def test_why_not():
    outcome = evaluate(TOY, {0: (Stop(0, (0, 1)),), 1: ()})
    assert [why_not(TOY, outcome, i) for i in range(4)] == ["atendida", "plazo", "habilidad", "prioridad"]
    alone = Scenario(LINE, (Incident(0, 1, "rescate", 1, 60.0, 900.0),), (Brigade(0, 3, frozenset({"rescate"})),))
    assert why_not(alone, {}, 0) == "aislada"


def test_share_by_group_counts_people_and_pools_days():
    by_skill = lambda scenario, call: call.skill
    days = [(TOY, {0: 100.0}), (TOY, {0: 100.0, 3: 200.0})]
    assert share_by_group(days, by_skill) == {"médica": 0.0, "rescate": pytest.approx((2 + 3) / 18)}
    assert share_by_group(iter(days), by_skill)["rescate"] == pytest.approx(5 / 18)


def test_mean_interval():
    rng = np.random.default_rng(SEED)
    data = rng.normal(3.0, 2.0, size=100)
    low, high = mean_interval(data, seed=1)
    margin = 1.96 * data.std() / 10  # lo que da la aproximación normal
    assert low == pytest.approx(data.mean() - margin, abs=0.15) and high == pytest.approx(data.mean() + margin, abs=0.15)
    assert mean_interval(data, seed=1) == (low, high)
    narrow = mean_interval(data, seed=1, level=0.5)
    assert low < narrow[0] < narrow[1] < high
    assert mean_interval([2.0, 2.0, 2.0], seed=1) == (2.0, 2.0)
