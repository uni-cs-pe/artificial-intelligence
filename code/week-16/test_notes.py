"""Pruebas de los programas que amplían el capítulo."""

import numpy as np
import pytest

from explain import PEOPLE, parts, trained
from feedback import RULES, expected, simulate
from label import experiment
from meals import PEOPLE as ARRIVE, average, best, payoff, worst
from privacy import group_sizes, population
from report import CELLS, coin_survey, rate
from rule import by_visits, measured_people
from sample import audit, fnr_from_sample, program, true_fnr
from small import districts, largest_hidden, margin
from tradeoff import calibrated, fpr_from

MOST, RECORDS, PER_VISIT = RULES.values()


def test_most_records_never_looks_at_b_again():
    assert all(share == 1 for share, _, _ in expected(MOST, (0.3, 0.9), 50))


def test_proportion_keeps_the_first_accident():
    assert all(share == pytest.approx(0.6) for share, _, _ in expected(RECORDS, (0.3, 0.3), 200))


def test_rate_per_visit_forgets_it():
    shares = [share for share, _, _ in expected(PER_VISIT, (0.3, 0.3), 200)]
    assert shares == sorted(shares, reverse=True) and shares[-1] < 0.51


@pytest.mark.parametrize("rates, fair", [((0.3, 0.3), 1 / 2), ((0.3, 0.4), 3 / 7)])
def test_rate_per_visit_ends_near_the_fair_share(rates, fair):
    rng = np.random.default_rng(0)
    runs = {rule: [simulate(rule, rates, 52, rng) for _ in range(300)] for rule in (RECORDS, PER_VISIT)}
    assert np.median(runs[PER_VISIT]) == pytest.approx(fair, abs=0.05)
    assert np.std(runs[PER_VISIT]) < np.std(runs[RECORDS])


def test_small_groups_look_different_by_chance():
    rng = np.random.default_rng(1)
    gap = {n: np.median([np.ptp(districts(n, rng)) for _ in range(500)]) for n in (10, 1000)}
    assert gap[10] > 0.4 and gap[1000] < 0.1


def test_zero_cases_found():
    for n in (5, 30, 100):
        assert (1 - largest_hidden(n)) ** n == pytest.approx(0.05) and largest_hidden(n) < 3 / n
    assert margin(0.0, 5) == 0  # la fórmula del margen promete una certeza que no existe


def test_fnr_from_sample():
    assert fnr_from_sample(150, 800, 100, 10)[0] == pytest.approx(80 / 230)
    d = program()
    for zone in ("cerca", "lejos"):
        truth, rng = true_fnr(d, zone), np.random.default_rng(2)
        assert truth == pytest.approx(experiment()["predice gasto"][zone].fnr)
        runs = [audit(d, zone, 400, rng) for _ in range(500)]
        assert 0.9 < np.mean([low <= truth <= high for _, low, high in runs]) < 0.98
        assert audit(d, zone, 400, rng, at_random=False)[0] > truth + 0.3


def test_precision_of_calibrated_scores_is_the_mean_of_the_chosen():
    rng = np.random.default_rng(3)
    means = []
    for a, b in ((2, 3), (1, 4)):
        score, needs = calibrated(200000, a, b, rng)
        chosen = score >= 0.5
        assert needs[chosen].mean() == pytest.approx(score[chosen].mean(), abs=0.015)  # B elige a unas 12500
        means.append(score[chosen].mean())
    assert means[0] > means[1] + 0.03


def test_block_plus_age_singles_people_out():
    d = population(20000, np.random.default_rng(4))
    alone = lambda *c: np.mean(group_sizes(d, c) == 1)
    assert alone("sexo", "edad") == alone("sexo", "manzana") == 0
    assert alone("sexo", "edad", "manzana") == pytest.approx((1 - 1 / 34000) ** 19999, abs=0.03)
    assert alone("sexo", "década", "manzana") < 0.02


def test_explanation_adds_up():
    w, cut = trained()
    rosa, julio = (sum(parts(w, *v)) for v in PEOPLE.values())
    assert rosa > cut > julio
    assert sum(parts(w, 9, 3)) > cut and sum(parts(w, 8, 3)) < cut  # con cuatro visitas más entra, con tres no


def test_visits_mean_different_things():
    d = measured_people()
    far, six = d["zona"] == "lejos", d["visits"] == 6
    assert d["need"][six & far].mean() > d["need"][six & ~far].mean() + 0.5
    chosen = by_visits(d, np.random.default_rng(0))
    assert chosen.sum() == 4000


def test_each_assumption_chooses_something_else():
    assert [best(lambda c, n=n: payoff(c, n)) for n in ARRIVE] == [60, 80, 120]
    assert best(worst) == 60 and best(average) == 80 and best(lambda c: average(c, (0.1, 0.3, 0.6))) == 120


def test_solved_exercises():
    assert fpr_from(0.1, 0.8, 0.1) == pytest.approx(0.025) and fpr_from(0.3, 0.8, 0.1) == pytest.approx(0.0964, abs=1e-4)
    assert np.mean([coin_survey(0.2, 1200, np.random.default_rng(s)) for s in range(1000)]) == pytest.approx(0.2, abs=0.003)
    assert all(rate(g) == pytest.approx(0.3) for g in ("cerca", "lejos", "de día", "de noche"))
    assert {f / n for f, n in CELLS.values()} == {0.1, 0.5}
