"""Pruebas de los programas de la semana."""

import numpy as np
import pytest

from label import experiment, fit_line, people, predict, top
from rates import Rates, by_group
from tradeoff import calibrated, fpr_from, threshold_for


def test_rates_by_counting():
    rng = np.random.default_rng(0)
    chosen, needs = rng.random((2, 300)) < 0.4
    group = np.array(["a", "b", "c"])[rng.integers(3, size=300)]
    table = by_group(chosen, needs, group)
    for g in "abc":
        people_ = [(c, n) for c, n, h in zip(chosen, needs, group) if h == g]
        sick = [c for c, n in people_ if n]
        well = [c for c, n in people_ if not n]
        r = table[g]
        assert r.fnr == pytest.approx(sick.count(False) / len(sick)) and r.fpr == pytest.approx(well.count(True) / len(well))
        assert r.precision == pytest.approx(np.mean([n for c, n in people_ if c]))
        assert r.selected == pytest.approx(np.mean([c for c, _ in people_])) and r.prevalence == pytest.approx(np.mean([n for _, n in people_]))


def test_identity_holds_for_any_table():
    rng = np.random.default_rng(1)
    for _ in range(200):
        r = Rates(*(int(v) for v in rng.integers(1, 100, size=4)))
        assert r.fpr == pytest.approx(fpr_from(r.prevalence, r.precision, r.fnr))


def test_equal_precision_and_fnr_force_different_fpr():
    assert fpr_from(0.4, 0.7, 0.4) > fpr_from(0.2, 0.7, 0.4)
    assert fpr_from(0.4, 1.0, 0.4) == fpr_from(0.2, 1.0, 0.4) == 0  # precision perfecta: sin conflicto
    assert fpr_from(0.3, 0.7, 0.4) == fpr_from(0.3, 0.7, 0.4)


def test_calibrated_scores():
    score, needs = calibrated(200000, 2, 3, np.random.default_rng(2))
    for low in (0.2, 0.5, 0.7):
        bin_ = (score >= low) & (score < low + 0.1)
        assert needs[bin_].mean() == pytest.approx(score[bin_].mean(), abs=0.01)
    assert np.mean(score[needs] < threshold_for(score, needs, 0.4)) == pytest.approx(0.4, abs=0.001)


def test_line_recovers_coefficients():
    X = np.random.default_rng(3).normal(size=(50, 2))
    w = fit_line(X, 1 + X @ [2.0, -3.0])
    assert np.allclose(w, [1, 2, -3]) and np.allclose(predict(w, X), 1 + X @ [2.0, -3.0])


def test_top_respects_capacity():
    score = np.random.default_rng(4).random(100)
    chosen = top(score, 0.2)
    assert chosen.sum() == 20 and score[chosen].min() > score[~chosen].max()


def test_zones_have_the_same_need():
    d = people(200000, np.random.default_rng(5))
    far = d["zona"] == "lejos"
    assert d["need"][far].mean() == pytest.approx(d["need"][~far].mean(), rel=0.02)
    assert d["spend"][far].mean() < 0.65 * d["spend"][~far].mean()


@pytest.mark.parametrize("seed", range(5))
def test_each_correction_closes_part_of_the_gap(seed):
    cost, need, zone = (t["lejos"].fnr - t["cerca"].fnr for t in experiment(seed).values())
    assert cost > need > 0.05, "corregir la etiqueta ayuda, y no basta: las visitas también miden acceso"
    assert abs(zone) < need


def test_all_models_fill_the_same_places():
    for table in experiment(0, 5000).values():
        assert sum(r.tp + r.fp for r in table.values()) == 1000
