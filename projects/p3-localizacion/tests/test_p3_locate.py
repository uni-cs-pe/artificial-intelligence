"""Pruebas públicas de P3: contra la enumeración de todos los recorridos posibles."""

import itertools
import os

import numpy as np
import pytest

from mundo import City, SignalModel, generate_city, load_pisco, shake, simulate_track
from yanapay.locate import filter_track, search_area, smooth, viterbi

SEED = int(os.environ.get("YANAPAY_SEED", "0"))
MODEL = SignalModel()
CASES = [(generate_city(SEED * 100 + i, 2, 3, damage=0.3), SEED * 100 + i) for i in range(8)]
every_case = pytest.mark.parametrize("city, seed", CASES, ids=lambda x: "caso")


def every_path(city, model, signals):
    """Cada recorrido posible y su probabilidad conjunta con las señales."""
    n = len(city)
    move = [model.transition(city, a) for a in range(n)]
    emit = [model.emission(city, a) for a in range(n)]
    out = {}
    for path in itertools.product(range(n), repeat=len(signals)):
        p = 1 / n
        for a, b in zip(path, path[1:]):
            p *= move[a].get(b, 0.0)
        for x, s in zip(path, signals):
            p *= emit[x][s]
        if p > 0:
            out[path] = p
    return out


def marginal(paths, n, t):
    row = np.zeros(n)
    for path, p in paths.items():
        row[path[t]] += p
    return row / row.sum()


@every_case
def test_filter_matches_enumeration(city, seed):
    signals = simulate_track(city, MODEL, 5, seed).signals
    got = filter_track(city, MODEL, signals)
    assert got.shape == (5, len(city))
    for t in range(5):
        np.testing.assert_allclose(got[t], marginal(every_path(city, MODEL, signals[: t + 1]), len(city), t), atol=1e-9)


@every_case
def test_smooth_matches_enumeration(city, seed):
    signals = simulate_track(city, MODEL, 5, seed).signals
    paths = every_path(city, MODEL, signals)
    got = smooth(city, MODEL, signals)
    for t in range(5):
        np.testing.assert_allclose(got[t], marginal(paths, len(city), t), atol=1e-9)
    np.testing.assert_allclose(got[-1], filter_track(city, MODEL, signals)[-1], atol=1e-9)


@every_case
def test_viterbi_is_the_most_likely_path(city, seed):
    signals = simulate_track(city, MODEL, 5, seed).signals
    paths = every_path(city, MODEL, signals)
    path = viterbi(city, MODEL, signals)
    assert len(path) == 5 and tuple(path) in paths, "un recorrido imposible"
    assert paths[tuple(path)] == pytest.approx(max(paths.values()))


def test_one_way_streets_and_dead_ends():
    # 0 -> 1 -> 2, y de 2 no se sale.
    city = City(positions=((0.0, 0.0), (100.0, 0.0), (200.0, 0.0)), streets=({1: 10.0}, {2: 10.0}, {}))
    signals = [0, 1, 2, 2]
    for t, row in enumerate(filter_track(city, MODEL, signals)):
        np.testing.assert_allclose(row, marginal(every_path(city, MODEL, signals[: t + 1]), 3, t), atol=1e-9)
    assert viterbi(city, MODEL, signals) == [0, 1, 2, 2]


def test_other_parameters():
    city, model = CASES[0][0], SignalModel(stay=0.1, hit=0.2, near=0.6)
    signals = simulate_track(city, model, 5, SEED).signals
    np.testing.assert_allclose(smooth(city, model, signals)[2], marginal(every_path(city, model, signals), len(city), 2), atol=1e-9)


def test_a_single_signal():
    city = CASES[0][0]
    assert filter_track(city, MODEL, [3]).shape == (1, len(city))
    np.testing.assert_allclose(smooth(city, MODEL, [3]), filter_track(city, MODEL, [3]))
    assert len(viterbi(city, MODEL, [3])) == 1


def test_long_tracks_do_not_underflow():
    city = generate_city(SEED, 5, 5)
    track = simulate_track(city, MODEL, 1500, SEED)
    got = filter_track(city, MODEL, track.signals)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got.sum(axis=1), 1)
    np.testing.assert_allclose(smooth(city, MODEL, track.signals).sum(axis=1), 1)
    path = np.array(viterbi(city, MODEL, track.signals))
    truth = np.array(track.states)
    assert (path == truth).mean() > (np.array(track.signals) == truth).mean(), "debe mejorar a creerle a la antena"


def test_pisco():
    city = shake(load_pisco(), 100 + SEED)
    track = simulate_track(city, MODEL, 20, SEED)
    belief = filter_track(city, MODEL, track.signals)[-1]
    assert belief.shape == (len(city),) and belief.sum() == pytest.approx(1)
    assert len(search_area(belief)) < 100


def test_search_area():
    belief = np.array([0.1, 0.4, 0.1, 0.3, 0.1])
    assert search_area(belief, 0.4) == [1]
    assert search_area(belief, 0.7) == [1, 3]
    assert search_area(belief, 0.75) == [1, 3, 0]
    assert search_area(belief, 1.0) == [1, 3, 0, 2, 4]
