"""Los algoritmos contra la suma sobre TODAS las secuencias de estados, en modelos pequeños."""

from itertools import product

import numpy as np
import pytest

from chain import stationary
from corridor import CELLS, corridor, impossible_moves
from hmm import HMM, filter_beliefs, predict, simulate, smooth, viterbi
from pump import LOW, PUMP, SEEN, steps_until_wrong


def random_hmm(rng, n=3, k=2, zeros=False) -> HMM:
    def rows(r, c):
        table = rng.random((r, c)) + 0.05
        if zeros:                                          # un 0 por fila, sin dejar filas vacías
            table[np.arange(r), rng.integers(c, size=r)] = 0
        return table / table.sum(axis=1, keepdims=True)
    return HMM(tuple("abcdef"[:n]), tuple("uvwxyz"[:k]), rows(1, n)[0], rows(n, n), rows(n, k))


def all_sequences(hmm, seen) -> dict[tuple, float]:
    """P(secuencia, señales) para cada secuencia de estados, multiplicando el modelo."""
    table = {}
    for path in product(range(len(hmm.start)), repeat=len(seen)):
        p = hmm.start[path[0]]
        for a, b in zip(path, path[1:]):
            p *= hmm.move[a, b]
        for s, e in zip(path, seen):
            p *= hmm.sense[s, e]
        table[path] = p
    return table


def marginal(table, t, n) -> np.ndarray:
    out = np.zeros(n)
    for path, p in table.items():
        out[path[t]] += p
    return out / out.sum()


CASES = [(seed, zeros) for seed in range(20) for zeros in (False, True)]


def make(seed, zeros):
    rng = np.random.default_rng(seed)
    hmm = random_hmm(rng, n=int(rng.integers(2, 5)), k=3, zeros=zeros)
    return hmm, simulate(hmm, 5, rng)[1]


@pytest.mark.parametrize("seed, zeros", CASES)
def test_filtering(seed, zeros):
    hmm, seen = make(seed, zeros)
    beliefs, scales = filter_beliefs(hmm, seen)
    for t in range(len(seen)):
        table = all_sequences(hmm, seen[:t + 1])
        assert beliefs[t] == pytest.approx(marginal(table, t, len(hmm.start)))
        assert scales[:t + 1].prod() == pytest.approx(sum(table.values()))


@pytest.mark.parametrize("seed, zeros", CASES)
def test_smoothing(seed, zeros):
    hmm, seen = make(seed, zeros)
    table = all_sequences(hmm, seen)
    for t, row in enumerate(smooth(hmm, seen)):
        assert row == pytest.approx(marginal(table, t, len(hmm.start)))


@pytest.mark.parametrize("seed, zeros", CASES)
def test_viterbi_finds_the_maximum(seed, zeros):
    hmm, seen = make(seed, zeros)
    table = all_sequences(hmm, seen)
    path, log_p = viterbi(hmm, seen)
    assert table[tuple(path)] == pytest.approx(max(table.values()))     # puede haber empates
    assert np.exp(log_p) == pytest.approx(table[tuple(path)])


@pytest.mark.parametrize("steps", [0, 1, 4])
def test_prediction(steps):
    hmm = random_hmm(np.random.default_rng(steps))
    expected = hmm.start @ np.linalg.matrix_power(hmm.move, steps)
    assert predict(hmm, hmm.start, steps) == pytest.approx(expected)


def test_last_smoothed_belief_is_the_filtered_one():
    assert smooth(PUMP, SEEN)[-1] == pytest.approx(filter_beliefs(PUMP, SEEN)[0][-1])


def test_pump_by_hand():
    beliefs, scales = filter_beliefs(PUMP, SEEN)
    assert beliefs[0, 1] == pytest.approx(0.07 / 0.16) and scales[0] == pytest.approx(0.16)
    assert viterbi(PUMP, SEEN)[0] == [1, 1, 1, 1]
    assert beliefs[2, 1] < 0.5                              # el filtro, en ese momento, decía "bien"


def test_impossible_signals_are_reported():
    hmm = HMM(("a", "b"), ("u", "v"), np.array([1.0, 0.0]), np.eye(2), np.eye(2))
    for method in (filter_beliefs, smooth, viterbi):
        with pytest.raises(ValueError):
            method(hmm, [0, 1])


def test_long_sequences_do_not_underflow():
    states, seen = simulate(PUMP, 5000, np.random.default_rng(0))
    beliefs, scales = filter_beliefs(PUMP, seen)
    assert np.isfinite(beliefs).all() and np.isfinite(np.log(scales).sum())
    assert np.isfinite(viterbi(PUMP, seen)[1]) and np.isfinite(smooth(PUMP, seen)).all()
    assert 0 < steps_until_wrong(PUMP, LOW) < 2000


def test_stationary_distribution():
    p = stationary(PUMP.move)
    assert p @ PUMP.move == pytest.approx(p) and p == pytest.approx([2 / 3, 1 / 3])
    assert predict(PUMP, np.array([0.0, 1.0]), 200) == pytest.approx(p)


def test_corridor():
    hmm = corridor()
    assert hmm.move.shape == (CELLS, CELLS) and (hmm.move > 0).sum() == 3 * CELLS
    for seed in range(5):
        states, seen = simulate(hmm, 30, np.random.default_rng(seed))
        assert impossible_moves(hmm, states) == impossible_moves(hmm, viterbi(hmm, seen)[0]) == 0


def test_rows_must_be_distributions():
    with pytest.raises(ValueError):
        HMM(("a", "b"), ("u", "v"), np.array([0.5, 0.4]), np.eye(2), np.eye(2))
