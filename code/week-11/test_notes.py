"""Comprueba lo que afirman las secciones que amplían el capítulo."""

import json
from pathlib import Path

import numpy as np
import pytest

from ancestors import survivors
from backward import SEED as LONG_SEED
from backward import futures, mistakes
from chain import stationary
from corridor import ADVANCE, CELLS, DOORS, HIT, SEED, STEPS, corridor, impossible_moves
from flow import hours
from frozen import FROZEN, readings
from heading import KEEP, right_after, walk
from histories import histories
from hmm import filter_beliefs, predict, simulate, smooth, viterbi
from pump import LOW, NORMAL, PUMP, SEEN
from river import RIVER, SEEN as COLORS, stages
from solved import HERE, AWAY, QUIET, from_calm, never_failed, rules, short_truck, truck
from stuck import STUCK, full_model, run, sure
from weights import useful, useful_one_step

TRACE = Path(__file__).parents[2] / "figures" / "week-11" / "data" / "particles.json"


def test_a_hundred_pumps():
    rows = hours([100, 0], 40)
    assert rows[3] == pytest.approx([78.1, 21.9])
    good, bad = rows[-1]
    assert good * 0.1 == pytest.approx(bad * 0.2, abs=1e-3)           # entran tantas como salen
    gap = np.array(rows)[:12, 1] - 100 / 3
    assert gap[1:] == pytest.approx(0.7 * gap[:-1])


def test_position_alone_is_not_enough():
    cells = walk()
    assert right_after(cells, 5) == pytest.approx(0.5, abs=0.03)
    assert right_after(cells, 5, 4) == pytest.approx(KEEP, abs=0.02)
    assert right_after(cells, 5, 6) == pytest.approx(1 - KEEP, abs=0.02)


def test_histories_answer_every_question():
    rows = histories()
    total = sum(p for _, p in rows)
    assert len(rows) == 16 and total == pytest.approx(filter_beliefs(PUMP, SEEN)[1].prod())
    assert list(rows[0][0]) == viterbi(PUMP, SEEN)[0] and rows[0][1] / total == pytest.approx(0.583, abs=5e-4)
    for t in range(4):
        assert sum(p for path, p in rows if path[t]) / total == pytest.approx(smooth(PUMP, SEEN)[t, 1])


def test_river_by_hand():
    rows = stages(RIVER, COLORS)
    for r, belief in zip(rows, filter_beliefs(RIVER, COLORS)[0]):
        assert r["belief"] == pytest.approx(belief)
    assert rows[1]["guess"] == pytest.approx([0.5829, 0.3643, 0.0529], abs=5e-5)
    assert rows[1]["belief"] == pytest.approx([0.2024, 0.6324, 0.1652], abs=5e-5)


def test_a_new_signal_rewrites_the_past():
    before, after = viterbi(RIVER, COLORS[:3])[0], viterbi(RIVER, COLORS)[0]
    assert before == [0, 1, 1] and after == [1, 2, 2, 2]
    by_step = filter_beliefs(RIVER, COLORS)[0].argmax(axis=1).tolist()
    assert by_step == [0, 1, 1, 2] and smooth(RIVER, COLORS).argmax(axis=1).tolist() == [1, 1, 2, 2]
    for path in (by_step, [1, 1, 2, 2]):
        assert impossible_moves(RIVER, path) == 0
    table = dict(histories(RIVER, COLORS))
    assert [table[p] for p in ((0, 1, 1, 2), (1, 1, 2, 2), (1, 2, 2, 2))] == pytest.approx([0.004374, 0.005103, 0.010716], abs=5e-7)


def test_predicting_can_sharpen_a_belief():
    assert predict(PUMP, np.array([0.5, 0.5]), 1) == pytest.approx([0.55, 0.45])


def test_without_prediction_the_failure_goes_unnoticed():
    seen = readings()
    moving, frozen = (filter_beliefs(m, seen)[0][:, 1] for m in (PUMP, FROZEN))
    assert moving[30] > 0.5 and frozen[30:45].max() < 0.001
    same = [filter_beliefs(FROZEN, s)[0][-1, 1] for s in ([LOW, LOW, NORMAL, NORMAL], [NORMAL, NORMAL, LOW, LOW])]
    assert same[0] == pytest.approx(same[1])
    levels = filter_beliefs(PUMP, [LOW] * 60)[0][:, 1]
    assert levels.max() < 0.96 and levels[-1] == pytest.approx(levels[20])


def test_backward_by_hand():
    b = futures(PUMP, SEEN)
    assert b[2] == pytest.approx([0.16, 0.58]) and b[1] == pytest.approx([0.147, 0.168])
    both = filter_beliefs(PUMP, SEEN)[0] * b
    assert both / both.sum(axis=1, keepdims=True) == pytest.approx(smooth(PUMP, SEEN))


def test_smoothing_helps_in_the_long_run():
    assert mistakes(LONG_SEED) == (7, 2)
    now, after = np.mean([mistakes(s) for s in range(100)], axis=0)
    assert after < now - 1


def test_most_likely_path_can_be_unlikely():
    hmm = corridor()
    _, seen = simulate(hmm, STEPS, np.random.default_rng(SEED))
    path, log_p = viterbi(hmm, seen)
    assert np.exp(log_p) / filter_beliefs(hmm, seen)[1].prod() == pytest.approx(0.00037, abs=5e-6)
    # Cambiar un solo paso puede dar otra igual de probable.
    def p(x):
        moves = np.prod([hmm.move[a, b] for a, b in zip(x, x[1:])])
        return hmm.start[x[0]] * moves * np.prod([hmm.sense[s, e] for s, e in zip(x, seen)])
    others = [p(path[:t] + [c] + path[t + 1:]) for t in range(STEPS) for c in range(CELLS) if c != path[t]]
    assert max(others) == pytest.approx(np.exp(log_p))


def test_stuck_sensor_has_the_same_tables_hour_by_hour():
    full = full_model()
    long = stationary(full.move)
    assert long[1] + long[3] == pytest.approx(STUCK)
    for pump in (0, 1):
        pair = long[2 * pump:2 * pump + 2]
        assert pair @ full.sense[2 * pump:2 * pump + 2, LOW] / pair.sum() == pytest.approx(PUMP.sense[pump, LOW])


def test_stuck_sensor_makes_the_short_model_overconfident():
    usual, short, full = (sure(*pair) for pair in run().values())
    assert usual[2] == pytest.approx(usual[1], abs=0.02) and full[2] == pytest.approx(full[1], abs=0.02)
    assert short[2] < short[1] - 0.12


def test_many_lows_end_up_blaming_the_sensor():
    p = filter_beliefs(full_model(), [LOW] * 40)[0][:, 2:].sum(axis=1)
    assert p[1] > p[0] and p[-1] < p[1]


def test_useful_fraction_against_sampled_paths():
    """El cálculo exacto contra recorridos sorteados de la cadena, con pocos pasos."""
    hmm, rng = corridor(), np.random.default_rng(0)
    seen = simulate(hmm, 3, np.random.default_rng(SEED))[1]
    w = []
    for _ in range(20_000):
        states, _ = simulate(hmm, 3, rng)
        w.append(np.prod([hmm.sense[s, e] for s, e in zip(states, seen)]))
    w = np.array(w)
    assert w.sum() ** 2 / (w ** 2).sum() / len(w) == pytest.approx(useful(hmm, seen), rel=0.05)
    assert useful_one_step(hmm, seen)[0] == pytest.approx(useful(hmm, seen[:1]))


def test_survivors():
    runs = np.mean([survivors(1000, 10, np.random.default_rng(s)) for s in range(30)], axis=0)
    assert runs[0] == pytest.approx(1000 * (1 - (1 - 1 / 1000) ** 1000), rel=0.01) and runs[-1] < 200


@pytest.mark.skipif(not TRACE.exists(), reason="sin la carpeta de figuras")
def test_arithmetic_of_the_particle_round():
    """La ronda que se sigue en los apuntes: pesos, estimación, copias y pasos posibles."""
    trace = json.loads(TRACE.read_text())
    exact = filter_beliefs(corridor(), [r["signal"] for r in trace["rounds"]])[0]
    cells = trace["start"]
    for r, belief in zip(trace["rounds"], exact):
        assert r["cells"] == cells
        weights = [HIT if (c in DOORS) == (r["signal"] == 1) else 1 - HIT for c in cells]
        assert r["weights"] == pytest.approx(weights)
        share = sum(w for w, c in zip(weights, cells) if c == r["state"]) / sum(weights)
        assert r["estimate"] == pytest.approx(share) and r["exact"] == pytest.approx(belief[r["state"]])
        assert all((new - cells[old]) % CELLS in ADVANCE for old, new in zip(r["picks"], r["moved"]))
        cells = r["moved"]


def test_truck():
    exact, short = truck(), short_truck()
    seen = [HERE, AWAY, AWAY, AWAY]
    p, q = (predict(m, filter_beliefs(m, seen)[0][-1], 1)[0] for m in (exact, short))
    assert p > 0.8 and q < 0.4
    assert stationary(exact.move)[0] == pytest.approx(stationary(short.move)[0])   # a la larga, lo mismo


def test_no_single_hour_gives_it_away():
    later = smooth(PUMP, QUIET)[:, 1]
    rows = histories(PUMP, QUIET)
    assert later.max() < 0.5
    assert never_failed(PUMP, QUIET) == pytest.approx(dict(rows)[(0,) * 8] / sum(p for _, p in rows))
    assert never_failed(PUMP, QUIET) == pytest.approx(0.30, abs=0.005) and np.prod(1 - later) < 0.2


def test_when_to_warn():
    assert from_calm([LOW, LOW, LOW]) == pytest.approx([0.0492, 0.5210, 0.8587, 0.9426], abs=5e-5)
    for _, _, hit, _, same in rules():
        assert same >= hit
