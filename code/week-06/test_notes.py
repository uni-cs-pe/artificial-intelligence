"""Lo que afirman las secciones que amplían el capítulo."""

import math
import random
from fractions import Fraction

import numpy as np
import pytest

from bandits import CHANCES, play, regret as loss, ucb1
from blunders import GAME as C4, losing, traps
from bounds import EXAMPLE, interval, look, look_min, share
from chance import choose, expectimax
from connect4 import center
from games import MAX, WIN, Count, search
from hold import roll, value
from mcts import grow, mcts
from regret import bound, curve, pulls
from repeat import best_of, coverage
from rival import F, MIXED, ROW, outcome, route
from rollouts import CORNER, GAME, flat, random_score, true_value, winners
from rounds import descent, replies
from tournament import margin
from trace import SEED, Sticks, steps
from trap import STATE, falls, watch


def test_ambulance_breaks_even_at_five_sevenths():
    assert route(F(5, 7), F(1, 2)) == {"A, puente": 10, "B, sin puente": 10}


def test_three_kinds_of_node():
    values = {a: expectimax(child) for a, child in MIXED[1].items()}
    assert values == {"A": 5, "B": F(19, 4)} and choose(MIXED) == "A"


def test_wrong_rival():
    perfect, chance = None, F(1, 2)
    table = [[outcome(ROW, model, actual) for actual in (perfect, chance)] for model in (perfect, chance)]
    assert table == [[3, 3], [-3, 4]]


def test_interval_holds_the_mean():
    for seed in range(200):
        values = np.random.default_rng(seed).integers(0, 11, size=6).tolist()
        for k in range(7):
            low, high = interval(values[:k], 6)
            assert low <= np.mean(values) <= high
        for alpha in range(11):  # si se corta antes del final, es porque no pasaba de alfa
            if look(values, alpha) < 6:
                assert np.mean(values) <= alpha
    assert look(EXAMPLE, 6) == 3 and look_min(EXAMPLE, 6) == 1


def test_chance_nodes_hardly_cut():
    assert share(21, True) > 0.85 > 0.6 > share(21, False)
    assert share(21, False) < share(6, False) < share(2, False)


def test_random_play_prefers_a_draw():
    scores = {a: random_score(GAME.result(CORNER, a)) for a in GAME.actions(CORNER)}
    assert max(scores, key=scores.get) == 4 and true_value(GAME.result(CORNER, 4)) == 0
    assert winners(CORNER) == {3, 6, 8}


def test_only_two_such_openings_up_to_symmetry():
    """Posiciones de X donde la mejor al azar no es una de las mejores."""
    turns = [lambda b: "".join(b[i] for i in (6, 3, 0, 7, 4, 1, 8, 5, 2)), lambda b: "".join(b[i] for i in (2, 1, 0, 5, 4, 3, 8, 7, 6))]
    seen, pending, found = set(), [GAME.start()], []
    while pending:
        state = pending.pop()
        if state in seen or GAME.over(state):
            continue
        seen.add(state)
        pending += [GAME.result(state, a) for a in GAME.actions(state)]
        if GAME.player(state) == MAX:
            scores = {a: random_score(GAME.result(state, a)) for a in GAME.actions(state)}
            values = {a: true_value(GAME.result(state, a)) for a in scores}
            top = max(scores.values())
            if all(values[a] < max(values.values()) for a in scores if scores[a] == top):
                found.append(state)
    classes = set()
    for state in found:
        images = [state]
        for _ in range(3):
            images.append(turns[0](images[-1]))
        classes.add(min(images + [turns[1](b) for b in images]))
    assert len(found) == 16 and len(classes) == 2 and all(s.count(".") == 7 for s in found)


def test_more_rollouts_do_not_fix_the_bias_and_the_tree_does():
    good = winners(CORNER)
    assert sum(flat(CORNER, 600, random.Random(s)) in good for s in range(15)) <= 5
    assert all(mcts(GAME, CORNER, 2240, random.Random(s)) in good for s in range(15))


def test_pulls_follow_the_rule():
    for step in pulls(50):
        wins, used = step["before"]
        assert step["arm"] == ucb1(wins, used)
    assert [s["arm"] for s in pulls(10)] == [0, 1, 2, 1, 2, 1, 0, 2, 1, 1]


def test_curve_agrees_with_the_slow_version():
    slow = np.mean([loss(play(ucb1, np.random.default_rng(s))) for s in range(200)])
    assert abs(curve(math.sqrt(2), (1000,))[0] - slow) < 3


def test_loss_flattens_and_the_bound_holds():
    early, late = curve(math.sqrt(2), (1000, 10_000))
    assert late < 6 * early and late < bound(10_000)
    assert bound(1000) > 1000 * (max(CHANCES) - min(CHANCES))  # con 1000 tiradas la cota no dice nada


def test_rounds_seven_to_ten():
    run = steps(10, SEED)
    for i in range(6, 10):
        for name, options in descent(run, i):
            best = max(a + b for a, b in options.values())
            chosen = "".join(map(str, run[i]["select"]))[: len(name) + 1]
            assert math.isclose(sum(options[chosen]), best)
    assert run[8]["leaf"] == run[8]["select"] == [2, 2]  # un final se vuelve a visitar
    assert run[8]["tree"]["2"] == [2, 4] and run[9]["tree"]["1"] == [5, 6]


def test_min_answers_well_inside_the_tree():
    row = replies(1000)
    assert row == {0: (4, 18), 1: (0, 3), 2: (14, 14)}


def test_the_trap():
    bad = losing(STATE)
    assert bad == {0, 1, 3, 4, 5, 6}
    lost = C4.result(C4.result(STATE, 4), 2)
    assert C4.over(lost) and C4.utility(lost) == -1
    rows = watch(4, (100, 800))
    assert rows[0]["best"] == 4 and rows[1]["best"] == 2
    assert all(r["replies"][2][0] == r["replies"][2][1] for r in rows)
    assert falls(100) > falls(800) == 0


def test_two_of_the_last_falls_have_no_way_out():
    positions = traps(60)
    fallen = [i for i, (state, bad) in enumerate(positions) if mcts(C4, state, 800, random.Random(i)) in bad]
    assert len(fallen) == 3
    hopeless = []
    for i in fallen:
        state = positions[i][0]
        sign = 1 if C4.player(state) == MAX else -1
        if sign * search(C4, state, 6, center, Count())[0] <= -WIN:
            hopeless.append(i)
    assert len(hopeless) == 2
    # En la tercera había dos columnas que resisten 12 jugadas.
    (i,) = set(fallen) - set(hopeless)
    state = positions[i][0]
    sign = 1 if C4.player(state) == MAX else -1
    holds = [c for c in C4.actions(state) if sign * search(C4, C4.result(state, c), 11, center, Count())[0] > -WIN]
    assert sorted(holds) == [3, 4]


@pytest.mark.parametrize("chance,games,low,high", [(0.5, 40, 0.90, 0.94), (0.95, 10, 0.3, 0.5), (0.5, 400, 0.94, 0.96)])
def test_coverage(chance, games, low, high):
    assert low < coverage(chance, games) < high


def test_coverage_against_simulation():
    wins = np.random.default_rng(0).binomial(40, 0.8, size=4000)
    hits = np.mean([abs(w / 40 - 0.8) <= margin([1] * w + [0] * (40 - w)) for w in wins.tolist()])
    assert abs(hits - coverage(0.8, 40)) < 0.02


def test_the_best_of_twenty_was_lucky():
    mean, beats = best_of(20, 40)
    assert 0.62 < mean < 0.68 and beats > 0.4
    assert best_of(1, 40)[1] < 0.06


def test_draws_narrow_the_margin():
    assert margin([1] * 10 + [0.5] * 90) < margin([1] * 30 + [0.5] * 50 + [0] * 20) < margin([1] * 55 + [0] * 45)
    assert margin([1] * 10) == 0


def test_hold_at_twenty():
    assert all((roll(p) > p) == (p < 20) for p in range(60)) and roll(20) == 20
    assert round(float(value(0)), 2) == 8.14 and isinstance(value(0), Fraction)


@pytest.mark.parametrize("game", [GAME, C4, Sticks(7)])
def test_first_simulation_can_be_recovered(game):
    """Lo que no explican los hijos es el resultado de la primera simulación: 0, medio o 1."""
    root = grow(game, game.start(), 400, random.Random(2))
    pending = list(root.children)
    while pending:
        node = pending.pop()
        pending += node.children
        if node.children:
            assert node.visits == 1 + sum(c.visits for c in node.children)
            assert node.wins - sum(c.visits - c.wins for c in node.children) in (0, 0.5, 1)


def test_bonus_with_a_prior():
    moves = {"a": (0.6, 10, 0.50), "b": (0.3, 5, 0.55), "c": (0.1, 1, 0.40)}
    total = {m: q + p * math.sqrt(16) / (1 + n) for m, (p, n, q) in moves.items()}
    assert [round(v, 2) for v in total.values()] == [0.72, 0.75, 0.6]
