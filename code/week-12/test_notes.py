"""Las cuentas que amplían el capítulo."""

import numpy as np
import pytest

from alert import SEND, WAIT, expected as worth, threshold
from backup import CELL, best_neighbour, parts, steps
from blind import PLAN, spread
from certainty import equal_minutes, longest_wait, with_radio
from convergence import random_map
from grid import GAMMA, make_grid
from longrun import CARE, other_pump, share_of_days
from loop import totals
from mdp import evaluate, policy_iteration, q_values, value_iteration
from pump import pump
from rewards import TRAP, arrival
from solved import medicine, offers, residual
from stopping import stop_when_still
from utility import BRIDGE, expected, urgent
from zones import OTHER_START, sweeps, zones

GRID = make_grid()
POLICY, V, ROUNDS = policy_iteration(GRID.mdp, GAMMA)
START, H, X = (GRID.index(x) for x in "IHX")


def test_certainty():
    sure = equal_minutes(expected(BRIDGE, urgent))
    assert urgent(sure) == pytest.approx(expected(BRIDGE, urgent)) and 32.2 < sure < 32.3
    assert with_radio(longest_wait()) == pytest.approx(-9) and 7.7 < longest_wait() < 7.8


def test_alert_threshold_is_where_both_are_equal():
    p = threshold(WAIT[1] - SEND[1], SEND[0] - WAIT[0])
    assert p == pytest.approx(3 / 11) and worth(SEND, p) == pytest.approx(worth(WAIT, p))
    assert worth(SEND, p + 0.01) > worth(WAIT, p + 0.01) and threshold(72, 8) == 0.9


def test_blind_plan():
    end, smart = spread(GRID, PLAN)[-1], spread(GRID, [POLICY] * 20)
    assert end.sum() == pytest.approx(1) and 0.8**6 < end[H] < 0.263
    assert smart[6][H] == pytest.approx(0.32768) and smart[20][H] > 0.96


def test_backup_adds_up():
    s, Q = GRID.cells.index(CELL), q_values(GRID.mdp, V, GAMMA)
    for a in range(4):
        assert sum(p * (r + GAMMA * v) for p, r, v, _ in parts(GRID, V, s, a)) == pytest.approx(Q[a, s])


def test_best_neighbour_only_fails_beside_the_hospital():
    wrong = best_neighbour(GRID, V)
    going = [s for s in range(len(V)) if not GRID.is_end(s)]
    assert [GRID.cells[s] for s in going if wrong[s] != POLICY[s]] == [(0, 2)]
    assert evaluate(GRID.mdp, wrong, GAMMA)[START] < -1.6 < V[START]
    assert arrival(GRID.mdp, wrong, START, H) > arrival(GRID.mdp, POLICY, START, H)
    assert steps(GRID, wrong) > 2 * steps(GRID, POLICY)


def test_zones():
    a, b = sweeps([0, 0], 0.5, 6), sweeps(OTHER_START, 0.5, 6)
    assert [np.abs(u - w).max() for u, w in zip(a, b)] == [30 / 2**k for k in range(7)]
    assert np.allclose(policy_iteration(zones(), 0.5)[1], [8, 40 / 3])
    a, b = sweeps([0, 0], 0.9, 3), sweeps(OTHER_START, 0.9, 3)
    assert np.abs(a[2] - b[2]).max() == pytest.approx(24.3) and np.abs(a[3] - b[3]).max() == pytest.approx(21.65)
    policy, v, rounds = policy_iteration(zones(), 0.9)
    assert policy.tolist() == [1, 0] and len(rounds) == 2 and np.allclose(v, [45.862, 52.069], atol=1e-3)


def test_stopping_bound():
    for mdp, gamma in ((pump(), 0.99), (GRID.mdp, 0.95)):
        _, error, bound = stop_when_still(mdp, gamma)
        assert error <= bound + 1e-9
    assert stop_when_still(pump(), 0.99)[1] > 0.98


def test_slow_cells_cannot_reach_the_hospital():
    """Con 0.99 solo quedan lentas las encerradas sin hospital ni derrumbe a donde ir."""
    slow = []
    for seed in range(30):
        mdp = make_grid(random_map(seed, 15, 20)).mdp
        slow.append(((np.abs(policy_iteration(mdp, 0.9)[1] + 10) < 1e-5).any(),
                     (np.abs(policy_iteration(mdp, 0.99)[1] + 100) < 1e-5).any(),
                     len(value_iteration(mdp, 0.99)[1]) - 1 == 1833))
    at_09, at_099, longest = np.array(slow).T
    assert at_09.sum() == 14 and at_099.sum() == 7 and (at_099 == longest).all()


def test_loop_pays_more_than_leaving():
    leave, turns = totals(5, 5, True)[-1], totals(5, 2000, False)
    assert turns[-1] > leave > turns[19] and totals(1, 5, True)[-1] > totals(1, 2000, False)[-1]
    arrivals = {}
    for bonus in (4.5, 4.75):
        g = make_grid(TRAP, bonus={"P": bonus})
        arrivals[bonus] = arrival(g.mdp, policy_iteration(g.mdp, GAMMA)[0], g.index("I"), g.index("H"), 20)
    assert arrivals[4.5] > 0.999 and arrivals[4.75] < 0.75


def test_long_run():
    p = share_of_days(pump(), CARE)
    assert np.allclose(p, [10 / 13, 3 / 13, 0])
    assert np.allclose(0.001 * evaluate(pump(), CARE, 0.999), 94 / 13, atol=0.03)
    # Un solo error no cambia la decisión; los dos juntos, sí.
    for wears, breaks, action in ((0.3, 0, 1), (0.3, 0.1, 1), (0.9, 0.5, 1), (0.9, 0.1, 0)):
        assert policy_iteration(other_pump(wears, breaks), 0.9)[0][1] == action


def test_solved():
    v = policy_iteration(medicine(), 0.9)[1]
    assert np.allclose(v[:7], [11.141, 11.141, 9.0269, 7.12421, 13.49, 16.1, 19])
    assert policy_iteration(offers(), 0.9)[0][:3].tolist() == [1, 1, 0]
    assert policy_iteration(offers(), 0.85)[0][:3].tolist() == [1, 0, 0]
    exact = policy_iteration(pump(), 0.9)[1]
    for table in ([34.988, 10.909, 0], [74.5, 65, 50]):
        assert np.abs(np.array(table) - exact).max() <= residual(np.array(table))[1] / 0.1
