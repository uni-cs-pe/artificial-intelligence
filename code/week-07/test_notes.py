"""Comprueba lo que afirman las secciones que amplían el capítulo."""

import numpy as np
import pytest

from by_hand import KB, QUERIES
from crates import crates, one_goal_at_a_time, three
from deliveries import small
from horn import RULES, forced, is_horn
from learning import alarm, conflicts_of_dpll, learn
from logic import entails_by_table, models, negate, to_cnf
from mistakes import forget, reachable, two_towns, with_fuel
from naming import extensions, name_parts, pairs
from parity import two_counts
from planning import INF, applicable, astar, execute, h_add, h_max, h_plus
from random_sat import random_formula
from relaxed import best_way, h_relaxed, medicine, real_and_relaxed, relaxed_plan
from sat import Stats, dpll, entails
from solved import WITNESSES, jerrycan
from test_logic import by_force, random_tree
from test_planning import random_problem
from worth import deliveries, measure, times_in_pisco


def test_radio_by_hand():
    assert len(models(KB)) == 4
    assert [entails_by_table(KB, q) for q in QUERIES.values()] == [True, False]


@pytest.mark.parametrize("seed", range(40))
def test_more_facts_never_remove_a_conclusion(seed):
    rng = np.random.default_rng(seed)
    kb, extra, query = (random_tree(rng, 3) for _ in range(3))
    if entails_by_table(kb, query):
        assert entails_by_table(("and", kb, extra), query)


@pytest.mark.parametrize("seed", range(40))
def test_deduction_theorem(seed):
    rng = np.random.default_rng(seed)
    kb, p, q = (random_tree(rng, 2) for _ in range(3))
    assert entails_by_table(kb, ("implies", p, q)) == entails_by_table(("and", kb, p), q)


@pytest.mark.parametrize("seed", range(40))
def test_naming_keeps_satisfiability(seed):
    f = random_tree(np.random.default_rng(seed), 3)
    assert (dpll(name_parts(f)) is not None) == bool(models(f))
    # Negar el resultado de name_parts no sirve: se nombra la negación de la consulta.
    assert (dpll(name_parts(("not", f))) is None) == (len(models(f, list("pqrs"))) == 16)


def test_naming_grows_in_proportion_even_with_iff():
    f, sizes = "p0", []
    for i in range(1, 9):
        f = ("iff", f"p{i}", f)
        sizes.append(len(name_parts(f)))
    assert sizes == [4 * i + 1 for i in range(1, 9)]


def test_naming_sizes():
    assert extensions(pairs(2)) == {1}
    for m in range(2, 9):
        assert len(to_cnf(pairs(m))) == 2 ** m and len(name_parts(pairs(m))) == 4 * m + 2


@pytest.mark.parametrize("seed", range(60))
def test_learning_is_correct(seed):
    rng = np.random.default_rng(seed)
    clauses = random_formula(7, int(rng.integers(20, 45)), rng)
    found = learn(clauses)
    assert (found.model is not None) == by_force(clauses)
    if found.model is not None:
        assert not any(negate(x) in found.model for x in found.model) and all(c & found.model for c in clauses)
    for new in found.learned:                                    # todo lo aprendido era consecuencia
        assert dpll(clauses + [frozenset([negate(x)]) for x in new]) is None


def test_learning_skips_what_does_not_matter():
    assert learn(alarm()).learned == [frozenset(["-a", "-d"]), frozenset(["-a"])]
    for k in (1, 2, 4, 6):
        assert conflicts_of_dpll(alarm(k)) == 2 ** (k + 1) and learn(alarm(k)).conflicts == 2


@pytest.mark.parametrize("n", [4, 6, 8])
def test_two_counts_are_expensive(n):
    clauses, stats = two_counts(n), Stats()
    assert dpll(clauses, stats=stats) is None and stats.calls == 2 ** n - 1
    assert learn(clauses).conflicts == conflicts_of_dpll(clauses) == 2 ** (n - 1)


@pytest.mark.parametrize("seed", range(60))
def test_propagation_decides_horn(seed):
    rng = np.random.default_rng(seed)
    clauses = []
    for _ in range(int(rng.integers(5, 14))):
        chosen = rng.choice(list("pqrstu"), size=int(rng.integers(1, 4)), replace=False)
        head = rng.random() < 0.7
        clauses.append(frozenset(("" if head and i == 0 else "-") + str(x) for i, x in enumerate(chosen)))
    assert is_horn(clauses)
    true, broken = forced(clauses)
    assert broken == (not by_force(clauses))
    if not broken:                                               # lo demás, en falso, completa un modelo
        assert all(any(x in true or (x.startswith("-") and x[1:] not in true) for x in c) for c in clauses)


def test_horn_example():
    assert is_horn(RULES) and not is_horn(to_cnf(("or", "n", "s")))
    assert forced(RULES) == (["generador", "combustible", "luz", "refrigeradora"], False)


def test_crates():
    problem = three()
    assert len(astar(problem).steps) == 3
    counts = [sum(len(p.steps) for p in one_goal_at_a_time(problem, order))
              for order in (["sobre(A,B)", "sobre(B,C)"], ["sobre(B,C)", "sobre(A,B)"])]
    assert counts == [5, 7]
    assert [h(problem.start, problem) for h in (h_max, h_plus, h_add)] == [2, 3, 3]
    assert len(reachable(problem)) == 13


@pytest.mark.parametrize("seed", range(40))
def test_relaxed_plan_works_when_nothing_is_deleted(seed):
    problem = random_problem(seed)
    steps = relaxed_plan(problem.start, problem)
    if steps is None:
        assert h_plus(problem.start, problem) == INF
        return
    state = problem.start
    for a in steps:
        assert applicable(state, a)
        state |= a.add
    assert problem.goal <= state
    assert h_plus(problem.start, problem) <= h_relaxed(problem.start, problem) <= h_add(problem.start, problem)


def test_medicine():
    p = medicine()
    assert [h(p.start, p) for h in (h_max, h_plus, h_relaxed, h_add)] == [8, 11, 11, 13] and astar(p).cost == 15
    assert best_way(p.start, p, max)[0]["camion(posta)"] == 5
    rows = real_and_relaxed(p)
    assert all(real <= free for _, real, free in rows) and [len(f) for _, _, f in rows] == [2, 3, 4, 5, 5, 6, 7]


def test_forgotten_delete():
    good, bad = small(), forget(small(), "cargar")
    assert (len(reachable(good)), len(reachable(bad))) == (48, 192)
    assert astar(two_towns(good)).steps is None
    plan = astar(two_towns(bad))
    real = {a.name: a for a in good.actions}
    assert two_towns(good).goal - execute(good.start, [real[a.name] for a in plan.steps]) == {"en(agua,plaza)"}


def test_fuel_is_invisible_to_the_relaxation():
    for units, cost in ((1, INF), (2, INF), (3, 7), (4, 7)):
        p = with_fuel(small(), units)
        assert [h(p.start, p) for h in (h_max, h_plus, h_add)] == [3, 6, 8] and astar(p, h_max).cost == cost
    p = with_fuel(small(), 0)
    assert h_max(p.start, p) == INF


def test_h_max_expands_less_and_works_more():
    out = measure(times_in_pisco(), 3, 20)
    assert out["h_max"]["expanded"] < out["cero"]["expanded"] / 4
    assert out["h_max"]["looked"] > out["cero"]["looked"]
    assert out["h_add"]["looked"] < out["cero"]["looked"] / 5
    assert (out["h_add"]["optimal"], out["relajado"]["optimal"]) == (2, 12)


def test_same_deliveries_as_city_plan():
    from city_plan import SEED, build
    from mundo import load_pisco, shake
    assert build(shake(load_pisco(), SEED), 0) == deliveries(times_in_pisco(), 3, 0)


def test_solved_exercises():
    assert models(WITNESSES) == [{"a": False, "b": True, "c": False}]
    assert entails(to_cnf(WITNESSES), "b")
    p = jerrycan()
    assert [h(p.start, p) for h in (h_max, h_plus, h_add)] == [8, 11, 16] and astar(p).cost == 16


def test_reversing_four_crates():
    tower = crates("ABCD", {"D": "C", "C": "B", "B": "A", "A": "piso"}, {"A": "B", "B": "C", "C": "D"})
    assert len(astar(tower).steps) == 4
