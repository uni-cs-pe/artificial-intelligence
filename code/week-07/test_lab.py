"""Pruebas del laboratorio. Revisa solution/ si existe; si no, lab/."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from logic import entails_by_table, models, to_cnf
from planning import Action, Problem, astar, execute

HERE = Path(__file__).parent
FOLDER = "solution" if (HERE / "solution" / "planner.py").exists() else "lab"


def load(folder):
    spec = importlib.util.spec_from_file_location(f"{folder}_planner", HERE / folder / "planner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lab = load(FOLDER)


def action(name, pre="", add="", delete=""):
    return Action(name, frozenset(pre), frozenset(add), frozenset(delete))


@pytest.mark.parametrize("seed", range(30))
def test_ask(seed):
    rng = np.random.default_rng(seed)
    kb = ("and", *(("or", *(x if rng.random() < 0.5 else ("not", x)
                            for x in rng.choice(list("pqr"), size=int(rng.integers(1, 3)), replace=False)))
                   for _ in range(int(rng.integers(2, 6)))))
    if not models(kb):
        expected = "contradicción"
    elif entails_by_table(kb, "p"):
        expected = "sí"
    elif entails_by_table(kb, ("not", "p")):
        expected = "no"
    else:
        expected = "no se sabe"
    opposite = {"sí": "no", "no": "sí"}.get(expected, expected)
    assert lab.ask(to_cnf(kb), "p") == expected
    assert lab.ask(to_cnf(kb), "-p") == opposite


def test_relevant():
    goal = frozenset("ab")
    assert lab.relevant(goal, action("aporta", "c", "a"))
    assert not lab.relevant(goal, action("no aporta", "c", "d"))
    assert not lab.relevant(goal, action("borra lo que se busca", "c", "a", "b"))
    assert lab.relevant(goal, action("borra otra cosa", "c", "a", "c"))


def test_regress():
    assert lab.regress(frozenset("ab"), action("x", "c", "a", "c")) == frozenset("bc")
    assert lab.regress(frozenset("ab"), action("x", "a", "b")) == frozenset("a")


@pytest.mark.parametrize("seed", range(40))
def test_backward_search_matches_forward(seed):
    rng = np.random.default_rng(seed)

    def some(k):
        return frozenset(str(x) for x in rng.choice(list("abcdefg"), size=int(rng.integers(1, k + 1)), replace=False))

    actions = []
    for i in range(9):
        plus = some(2)
        actions.append(Action(f"a{i}", some(2), plus, some(2) - plus))
    problem = Problem(some(2), some(3), tuple(actions))
    plan, expected = lab.backward_search(problem), astar(problem)
    assert plan.cost == expected.cost
    if plan.steps is None:
        assert expected.steps is None
    else:
        assert len(plan.steps) == plan.cost
        assert problem.goal <= execute(problem.start, plan.steps)


ROADS = [("h", "a"), ("a", "b"), ("b", "c")]


def rescue(debris=(), patients=None, machine="b"):
    return lab.rescue_problem(ROADS, list(debris), {"maquina": machine, "ambulancia": "h"},
                              patients or {"ana": "b"}, "h")


def test_rescue_with_open_roads():
    problem = rescue()
    assert {"en(maquina,b)", "en(ambulancia,h)", "en(ana,b)", "vacia", "libre(a,h)", "libre(h,a)"} <= problem.start
    assert problem.goal == {"en(ana,h)"}
    assert astar(problem).cost == 6                      # ir 2, subir, ir 2, bajar


def test_rescue_needs_the_machine():
    assert astar(rescue([("a", "b")])).cost == 7          # despejar desde b no exige moverse
    assert astar(rescue([("b", "a")])).cost == 7
    assert astar(rescue([("h", "a")])).cost == 8          # la máquina va antes hasta a
    assert astar(rescue([("h", "a"), ("a", "b")])).cost == 9


def test_ambulance_carries_one_patient_at_a_time():
    problem = rescue(patients={"ana": "b", "luis": "b"})
    plan = astar(problem)
    assert plan.cost == 12
    state, aboard = problem.start, 0
    for step in plan.steps:
        state = execute(state, [step])
        aboard = sum(f.startswith("abordo") for f in state)
        assert aboard <= 1 and ("vacia" in state) == (aboard == 0)


def test_backward_search_on_a_rescue():
    problem = rescue([("h", "a")])
    plan = lab.backward_search(problem)
    assert plan.cost == 8 and problem.goal <= execute(problem.start, plan.steps)


def test_impossible_rescue():
    for goal in ("en(ambulancia,a) en(ambulancia,b)", "en(ana,a) abordo(ana)", "abordo(ana) abordo(luis)",
                 "abordo(ana) vacia"):
        assert lab.impossible_rescue(frozenset(goal.split())), goal
    for goal in ("en(ambulancia,a) en(maquina,a)", "en(ana,a) abordo(luis)", "vacia en(ana,a)", "libre(a,b) libre(b,a)"):
        assert not lab.impossible_rescue(frozenset(goal.split())), goal


def test_pruning_keeps_the_best_plan_and_expands_less():
    problem = rescue([("h", "a"), ("a", "b")])
    a, b = lab.backward_search(problem), lab.backward_search(problem, lab.impossible_rescue)
    assert a.cost == b.cost == 9 and b.expanded < a.expanded
    assert problem.goal <= execute(problem.start, b.steps)


@pytest.mark.skipif(FOLDER == "lab", reason="solo con la solución")
def test_starter_is_unfinished():
    starter = load("lab")
    with pytest.raises(NotImplementedError):
        starter.ask([frozenset(["p"])], "p")
