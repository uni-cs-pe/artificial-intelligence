import itertools

import numpy as np
import pytest

import bridge
from logic import entails_by_table, holds, models, negate, symbols, to_cnf
from random_sat import random_formula
from sat import dpll, entails
from small_sat import CLAUSES


def random_tree(rng, depth):
    if depth == 0 or rng.random() < 0.2:
        return "pqrs"[rng.integers(4)]
    op = ("not", "and", "or", "implies", "iff")[rng.integers(5)]
    return (op, *(random_tree(rng, depth - 1) for _ in range(1 if op == "not" else 2)))


def satisfied(clauses, model):
    return all(any(model[x.lstrip("-")] != x.startswith("-") for x in c) for c in clauses)


def by_force(clauses):
    names = sorted({x.lstrip("-") for c in clauses for x in c})
    return any(satisfied(clauses, dict(zip(names, row))) for row in itertools.product([True, False], repeat=len(names)))


@pytest.mark.parametrize("seed", range(40))
def test_cnf_is_equivalent(seed):
    f = random_tree(np.random.default_rng(seed), 3)
    clauses = to_cnf(f)
    for row in itertools.product([True, False], repeat=4):
        model = dict(zip("pqrs", row))
        assert holds(f, model) == satisfied(clauses, model)


@pytest.mark.parametrize("simplify", [True, False])
@pytest.mark.parametrize("seed", range(40))
def test_dpll_matches_truth_table(seed, simplify):
    rng = np.random.default_rng(seed)
    clauses = random_formula(7, int(rng.integers(20, 45)), rng)
    found = dpll(clauses, simplify)
    assert (found is not None) == by_force(clauses)
    if found is not None:
        assert not any(negate(x) in found for x in found)
        assert all(c & found for c in clauses)


@pytest.mark.parametrize("seed", range(40))
def test_refutation_matches_definition(seed):
    rng = np.random.default_rng(100 + seed)
    kb, query = random_tree(rng, 3), random_tree(rng, 2)
    assert entails(to_cnf(kb), query) == entails_by_table(kb, query)


def test_contradiction_entails_everything():
    kb = [frozenset(["p"]), frozenset(["-p"])]
    assert entails(kb, "q") and entails(kb, ("not", "q"))


def test_chapter_examples():
    assert symbols(bridge.KB) == list("cknrs") and len(models(bridge.KB)) == 1
    assert entails(to_cnf(bridge.KB), "k")
    assert not entails(to_cnf(("and", *bridge.RULES)), "k")
    assert dpll(CLAUSES) == {"-a", "-b", "-c", "d", "-e"}
