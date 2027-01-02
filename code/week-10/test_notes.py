"""Comprueba lo que afirman las secciones que amplían el capítulo."""

import itertools

import numpy as np
import pytest

from diamond import MATCH, ON_TIME, PHI, PSI, trace, traffic_and_on_time
from draws import one_world
from factors import Work, multiply, sum_out, variable_elimination
from gas import GAS, SEEN
from guided import guided, useful
from joined import CENTER_FIRST, ENDS_FIRST, corner, follow
from landslide import ROAD, by_steps, by_worlds
from margin import RARE, compare, effective_size, estimate, many_weighted
from network import Network, joint_table, query
from route import BLOCKED, HARD_HIT, SEED, by_formula, case, route_network
from sampling import likelihood_weighting, weighted_sample
from segments import beliefs
from sharing import LOOSE, STUCK, TIED, passes, share
from solved import CAREFUL, HASTY, LETTERS, needed, run, without_weights
from test_inference import random_evidence, random_network

T, F = True, False


def test_paths_and_steps_agree():
    assert sum(p for _, _, p in by_worlds()) == pytest.approx(0.312)
    for x, p in by_steps():
        assert p == pytest.approx(query(ROAD, x))


def test_tables_by_hand():
    product = multiply(PHI, PSI)
    assert [int(v) for v in product.rows.values()] == [10, 2, 2, 3, 15, 3, 8, 12]
    assert [int(v) for v in sum_out(product, "y").rows.values()] == [12, 5, 23, 15]


def test_the_match_in_both_orders():
    for order in (["trafico", "lleno"], ["lleno", "trafico"]):
        s = trace(order)
        assert list(s["h"].rows.values()) == pytest.approx([0.276, 0.676])
        assert s["last"].at({"partido": T}) / sum(s["last"].rows.values()) == pytest.approx(query(MATCH, "partido", ON_TIME))
    assert list(trace(["trafico", "lleno"])["g"].rows.values()) == pytest.approx([0.18, 0.50, 0.38, 0.75])
    assert list(trace(["lleno", "trafico"])["g"].rows.values()) == pytest.approx([0.19, 0.62, 0.34, 0.82])


def test_intermediate_factors_of_the_building():
    """g1 es P(fuga | réplica); g2 es P(fuga, alarma)."""
    from by_hand import steps
    s = steps()
    assert s["g1"].rows[(T, T)] == pytest.approx(query(GAS, "fuga", {"replica": T}))
    assert s["g2"].rows[(T,)] == pytest.approx(query(GAS, "fuga", {"alarma": T}) * query(GAS, "alarma"))


def test_joined_variables():
    (p, good), (q, bad) = follow(ENDS_FIRST), follow(CENTER_FIRST)
    assert p == pytest.approx(q)
    assert [2 ** len(s) for _, s in good.steps] == [8, 4, 8, 4, 8, 4]
    assert [2 ** len(s) for _, s in bad.steps] == [128, 64, 32, 16, 8, 4]


def test_the_rest_of_the_grid_only_adds_work():
    assert corner(4).products == 380 and corner(4).biggest == 32
    assert corner(6).products > 5 * corner(4).products


def test_evidence_cuts_the_route():
    """Separadas por la evidencia, una parte de la red no influye aunque sea antepasada."""
    for r, t in itertools.product([T, F], repeat=2):
        assert query(GAS, "llamada", {"fuga": T, "replica": r, "rotura": t}) == pytest.approx(0.7)


def test_one_world_uses_each_row():
    for x, p, u, value in one_world(GAS, np.random.default_rng(0)):
        assert value == (u < p)


def test_weights_by_hand():
    rows = traffic_and_on_time(0, 200)
    table = {(T, T): 0.08, (T, F): 0.32, (F, T): 0.03, (F, F): 0.12}
    assert all(r["weight"] == pytest.approx(table[r["partido"], r["lleno"]]) for r in rows)
    exact = query(MATCH, "partido", {"trafico": T, "tarde": F})
    assert traffic_and_on_time(1, 20_000)[-1]["estimate"] == pytest.approx(exact, abs=0.02)


def test_a_certain_node_turns_weights_into_rejection():
    net, rng = route_network(18), np.random.default_rng(0)
    weights = [weighted_sample(net, {"a18": T}, rng)[1] for _ in range(500)]
    assert set(weights) == {0.0, 1.0}
    _, effective = likelihood_weighting(net, "golpeado", {"a18": T}, 500, np.random.default_rng(0))
    assert effective == pytest.approx(sum(weights))


@pytest.mark.parametrize("seed", range(5))
def test_many_weighted_follows_the_same_distribution(seed):
    rng = np.random.default_rng(seed)
    net = random_network(rng, 5)
    evidence = random_evidence(rng, net, "x0", 0.5)
    values, w = many_weighted(net, evidence, 60_000, rng)
    p, error = estimate(values["x0"], w)
    assert abs(p - query(net, "x0", evidence)) < 4.5 * error + 1e-9
    seen = sum(q for world, q in joint_table(net) if all(world[v] == value for v, value in evidence.items()))
    assert w.mean() == pytest.approx(seen, rel=0.05)


def test_equal_weights_give_the_usual_margin():
    hit = np.array([1, 0, 0, 1, 1.0])
    p, error = estimate(hit, np.full(5, 0.3))
    assert p == pytest.approx(0.6) and error == pytest.approx(np.sqrt(0.6 * 0.4 / 5))
    assert effective_size(np.full(5, 0.3)) == pytest.approx(5)
    assert effective_size(np.array([0.5, 0.5, 0, 0, 0])) == pytest.approx(2)


def test_effective_size_misses_the_question():
    leak, shock, rare = (compare(x, net, e, seeds=200) for x, net, e in
                         (("fuga", GAS, SEEN), ("replica", GAS, SEEN), ("falla", RARE, {"aviso": T})))
    assert leak["by_size"] > 2 * leak["measured"]
    assert shock["by_size"] == pytest.approx(shock["measured"], rel=0.2)
    assert rare["by_size"] < rare["measured"] / 2
    for r in (leak, shock, rare):
        assert r["by_weights"] == pytest.approx(r["measured"], rel=0.25)


def test_guided_sampling():
    _, reports = case(SEED)
    opened, w = guided(reports, 100_000, np.random.default_rng(0))
    p, error = estimate(opened, w)
    exact, seen = by_formula(reports)
    assert abs(p - exact) < 4 * error and w.mean() == pytest.approx(seen, rel=0.01)
    rejection, plain, own = useful(reports)
    assert rejection == pytest.approx(seen)
    assert effective_size(w) / len(w) == pytest.approx(own, rel=0.01)
    few, plain = reports[:6], useful(reports[:6])[1]
    _, w = many_weighted(route_network(6), {f"r{i}": r for i, r in enumerate(few, 1)}, 200_000, np.random.default_rng(0))
    assert effective_size(w) / len(w) == pytest.approx(plain, rel=0.05)


def test_measured_effective_size_is_optimistic():
    """Las muestras que más pesan son las más raras: con 10,000 suelen faltar."""
    _, reports = case(SEED)
    evidence = {f"r{i}": r for i, r in enumerate(reports, 1)}
    sizes = [effective_size(many_weighted(route_network(18), evidence, 10_000, np.random.default_rng(s))[1]) for s in range(60)]
    assert np.median(sizes) > 1.15 * 10_000 * useful(reports)[1]


def test_segments():
    reports = [F, T, F, F, T]
    net, evidence = route_network(5), {f"r{i}": r for i, r in enumerate([F, T, F, F, T], 1)}
    small = Network({x: ps for x, ps in net.parents.items() if x[0] != "a"}, net.cpt)
    each, upto = beliefs(reports)
    assert each == pytest.approx([query(small, f"b{i}", evidence) for i in range(1, 6)])
    assert upto[-1] == pytest.approx(by_formula(reports)[0])
    assert all(a >= b for a, b in zip(upto, upto[1:]))
    # Los tramos comparten el sector: el producto de las partes no es la probabilidad del total.
    assert np.prod([1 - p for p in each]) < upto[-1]


def test_probability_of_an_open_route():
    opened = {h: (1 - b) ** 18 for h, b in BLOCKED.items()}
    assert HARD_HIT * opened[T] + (1 - HARD_HIT) * opened[F] == pytest.approx(0.1052, abs=5e-5)


def test_sharing_keeps_the_target_and_reaches_it():
    for p in (LOOSE, TIED, STUCK):
        for axis in (0, 1):
            assert share(p, p, axis) == pytest.approx(p)
    assert passes(LOOSE, 30)[-1] == pytest.approx(LOOSE, abs=1e-6)
    assert passes(TIED, 50)[-1][0].sum() < 0.45 and passes(TIED, 400)[-1] == pytest.approx(TIED, abs=1e-4)
    assert passes(STUCK, 400)[-1][0].sum() == 0


def test_one_pass_over_the_building():
    """Las tres probabilidades que se calculan a mano en Gibbs sampling."""
    assert query(GAS, "replica", SEEN | {"rotura": F, "fuga": F}) == pytest.approx(0.0280 / 0.04564)
    assert query(GAS, "rotura", SEEN | {"replica": T, "fuga": F}) == pytest.approx(0.120 / 0.813)
    assert query(GAS, "fuga", SEEN | {"replica": T, "rotura": T}) == pytest.approx(0.4116 / 0.4196)


def test_solved_order():
    work = [Work(), Work()]
    a, b = (variable_elimination(LETTERS, "A", {"G": T}, o, w) for o, w in zip((CAREFUL, HASTY), work))
    assert a == pytest.approx(b) == pytest.approx(query(LETTERS, "A", {"G": T}))
    assert [[2 ** len(s) for _, s in w.steps] for w in work] == [[8, 8, 8, 4, 4], [32, 16, 16, 8, 4]]


def test_forgotten_weights():
    assert without_weights("fuga", SEEN, 200_000) == pytest.approx(query(GAS, "fuga"), abs=0.003)
    assert without_weights("llamada", {"rotura": T}, 200_000) == pytest.approx(query(GAS, "llamada", {"rotura": T}), abs=0.006)
    assert query(GAS, "alarma", {"rotura": T}) - without_weights("alarma", {"rotura": T}, 200_000) > 0.05


def test_pilot():
    n = needed(2_000, run("replica", 2_000, 0)[1], 0.02)
    exact = query(GAS, "replica", SEEN)
    runs = [run("replica", n, s) for s in range(200)]
    assert 0.90 <= np.mean([abs(p - exact) <= 1.96 * e for p, e, _ in runs]) <= 0.99
    assert np.mean([1.96 * e for _, e, _ in runs]) == pytest.approx(0.02, rel=0.15)
