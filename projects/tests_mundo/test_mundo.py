import math

import numpy as np
import pytest

from mundo import City, Patrol, SignalModel, generate_city, generate_scenario, load_pisco, shake, simulate_track
from mundo.city import MAX_SPEED
from mundo.emergency import SKILLS

SEEDS = range(20)


@pytest.mark.parametrize("seed", SEEDS)
def test_no_street_beats_max_speed(seed):
    city = generate_city(seed)
    for a, row in enumerate(city.streets):
        for b, t in row.items():
            assert t * MAX_SPEED >= city.distance(a, b) - 1e-9


def test_same_seed_same_city_and_round_trip(tmp_path):
    a, b = generate_city(3), generate_city(3)
    assert a == b and a != generate_city(4)
    a.save(tmp_path / "c.json")
    assert City.load(tmp_path / "c.json") == a


def test_blocked_streets_do_not_exist():
    city = generate_city(1, damage=0.4)
    assert city.blocked
    for a, b in city.blocked:
        assert b not in city.streets[a] and a not in city.streets[b]


def test_route_time():
    city = generate_city(0, damage=0)
    b, t = city.neighbors(0)[0]
    assert city.route_time([0]) == 0 and city.route_time([0, b]) == t
    with pytest.raises(ValueError):
        city.route_time([0, len(city) - 1])


@pytest.mark.parametrize("brigades", [1, 2, 3, 5])
@pytest.mark.parametrize("seed", range(5))
def test_scenario_covers_every_skill(seed, brigades):
    s = generate_scenario(generate_city(seed), seed, brigades=brigades)
    assert set().union(*(b.skills for b in s.brigades)) == set(SKILLS)
    nodes = [b.base for b in s.brigades] + [i.node for i in s.incidents]
    assert len(set(nodes)) == len(nodes)


@pytest.mark.parametrize("seed", range(5))
def test_signal_rows_add_up_to_one(seed):
    city, model = generate_city(seed, 6, 6, damage=0.4), SignalModel()
    for n in range(len(city)):
        assert math.isclose(sum(model.transition(city, n).values()), 1)
        assert math.isclose(sum(model.emission(city, n).values()), 1)


def test_signals_follow_the_model():
    city, model = generate_city(2), SignalModel()
    hits = moves = total = 0
    for seed in range(200):
        track = simulate_track(city, model, 30, seed)
        hits += sum(s == o for s, o in zip(track.states, track.signals))
        total += 30
        for a, b in zip(track.states, track.states[1:]):
            assert b in model.transition(city, a)
    assert abs(hits / total - (0.5 + 0.1 / len(city))) < 0.03


def test_patrol_is_a_valid_mdp():
    city = generate_city(5, 6, 6)
    mdp = Patrol(city, goal=35, danger=frozenset({14}))
    assert mdp.actions(35) == []
    for s in mdp.states:
        for a in mdp.actions(s):
            rows = mdp.transitions(s, a)
            assert math.isclose(sum(p for p, _, _ in rows), 1)
            assert len({n for _, n, _ in rows}) == len(rows)


def test_patrol_step_matches_transitions():
    mdp = Patrol(generate_city(5, 6, 6), goal=35)
    s = next(s for s in mdp.states if len(mdp.actions(s)) >= 3)
    a = mdp.actions(s)[0]
    rng = np.random.default_rng(0)
    n = 5000
    got = sum(mdp.step(s, a, rng)[0] == a for _ in range(n)) / n
    assert abs(got - 0.8) < 0.03


def reachable(city, start):
    seen, stack = {start}, [start]
    while stack:
        for b, _ in city.neighbors(stack.pop()):
            if b not in seen:
                seen.add(b)
                stack.append(b)
    return seen


def test_pisco_is_connected_and_respects_max_speed():
    city = load_pisco()
    assert len(reachable(city, 0)) == len(city)
    for a, row in enumerate(city.streets):
        assert a not in row
        for b, t in row.items():
            assert t * MAX_SPEED >= city.distance(a, b) - 1e-9
    assert len(city.places_of("hospital")) == 2 and len(city.places_of("bomberos")) == 1


@pytest.mark.parametrize("seed", range(10))
def test_shake_only_makes_things_worse(seed):
    before = load_pisco()
    after = shake(before, seed)
    assert after == shake(before, seed)
    share = len(after.blocked) / len({frozenset((a, b)) for a, r in enumerate(before.streets) for b in r})
    assert 0.08 < share < 0.35
    for a, row in enumerate(after.streets):
        for b, t in row.items():
            assert t >= before.streets[a][b] and (min(a, b), max(a, b)) not in after.blocked


def test_pisco_brigades_wait_at_real_places():
    city = shake(load_pisco(), 1)
    s = generate_scenario(city, 1, incidents=12, brigades=4)
    known = {p.node for p in city.places}
    assert all(b.base in known for b in s.brigades)


def test_pisco_round_trip(tmp_path):
    city = shake(load_pisco(), 2)
    city.save(tmp_path / "p.json")
    assert City.load(tmp_path / "p.json") == city
