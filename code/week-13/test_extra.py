"""Lo que afirma el capítulo sobre retornos, dos tablas, learning rates, features e inestabilidad."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from cliff import ravine
from counts import tries
from instability import weights
from learn import GAMMA
from maximum import biased_maximum
from rates import RATES, estimates
from returns import by_hand, first_targets, replay
from risk import fall_probability, route_policy
from transfer import follow, make_map, matrix, train
from twotables import SCRIPT, updates
from world import World, exact_q

SOLUTION = Path(__file__).parent / "solution" / "generalize.py"


def test_returns_and_steps_by_hand():
    (_, returns, full, targets, td), (_, _, full2, targets2, td2) = by_hand(2)
    assert np.allclose(returns, [2.68, 5.2, 8]) and np.allclose(full, [1.34, 2.6, 4])
    assert np.allclose(targets, [-2, -2, 8]) and np.allclose(td, [-1, -1, 4])
    assert np.allclose(full2, [2.01, 3.9, 6]) and np.allclose(targets2, [-2.9, 1.6, 8]) and np.allclose(td2, [-1.95, 0.3, 6])


def test_the_same_log_gives_two_answers():
    full, td = replay(500)
    assert full["cruce"] == pytest.approx(6.25) and td["cruce"] == pytest.approx(6.25)
    assert full["loma"] == pytest.approx(-5.5) and td["loma"] == pytest.approx(-1 + 0.9 * 6.25)


def test_bias_and_spread_of_the_targets():
    world = World()
    Q = exact_q(world, GAMMA)
    V = np.where(world.ends, 0.0, Q.max(axis=1))
    full, step = first_targets(world, Q.argmax(axis=1), V, 20000, np.random.default_rng(3))
    assert full.mean() == pytest.approx(V[world.start], abs=0.2) and step.mean() == pytest.approx(V[world.start], abs=0.05)
    assert full.std() > 4 * step.std()


def test_model_pairs():
    assert tries(World(), 500, np.random.default_rng(0)).sum() == 500


def test_two_tables_share_everything_but_one_target():
    rows = updates(SCRIPT)
    for _, _, _, _, _, Q, S in rows:
        assert np.allclose(Q[1:], S[1:])
    assert np.allclose([r[5][0] for r in rows[::2]], [-0.5, 1.5, 2.5, 4.125])
    assert np.allclose([r[6][0] for r in rows[::2]], [-0.5, -0.75, 1.375, -4.3125])


def test_learning_rates():
    last = {name: np.array([estimates(rate, 1000, np.random.default_rng(s))[-1] for s in range(300)]) for name, rate in RATES.items()}
    assert last["fijo en 0.2"].std() == pytest.approx(4 * np.sqrt(0.2 / 1.8), rel=0.15)
    assert abs(last["n^-0.7"] - 7).mean() < 0.4
    assert last["1/(n+1)^2"].mean() == pytest.approx(3.5, abs=0.3)  # se queda a mitad de camino


def test_the_maximum_is_optimistic():
    one, two = biased_maximum(4, 5, 20000, np.random.default_rng(1))
    assert one > 0.25 and abs(two) < 0.02


def test_falls_at_the_edge():
    world = ravine()
    edge, above = (fall_probability(world, route_policy(world, row)) for row in (2, 1))
    assert edge == pytest.approx(0.174, abs=0.002) and above == pytest.approx(0.033, abs=0.002)


def test_unstable_only_with_the_three_together():
    assert np.allclose(weights("tres juntas", 50), 1.09 ** np.arange(51))
    assert np.allclose(weights("on-policy", 50), (1.09 * 0.6) ** np.arange(51))
    assert np.allclose(weights("retorno real", 50), 0.9 ** np.arange(51))
    assert weights("tabla", 200)[-1] == pytest.approx(1.9)


def test_features_avoid_slides_never_seen():
    """En mapas nuevos la tabla cae muchas veces; las features, ninguna, lleguen o no."""
    maps = [make_map(np.random.default_rng(5000 + i)) for i in range(60)]
    for seed in range(4):
        _, table, W, _ = train(seed)
        assert all(follow(w, (matrix(w) @ W.T).argmax(axis=1))[0] != "derrumbe" for w in maps)
        assert sum(follow(w, table)[0] == "derrumbe" for w in maps) > 20
    assert make_map(np.random.default_rng(0), 0).rows[3] == "." * 8


def test_shared_feature_settles_at_the_weighted_average():
    """Ejercicio resuelto 3: dos celdas que se ven iguales, una visitada el triple."""
    rng, v, history = np.random.default_rng(0), 0.0, []
    for _ in range(40000):
        v += 0.01 * ((10 if rng.random() < 0.75 else 2) - v)
        history.append(v)
    assert np.mean(history[2000:]) == pytest.approx(8, abs=0.1)


@pytest.mark.skipif(not SOLUTION.exists(), reason="solo con la solución")
def test_weights_by_hand():
    """Los pesos de la cuenta a mano del capítulo."""
    spec = importlib.util.spec_from_file_location("trace_generalize", SOLUTION)
    lab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab)
    W, start, edge = np.zeros((1, 3)), np.array([1, 1, 0.0]), np.array([1, 6 / 7, 1])
    lab.linear_update(W, start, 0, -1.0, edge, False, 0.1, 0.9)
    assert np.allclose(W, [[-0.1, -0.1, 0]])
    lab.linear_update(W, edge, 0, -21.0, edge, True, 0.1, 0.9)
    assert np.allclose(W, [[-2.1814, -1.8841, -2.0814]], atol=1e-4)
