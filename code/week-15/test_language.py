"""Pruebas de los programas de la semana."""

import itertools

import numpy as np
import pytest

from agent import CALLS, CAPACITY, SKILLS, propose, solve, verify
from attention import K, Q, V, attention, softmax
from ngram import TOY, Bigram, perplexity
from reports import PLACES, VOCABULARY, encode, generate, keeps_the_rule, trained, transformer_probabilities
from sampling import SCORES, with_temperature
from transformer import forward, loss_and_gradients, new_params


@pytest.mark.parametrize("k", [0.1, 1])
def test_bigram_rows_are_distributions(k):
    model = Bigram(TOY, sorted({w for s in TOY for w in s}), k)
    assert np.allclose(model.P.sum(axis=1), 1) and (model.P > 0).all()


def test_bigram_probability_by_counting():
    model = Bigram(TOY, sorted({w for s in TOY for w in s}))
    text = [w for s in TOY for w in [".", *s][:-1]]
    after = [w for s in TOY for w in s]
    for a, b in itertools.product(model.words, repeat=2):
        times = sum(x == a and y == b for x, y in zip(text, after))
        assert model.P[model.index[a], model.index[b]] == pytest.approx(times / max(text.count(a), 1))


def test_perplexity_of_equal_options():
    assert perplexity(np.full(7, 1 / 20)) == pytest.approx(20)
    assert perplexity(np.array([0.5, 0.0])) == np.inf


def slow_attention(Q, K, V):
    out = []
    for t in range(len(Q)):
        e = [np.exp(sum(Q[t] * K[s]) / len(K[0]) ** 0.5) for s in range(t + 1)]
        out.append(sum(e[s] / sum(e) * V[s] for s in range(t + 1)))
    return np.array(out)


def test_attention_matches_loops():
    rng = np.random.default_rng(0)
    assert np.allclose(attention(Q, K, V)[0], slow_attention(Q, K, V))
    q, k, v = rng.normal(size=(3, 9, 5))
    assert np.allclose(attention(q, k, v)[0], slow_attention(q, k, v))


def test_transformer_uses_the_same_attention_and_does_not_look_ahead():
    rng = np.random.default_rng(1)
    p = new_params(9, 8, 6, rng)
    ids = rng.integers(9, size=(1, 7))
    P, c = forward(p, ids)
    assert np.allclose(c["A"][0], attention(c["q"][0], c["k"][0], c["v"][0])[1])
    other = ids.copy()
    other[0, 4:] = (other[0, 4:] + 1) % 9
    assert np.allclose(forward(p, other)[0][0, :4], P[0, :4]) and not np.allclose(forward(p, other)[0][0, 4:], P[0, 4:])


def test_transformer_gradient():
    rng = np.random.default_rng(2)
    p = new_params(6, 5, 4, rng)
    ids, targets = rng.integers(6, size=(2, 3, 5))
    use = np.ones_like(ids)
    use[0, 3:] = 0
    _, g = loss_and_gradients(p, ids, targets, use)
    for name, value in p.items():
        for i in np.ndindex(value.shape):
            old, h = value[i], 1e-5
            value[i] = old + h
            up = loss_and_gradients(p, ids, targets, use)[0]
            value[i] = old - h
            down = loss_and_gradients(p, ids, targets, use)[0]
            value[i] = old
            assert g[name][i] == pytest.approx((up - down) / (2 * h), abs=1e-7), name


def test_transformer_keeps_the_rule_on_new_reports():
    bigram, params, _, train_set, test_set = trained()
    assert not any(s in train_set for s in test_set)
    assert perplexity(transformer_probabilities(params, test_set)) < perplexity(np.concatenate([bigram.probabilities(s) for s in test_set]))
    rng = np.random.default_rng(5)
    assert np.mean([keeps_the_rule(generate(params, rng)) for _ in range(100)]) > 0.9
    assert np.mean([keeps_the_rule(bigram.generate(rng)) for _ in range(100)]) < 0.35


def test_encode_shifts_one_word():
    ids, targets, use = encode([["la", "brigada", "."], ["la", "."]])
    words = np.array(VOCABULARY)
    assert list(words[ids[0]]) == [".", "la", "brigada"] and list(words[targets[0]]) == ["la", "brigada", "."]
    assert use.tolist() == [[1, 1, 1], [1, 1, 0]]
    assert len(PLACES) == 6


def test_temperature():
    assert np.allclose(with_temperature(SCORES, 1), softmax(SCORES))
    p = softmax(SCORES)
    for T in (0.25, 2.0):
        assert np.allclose(with_temperature(SCORES, T), p ** (1 / T) / (p ** (1 / T)).sum())


def test_verifier_against_all_plans():
    good = 0
    for choice in itertools.product([*SKILLS, "oeste"], repeat=len(CALLS)):
        plan = dict(zip(CALLS, choice))
        fits = "oeste" not in choice and all(CALLS[c][0] in SKILLS[b] for c, b in plan.items()) and all(
            sum(CALLS[c][1] for c in plan if plan[c] == b) <= CAPACITY for b in SKILLS)
        assert (verify(plan) == []) == fits
        good += fits
    assert good > 0
    assert verify({}) and verify({**plan, "meteorito": "sur"})


def test_agent_only_returns_verified_plans():
    rng = np.random.default_rng(0)
    for _ in range(200):
        plan, attempts = solve(rng, 3)
        assert attempts <= 3 and (plan is None or verify(plan) == [])
    assert any(verify(propose(rng)) for _ in range(50))
