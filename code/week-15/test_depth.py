"""Pruebas de los programas que amplían el capítulo."""

import numpy as np
import pytest

from agent import verify
from attention import attention, softmax
from block import through_layers, train_without
from decoding import VALID, compare, top_k, top_p, warm
from facts import KNOWN, NUMBERS, UNKNOWN, likeness, next_word
from lookup import KEYS, PLACE, TIME, VALUES, ask, last_mix
from loop import corrects, independent, insists, run
from permissions import REPORTS, allowed, checked, obedient_model
from pieces import CORPUS, END, learn, merge, split
from preferences import CORRECT_BUT_UNSURE, WRONG_BUT_SURE, compare as judge, fit
from reports import PLACES, keeps_the_rule, report
from sampling import SCORES, with_temperature
from vectors import CORPUS as SENTENCES, context_vectors, cosine


def test_merges_never_lose_letters_and_split_repeats_the_corpus():
    rules, states = learn(CORPUS, 6)
    for state in states:
        assert ["".join(w) for w in state] == [w + END for w in CORPUS]
    assert [split(w, rules) for w in CORPUS] == list(states[-1])
    assert "".join(split("llegada", rules)) == "llegada" + END
    assert merge(("a", "a", "a"), ("a", "a")) == ("aa", "a")


def test_words_with_the_same_neighbours_point_the_same_way():
    words, counts = context_vectors(SENTENCES)
    row = lambda w: counts[words.index(w)]
    assert np.array_equal(counts, counts.T)
    assert cosine(row("hospital"), row("clínica")) > 0.8 > 0.6 > cosine(row("hospital"), row("mantas"))


def test_one_query_is_one_row_of_attention():
    for q in (PLACE, TIME):
        steps = ask(q, KEYS, VALUES)
        mix, weights = attention(q[None], KEYS, VALUES, causal=False)
        assert np.allclose(steps["mix"], mix[0]) and np.allclose(steps["weights"], weights[0])
    assert ask(PLACE, KEYS, VALUES)["weights"].argmax() == 1 and ask(TIME, KEYS, VALUES)["weights"].argmax() == 3


def test_order_matters_only_with_position():
    rng = np.random.default_rng(0)
    E, position = rng.normal(size=(5, 4)), rng.normal(size=(5, 4))
    a, b = "del hospital al colegio .".split(), "del colegio al hospital .".split()
    assert np.allclose(last_mix(a, E, None), last_mix(b, E, None))
    assert not np.allclose(last_mix(a, E, position), last_mix(b, E, position))


def test_without_attention_the_rule_is_not_learned():
    assert train_without("V")[1][-1][1] > 5
    assert train_without("W2")[1][-1][1] < 1.5


def test_residual_keeps_the_gradient_alive():
    assert through_layers(32, False)[1] < 0.2 < 1 < through_layers(32, True)[1]


def test_truncated_choices():
    p = softmax(SCORES)
    assert np.allclose(top_k(p, 4), p) and np.allclose(top_p(p, 1.0), p)
    assert np.count_nonzero(top_p(p, 0.8)) == 2 and np.count_nonzero(top_p(p, 0.5)) == 1
    assert np.allclose(warm(2.0)(p), with_temperature(SCORES, 2.0))


def test_valid_reports_and_decoding():
    rng = np.random.default_rng(0)
    assert len(VALID) == 768 and all(tuple(report(rng)) in VALID for _ in range(200))
    assert all(keeps_the_rule(list(s)) for s in VALID) and len({s[5] for s in VALID}) == len(PLACES)
    made = compare(100)
    assert made["la más probable"][1] <= 1
    assert made["T = 0.5"][0] > made["T = 2"][0] > made["T = 3"][0]


def test_facts():
    for name, number in KNOWN.items():
        assert next_word(f"{name} tiene")[number] > 0.9
    for name in UNKNOWN:  # no tiene el dato y responde igual con un número
        assert sum(next_word(f"{name} tiene")[w] for w in NUMBERS) > 0.8
    assert likeness("suri", "molle") > likeness("suri", "totora") + 0.2  # solo leyó dónde están
    assert next_word("nota puma tiene treinta . puma tiene")["treinta"] > 0.9
    assert next_word("nota molle tiene cinco . suri tiene")["cinco"] > 0.9


def test_loop_returns_only_verified_plans_and_keeps_the_text():
    rng = np.random.default_rng(1)
    for model in (independent, corrects, insists):
        for _ in range(100):
            plan, text = run(model, rng, 3)
            assert plan is None or verify(plan) == []
            assert sum(t.startswith("PROPUESTA") for t in text) == sum(t.startswith("RECHAZO") for t in text) + (plan is not None)
    rates = [np.mean([run(m, rng, 3)[0] is not None for _ in range(2000)]) for m in (corrects, independent, insists)]
    assert rates[0] > rates[1] > rates[2]


def test_guards():
    actions = {name: obedient_model(text) for name, text in REPORTS.items()}
    assert not checked(actions["informe honesto"]) and not checked(actions["mentira posible"])
    assert allowed(actions["otra acción"]) and not allowed(actions["cantidad absurda"])
    assert checked(actions["cantidad absurda"]) and checked(actions["lugar inventado"])


@pytest.mark.parametrize(("can_check", "wins"), [(0.9, True), (0.3, False)])
def test_reward_follows_the_judges(can_check, wins):
    w = fit(*judge(4000, can_check, np.random.default_rng(2)))
    assert (w @ CORRECT_BUT_UNSURE > w @ WRONG_BUT_SURE) == wins
