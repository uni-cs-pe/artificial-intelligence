"""Partes de brigada inventados: un bigrama contra un transformer diminuto.

Las oraciones salen de una gramática. Todas cumplen una regla que ninguna
palabra vecina delata: la brigada vuelve al mismo lugar del que salió.
"""

from functools import cache

import numpy as np

from ngram import END, Bigram, perplexity
from transformer import forward, new_params, train

PLACES = ["hospital", "colegio", "estadio", "albergue", "mercado", "puerto"]
WHEN = [[], ["de", "noche"], ["muy", "temprano"], ["hoy"]]
LOAD = [[], ["con", "agua"], ["con", "mantas"], ["con", "agua", "y", "mantas"]]
VOCABULARY = sorted({END, "la", "brigada", "norte", "sur", "salió", "del", "volvió", "al", "y", *PLACES,
                     *(w for part in WHEN + LOAD for w in part)})
INDEX = {w: i for i, w in enumerate(VOCABULARY)}


def report(rng: np.random.Generator) -> list[str]:
    def pick(options):
        return options[rng.integers(len(options))]

    place = pick(PLACES)
    return ["la", "brigada", pick(["norte", "sur"]), "salió", "del", place, *pick(LOAD), *pick(WHEN),
            "y", "volvió", "al", place, *pick(WHEN), END]


def encode(sentences: list[list[str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(entradas, objetivos, uso): en cada posición, el objetivo es la palabra siguiente."""
    length = max(map(len, sentences))
    ids, targets, use = (np.zeros((len(sentences), length), dtype=int) for _ in range(3))
    for row, sentence in enumerate(sentences):
        coded = [INDEX[w] for w in [END, *sentence]]
        ids[row, :len(sentence)] = coded[:-1]
        targets[row, :len(sentence)] = coded[1:]
        use[row, :len(sentence)] = 1
    return ids, targets, use


def keeps_the_rule(sentence: list[str]) -> bool:
    """¿Volvió al lugar del que salió?"""
    if "del" not in sentence[:-1] or "al" not in sentence[:-1]:
        return False
    return sentence[sentence.index("del") + 1] == sentence[sentence.index("al") + 1]


@cache
def trained(steps: int = 600):
    """Los datos y los dos modelos entrenados. Se calcula una vez por corrida."""
    rng = np.random.default_rng(15)
    train_set = [report(rng) for _ in range(400)]
    test_set = []
    while len(test_set) < 200:  # solo partes que no están en el entrenamiento
        s = report(rng)
        if s not in train_set and s not in test_set:
            test_set.append(s)
    bigram = Bigram(train_set, VOCABULARY, k=0.01)
    params = new_params(len(VOCABULARY), 20, 24, rng)
    losses = train(params, *encode(train_set), steps, rng)
    return bigram, params, losses, train_set, test_set


def transformer_probabilities(params, sentences) -> np.ndarray:
    ids, targets, use = encode(sentences)
    P = forward(params, ids)[0]
    rows, cols = np.indices(ids.shape)
    return P[rows, cols, targets][use == 1]


def generate(params, rng: np.random.Generator, limit: int = 19) -> list[str]:
    ids = [INDEX[END]]
    while len(ids) <= limit and (len(ids) == 1 or ids[-1] != INDEX[END]):
        ids.append(int(rng.choice(len(VOCABULARY), p=forward(params, np.array([ids]))[0][0, -1])))
    return [VOCABULARY[i] for i in ids[1:]]


def main() -> None:
    bigram, params, losses, train_set, test_set = trained()
    print("Vocabulario:", len(VOCABULARY), "palabras. Parámetros del transformer:", sum(v.size for v in params.values()))
    print("Un parte de prueba:", " ".join(test_set[0]))
    p2 = np.concatenate([bigram.probabilities(s) for s in test_set])
    pt = transformer_probabilities(params, test_set)
    after_al = np.concatenate([[a == "al" for a in [END, *s[:-1]]] for s in test_set])
    print(f"{'':12} {'perplejidad':>12} {'solo después de «al»':>22} {'cumplen la regla':>17}")
    for name, p, make in (("bigrama", p2, bigram.generate), ("transformer", pt, lambda r: generate(params, r))):
        rng = np.random.default_rng(1)
        good = np.mean([keeps_the_rule(make(rng)) for _ in range(300)])
        print(f"{name:12} {perplexity(p):12.2f} {perplexity(p[after_al]):22.2f} {100 * good:16.0f}%")
    rng = np.random.default_rng(3)
    print("El bigrama escribe:")
    for _ in range(3):
        print("  ", " ".join(bigram.generate(rng)))
    print("El transformer escribe:")
    for _ in range(3):
        print("  ", " ".join(generate(params, rng)))
    sentence = "la brigada sur salió del mercado con agua y volvió al".split()
    P, inside = forward(params, np.array([[INDEX[w] for w in [END, *sentence]]]))
    print("Peso que «al» le da a cada palabra anterior:")
    print("  ", "  ".join(f"{w} {a:.2f}" for w, a in zip([END, *sentence], inside["A"][0, -1])))
    best = np.argsort(-P[0, -1])[:3]
    print("Siguiente:", "  ".join(f"{VOCABULARY[i]} {P[0, -1, i]:.3f}" for i in best))


if __name__ == "__main__":
    main()
