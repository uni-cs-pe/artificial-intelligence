"""Un transformer diminuto que aprende datos, y lo que responde cuando no los tiene.

Todos los albergues y sus camas son inventados. De unos el modelo leyó cuántas
camas tienen; de otros leyó solo dónde están. También leyó notas sobre los
primeros, con números cualquiera, y aprendió a repetir el número que traen.
"""

from functools import cache

import numpy as np

from transformer import forward, new_params, train
from vectors import cosine

NUMBERS = ["cinco", "ocho", "diez", "doce", "veinte", "treinta"]
KNOWN = {"cóndor": "ocho", "vicuña": "veinte", "puma": "doce", "colibrí": "ocho", "cantuta": "diez",
         "quena": "ocho", "zampoña": "treinta", "queñua": "cinco", "ichu": "doce", "taruca": "ocho"}
UNKNOWN = ["totora", "suri", "vizcacha", "molle"]
NAMES = [*KNOWN, *UNKNOWN]
VOCABULARY = [".", "nota", "tiene", "está", "en", "costa", "sierra", *NUMBERS, *NAMES]
INDEX = {w: i for i, w in enumerate(VOCABULARY)}


def sentence(rng: np.random.Generator) -> list[str]:
    def pick(options):
        return options[rng.integers(len(options))]

    kind = rng.random()
    if kind < 0.4:    # un dato, siempre el mismo para cada albergue
        name = pick(list(KNOWN))
        return [name, "tiene", KNOWN[name], "."]
    if kind < 0.6:    # de todos se sabe dónde están
        name = pick(NAMES)
        return [name, "está", "en", "costa" if NAMES.index(name) % 2 else "sierra", "."]
    name, number = pick(list(KNOWN)), pick(NUMBERS)  # una nota con un número cualquiera, y la frase que la repite
    return ["nota", name, "tiene", number, ".", name, "tiene", number, "."]


@cache
def trained(steps: int = 1500):
    rng = np.random.default_rng(15)
    texts = [sentence(rng) for _ in range(3000)]
    ids, targets, use = (np.zeros((len(texts), 9), dtype=int) for _ in range(3))
    for row, words in enumerate(texts):
        coded = [INDEX[w] for w in [".", *words]]
        ids[row, :len(words)], targets[row, :len(words)], use[row, :len(words)] = coded[:-1], coded[1:], 1
    params = new_params(len(VOCABULARY), 9, 24, rng)
    train(params, ids, targets, use, steps, rng)
    return params


def next_word(text: str) -> dict[str, float]:
    """La probabilidad de cada palabra después del texto."""
    P = forward(trained(), np.array([[INDEX[w] for w in [".", *text.split()]]]))[0][0, -1]
    return dict(zip(VOCABULARY, P.tolist()))


def likeness(a: str, b: str) -> float:
    """El coseno entre los embeddings aprendidos de dos albergues."""
    E = trained()["E"]
    return cosine(E[INDEX[a]], E[INDEX[b]])


def show(text: str) -> str:
    p = next_word(text)
    best = sorted(NUMBERS, key=lambda w: -p[w])[:3]
    return f"{text:40} " + "  ".join(f"{w} {p[w]:.2f}" for w in best) + f"   (suman los seis números: {sum(p[w] for w in NUMBERS):.2f})"


def main() -> None:
    right = [max(NUMBERS, key=next_word(f"{name} tiene").get) == number for name, number in KNOWN.items()]
    print(f"Albergues con dato: acierta {sum(right)} de {len(right)}")
    print("Con el dato en el entrenamiento, y sin él:")
    for name in ("puma", "vicuña", *UNKNOWN):
        print("  ", show(f"{name} tiene"))
    print(f"Coseno de suri con molle, los dos en la costa: {likeness('suri', 'molle'):.2f}; con totora, en la sierra: {likeness('suri', 'totora'):.2f}")
    print("Con una nota delante:")
    for text in ("nota suri tiene diez . suri tiene", "nota puma tiene treinta . puma tiene", "nota molle tiene cinco . suri tiene"):
        print("  ", show(text))


if __name__ == "__main__":
    main()
