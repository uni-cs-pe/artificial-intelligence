"""Maneras de elegir la palabra siguiente, comparadas en el mismo transformer."""

import itertools

import numpy as np

from attention import softmax
from ngram import END
from reports import INDEX, LOAD, PLACES, VOCABULARY, WHEN, trained
from sampling import SCORES, WORDS
from transformer import forward

# Todos los partes que la gramática puede producir: con ellos se sabe si un texto es correcto.
VALID = {tuple(["la", "brigada", side, "salió", "del", place, *load, *when, "y", "volvió", "al", place, *again, END])
         for side, place, load, when, again in itertools.product(["norte", "sur"], PLACES, LOAD, WHEN, WHEN)}


def top_k(p: np.ndarray, k: int) -> np.ndarray:
    """Solo las k más probables, repartiendo entre ellas toda la probabilidad."""
    keep = np.zeros_like(p)
    best = np.argsort(-p, kind="stable")[:k]
    keep[best] = p[best]
    return keep / keep.sum()


def top_p(p: np.ndarray, mass: float) -> np.ndarray:
    """Las más probables, hasta que juntas lleguen a `mass`."""
    order = np.argsort(-p, kind="stable")
    enough = int(np.searchsorted(np.cumsum(p[order]), mass)) + 1
    return top_k(p, min(enough, len(p)))


def write(params, choose, rng: np.random.Generator, limit: int = 19) -> tuple[str, ...]:
    """Genera un parte. `choose` cambia las probabilidades antes de sortear."""
    ids = [INDEX[END]]
    while len(ids) <= limit and (len(ids) == 1 or ids[-1] != INDEX[END]):
        p = choose(forward(params, np.array([ids]))[0][0, -1])
        ids.append(int(rng.choice(len(p), p=p)))
    return tuple(VOCABULARY[i] for i in ids[1:])


def warm(T: float):
    """Temperatura, a partir de las probabilidades: su logaritmo sirve de número de entrada a softmax."""
    return lambda p: softmax(np.log(np.maximum(p, 1e-300)) / T)


WAYS = {"la más probable": lambda p: top_k(p, 1), "T = 0.5": warm(0.5), "T = 1": lambda p: p, "T = 1.5": warm(1.5), "T = 2": warm(2.0),
        "T = 3": warm(3.0), "top-k, k = 3": lambda p: top_k(p, 3), "top-p, 0.9": lambda p: top_p(p, 0.9),
        "T = 2 y top-p, 0.9": lambda p: top_p(warm(2.0)(p), 0.9)}


def compare(texts: int = 300) -> dict[str, tuple[float, int]]:
    """De cada manera: qué fracción de los textos es correcta y cuántos correctos distintos hay."""
    params = trained()[1]
    out = {}
    for name, choose in WAYS.items():
        rng = np.random.default_rng(7)
        made = [write(params, choose, rng) for _ in range(texts)]
        good = [t for t in made if t in VALID]
        out[name] = (len(good) / texts, len(set(good)))
    return out


def main() -> None:
    p = softmax(SCORES)
    print(" " * 13 + "".join(f"{w:>10}" for w in WORDS))
    for name, q in (("completa", p), ("top-k, k = 3", top_k(p, 3)), ("top-p, 0.8", top_p(p, 0.8))):
        print(f"{name:13}" + "".join(f"{v:10.3f}" for v in q))
    print(f"Partes posibles: {len(VALID)}. De 300 textos:")
    print(f"{'':20}{'correctos':>10}{'distintos y correctos':>23}")
    for name, (good, different) in compare().items():
        print(f"{name:20}{100 * good:9.0f}%{different:23}")
    params, rng = trained()[1], np.random.default_rng(7)
    print("La más probable:", " ".join(write(params, WAYS["la más probable"], rng)))
    for _ in range(2):
        print("Con T = 3:", " ".join(write(params, WAYS["T = 3"], rng)))


if __name__ == "__main__":
    main()
