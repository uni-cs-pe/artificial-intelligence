"""Podar un nodo de azar con cotas: cuándo se puede cortar y cuánto se ahorra."""

import numpy as np

LOW, HIGH = 0, 10


def interval(seen, outcomes: int) -> tuple[float, float]:
    """Entre qué valores está el promedio de `outcomes` resultados igual de probables, vistos los primeros."""
    rest = outcomes - len(seen)
    return (sum(seen) + rest * LOW) / outcomes, (sum(seen) + rest * HIGH) / outcomes


def look(values, alpha: float) -> int:
    """Cuántos resultados se miran antes de saber que el promedio no pasa de alfa."""
    for k in range(1, len(values) + 1):
        if interval(values[:k], len(values))[1] <= alpha:
            return k
    return len(values)


def look_min(values, alpha: float) -> int:
    """Lo mismo en un nodo MIN: basta un valor que no pase de alfa."""
    return next((k for k, v in enumerate(values, 1) if v <= alpha), len(values))


def share(outcomes: int, chance: bool, actions: int = 5, trees: int = 2000, seed: int = 0) -> float:
    """Parte de las hojas que se mira en árboles de MAX sobre azar (o sobre MIN), con hojas enteras de 0 a 10."""
    rng, seen = np.random.default_rng(seed), 0
    for _ in range(trees):
        alpha = -1.0
        for values in rng.integers(LOW, HIGH + 1, size=(actions, outcomes)).tolist():
            seen += (look if chance else look_min)(values, alpha)
            alpha = max(alpha, sum(values) / outcomes if chance else min(values))
    return seen / (trees * actions * outcomes)


EXAMPLE, ALPHA = [3, 5, 1, 8], 6

if __name__ == "__main__":
    print(f"Cuatro resultados igual de probables, entre {LOW} y {HIGH}. MAX ya tiene {ALPHA}")
    for k in range(1, look(EXAMPLE, ALPHA) + 1):
        low, high = interval(EXAMPLE[:k], len(EXAMPLE))
        print(f"vistos {str(EXAMPLE[:k]):12} el promedio está entre {low:.2f} y {high:.2f}{'   se corta' if high <= ALPHA else ''}")
    print("\nHojas que se miran en árboles al azar: MAX elige entre 5 nodos")
    print("hijos por nodo   nodos MIN   nodos de azar")
    for outcomes in (2, 6, 21):
        print(f"{outcomes:14} {share(outcomes, False):11.0%} {share(outcomes, True):15.0%}")
