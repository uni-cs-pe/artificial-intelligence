"""Repetir el torneo: qué promete un intervalo de 95 %, cuándo miente, y el mejor de veinte."""

import math

import numpy as np

from tournament import margin


def series(chance: float, games: int, count: int, seed: int = 0) -> list[list[int]]:
    """`count` torneos de `games` partidas, sin empates, donde se gana con probabilidad `chance`."""
    return (np.random.default_rng(seed).random((count, games)) < chance).astype(int).tolist()


def coverage(chance: float, games: int) -> float:
    """Probabilidad exacta de que el intervalo contenga a `chance`: suma sobre todos los resultados posibles."""
    total = 0.0
    for wins in range(games + 1):
        points = [1] * wins + [0] * (games - wins)
        if abs(wins / games - chance) <= margin(points):
            total += math.comb(games, wins) * chance**wins * (1 - chance) ** (games - wins)
    return total


def best_of(players: int, games: int, repeats: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Con jugadores iguales al rival: puntaje medio del mejor y cuántas veces su intervalo deja fuera al 0.5."""
    wins = np.random.default_rng(seed).binomial(games, 0.5, size=(repeats, players)).max(axis=1)
    beats = [w / games - margin([1] * w + [0] * (games - w)) > 0.5 for w in wins.tolist()]
    return float(wins.mean()) / games, float(np.mean(beats))


TWENTY = series(0.5, 40, 20, seed=0)

if __name__ == "__main__":
    print("Veinte torneos de 40 partidas entre dos jugadores iguales")
    for i, points in enumerate(TWENTY, 1):
        mean, error = float(np.mean(points)), margin(points)
        print(f"{i:2}. {mean:.3f} ± {error:.2f}   de {mean - error:.2f} a {mean + error:.2f}{'' if abs(mean - 0.5) <= error else '   no contiene a 0.5'}")
    print("\nProbabilidad de que el intervalo contenga al puntaje verdadero")
    print("partidas" + "".join(f"{f'gana {p:.0%}':>12}" for p in (0.5, 0.8, 0.95)))
    for games in (10, 40, 400):
        print(f"{games:8}" + "".join(f"{coverage(p, games):12.0%}" for p in (0.5, 0.8, 0.95)))
    mean, beats = best_of(20, 40)
    print(f"\nVeinte valores de c que dan lo mismo, 40 partidas cada uno. El mejor puntúa {mean:.2f} en promedio,")
    print(f"y su intervalo queda por encima de 0.5 en {beats:.0%} de las veces")
    print("\nMismo puntaje, 100 partidas")
    for won, drawn in ((55, 0), (30, 50), (10, 90)):
        points = [1] * won + [0.5] * drawn + [0] * (100 - won - drawn)
        print(f"gana {won}, empata {drawn}, pierde {100 - won - drawn}: {np.mean(points):.2f} ± {margin(points):.3f}")
