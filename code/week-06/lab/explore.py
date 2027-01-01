"""Torneos del laboratorio: qué aporta cada mejora, con su margen."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blunders import GAME, traps
from mcts import player, simulate
from players import TreePlayer, careful, paired_interval
from tournament import margin, match

SIMULATIONS, OPENINGS = 150, 20


def duel(name, a, b) -> None:
    points = match(a, b, OPENINGS)
    mean, paired = paired_interval(points)
    print(f"{name:36} {mean:.2f} ± {paired:.2f}   (sin parejas, ± {margin(points):.2f})", flush=True)


def seconds(agent) -> float:
    start = time.perf_counter()
    agent(GAME.start())
    return time.perf_counter() - start


VARIANTS = {
    "al azar": (simulate, False),
    "con cuidado, solo al simular": (careful, False),
    "con cuidado, también en el árbol": (careful, True),
}

if __name__ == "__main__":
    positions = traps(60)
    print("Posiciones con trampa donde cae, de 60")
    print(f"{'simulaciones':34}" + "".join(f"{n:5}" for n in (25, 50, 100, 400)))
    for name, (rollout, focused) in VARIANTS.items():
        falls = [sum(TreePlayer(n, i, rollout, focused)(state) in bad for i, (state, bad) in enumerate(positions))
                 for n in (25, 50, 100, 400)]
        print(f"{name:34}" + "".join(f"{f:5}" for f in falls), flush=True)
    print(f"\nTorneos, {SIMULATIONS} simulaciones por jugada, {2 * OPENINGS} partidas. Puntaje del primero, que siempre guarda el árbol")
    plain = lambda seed: player(GAME, SIMULATIONS, seed)
    duel("solo guardar el árbol", TreePlayer(SIMULATIONS, 1, simulate, False), plain(2))
    duel("con cuidado, solo al simular", TreePlayer(SIMULATIONS, 1, careful, False), plain(2))
    duel("con cuidado, también en el árbol", TreePlayer(SIMULATIONS, 1), plain(2))
    ratio = seconds(TreePlayer(2000, 0)) / seconds(TreePlayer(2000, 0, simulate, False))
    print(f"\nEn esta computadora, una simulación con cuidado tarda {ratio:.1f} veces lo que una al azar")
    fewer = max(1, round(SIMULATIONS / ratio))
    duel(f"mismo tiempo ({fewer} contra {SIMULATIONS})", TreePlayer(fewer, 1), plain(2))
