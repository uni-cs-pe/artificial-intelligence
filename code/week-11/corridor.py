"""Un robot en un pasillo que da la vuelta a un patio. No sabe dónde está; ve puertas o pared."""

import numpy as np

from hmm import HMM, filter_beliefs, simulate, smooth, viterbi

CELLS = 20
DOORS = (0, 3, 4, 9, 14)
ADVANCE = {0: 0.15, 1: 0.75, 2: 0.10}      # patina, avanza una celda, se pasa
HIT = 0.9                                  # P(el sensor dice lo que hay)
STEPS = 30
RUNS = 200
SEED = 1


def corridor() -> HMM:
    move, sense = np.zeros((CELLS, CELLS)), np.zeros((CELLS, 2))
    for i in range(CELLS):
        for k, p in ADVANCE.items():
            move[i, (i + k) % CELLS] = p
        sense[i] = (1 - HIT, HIT) if i in DOORS else (HIT, 1 - HIT)
    return HMM(tuple(map(str, range(CELLS))), ("pared", "puerta"), np.full(CELLS, 1 / CELLS), move, sense)


def impossible_moves(hmm: HMM, path) -> int:
    """Cuántos pasos de la secuencia tienen probabilidad 0 según la transición."""
    return sum(hmm.move[a, b] == 0 for a, b in zip(path, path[1:]))


def compare(hmm: HMM, runs: int = RUNS, steps: int = STEPS) -> dict:
    """Con semillas 0, 1, ...: (fracción de aciertos en cada paso, corridas con algún movimiento imposible)."""
    hits = {name: np.zeros(steps) for name in ("filtrado", "suavizado", "Viterbi")}
    broken = dict.fromkeys(hits, 0)
    for seed in range(runs):
        states, seen = simulate(hmm, steps, np.random.default_rng(seed))
        answers = (filter_beliefs(hmm, seen)[0].argmax(axis=1), smooth(hmm, seen).argmax(axis=1), viterbi(hmm, seen)[0])
        for name, answer in zip(hits, answers):
            hits[name] += np.array(answer) == np.array(states)
            broken[name] += impossible_moves(hmm, answer) > 0
    return {name: (h / runs, broken[name]) for name, h in hits.items()}


def main() -> None:
    hmm = corridor()
    states, seen = simulate(hmm, STEPS, np.random.default_rng(SEED))
    beliefs, _ = filter_beliefs(hmm, seen)
    print(f"Una corrida (semilla {SEED})")
    print(f"{'paso':>4} {'sensor':>7} {'celda':>6} {'más probable':>13} {'con prob.':>10} {'celdas con más de 5 %':>22}")
    for t in (0, 1, 2, 5, 9, 14, 17, 18, 24, 29):
        b = beliefs[t]
        print(f"{t + 1:4} {hmm.signals[seen[t]]:>7} {states[t]:6} {b.argmax():13} {b.max():10.2f} {(b > 0.05).sum():22}")
    print(f"\n{RUNS} corridas de {STEPS} pasos: celdas acertadas")
    print(f"{'':12} {'paso 1':>8} {'paso 10':>8} {'paso 30':>8} {'promedio':>9} {'con saltos imposibles':>22}")
    for name, (h, broken) in compare(hmm).items():
        print(f"{name:12} {h[0]:8.1%} {h[9]:8.1%} {h[29]:8.1%} {h.mean():9.1%} {broken:22}")


if __name__ == "__main__":
    main()
