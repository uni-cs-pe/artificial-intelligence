"""Cuántos recorridos sorteados sirven si nunca se remuestrea. Cálculo exacto, sin sortear nada."""

import numpy as np

from corridor import SEED, STEPS, corridor
from hmm import HMM, filter_beliefs, simulate


def mean_weight(hmm: HMM, seen, power: int = 1) -> float:
    """El promedio de peso**power sobre todos los recorridos; el peso multiplica P(señal | estado) de cada paso."""
    v = hmm.start * hmm.sense[:, seen[0]] ** power
    for e in seen[1:]:
        v = (v @ hmm.move) * hmm.sense[:, e] ** power
    return float(v.sum())


def useful(hmm: HMM, seen) -> float:
    """La fracción de recorridos que cuenta, como el tamaño efectivo de la semana 10."""
    return mean_weight(hmm, seen) ** 2 / mean_weight(hmm, seen, 2)


def useful_one_step(hmm: HMM, seen) -> list[float]:
    """Lo mismo si cada paso empieza con todos los pesos iguales."""
    guess, out = hmm.start, []
    for e, belief in zip(seen, filter_beliefs(hmm, seen)[0]):
        b = hmm.sense[:, e]
        out.append(float((guess @ b) ** 2 / (guess @ b ** 2)))
        guess = belief @ hmm.move
    return out


def main() -> None:
    hmm = corridor()
    _, seen = simulate(hmm, STEPS, np.random.default_rng(SEED))
    one = useful_one_step(hmm, seen)
    print("De 10,000 recorridos del robot, cuántos cuentan")
    print("paso  sin remuestrear  si el paso empieza con pesos iguales")
    for t in (1, 2, 3, 5, 10, 20, 30):
        print(f"{t:4} {1e4 * useful(hmm, seen[:t]):16,.1f} {1e4 * one[t - 1]:12,.0f}")


if __name__ == "__main__":
    main()
